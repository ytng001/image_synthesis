"""YOLO-segmentation dataset compositing API."""
from __future__ import annotations

import json
import random
import shutil
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import io
import zipfile
from fastapi.responses import FileResponse, StreamingResponse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ASSETS = DATA / "assets"
STATE_FILE = DATA / "state.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = FastAPI(title="SynthLab API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


def initial_state() -> dict[str, Any]:
    project = {"id": new_id("project"), "name": "Untitled project", "images": [], "foregrounds": [], "backgrounds": [], "outputs": []}
    return {"projects": [project], "active_project_id": project["id"]}


def state() -> dict[str, Any]:
    DATA.mkdir(exist_ok=True)
    value = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else initial_state()
    # Migrate the first flat-state prototype without losing existing local work.
    if "projects" not in value:
        project = {"id": new_id("project"), "name": "Imported legacy project", "images": value.get("images", []), "foregrounds": value.get("foregrounds", []), "backgrounds": value.get("backgrounds", []), "outputs": value.get("outputs", [])}
        value = {"projects": [project], "active_project_id": project["id"]}
        save_state(value)
    return value


def save_state(value: dict[str, Any]) -> None:
    DATA.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(value, indent=2), encoding="utf-8")


def active_project(value: dict[str, Any]) -> dict[str, Any]:
    project = next((item for item in value["projects"] if item["id"] == value["active_project_id"]), None)
    if project is None:
        raise HTTPException(404, "Active project not found")
    return project


def client_state(value: dict[str, Any]) -> dict[str, Any]:
    project = active_project(value)
    return {**project, "active_project_id": value["active_project_id"], "projects": [{"id": item["id"], "name": item["name"]} for item in value["projects"]]}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def asset_url(path: Path) -> str:
    return "/assets/" + path.relative_to(ASSETS).as_posix()


def parse_yolo(label: Path, width: int, height: int) -> list[dict[str, Any]]:
    instances = []
    if not label.exists():
        return instances
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) < 7 or (len(values) - 1) % 2:
            continue
        try:
            class_id = int(values[0])
            points = np.asarray(values[1:], dtype=np.float32).reshape(-1, 2)
        except ValueError:
            continue
        points = np.clip(points, 0, 1)
        instances.append({"id": new_id("inst"), "class_id": class_id, "points": points.round(6).tolist(), "line": line_number})
    return instances


async def save_uploads(files: list[UploadFile], folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for upload in files:
        # Browsers may send relative folders; flatten safely while retaining unique names.
        name = Path(upload.filename or "upload").name
        target = folder / name
        if target.exists():
            target = folder / f"{uuid.uuid4().hex[:6]}_{name}"
        with target.open("wb") as destination:
            shutil.copyfileobj(upload.file, destination)
        saved.append(target)
    return saved


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return client_state(state())


@app.get("/api/outputs/{output_id}/visualization")
def visualize_output(output_id: str) -> FileResponse:
    """Render a validation preview from the exact exported YOLO file."""
    project = active_project(state())
    output = next((item for item in project["outputs"] if item["id"] == output_id), None)
    if not output:
        raise HTTPException(404, "Output not found")
    image_path = ASSETS / output["url"].replace("/assets/", "")
    image = cv2.imread(str(image_path))
    if image is None:
        raise HTTPException(404, "Output image not found")
    overlay = image.copy()
    height, width = image.shape[:2]
    label_url = output.get("label_url")
    if label_url:
        label_path = ASSETS / label_url.replace("/assets/", "")
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) < 7 or (len(values) - 1) % 2:
                    continue
                class_id = int(values[0])
                points = np.asarray(values[1:], dtype=np.float32).reshape(-1, 2) * [width, height]
                points = np.rint(points).astype(np.int32)
                hue = (class_id * 47) % 180
                color = tuple(int(value) for value in cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
                contour = points.reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [contour], color)
                cv2.polylines(image, [contour], True, color, 2, cv2.LINE_AA)
                moments = cv2.moments(contour)
                center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])) if moments["m00"] else tuple(points[0])
                cv2.putText(image, f"Class {class_id}", center, cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 2, cv2.LINE_AA)
    result = cv2.addWeighted(overlay, .38, image, .62, 0)
    preview_path = ASSETS / "outputs" / f"{output_id}_annotated.png"
    cv2.imwrite(str(preview_path), result)
    return FileResponse(preview_path, media_type="image/png")

@app.get("/api/export")
def export_dataset() -> StreamingResponse:
    """Bundle every generated output into a ready-to-train YOLO dataset zip."""
    current = state()
    project = active_project(current)
    outputs = [o for o in project["outputs"] if o.get("label_url")]
    if not outputs:
        raise HTTPException(422, "No outputs with labels to export yet")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        train_lines = []
        used_names: set[str] = set()
        for output in outputs:
            image_path = ASSETS / output["url"].replace("/assets/", "")
            label_path = ASSETS / output["label_url"].replace("/assets/", "")
            if not image_path.exists() or not label_path.exists():
                continue
            stem = image_path.stem
            # Guard against stem collisions across imported + generated outputs.
            if stem in used_names:
                stem = f"{stem}_{output['id']}"
            used_names.add(stem)
            image_name = f"{stem}{image_path.suffix}"
            archive.write(image_path, f"images/{image_name}")
            archive.write(label_path, f"labels/{stem}.txt")
            train_lines.append(f"./images/{image_name}")

        archive.writestr("train.txt", "\n".join(train_lines) + "\n")

    buffer.seek(0)
    filename = f"{project['name'].strip().replace(' ', '_') or 'dataset'}_yolo_export.zip"
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

class ProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@app.post("/api/projects")
def create_project(request: ProjectRequest) -> dict[str, Any]:
    current = state()
    project = {"id": new_id("project"), "name": request.name.strip(), "images": [], "foregrounds": [], "backgrounds": [], "outputs": []}
    current["projects"].append(project)
    current["active_project_id"] = project["id"]
    save_state(current)
    return client_state(current)


@app.patch("/api/projects/{project_id}")
def rename_project(project_id: str, request: ProjectRequest) -> dict[str, Any]:
    current = state()
    project = next((item for item in current["projects"] if item["id"] == project_id), None)
    if not project:
        raise HTTPException(404, "Project not found")
    project["name"] = request.name.strip()
    save_state(current)
    return client_state(current)


@app.post("/api/projects/{project_id}/activate")
def activate_project(project_id: str) -> dict[str, Any]:
    current = state()
    if not any(item["id"] == project_id for item in current["projects"]):
        raise HTTPException(404, "Project not found")
    current["active_project_id"] = project_id
    save_state(current)
    return client_state(current)


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, Any]:
    current = state()
    if len(current["projects"]) == 1:
        raise HTTPException(422, "Create another project before deleting the last project")
    if not any(item["id"] == project_id for item in current["projects"]):
        raise HTTPException(404, "Project not found")
    current["projects"] = [item for item in current["projects"] if item["id"] != project_id]
    if current["active_project_id"] == project_id:
        current["active_project_id"] = current["projects"][0]["id"]
    save_state(current)
    return client_state(current)


@app.post("/api/source-upload")
async def source_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload a YOLO dataset folder: images plus same-stem .txt segmentation labels."""
    batch = ASSETS / "source" / uuid.uuid4().hex
    paths = await save_uploads(files, batch)
    labels = {p.stem: p for p in paths if p.suffix.lower() == ".txt"}
    images = [p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS]
    current = state()
    project = active_project(current)
    imported, skipped = 0, []
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            skipped.append(image_path.name)
            continue
        h, w = image.shape[:2]
        item = {"id": new_id("image"), "name": image_path.name, "url": asset_url(image_path), "width": w, "height": h,
                "instances": parse_yolo(labels.get(image_path.stem, Path("__missing__")), w, h)}
        project["images"].append(item)
        imported += 1
    save_state(current)
    return {"imported": imported, "unmatched_images": sum(1 for i in images if i.stem not in labels), "skipped": skipped, "state": client_state(current)}


@app.post("/api/background-upload")
async def background_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    batch = ASSETS / "backgrounds" / uuid.uuid4().hex
    paths = await save_uploads(files, batch)
    current = state()
    project = active_project(current)
    added = 0
    for path in paths:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        h, w = image.shape[:2]
        project["backgrounds"].append({"id": new_id("bg"), "name": path.name, "url": asset_url(path), "width": w, "height": h})
        added += 1
    save_state(current)
    return {"imported": added, "state": client_state(current)}


@app.post("/api/result-upload")
async def result_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Import generated image/YOLO-label pairs solely for result visualization."""
    batch = ASSETS / "imported-results" / uuid.uuid4().hex
    paths = await save_uploads(files, batch)
    labels = {path.stem: path for path in paths if path.suffix.lower() == ".txt"}
    current = state()
    project = active_project(current)
    added = 0
    for path in paths:
        if path.suffix.lower() not in IMAGE_EXTENSIONS or cv2.imread(str(path)) is None:
            continue
        label = labels.get(path.stem)
        project["outputs"].append({"id": new_id("imported"), "url": asset_url(path), "label_url": asset_url(label) if label else None,
                                   "instances": len(label.read_text(encoding="utf-8").splitlines()) if label else 0})
        added += 1
    save_state(current)
    return {"imported": added, "state": client_state(current)}

@app.delete("/api/outputs")
def clear_outputs() -> dict[str, Any]:
    """Delete every output image/label for the active project and clear its list."""
    current = state()
    project = active_project(current)
    for output in project["outputs"]:
        for key in ("url", "label_url"):
            url = output.get(key)
            if not url:
                continue
            path = ASSETS / url.replace("/assets/", "")
            path.unlink(missing_ok=True)
    removed = len(project["outputs"])
    project["outputs"] = []
    save_state(current)
    return {"removed": removed, "state": client_state(current)}

class ForegroundRequest(BaseModel):
    instance_ids: list[str] = Field(min_length=1)
    parent_instance_id: str | None = None


@app.post("/api/foregrounds")
def create_foregrounds(request: ForegroundRequest) -> dict[str, Any]:
    current = state()
    project = active_project(current)
    lookup = {instance["id"]: (image, instance) for image in project["images"] for instance in image["instances"]}
    selected = [lookup[item_id] for item_id in request.instance_ids if item_id in lookup]
    if not selected:
        raise HTTPException(404, "No selected instances were found")
    image_ids = {image["id"] for image, _ in selected}
    if len(image_ids) != 1:
        raise HTTPException(422, "A composite foreground must use instances from one source image")
    image_record = selected[0][0]
    if request.parent_instance_id and request.parent_instance_id not in request.instance_ids:
        raise HTTPException(422, "The parent must be one of the selected instances")
    parent_id = request.parent_instance_id or selected[0][1]["id"]
    parent = lookup[parent_id][1]
    source = cv2.imread(str(ASSETS / image_record["url"].replace("/assets/", "")), cv2.IMREAD_COLOR)
    masks: list[tuple[dict[str, Any], np.ndarray]] = []
    combined_mask = np.zeros(source.shape[:2], dtype=np.uint8)
    for _, instance in selected:
        points = (np.asarray(instance["points"], dtype=np.float32) * [image_record["width"], image_record["height"]]).round().astype(np.int32)
        mask = np.zeros(source.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        masks.append((instance, mask))
        combined_mask = cv2.bitwise_or(combined_mask, mask)
    x, y, w, h = cv2.boundingRect(combined_mask)
    rgba = cv2.cvtColor(source[y:y+h, x:x+w], cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = combined_mask[y:y+h, x:x+w]
    foreground_id = new_id("fg")
    target = ASSETS / "foregrounds" / f"{foreground_id}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), rgba)
    components = []
    for index, (instance, mask) in enumerate(masks):
        component_path = ASSETS / "foregrounds" / f"{foreground_id}_part_{index}.png"
        cv2.imwrite(str(component_path), mask[y:y+h, x:x+w])
        components.append({"source_instance_id": instance["id"], "class_id": instance["class_id"], "mask_url": asset_url(component_path)})
    item = {"id": foreground_id, "name": f"class {parent['class_id']} composite · {image_record['name']}", "class_id": parent["class_id"],
            "parent_instance_id": parent_id, "url": asset_url(target), "width": w, "height": h, "components": components}
    project["foregrounds"].append(item)
    created = [item]
    save_state(current)
    return {"created": created, "state": client_state(current)}


class CompositionObject(BaseModel):
    foreground_id: str
    x: float
    y: float
    scale: float = Field(default=1, gt=0.02, le=10)
    rotation: float = 0
    shear: float = Field(default=0, ge=-45, le=45)
    flip_x: bool = False
    flip_y: bool = False
    brightness: float = Field(default=1, ge=0.2, le=2.0)
    contrast: float = Field(default=1, ge=0.2, le=2.0)
    saturation: float = Field(default=1, ge=0, le=2.0)
    blur: float = Field(default=0, ge=0, le=10)
    noise: float = Field(default=0, ge=0, le=50)
    random: "RandomTransform | None" = None


class RandomTransform(BaseModel):
    scale_min: float = Field(default=1, gt=0.02, le=10)
    scale_max: float = Field(default=1, gt=0.02, le=10)
    rotation_min: float = Field(default=0, ge=-360, le=360)
    rotation_max: float = Field(default=0, ge=-360, le=360)
    shear_min: float = Field(default=0, ge=-45, le=45)
    shear_max: float = Field(default=0, ge=-45, le=45)
    brightness_min: float = Field(default=1, ge=0.2, le=2.0)
    brightness_max: float = Field(default=1, ge=0.2, le=2.0)
    contrast_min: float = Field(default=1, ge=0.2, le=2.0)
    contrast_max: float = Field(default=1, ge=0.2, le=2.0)
    saturation_min: float = Field(default=1, ge=0, le=2.0)
    saturation_max: float = Field(default=1, ge=0, le=2.0)
    blur_min: float = Field(default=0, ge=0, le=10)
    blur_max: float = Field(default=0, ge=0, le=10)
    noise_min: float = Field(default=0, ge=0, le=50)
    noise_max: float = Field(default=0, ge=0, le=50)


class ComposeRequest(BaseModel):
    background_id: str
    objects: list[CompositionObject] = Field(min_length=1)
    feather: float = Field(default=1.0, ge=0, le=5)
    allow_overlay: bool = True
    output_width: int = Field(default=0, ge=0, le=4096)
    output_height: int = Field(default=0, ge=0, le=4096)
    resize_mode: str = Field(default="contain", pattern="^(contain|cover)$")
    random_position: bool = False


def transform_foreground(rgba: np.ndarray, scale: float, rotation: float, shear: float = 0, flip_x: bool = False, flip_y: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if flip_x:
        rgba = cv2.flip(rgba, 1)
    if flip_y:
        rgba = cv2.flip(rgba, 0)
    h, w = rgba.shape[:2]
    scaled = cv2.resize(rgba, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_LANCZOS4)
    h, w = scaled.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rotation, 1)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += nw / 2 - w / 2
    matrix[1, 2] += nh / 2 - h / 2
    rotated = cv2.warpAffine(scaled, matrix, (nw, nh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    shear_factor = np.tan(np.deg2rad(shear))
    shear_width = max(1, round(nw + abs(shear_factor) * nh))
    shear_matrix = np.float32([[1, shear_factor, max(0, -shear_factor * nh)], [0, 1, 0]])
    transformed = cv2.warpAffine(rotated, shear_matrix, (shear_width, nh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    return transformed[:, :, :3], transformed[:, :, 3]


def transform_mask(mask: np.ndarray, scale: float, rotation: float, shear: float, flip_x: bool, flip_y: bool) -> np.ndarray:
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 3] = mask
    _, alpha = transform_foreground(rgba, scale, rotation, shear, flip_x, flip_y)
    return alpha


def apply_appearance(rgb: np.ndarray, brightness: float, contrast: float, saturation: float, blur: float, noise: float) -> np.ndarray:
    """Apply foreground-only photometric augmentation without changing its mask."""
    result = rgb.astype(np.float32)
    result = result * contrast + (brightness - 1) * 127.5
    result = np.clip(result, 0, 255).astype(np.uint8)
    if saturation != 1:
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if blur > .05:
        result = cv2.GaussianBlur(result, (0, 0), blur)
    if noise > .05:
        result = np.clip(result.astype(np.float32) + np.random.normal(0, noise, result.shape), 0, 255).astype(np.uint8)
    return result


@app.post("/api/compose")
def compose(request: ComposeRequest) -> dict[str, Any]:
    current = state()
    project = active_project(current)
    backgrounds = {item["id"]: item for item in project["backgrounds"]}
    foregrounds = {item["id"]: item for item in project["foregrounds"]}
    if request.background_id not in backgrounds:
        raise HTTPException(404, "Background not found")
    background = backgrounds[request.background_id]
    canvas = cv2.imread(str(ASSETS / background["url"].replace("/assets/", "")), cv2.IMREAD_COLOR)
    if canvas is None:
        raise HTTPException(500, "Background file cannot be read")
    if request.output_width and request.output_height:
        source_h, source_w = canvas.shape[:2]
        if request.resize_mode == "contain":
            factor = min(request.output_width / source_w, request.output_height / source_h)
            resized = cv2.resize(canvas, (round(source_w * factor), round(source_h * factor)), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
            top = (request.output_height - resized.shape[0]) // 2
            left = (request.output_width - resized.shape[1]) // 2
            canvas = cv2.copyMakeBorder(resized, top, request.output_height-resized.shape[0]-top, left, request.output_width-resized.shape[1]-left, cv2.BORDER_CONSTANT, value=(114,114,114))
        else:
            factor = max(request.output_width / source_w, request.output_height / source_h)
            resized = cv2.resize(canvas, (round(source_w * factor), round(source_h * factor)), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
            top = (resized.shape[0] - request.output_height) // 2
            left = (resized.shape[1] - request.output_width) // 2
            canvas = resized[top:top+request.output_height, left:left+request.output_width]
    height, width = canvas.shape[:2]
    # Each placed foreground is a group. Child component masks must retain their
    # own class IDs and must not hide one another during annotation export.
    object_groups: list[tuple[list[tuple[int, np.ndarray]], np.ndarray]] = []
    sampled_transforms = []
    occupied = np.zeros((height, width), dtype=np.uint8)
    for obj in request.objects:
        fg = foregrounds.get(obj.foreground_id)
        if not fg:
            continue
        rgba = cv2.imread(str(ASSETS / fg["url"].replace("/assets/", "")), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            continue
        if obj.random:
            if obj.random.scale_min > obj.random.scale_max or obj.random.rotation_min > obj.random.rotation_max or obj.random.shear_min > obj.random.shear_max:
                raise HTTPException(422, "Each random minimum must be less than or equal to its maximum")
            scale = random.uniform(obj.random.scale_min, obj.random.scale_max)
            rotation = random.uniform(obj.random.rotation_min, obj.random.rotation_max)
            shear = random.uniform(obj.random.shear_min, obj.random.shear_max)
            brightness = random.uniform(obj.random.brightness_min, obj.random.brightness_max)
            contrast = random.uniform(obj.random.contrast_min, obj.random.contrast_max)
            saturation = random.uniform(obj.random.saturation_min, obj.random.saturation_max)
            blur = random.uniform(obj.random.blur_min, obj.random.blur_max)
            noise = random.uniform(obj.random.noise_min, obj.random.noise_max)
        else:
            scale, rotation, shear = obj.scale, obj.rotation, obj.shear
            brightness, contrast, saturation, blur, noise = obj.brightness, obj.contrast, obj.saturation, obj.blur, obj.noise
        sampled_transforms.append({"foreground_id": obj.foreground_id, "scale": round(scale, 4), "rotation": round(rotation, 4), "shear": round(shear, 4), "flip_x": obj.flip_x, "flip_y": obj.flip_y, "brightness": round(brightness, 4), "contrast": round(contrast, 4), "saturation": round(saturation, 4), "blur": round(blur, 4), "noise": round(noise, 4)})
        rgb, alpha = transform_foreground(rgba, scale, rotation, shear, obj.flip_x, obj.flip_y)
        # Keep the fully transformed foreground inside the target canvas. This
        # also protects batch generation when a sampled scale is too large.
        if alpha.shape[1] > width or alpha.shape[0] > height:
            scale *= min(width / alpha.shape[1], height / alpha.shape[0]) * .98
            rgb, alpha = transform_foreground(rgba, scale, rotation, shear, obj.flip_x, obj.flip_y)
        rgb = apply_appearance(rgb, brightness, contrast, saturation, blur, noise)
        if request.feather:
            alpha = cv2.GaussianBlur(alpha, (0, 0), request.feather)
        x = random.randint(0, max(0, width-alpha.shape[1])) if request.random_position else round(obj.x)
        y = random.randint(0, max(0, height-alpha.shape[0])) if request.random_position else round(obj.y)
        x = min(max(0, x), max(0, width - alpha.shape[1]))
        y = min(max(0, y), max(0, height - alpha.shape[0]))
        x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + alpha.shape[1]), min(height, y + alpha.shape[0])
        if x1 >= x2 or y1 >= y2:
            continue
        ax1, ay1 = x1 - x, y1 - y
        a = alpha[ay1:ay1 + y2-y1, ax1:ax1 + x2-x1].astype(np.float32) / 255
        current_mask = (a > .5).astype(np.uint8) * 255
        if not request.allow_overlay and cv2.countNonZero(cv2.bitwise_and(occupied[y1:y2, x1:x2], current_mask)):
            raise HTTPException(422, "Foregrounds overlap. Enable allow overlay or re-roll their placement.")
        occupied[y1:y2, x1:x2] = cv2.bitwise_or(occupied[y1:y2, x1:x2], current_mask)
        color = rgb[ay1:ay1 + y2-y1, ax1:ax1 + x2-x1]
        roi = canvas[y1:y2, x1:x2]
        canvas[y1:y2, x1:x2] = (color * a[..., None] + roi * (1 - a[..., None])).astype(np.uint8)
        components = fg.get("components") or [{"class_id": fg["class_id"], "mask_url": fg["url"]}]
        component_layers: list[tuple[int, np.ndarray]] = []
        object_mask = np.zeros((height, width), dtype=np.uint8)
        for component in components:
            if component["mask_url"] == fg["url"]:
                component_mask = rgba[:, :, 3]
            else:
                component_mask = cv2.imread(str(ASSETS / component["mask_url"].replace("/assets/", "")), cv2.IMREAD_GRAYSCALE)
            transformed_mask = transform_mask(component_mask, scale, rotation, shear, obj.flip_x, obj.flip_y)
            mask_roi = transformed_mask[ay1:ay1 + y2-y1, ax1:ax1 + x2-x1]
            full_mask = np.zeros((height, width), dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = (mask_roi > 127).astype(np.uint8) * 255
            component_layers.append((component["class_id"], full_mask))
            object_mask = cv2.bitwise_or(object_mask, full_mask)
        object_groups.append((component_layers, object_mask))
    # Objects higher in the supplied list are underneath later objects. Child
    # masks in one composite share the same transform and retain their labels.
    occluder = np.zeros((height, width), dtype=np.uint8)
    label_lines = []
    for component_layers, object_mask in reversed(object_groups):
        for class_id, mask in component_layers:
            visible = cv2.bitwise_and(mask, cv2.bitwise_not(occluder))
            # Preserve the transformed binary mask boundary. Polygon reduction can
            # visibly shift narrow PPE/hand boundaries and make validation misleading.
            contours, _ = cv2.findContours(visible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if cv2.contourArea(contour) < 9:
                    continue
                contour = contour.reshape(-1, 2)
                if len(contour) < 3:
                    continue
                normalized = contour.astype(np.float32) / [width, height]
                label_lines.append(str(class_id) + " " + " ".join(f"{value:.6f}" for point in normalized for value in point))
        occluder = cv2.bitwise_or(occluder, object_mask)
    output_id = new_id("synth")
    output_dir = ASSETS / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path, label_path = output_dir / f"{output_id}.jpg", output_dir / f"{output_id}.txt"
    cv2.imwrite(str(image_path), canvas)
    label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
    result = {"id": output_id, "url": asset_url(image_path), "label_url": asset_url(label_path), "instances": len(label_lines), "sampled_transforms": sampled_transforms}
    project["outputs"].append(result)
    save_state(current)
    return result


ASSETS.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
