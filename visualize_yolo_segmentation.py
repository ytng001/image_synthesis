"""Draw YOLO segmentation polygons on an image.

Example:
    python visualize_yolo_segmentation.py --image test.jpg --labels test.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


# Change these names to match the class order in your dataset YAML, if desired.
CLASS_NAMES: dict[int, str] = {}


def color_for_class(class_id: int) -> tuple[int, int, int]:
    """Return a repeatable bright BGR color for a class ID."""
    hue = (class_id * 47) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    return tuple(int(x) for x in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def read_polygons(label_path: Path, image_width: int, image_height: int):
    """Read YOLO segmentation labels as (class_id, integer_pixel_polygon)."""
    polygons = []
    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        values = raw_line.split()
        if not values:
            continue
        if len(values) < 7 or (len(values) - 1) % 2:
            print(f"Skipping invalid row {line_number}: expected class ID plus polygon points.")
            continue

        class_id = int(values[0])
        normalized_points = np.asarray(values[1:], dtype=np.float32).reshape(-1, 2)
        points = normalized_points * np.array([image_width, image_height], dtype=np.float32)
        points = np.rint(points).astype(np.int32)
        polygons.append((class_id, points))
    return polygons


def visualize(image_path: Path, label_path: Path, output_path: Path, alpha: float) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]
    overlay = image.copy()
    polygons = read_polygons(label_path, width, height)

    for class_id, points in polygons:
        color = color_for_class(class_id)
        contour = points.reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [contour], color)
        cv2.polylines(image, [contour], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        name = CLASS_NAMES.get(class_id, f"class {class_id}")
        text_position = tuple(points[0])
        cv2.putText(image, name, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    result = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result):
        raise OSError(f"Could not write output image: {output_path}")

    print(f"Visualized {len(polygons)} segmentation polygon(s).")
    print(f"Saved: {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize YOLO segmentation labels.")
    parser.add_argument("--image", type=Path, default=Path("test.jpg"), help="Input image path")
    parser.add_argument("--labels", type=Path, default=Path("test.txt"), help="YOLO label path")
    parser.add_argument("--output", type=Path, default=Path("test_segmentation.jpg"), help="Output image path")
    parser.add_argument("--alpha", type=float, default=0.40, help="Mask opacity from 0 to 1")
    args = parser.parse_args()

    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be between 0 and 1")
    if not args.labels.is_file():
        parser.error(f"Label file not found: {args.labels}")

    visualize(args.image, args.labels, args.output, args.alpha)


if __name__ == "__main__":
    main()
