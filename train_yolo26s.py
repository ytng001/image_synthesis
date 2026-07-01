import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

r"""
python train_yolo26s.py `
  --data "c:\Research\sbs_yolo26\sbst_crowd\data.yaml" `
  --model "c:\Research\sbs_yolo26\yolo26s.pt" `
  --epochs 300 `
  --batch 8 `
  --imgsz 768 `
  --device 0 `
  --lr0 0.003 `
  --lrf 0.005 `
  --hsv-h 0.015 `
  --hsv-s 0.7 `
  --hsv-v 0.4 `
  --degrees 10.0 `
  --translate 0.1 `
  --scale 0.5 `
  --fliplr 0.5 `
  --mosaic 1.0
"""
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO v26s on a prepared dataset")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("prepared_yolo/data.yaml"),
        help="Path to data.yaml produced by prepare_yolo_data.py",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26s.pt",
        help="Base model weights (local path or model name).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a checkpoint .pt file (for example, runs/train/exp/weights/last.pt).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="0", help="Device id or 'cpu'")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/train"),
        help="Project directory for saving runs",
    )
    parser.add_argument("--name", type=str, default=None, help="Run name; auto-generated if omitted")
    parser.add_argument("--exist-ok", action="store_true", help="Overwrite existing run directory")
    parser.add_argument("--resume", action="store_true", help="Resume the last run in the given project/name")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--optimizer", type=str, default="auto", help="Optimizer (auto, sgd, adam, adamw)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay")
    parser.add_argument("--momentum", type=float, default=0.937, help="Momentum (or beta1 for Adam)")
    parser.add_argument("--save-period", type=int, default=-1, help="Save checkpoint every N epochs (-1 disables)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Image augmentation parameters (industrial standards)
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV-Hue augmentation (fraction)")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="HSV-Saturation augmentation (fraction)")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="HSV-Value augmentation (fraction)")
    parser.add_argument("--degrees", type=float, default=10.0, help="Rotation degrees (-180 to +180)")
    parser.add_argument("--translate", type=float, default=0.1, help="Image translation (fraction of image size)")
    parser.add_argument("--scale", type=float, default=0.5, help="Image scale augmentation (fraction)")
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability (0.0-1.0)")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability (0.0-1.0)")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability (0.0-1.0)")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup augmentation probability (0.0-1.0)")
    return parser.parse_args()


def validate_paths(data_path: Path) -> None:
    if not data_path.exists():
        raise SystemExit(f"data.yaml not found: {data_path}")


def make_run_name(name: Optional[str]) -> str:
    if name:
        return name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"yolo26s_{timestamp}"


def find_latest_last_checkpoint(project_dir: Path, run_name: Optional[str]) -> Optional[Path]:
    if run_name:
        candidate = project_dir / run_name / "weights" / "last.pt"
        return candidate if candidate.exists() else None

    if not project_dir.exists():
        return None

    candidates = [p for p in project_dir.rglob("last.pt") if p.parent.name == "weights"]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def print_device_report(device_arg: str) -> None:
    cuda_available = torch.cuda.is_available()
    print("Device report before training:")
    print(f"  Requested device arg: {device_arg}")
    print(f"  torch.cuda.is_available(): {cuda_available}")

    if not cuda_available:
        print("  Training will run on CPU unless another accelerator backend is configured.")
        return

    gpu_count = torch.cuda.device_count()
    print(f"  CUDA device count: {gpu_count}")
    for idx in range(gpu_count):
        print(f"  GPU {idx}: {torch.cuda.get_device_name(idx)}")

    # Show which GPU index is implied by the --device argument when possible.
    normalized = device_arg.strip().lower()
    if normalized == "cpu":
        print("  Note: --device=cpu forces CPU training even though CUDA is available.")
    elif normalized.isdigit():
        chosen = int(normalized)
        if 0 <= chosen < gpu_count:
            print(f"  Selected GPU: {chosen} ({torch.cuda.get_device_name(chosen)})")
        else:
            print(f"  Warning: requested GPU index {chosen} is out of range [0, {gpu_count - 1}].")
    else:
        print("  Non-numeric device argument provided; Ultralytics will resolve the target device.")


def main() -> None:
    args = parse_args()

    data_path = args.data.resolve()
    validate_paths(data_path)

    project_dir = args.project.resolve()
    resume_ckpt: Optional[Path] = None

    if args.checkpoint is not None:
        resume_ckpt = args.checkpoint.resolve()
        if not resume_ckpt.exists():
            raise SystemExit(f"Checkpoint not found: {resume_ckpt}")
    elif args.resume:
        resume_ckpt = find_latest_last_checkpoint(project_dir, args.name)
        if resume_ckpt is None:
            raise SystemExit(
                "--resume was requested but no last checkpoint was found. "
                "Provide --name for an existing run, or pass --checkpoint explicitly."
            )

    run_name = make_run_name(args.name)
    model_source = str(resume_ckpt) if resume_ckpt else args.model
    model = YOLO(model_source)

    if resume_ckpt:
        run_name = resume_ckpt.parent.parent.name
        print(f"Resuming from checkpoint: {resume_ckpt}")

    print(f"Starting training with model={model_source}, data={data_path}, run={run_name}")
    print_device_report(args.device)

    should_resume = args.resume or (resume_ckpt is not None)

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=run_name,
        exist_ok=args.exist_ok,
        resume=should_resume,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        save_period=args.save_period,
        seed=args.seed,
        # Image augmentation parameters (industrial standards)
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
    )

    print("Training complete.")
    if hasattr(results, "save_dir"):
        print(f"Run artifacts: {results.save_dir}")


if __name__ == "__main__":
    main()
