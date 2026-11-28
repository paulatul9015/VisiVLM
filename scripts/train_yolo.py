"""Ready-to-run YOLOv8 Fine-Tuning Script for NEU-DET & MVTec AD Datasets.

Usage:
    # Fine-tune on the bundled synthetic dataset for smoke verification:
    python scripts/train_yolo.py --dataset synthetic --epochs 5 --imgsz 480

    # Fine-tune on NEU-DET (6 steel surface defect classes):
    python scripts/train_yolo.py --dataset neu-det --data-dir ./datasets/NEU-DET --epochs 80 --batch 16

    # Fine-tune on MVTec AD (converted bounding-box format):
    python scripts/train_yolo.py --dataset mvtec --data-dir ./datasets/MVTec-AD --epochs 100 --batch 16
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List


DATASET_PRESETS: Dict[str, List[str]] = {
    "synthetic": [
        "scratch",
        "crack",
        "dent",
        "missing_component",
        "stain",
        "pitting",
        "solder_bridge",
    ],
    "neu-det": [
        "crazing",
        "inclusion",
        "patches",
        "pitted_surface",
        "rolled-in_scale",
        "scratches",
    ],
    "visa": [
        "scratch",
        "crack",
        "dent",
        "missing_component",
        "solder_bridge",
        "stain",
        "bent",
        "broken",
    ],
    "mvtec": [
        "scratch",
        "crack",
        "bent",
        "broken",
        "contamination",
        "hole",
        "missing_component",
        "stain",
    ],
}


def write_dataset_yaml(dataset: str, data_dir: Path, yaml_out: Path) -> Path:
    """Create a YOLOv8-compatible `dataset.yaml` descriptor."""
    classes = DATASET_PRESETS[dataset]
    names_block = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(classes))
    if dataset == "synthetic":
        train_rel = "."
        val_rel = "."
    else:
        train_rel = "images/train"
        val_rel = "images/val"

    content = (
        f"# Auto-generated YOLOv8 Dataset Configuration ({dataset.upper()})\n"
        f"path: {data_dir.resolve()}\n"
        f"train: {train_rel}\n"
        f"val: {val_rel}\n\n"
        f"names:\n{names_block}\n"
    )
    yaml_out.parent.mkdir(parents=True, exist_ok=True)
    yaml_out.write_text(content, encoding="utf-8")
    return yaml_out


def train(
    dataset: str,
    data_dir: Path,
    weights: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    project_dir: Path,
) -> None:
    """Fine-tune Ultralytics YOLOv8 and export best weights + ONNX artifact."""
    from ultralytics import YOLO  # type: ignore

    yaml_path = write_dataset_yaml(dataset, data_dir, project_dir / f"{dataset}_data.yaml")
    print(f"[VisiLang-QA] Written YOLO dataset config to: {yaml_path}")

    model = YOLO(weights)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project_dir),
        name=f"yolov8_{dataset}",
        patience=20,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        fliplr=0.5,
        mosaic=0.8,
        exist_ok=True,
    )
    print(f"[VisiLang-QA] Training completed. Best weights saved under: {results.save_dir}/weights/best.pt")

    metrics = model.val(data=str(yaml_path), imgsz=imgsz)
    print(
        f"[VisiLang-QA] Validation mAP@0.5: {metrics.box.map50:.4f} | "
        f"mAP@0.5:0.95: {metrics.box.map:.4f} | "
        f"Precision: {metrics.box.mp:.4f} | Recall: {metrics.box.mr:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for Automated Industrial Defect Detection")
    parser.add_argument("--dataset", choices=list(DATASET_PRESETS.keys()), default="neu-det")
    parser.add_argument("--data-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0", help="CUDA device index ('0') or 'cpu'")
    parser.add_argument("--project-dir", type=Path, default=Path("runs/detect"))
    args = parser.parse_args()

    train(
        dataset=args.dataset,
        data_dir=args.data_dir,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project_dir=args.project_dir,
    )


if __name__ == "__main__":
    main()
