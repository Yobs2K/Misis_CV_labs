from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


TARGET_CLASSES = ["mouse", "keyboard", "monitor", "cell phone", "bottle"]
COCO_CLASSES = ["mouse", "keyboard", "tv", "cell phone", "bottle"]
CLASS_REMAP = {"tv": "monitor"}

DATA_ROOT = Path("resources/Lab6")
YOLO_DATASET_DIR = DATA_ROOT / "datasets" / "coco_office_objects_yolo"
RUNS_DIR = DATA_ROOT / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a filtered COCO subset and train YOLO on 5 office-related classes."
    )
    parser.add_argument("--train-samples", type=int, default=2500, help="Max train images to download.")
    parser.add_argument("--val-samples", type=int, default=500, help="Max validation images to download.")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=64, help="Batch size. Use -1 for auto batch.")
    parser.add_argument("--workers", type=int, default=2, help="Number of dataloader workers.")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model checkpoint.")
    parser.add_argument("--device", default=None, help="Training device, e.g. 0, 0,1 or cpu.")
    parser.add_argument(
        "--cache",
        choices=("none", "disk", "ram"),
        default="none",
        help="Dataset cache mode. 'none' uses the least RAM and disk activity.",
    )
    parser.add_argument(
        "--save-period",
        type=int,
        default=-1,
        help="Extra checkpoint period in epochs. -1 disables periodic checkpoints to reduce disk writes.",
    )
    parser.add_argument(
        "--checkpoint-every-batches",
        type=int,
        default=50,
        help="Emergency checkpoint interval inside an epoch. 0 disables batch-level checkpointing.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset sampling.")
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="Delete and rebuild the YOLO dataset export even if it already exists.",
    )
    parser.add_argument(
        "--project",
        default=str(RUNS_DIR),
        help="Ultralytics project directory for training runs.",
    )
    parser.add_argument(
        "--name",
        default="yolo11m_coco_office5",
        help="Ultralytics run name.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def check_dependencies():
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies. Install them first:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install ultralytics fiftyone torch torchvision torchaudio\n"
            f"Original import error: {exc}"
        ) from exc

    return fo, foz, torch, YOLO


def dataset_yaml_path(export_dir: Path) -> Path:
    return export_dir / "dataset.yaml"


def export_info_path(export_dir: Path) -> Path:
    return export_dir / "_export_info.json"


def maybe_remove_export_dir(export_dir: Path, force_export: bool) -> None:
    if force_export and export_dir.exists():
        shutil.rmtree(export_dir)


def filter_and_remap_dataset(dataset, fo) -> None:
    allowed = set(COCO_CLASSES)

    for sample in dataset.iter_samples(progress=True, autosave=True):
        detections = sample["ground_truth"]
        if detections is None:
            continue

        filtered = []
        for det in detections.detections:
            if det.label not in allowed:
                continue

            if det.label in CLASS_REMAP:
                det.label = CLASS_REMAP[det.label]

            filtered.append(det)

        sample["ground_truth"] = fo.Detections(detections=filtered)


def expected_export_info(train_samples: int, val_samples: int, seed: int) -> dict:
    return {
        "train_samples": train_samples,
        "val_samples": val_samples,
        "seed": seed,
        "target_classes": TARGET_CLASSES,
        "coco_classes": COCO_CLASSES,
    }


def load_export_info(export_dir: Path) -> dict | None:
    info_path = export_info_path(export_dir)
    if not info_path.exists():
        return None
    return json.loads(info_path.read_text(encoding="utf-8"))


def write_export_info(export_dir: Path, info: dict) -> None:
    export_info_path(export_dir).write_text(json.dumps(info, indent=2), encoding="utf-8")


def build_or_load_yolo_dataset(
    fo,
    foz,
    export_dir: Path,
    train_samples: int,
    val_samples: int,
    seed: int,
    force_export: bool,
) -> Path:
    yaml_path = dataset_yaml_path(export_dir)
    expected_info = expected_export_info(train_samples, val_samples, seed)
    maybe_remove_export_dir(export_dir, force_export)

    if yaml_path.exists():
        current_info = load_export_info(export_dir)
        if current_info == expected_info:
            print(f"Using existing YOLO dataset export: {yaml_path.as_posix()}")
            return yaml_path

        print("Existing YOLO dataset export does not match current sample settings. Rebuilding...")
        shutil.rmtree(export_dir)

    ensure_dir(export_dir)
    print("Preparing filtered COCO dataset via FiftyOne Zoo...")

    train_dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="train",
        label_types=["detections"],
        classes=COCO_CLASSES,
        max_samples=train_samples,
        shuffle=True,
        seed=seed,
    )
    val_dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        label_types=["detections"],
        classes=COCO_CLASSES,
        max_samples=val_samples,
        shuffle=True,
        seed=seed,
    )

    print("Filtering detections to required classes and remapping 'tv' -> 'monitor'...")
    filter_and_remap_dataset(train_dataset, fo)
    filter_and_remap_dataset(val_dataset, fo)

    print("Exporting train split to YOLO format...")
    train_dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split="train",
        classes=TARGET_CLASSES,
    )

    print("Exporting validation split to YOLO format...")
    val_dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split="val",
        classes=TARGET_CLASSES,
    )

    if not yaml_path.exists():
        raise RuntimeError("YOLO dataset export finished, but dataset.yaml was not created.")

    write_export_info(export_dir, expected_info)
    return yaml_path


def choose_device(torch, requested_device: str | None) -> str:
    if requested_device:
        return requested_device

    if torch.cuda.is_available():
        return "0"

    return "cpu"


def train_yolo(YOLO, torch, data_yaml: Path, args: argparse.Namespace) -> None:
    ensure_dir(Path(args.project))
    device = choose_device(torch, args.device)
    run_dir = Path(args.project) / args.name
    weights_dir = run_dir / "weights"

    print()
    print("Training configuration")
    print(f"Classes: {', '.join(TARGET_CLASSES)}")
    print(f"Data YAML: {data_yaml.as_posix()}")
    print(f"Model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch: {args.batch}")
    print(f"Workers: {args.workers}")
    print(f"Cache mode: {args.cache}")
    print(f"Save period: {args.save_period}")
    print(f"Checkpoint every batches: {args.checkpoint_every_batches}")
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO(args.model)

    batch_state = {"count": 0}

    def emergency_batch_checkpoint(trainer) -> None:
        if args.checkpoint_every_batches <= 0:
            return

        batch_state["count"] += 1
        if batch_state["count"] % args.checkpoint_every_batches != 0:
            return

        try:
            if trainer.save_model():
                shutil.copy2(trainer.last, trainer.wdir / "batch_last.pt")
                if trainer.best.exists():
                    shutil.copy2(trainer.best, trainer.wdir / "batch_best.pt")
        except Exception as exc:  # best effort only
            print(f"Batch checkpoint warning: {exc}")

    model.add_callback("on_train_batch_end", emergency_batch_checkpoint)

    try:
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            project=args.project,
            name=args.name,
            pretrained=True,
            cache=False if args.cache == "none" else args.cache,
            amp=True,
            patience=max(20, args.epochs // 4),
            cos_lr=True,
            close_mosaic=10,
            seed=args.seed,
            plots=False,
            save=True,
            save_period=args.save_period,
            exist_ok=True,
            verbose=True,
        )
    except KeyboardInterrupt:
        ensure_dir(weights_dir)
        trainer = getattr(model, "trainer", None)

        if trainer is not None:
            try:
                trainer.save_model()
            except Exception as exc:
                print(f"Interrupt save warning: {exc}")

        best_path = weights_dir / "best.pt"
        last_path = weights_dir / "last.pt"

        if best_path.exists():
            shutil.copy2(best_path, weights_dir / "best_interrupt.pt")
            print()
            print("Training interrupted.")
            print(f"Preserved best checkpoint: {(weights_dir / 'best_interrupt.pt').as_posix()}")
        elif last_path.exists():
            shutil.copy2(last_path, weights_dir / "last_interrupt.pt")
            print()
            print("Training interrupted.")
            print(f"Preserved last checkpoint: {(weights_dir / 'last_interrupt.pt').as_posix()}")
        else:
            print()
            print("Training interrupted before any checkpoint was written.")
        return


def main() -> None:
    args = parse_args()
    ensure_dir(DATA_ROOT)
    ensure_dir(RUNS_DIR)

    fo, foz, torch, YOLO = check_dependencies()

    data_yaml = build_or_load_yolo_dataset(
        fo=fo,
        foz=foz,
        export_dir=YOLO_DATASET_DIR,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        seed=args.seed,
        force_export=args.force_export,
    )

    train_yolo(YOLO, torch, data_yaml, args)


if __name__ == "__main__":
    main()
