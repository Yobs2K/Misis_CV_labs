from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import cv2
import joblib
import numpy as np


TARGET_CLASSES = ["mouse", "keyboard", "monitor", "cell phone", "bottle"]

INPUT_DIR = Path("resources/Lab6/webcam_raw")
GT_DIR = Path("resources/Lab6/webcam_gt")
YOLO_EXPORT_DIR = Path("resources/Lab6/datasets/coco_office_objects_yolo")
MODEL_DIR = Path("resources/Lab6/hog_svm_models")
TEMPLATES_DIR = Path("resources/Lab6/templates")
SPLITS_DIR = Path("resources/Lab6/splits")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one-vs-rest HOG+SVM detectors from Lab6 webcam images and YOLO labels."
    )
    parser.add_argument("--input-dir", default=str(INPUT_DIR), help="Folder with labeled images.")
    parser.add_argument("--gt-dir", default=str(GT_DIR), help="Folder with YOLO-format labels.")
    parser.add_argument(
        "--yolo-export-dir",
        default=str(YOLO_EXPORT_DIR),
        help="Optional YOLO dataset export root with images/train, images/val, labels/train, labels/val.",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "local", "yolo_export"),
        default="auto",
        help="Training source: local webcam labels, exported YOLO dataset, or auto fallback.",
    )
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="Where to save trained HOG+SVM models.")
    parser.add_argument("--templates-dir", default=str(TEMPLATES_DIR), help="Where to save template crops.")
    parser.add_argument("--splits-dir", default=str(SPLITS_DIR), help="Where to save train/test split lists.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio.")
    parser.add_argument("--window-size", type=int, default=96, help="Square window size for HOG.")
    parser.add_argument("--negatives-per-image", type=int, default=6, help="Random background negatives per image.")
    parser.add_argument(
        "--max-negatives-per-class",
        type=int,
        default=2500,
        help="Cap background negatives used for each one-vs-rest SVM. Lower is much faster.",
    )
    parser.add_argument(
        "--max-other-positives-per-class",
        type=int,
        default=1200,
        help="Cap positives from other classes used as negatives for each SVM.",
    )
    parser.add_argument(
        "--max-train-images",
        type=int,
        default=50,
        help="Cap the number of train images used by HOG+SVM. Lower is much faster.",
    )
    parser.add_argument(
        "--max-test-images",
        type=int,
        default=200,
        help="Cap the number of test images kept in the split lists.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def check_dependencies():
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies. Install them first:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install scikit-learn joblib\n"
            f"Original import error: {exc}"
        ) from exc

    return make_pipeline, StandardScaler, LinearSVC


def make_hog(window_size: int) -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=(window_size, window_size),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def find_images(input_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def find_images_recursive(input_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def load_ground_truth(image_path: Path, gt_dir: Path, image_shape: tuple[int, int, int]) -> list[dict]:
    label_path = gt_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        return []

    height, width = image_shape[:2]
    boxes = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        class_id, xc, yc, bw, bh = map(float, line.split())
        class_id = int(class_id)
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(width - 1.0, (xc + bw / 2.0) * width)
        y2 = min(height - 1.0, (yc + bh / 2.0) * height)
        if x2 <= x1 or y2 <= y1:
            continue
        class_name = TARGET_CLASSES[class_id] if 0 <= class_id < len(TARGET_CLASSES) else str(class_id)
        boxes.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    return boxes


def compute_iou(box_a: dict, box_b: dict) -> float:
    xa1, ya1, xa2, ya2 = box_a["x1"], box_a["y1"], box_a["x2"], box_a["y2"]
    xb1, yb1, xb2, yb2 = box_b["x1"], box_b["y1"], box_b["x2"], box_b["y2"]

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter_area

    if union <= 0.0:
        return 0.0
    return inter_area / union


def to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def extract_patch(image: np.ndarray, box: dict, window_size: int) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(box[k])) for k in ("x1", "y1", "x2", "y2")]
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((window_size, window_size), dtype=np.uint8)
    resized = cv2.resize(crop, (window_size, window_size), interpolation=cv2.INTER_AREA)
    return to_gray(resized)


def sample_negative_patches(
    image: np.ndarray,
    gt_boxes: list[dict],
    window_size: int,
    count: int,
    rng: random.Random,
) -> list[np.ndarray]:
    height, width = image.shape[:2]
    negatives = []
    attempts = 0
    max_attempts = max(60, count * 20)

    while len(negatives) < count and attempts < max_attempts:
        attempts += 1

        size = rng.randint(max(window_size, 48), min(max(window_size, 64), min(width, height)))
        if width <= size or height <= size:
            break

        x1 = rng.randint(0, width - size)
        y1 = rng.randint(0, height - size)
        candidate = {"x1": x1, "y1": y1, "x2": x1 + size, "y2": y1 + size}

        if any(compute_iou(candidate, gt) > 0.05 for gt in gt_boxes):
            continue

        crop = image[y1:y1 + size, x1:x1 + size]
        crop = cv2.resize(crop, (window_size, window_size), interpolation=cv2.INTER_AREA)
        negatives.append(to_gray(crop))

    return negatives


def split_images(images: list[Path], train_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    rng = random.Random(seed)
    images = list(images)
    rng.shuffle(images)

    split_idx = max(1, int(round(len(images) * train_ratio)))
    split_idx = min(split_idx, len(images) - 1) if len(images) > 1 else len(images)
    train_images = images[:split_idx]
    test_images = images[split_idx:]
    return train_images, test_images


def load_local_labeled_images(input_dir: Path, gt_dir: Path) -> list[Path]:
    labeled_images = []
    for image_path in find_images(input_dir):
        label_path = gt_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            labeled_images.append(image_path)
    return labeled_images


def load_yolo_export_split(yolo_export_dir: Path, split: str) -> list[Path]:
    images_dir = yolo_export_dir / "images" / split
    labels_dir = yolo_export_dir / "labels" / split
    if not images_dir.exists() or not labels_dir.exists():
        return []

    labeled_images = []
    for image_path in find_images_recursive(images_dir):
        relative_stem = image_path.relative_to(images_dir).with_suffix("")
        label_path = labels_dir / relative_stem.with_suffix(".txt")
        if label_path.exists():
            labeled_images.append(image_path)
    return labeled_images


def resolve_label_path(image_path: Path, local_input_dir: Path, local_gt_dir: Path, yolo_export_dir: Path) -> Path:
    image_path = image_path.resolve()

    try:
        relative = image_path.relative_to(local_input_dir.resolve())
        return (local_gt_dir / relative.with_suffix(".txt")).resolve()
    except ValueError:
        pass

    for split in ("train", "val"):
        images_dir = (yolo_export_dir / "images" / split).resolve()
        labels_dir = (yolo_export_dir / "labels" / split).resolve()
        try:
            relative = image_path.relative_to(images_dir)
            return (labels_dir / relative.with_suffix(".txt")).resolve()
        except ValueError:
            continue

    return (local_gt_dir / f"{image_path.stem}.txt").resolve()


def save_split_list(path: Path, images: list[Path]) -> None:
    path.write_text("\n".join(image.name for image in images), encoding="utf-8")


def select_template_examples(train_images: list[Path], gt_dir: Path, window_size: int) -> dict[str, dict]:
    chosen: dict[str, dict] = {}

    for image_path in train_images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        gt_boxes = load_ground_truth(image_path, gt_dir, image.shape)

        for box in gt_boxes:
            area = (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
            current = chosen.get(box["class_name"])
            if current is None or area > current["area"]:
                x1, y1, x2, y2 = [int(round(box[k])) for k in ("x1", "y1", "x2", "y2")]
                crop = image[y1:y2, x1:x2].copy()
                if crop.size == 0:
                    continue
                chosen[box["class_name"]] = {"area": area, "crop": crop}

    return chosen


def limit_images(images: list[Path], max_count: int, seed: int) -> list[Path]:
    if max_count <= 0 or len(images) <= max_count:
        return images
    rng = random.Random(seed)
    images = list(images)
    rng.shuffle(images)
    selected = images[:max_count]
    return sorted(selected)


def progress_iter(items: list[Path], desc: str) -> list[Path]:
    total = len(items)
    if total == 0:
        return items

    start = time.perf_counter()
    for idx, item in enumerate(items, start=1):
        elapsed = time.perf_counter() - start
        rate = idx / elapsed if elapsed > 0 else 0.0
        remaining = (total - idx) / rate if rate > 0 else 0.0
        print(
            f"\r{desc}: {idx}/{total} "
            f"({idx / total * 100:5.1f}%) "
            f"elapsed={elapsed:6.1f}s eta={remaining:6.1f}s",
            end="",
            flush=True,
        )
        yield item
    print()


def progress_iter_generic(items, desc: str):
    items = list(items)
    total = len(items)
    if total == 0:
        return

    start = time.perf_counter()
    for idx, item in enumerate(items, start=1):
        elapsed = time.perf_counter() - start
        rate = idx / elapsed if elapsed > 0 else 0.0
        remaining = (total - idx) / rate if rate > 0 else 0.0
        print(
            f"\r{desc}: {idx}/{total} "
            f"({idx / total * 100:5.1f}%) "
            f"elapsed={elapsed:6.1f}s eta={remaining:6.1f}s",
            end="",
            flush=True,
        )
        yield item
    print()


def sample_feature_rows(features: np.ndarray, max_rows: int, rng: random.Random) -> np.ndarray:
    if max_rows <= 0 or len(features) <= max_rows:
        return features

    indices = list(range(len(features)))
    rng.shuffle(indices)
    selected = np.array(indices[:max_rows], dtype=np.int64)
    return features[selected]


def main() -> None:
    args = parse_args()
    ensure_dir(Path(args.model_dir))
    ensure_dir(Path(args.templates_dir))
    ensure_dir(Path(args.splits_dir))

    make_pipeline, StandardScaler, LinearSVC = check_dependencies()
    hog = make_hog(args.window_size)
    rng = random.Random(args.seed)

    local_input_dir = Path(args.input_dir)
    local_gt_dir = Path(args.gt_dir)
    yolo_export_dir = Path(args.yolo_export_dir)

    train_images: list[Path]
    test_images: list[Path]
    data_source: str

    if args.source in {"auto", "local"}:
        local_labeled_images = load_local_labeled_images(local_input_dir, local_gt_dir)
    else:
        local_labeled_images = []

    if args.source == "local":
        if len(local_labeled_images) < 4:
            raise SystemExit("Need at least 4 labeled local images to train HOG+SVM properly.")
        train_images, test_images = split_images(local_labeled_images, args.train_ratio, args.seed)
        data_source = "local"
    elif args.source == "yolo_export":
        train_images = load_yolo_export_split(yolo_export_dir, "train")
        test_images = load_yolo_export_split(yolo_export_dir, "val")
        if len(train_images) < 4:
            raise SystemExit(
                "YOLO export dataset is missing or too small.\n"
                f"Expected labeled images under {(yolo_export_dir / 'images' / 'train').as_posix()}"
            )
        data_source = "yolo_export"
    else:
        if len(local_labeled_images) >= 4:
            train_images, test_images = split_images(local_labeled_images, args.train_ratio, args.seed)
            data_source = "local"
        else:
            train_images = load_yolo_export_split(yolo_export_dir, "train")
            test_images = load_yolo_export_split(yolo_export_dir, "val")
            if len(train_images) < 4:
                raise SystemExit(
                    "Need at least 4 labeled images to train HOG+SVM properly.\n"
                    "Options:\n"
                    f"  1. Add local labels to {local_gt_dir.as_posix()}\n"
                    f"  2. Train/export YOLO dataset first so {yolo_export_dir.as_posix()} exists"
                )
            data_source = "yolo_export"

    train_images = limit_images(train_images, args.max_train_images, args.seed)
    test_images = limit_images(test_images, args.max_test_images, args.seed + 1)

    save_split_list(Path(args.splits_dir) / "train_images.txt", train_images)
    save_split_list(Path(args.splits_dir) / "test_images.txt", test_images)

    positive_patches: dict[str, list[np.ndarray]] = {name: [] for name in TARGET_CLASSES}
    negative_patches: list[np.ndarray] = []

    print(f"Data source: {data_source}")
    print(f"Train images used: {len(train_images)}")
    print(f"Test images kept: {len(test_images)}")
    print("Extracting positive and negative patches...")

    for image_path in progress_iter(train_images, "Extracting patches"):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        label_path = resolve_label_path(image_path, local_input_dir, local_gt_dir, yolo_export_dir)
        gt_boxes = load_ground_truth(label_path.with_suffix(image_path.suffix), label_path.parent, image.shape)

        for box in gt_boxes:
            patch = extract_patch(image, box, args.window_size)
            positive_patches[box["class_name"]].append(patch)

        negative_patches.extend(
            sample_negative_patches(image, gt_boxes, args.window_size, args.negatives_per_image, rng)
        )

    if not negative_patches:
        raise SystemExit("Could not sample any negative patches. Check your images and labels.")

    # select templates from the same train split used for HOG+SVM
    template_examples = {}
    for image_path in progress_iter(train_images, "Selecting templates"):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        label_path = resolve_label_path(image_path, local_input_dir, local_gt_dir, yolo_export_dir)
        gt_boxes = load_ground_truth(label_path.with_suffix(image_path.suffix), label_path.parent, image.shape)

        for box in gt_boxes:
            area = (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
            current = template_examples.get(box["class_name"])
            if current is None or area > current["area"]:
                x1, y1, x2, y2 = [int(round(box[k])) for k in ("x1", "y1", "x2", "y2")]
                crop = image[y1:y2, x1:x2].copy()
                if crop.size == 0:
                    continue
                template_examples[box["class_name"]] = {"area": area, "crop": crop}

    for class_name, info in template_examples.items():
        cv2.imwrite(str(Path(args.templates_dir) / f"{class_name}.png"), info["crop"])

    model_bundle = {
        "target_classes": TARGET_CLASSES,
        "window_size": args.window_size,
        "thresholds": {},
        "models": {},
    }

    total_positives = sum(len(v) for v in positive_patches.values())
    print(f"Positive patches total: {total_positives}")
    for class_name in TARGET_CLASSES:
        print(f"  {class_name}: {len(positive_patches[class_name])}")
    print(f"Negative patches total: {len(negative_patches)}")
    print("Computing HOG features for negative patches...")

    background_feature_rows = []
    for patch in progress_iter_generic(negative_patches, "Negative HOG"):
        background_feature_rows.append(hog.compute(patch).reshape(1, -1))
    background_features = np.vstack(background_feature_rows).astype(np.float32, copy=False)
    print(f"Negative feature matrix shape: {background_features.shape}")

    positive_feature_cache: dict[str, np.ndarray] = {}
    for class_name in TARGET_CLASSES:
        positives = positive_patches[class_name]
        if len(positives) < 2:
            continue

        print(f"Precomputing positive HOG features for {class_name}...")
        positive_feature_rows = []
        for patch in progress_iter_generic(positives, f"{class_name} positive HOG"):
            positive_feature_rows.append(hog.compute(patch).reshape(1, -1))
        positive_feature_cache[class_name] = np.vstack(positive_feature_rows).astype(np.float32, copy=False)

    for class_name in TARGET_CLASSES:
        positives = positive_patches[class_name]
        if len(positives) < 2:
            print(f"Skipping {class_name}: not enough positive samples ({len(positives)}).")
            continue

        positive_features = positive_feature_cache[class_name]
        print()
        print(f"Preparing class '{class_name}'...")
        other_positive_blocks = []
        for other_name, features in positive_feature_cache.items():
            if other_name == class_name:
                continue
            other_positive_blocks.append(features)

        sampled_background = sample_feature_rows(background_features, args.max_negatives_per_class, rng)

        if other_positive_blocks:
            other_positive_features = np.vstack(other_positive_blocks)
            sampled_other_positive_features = sample_feature_rows(
                other_positive_features,
                args.max_other_positives_per_class,
                rng,
            )
            negative_features = np.vstack([sampled_background, sampled_other_positive_features])
        else:
            negative_features = sampled_background

        x = np.vstack([positive_features, negative_features])
        y = np.hstack([np.ones(len(positive_features)), np.zeros(len(negative_features))])

        print(
            f"Training samples for {class_name}: "
            f"positives={len(positive_features)}, negatives={len(negative_features)}, total={len(x)}"
        )
        print(f"Fitting LinearSVC for {class_name}...")

        fit_start = time.perf_counter()
        clf = make_pipeline(
            StandardScaler(with_mean=False),
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=5000,
                tol=1e-3,
                dual=False,
                random_state=args.seed,
            ),
        )
        clf.fit(x, y)
        fit_elapsed = time.perf_counter() - fit_start
        print(f"LinearSVC fit complete for {class_name} in {fit_elapsed:.1f}s.")

        pos_scores = clf.decision_function(positive_features)
        neg_scores = clf.decision_function(negative_features[: min(5000, len(negative_features))])
        threshold = float((np.percentile(pos_scores, 10) + np.percentile(neg_scores, 90)) / 2.0)

        model_bundle["models"][class_name] = clf
        model_bundle["thresholds"][class_name] = threshold

        print(
            f"Trained {class_name}: positives={len(positive_features)}, "
            f"negatives={len(negative_features)}, threshold={threshold:.4f}"
        )

    if not model_bundle["models"]:
        raise SystemExit("No HOG+SVM models were trained. You need more labeled positives.")

    model_path = Path(args.model_dir) / "hog_svm_bundle.joblib"
    joblib.dump(model_bundle, model_path)

    print()
    print("HOG+SVM training complete.")
    print(f"Model bundle: {model_path.as_posix()}")
    print(f"Templates saved to: {Path(args.templates_dir).as_posix()}")
    print(f"Train split: {(Path(args.splits_dir) / 'train_images.txt').as_posix()}")
    print(f"Test split: {(Path(args.splits_dir) / 'test_images.txt').as_posix()}")


if __name__ == "__main__":
    main()
