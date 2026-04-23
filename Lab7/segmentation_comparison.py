from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from sklearn.mixture import GaussianMixture


TARGET_CLASSES = ["mouse", "keyboard", "monitor", "cell phone", "bottle"]

CAMERA_INPUT_DIR = Path("resources/Lab6/webcam_raw")
CAMERA_GT_DIR = Path("resources/Lab6/webcam_gt")
OUTPUT_DIR = Path("resources/Lab7/output")
DATASET_IMAGES_DIR = Path("resources/Lab7/dataset/images")
DATASET_MASKS_DIR = Path("resources/Lab7/dataset/masks")

CALIBRATION_CANDIDATES = [
    Path("resources/Lab1/output_chessboard/calibration_data.npz"),
    Path("resources/Lab1/output_circles/calibration_data.npz"),
]


@dataclass
class Box:
    class_id: int
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lab7 segmentation comparison for threshold, k-means, GMM and mean-shift."
    )
    parser.add_argument("--camera-input-dir", default=str(CAMERA_INPUT_DIR), help="Camera images folder.")
    parser.add_argument("--camera-gt-dir", default=str(CAMERA_GT_DIR), help="YOLO txt labels from Lab6.")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Where to save Lab7 results.")
    parser.add_argument(
        "--dataset-images-dir",
        default=str(DATASET_IMAGES_DIR),
        help="Optional segmentation dataset images folder.",
    )
    parser.add_argument(
        "--dataset-masks-dir",
        default=str(DATASET_MASKS_DIR),
        help="Optional segmentation dataset masks folder.",
    )
    parser.add_argument(
        "--dataset-limit",
        type=int,
        default=30,
        help="Maximum dataset images to evaluate for pixel-level metrics. Use 0 for all.",
    )
    parser.add_argument(
        "--skip-undistort",
        action="store_true",
        help="Disable camera undistortion even if calibration data exists.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_images(path: Path) -> list[Path]:
    if not path.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([item for item in path.iterdir() if item.is_file() and item.suffix.lower() in exts])


def find_images_recursive(path: Path) -> list[Path]:
    if not path.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in exts])


def load_calibration(skip_undistort: bool) -> tuple[np.ndarray, np.ndarray] | None:
    if skip_undistort:
        return None

    for path in CALIBRATION_CANDIDATES:
        if path.exists():
            data = np.load(path)
            return data["camera_matrix"], data["dist_coeffs"]
    return None


def undistort_image(image: np.ndarray, calibration: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    if calibration is None:
        return image

    camera_matrix, dist_coeffs = calibration
    height, width = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (width, height), 1, (width, height)
    )
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)


def load_yolo_boxes(image_path: Path, gt_dir: Path, image_shape: tuple[int, int, int]) -> list[Box]:
    label_path = gt_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        return []

    height, width = image_shape[:2]
    boxes: list[Box] = []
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
        boxes.append(Box(class_id, class_name, x1, y1, x2, y2))
    return boxes


def make_box_mask(shape: tuple[int, int], boxes: list[Box]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in (box.x1, box.y1, box.x2, box.y2)]
        mask[y1:y2, x1:x2] = 255
    return mask


def largest_component(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if count <= 1:
        return mask_u8 * 255

    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best_idx, 255, 0).astype(np.uint8)


def binary_mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def binary_mask_center(mask: np.ndarray) -> tuple[int, int] | None:
    count, _, stats, centroids = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = centroids[best_idx]
    return int(round(cx)), int(round(cy))


def load_binary_mask(mask_path: Path) -> np.ndarray | None:
    image = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return largest_component(binary)


def match_dataset_pairs(images_dir: Path, masks_dir: Path) -> list[tuple[Path, Path]]:
    image_files = find_images_recursive(images_dir)
    mask_files = find_images_recursive(masks_dir)
    mask_map = {mask.stem: mask for mask in mask_files}

    pairs = []
    for image_path in image_files:
        mask_path = mask_map.get(image_path.stem)
        if mask_path is not None:
            pairs.append((image_path, mask_path))
    return pairs


def expand_box(box: tuple[int, int, int, int], image_shape: tuple[int, int, int], pad_ratio: float = 0.18) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    height, width = image_shape[:2]
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = max(12, int(round(box_w * pad_ratio)))
    pad_y = max(12, int(round(box_h * pad_ratio)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def morph_cleanup(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cleaned


def component_from_seed(mask: np.ndarray, seed_xy: tuple[int, int], fallback_box: tuple[int, int, int, int]) -> np.ndarray:
    binary = morph_cleanup((mask > 0).astype(np.uint8) * 255)
    h, w = binary.shape[:2]
    sx = int(np.clip(seed_xy[0], 0, w - 1))
    sy = int(np.clip(seed_xy[1], 0, h - 1))

    count, labels, stats, centroids = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return binary

    seed_label = int(labels[sy, sx])
    if seed_label > 0:
        return np.where(labels == seed_label, 255, 0).astype(np.uint8)

    bx1, by1, bx2, by2 = fallback_box
    best_label = 0
    best_score = -1e18
    for label_idx in range(1, count):
        area = float(stats[label_idx, cv2.CC_STAT_AREA])
        component_mask = labels == label_idx
        overlap = float(component_mask[by1:by2, bx1:bx2].sum())
        cx, cy = centroids[label_idx]
        dist = float(np.hypot(cx - sx, cy - sy))
        score = overlap - 0.2 * area - 1.5 * dist
        if score > best_score:
            best_score = score
            best_label = label_idx

    if best_label == 0:
        return largest_component(binary)
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def roi_from_box(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int], tuple[int, int, int, int]]:
    rx1, ry1, rx2, ry2 = expand_box(box, image.shape)
    roi = image[ry1:ry2, rx1:rx2]
    local_seed = (seed_xy[0] - rx1, seed_xy[1] - ry1)
    local_box = (box[0] - rx1, box[1] - ry1, box[2] - rx1, box[3] - ry1)
    return roi, (rx1, ry1, rx2, ry2), local_seed, local_box


def place_roi_mask(full_shape: tuple[int, int], roi_rect: tuple[int, int, int, int], roi_mask: np.ndarray) -> np.ndarray:
    full_mask = np.zeros(full_shape, dtype=np.uint8)
    x1, y1, x2, y2 = roi_rect
    full_mask[y1:y2, x1:x2] = roi_mask
    return full_mask


def box_score(mask: np.ndarray, box_mask: np.ndarray) -> float:
    fg = mask > 0
    box_fg = box_mask > 0
    overlap = float(np.logical_and(fg, box_fg).sum())
    leakage = float(np.logical_and(fg, ~box_fg).sum())
    total_box = max(1.0, float(box_fg.sum()))
    return overlap / total_box - 0.35 * leakage / total_box


def threshold_segment(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int]) -> np.ndarray:
    roi, roi_rect, local_seed, local_box = roi_from_box(image, box, seed_xy)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    local_box_mask = np.zeros(gray.shape, dtype=np.uint8)
    bx1, by1, bx2, by2 = local_box
    local_box_mask[by1:by2, bx1:bx2] = 255

    candidates = []
    for candidate in (binary, binary_inv):
        selected = component_from_seed(candidate, local_seed, local_box)
        candidates.append(selected)

    best = max(candidates, key=lambda item: box_score(item, local_box_mask))
    return place_roi_mask(image.shape[:2], roi_rect, best)


def kmeans_segment(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int], clusters: int = 3) -> np.ndarray:
    roi, roi_rect, local_seed, local_box = roi_from_box(image, box, seed_xy)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape((-1, 3)).astype(np.float32)

    unique_rows = np.unique(pixels, axis=0)
    k = max(2, min(clusters, len(unique_rows)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    _, labels, _ = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels_2d = labels.reshape(lab.shape[:2])

    sx, sy = local_seed
    seed_label = int(labels_2d[sy, sx])
    binary = np.where(labels_2d == seed_label, 255, 0).astype(np.uint8)
    selected = component_from_seed(binary, local_seed, local_box)
    return place_roi_mask(image.shape[:2], roi_rect, selected)


def gmm_segment(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int], components: int = 3) -> np.ndarray:
    roi, roi_rect, local_seed, local_box = roi_from_box(image, box, seed_xy)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape((-1, 3)).astype(np.float32)

    unique_rows = np.unique(pixels, axis=0)
    k = max(2, min(components, len(unique_rows)))
    if len(pixels) > 12000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(pixels), size=12000, replace=False)
        fit_pixels = pixels[sample_idx]
    else:
        fit_pixels = pixels

    model = GaussianMixture(n_components=k, covariance_type="tied", random_state=42, reg_covar=1e-5)
    model.fit(fit_pixels)
    labels = model.predict(pixels).reshape(lab.shape[:2])

    sx, sy = local_seed
    seed_label = int(labels[sy, sx])
    binary = np.where(labels == seed_label, 255, 0).astype(np.uint8)
    selected = component_from_seed(binary, local_seed, local_box)
    return place_roi_mask(image.shape[:2], roi_rect, selected)


def mean_shift_segment(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int]) -> np.ndarray:
    roi, roi_rect, local_seed, local_box = roi_from_box(image, box, seed_xy)
    filtered = cv2.pyrMeanShiftFiltering(roi, sp=16, sr=24, maxLevel=1)

    local_box_mask = np.zeros(filtered.shape[:2], dtype=np.uint8)
    bx1, by1, bx2, by2 = local_box
    local_box_mask[by1:by2, bx1:bx2] = 255

    candidates = []
    for tol in (12, 20, 28, 36):
        flood_mask = np.zeros((filtered.shape[0] + 2, filtered.shape[1] + 2), dtype=np.uint8)
        filled = filtered.copy()
        flags = 8 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        cv2.floodFill(
            filled,
            flood_mask,
            local_seed,
            (0, 0, 0),
            loDiff=(tol, tol, tol),
            upDiff=(tol, tol, tol),
            flags=flags,
        )
        region = (flood_mask[1:-1, 1:-1] > 0).astype(np.uint8) * 255
        selected = component_from_seed(region, local_seed, local_box)
        candidates.append(selected)

    best = max(candidates, key=lambda item: box_score(item, local_box_mask))
    return place_roi_mask(image.shape[:2], roi_rect, best)


def compute_binary_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict[str, float]:
    pred = pred_mask > 0
    true = true_mask > 0

    tp = float(np.logical_and(pred, true).sum())
    fp = float(np.logical_and(pred, ~true).sum())
    fn = float(np.logical_and(~pred, true).sum())
    tn = float(np.logical_and(~pred, ~true).sum())

    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    dice = 2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    pixel_accuracy = (tp + tn) / max(1.0, tp + fp + fn + tn)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": pixel_accuracy,
    }


def compute_camera_weak_metrics(pred_mask: np.ndarray, box_mask: np.ndarray) -> dict[str, float]:
    pred = pred_mask > 0
    box = box_mask > 0

    overlap = float(np.logical_and(pred, box).sum())
    union = float(np.logical_or(pred, box).sum())
    pred_area = float(pred.sum())
    box_area = float(box.sum())
    outside = float(np.logical_and(pred, ~box).sum())

    pred_bbox = binary_mask_bbox(pred_mask)
    gt_bbox = binary_mask_bbox(box_mask)
    bbox_iou = 0.0
    if pred_bbox is not None and gt_bbox is not None:
        px1, py1, px2, py2 = pred_bbox
        gx1, gy1, gx2, gy2 = gt_bbox
        ix1 = max(px1, gx1)
        iy1 = max(py1, gy1)
        ix2 = min(px2, gx2)
        iy2 = min(py2, gy2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        pred_box_area = max(0, px2 - px1) * max(0, py2 - py1)
        gt_box_area = max(0, gx2 - gx1) * max(0, gy2 - gy1)
        bbox_union = pred_box_area + gt_box_area - inter
        bbox_iou = inter / bbox_union if bbox_union else 0.0

    return {
        "mask_box_iou": overlap / union if union else 0.0,
        "box_coverage": overlap / box_area if box_area else 0.0,
        "leakage_ratio": outside / pred_area if pred_area else 0.0,
        "bbox_iou": bbox_iou,
    }


def save_mask(path: Path, mask: np.ndarray) -> None:
    cv2.imwrite(str(path), mask)


def mask_to_color(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    colored = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    colored[mask > 0] = color
    return colored


def draw_overlay(image: np.ndarray, pred_mask: np.ndarray, true_mask: np.ndarray | None = None) -> np.ndarray:
    overlay = image.copy()
    pred_color = mask_to_color(pred_mask, (30, 220, 30))
    overlay = cv2.addWeighted(overlay, 1.0, pred_color, 0.35, 0.0)

    contours, _ = cv2.findContours((pred_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (20, 255, 20), 2)

    if true_mask is not None:
        gt_contours, _ = cv2.findContours((true_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, gt_contours, -1, (0, 140, 255), 2)

    return overlay


def annotate_tile(image: np.ndarray, title: str) -> np.ndarray:
    tile = image.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 36), (0, 0, 0), thickness=-1)
    cv2.putText(tile, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return tile


def make_panel(tiles: list[np.ndarray], titles: list[str], width: int = 420) -> np.ndarray:
    prepared = []
    for tile, title in zip(tiles, titles):
        h, w = tile.shape[:2]
        scale = width / max(1, w)
        resized = cv2.resize(tile, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        prepared.append(annotate_tile(resized, title))

    max_h = max(tile.shape[0] for tile in prepared)
    padded = []
    for tile in prepared:
        if tile.shape[0] < max_h:
            pad = np.full((max_h - tile.shape[0], tile.shape[1], 3), 255, dtype=np.uint8)
            tile = np.vstack([tile, pad])
        padded.append(tile)

    top = cv2.hconcat(padded[:3])
    bottom = cv2.hconcat(padded[3:])
    return cv2.vconcat([top, bottom])


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(row[key]) for row in rows) / len(rows))


def save_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    path: Path,
    camera_images_processed: int,
    camera_images_skipped: list[str],
    camera_metrics: list[dict],
    dataset_metrics: list[dict],
    calibration_used: bool,
    dataset_found: bool,
) -> None:
    methods = ["threshold", "kmeans", "gmm", "meanshift"]
    lines = [
        "Lab7 segmentation summary",
        f"Camera images processed: {camera_images_processed}",
        f"Undistortion used: {'yes' if calibration_used else 'no'}",
        f"External segmentation dataset found: {'yes' if dataset_found else 'no'}",
        "",
        "Camera metrics are weak object-focused metrics derived from Lab6 bounding boxes.",
        "Dataset metrics are full pixel metrics against binary masks.",
    ]

    if camera_images_skipped:
        lines.append("")
        lines.append("Skipped camera images without target boxes:")
        for name in camera_images_skipped:
            lines.append(f"- {name}")

    if camera_metrics:
        lines.append("")
        lines.append("Average camera weak metrics by method:")
        for method in methods:
            method_rows = [row for row in camera_metrics if row["method"] == method]
            if not method_rows:
                continue
            lines.append(
                f"- {method}: "
                f"mask_box_iou={mean_metric(method_rows, 'mask_box_iou'):.4f}, "
                f"box_coverage={mean_metric(method_rows, 'box_coverage'):.4f}, "
                f"leakage_ratio={mean_metric(method_rows, 'leakage_ratio'):.4f}, "
                f"bbox_iou={mean_metric(method_rows, 'bbox_iou'):.4f}"
            )

    if dataset_metrics:
        lines.append("")
        lines.append("Average dataset pixel metrics by method:")
        for method in methods:
            method_rows = [row for row in dataset_metrics if row["method"] == method]
            if not method_rows:
                continue
            lines.append(
                f"- {method}: "
                f"iou={mean_metric(method_rows, 'iou'):.4f}, "
                f"dice={mean_metric(method_rows, 'dice'):.4f}, "
                f"precision={mean_metric(method_rows, 'precision'):.4f}, "
                f"recall={mean_metric(method_rows, 'recall'):.4f}, "
                f"pixel_accuracy={mean_metric(method_rows, 'pixel_accuracy'):.4f}"
            )
    else:
        lines.append("")
        lines.append("No segmentation dataset metrics were computed.")
        lines.append(f"To enable them, place images in {DATASET_IMAGES_DIR.as_posix()}")
        lines.append(f"and masks with the same stems in {DATASET_MASKS_DIR.as_posix()}.")

    path.write_text("\n".join(lines), encoding="utf-8")


def segment_all_methods(image: np.ndarray, box: tuple[int, int, int, int], seed_xy: tuple[int, int]) -> dict[str, np.ndarray]:
    return {
        "threshold": threshold_segment(image, box, seed_xy),
        "kmeans": kmeans_segment(image, box, seed_xy),
        "gmm": gmm_segment(image, box, seed_xy),
        "meanshift": mean_shift_segment(image, box, seed_xy),
    }


def main() -> None:
    args = parse_args()

    camera_input_dir = Path(args.camera_input_dir)
    camera_gt_dir = Path(args.camera_gt_dir)
    output_dir = Path(args.output_dir)
    dataset_images_dir = Path(args.dataset_images_dir)
    dataset_masks_dir = Path(args.dataset_masks_dir)

    ensure_dir(output_dir)
    ensure_dir(output_dir / "camera" / "undistorted")
    ensure_dir(output_dir / "camera" / "panels")
    ensure_dir(output_dir / "dataset" / "panels")
    for scope in ("camera", "dataset"):
        for method in ("threshold", "kmeans", "gmm", "meanshift"):
            ensure_dir(output_dir / scope / method / "masks")
            ensure_dir(output_dir / scope / method / "overlays")

    calibration = load_calibration(args.skip_undistort)
    camera_images = find_images(camera_input_dir)

    print("Lab7 segmentation comparison")
    print(f"Camera images folder: {camera_input_dir.as_posix()}")
    print(f"Camera labels folder: {camera_gt_dir.as_posix()}")
    print(f"Output folder: {output_dir.as_posix()}")
    print(f"Undistortion: {'enabled' if calibration is not None else 'disabled'}")

    camera_metrics_rows: list[dict] = []
    dataset_metrics_rows: list[dict] = []
    skipped_camera_images: list[str] = []
    processed_camera_count = 0

    for image_path in camera_images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        undistorted = undistort_image(image, calibration)
        cv2.imwrite(str(output_dir / "camera" / "undistorted" / image_path.name), undistorted)

        boxes = load_yolo_boxes(image_path, camera_gt_dir, undistorted.shape)
        if not boxes:
            skipped_camera_images.append(image_path.name)
            print(f"Skipping camera image without target boxes: {image_path.name}")
            continue

        target_box = max(boxes, key=lambda item: (item.x2 - item.x1) * (item.y2 - item.y1))
        box = tuple(int(round(v)) for v in (target_box.x1, target_box.y1, target_box.x2, target_box.y2))
        seed_xy = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        box_mask = make_box_mask(undistorted.shape[:2], [target_box])

        predictions = segment_all_methods(undistorted, box, seed_xy)

        panel_tiles = [undistorted]
        panel_titles = ["Undistorted"]
        for method, pred_mask in predictions.items():
            save_mask(output_dir / "camera" / method / "masks" / f"{image_path.stem}.png", pred_mask)
            overlay = draw_overlay(undistorted, pred_mask, box_mask)
            cv2.imwrite(str(output_dir / "camera" / method / "overlays" / image_path.name), overlay)

            weak_metrics = compute_camera_weak_metrics(pred_mask, box_mask)
            camera_metrics_rows.append(
                {
                    "image": image_path.name,
                    "method": method,
                    "class_name": target_box.class_name,
                    **weak_metrics,
                }
            )

            panel_tiles.append(overlay)
            panel_titles.append(method)

        panel_tiles.append(draw_overlay(undistorted, box_mask))
        panel_titles.append("box reference")
        panel = make_panel(panel_tiles, panel_titles)
        cv2.imwrite(str(output_dir / "camera" / "panels" / image_path.name), panel)

        processed_camera_count += 1
        print(f"Processed camera image: {image_path.name}")

    dataset_pairs = match_dataset_pairs(dataset_images_dir, dataset_masks_dir)
    if args.dataset_limit > 0:
        dataset_pairs = dataset_pairs[: args.dataset_limit]

    if dataset_pairs:
        print(f"Dataset image/mask pairs found: {len(dataset_pairs)}")
    else:
        print("No external segmentation dataset found, dataset metrics will be skipped.")

    for image_path, mask_path in dataset_pairs:
        image = cv2.imread(str(image_path))
        true_mask = load_binary_mask(mask_path)
        if image is None or true_mask is None:
            continue

        bbox = binary_mask_bbox(true_mask)
        seed_xy = binary_mask_center(true_mask)
        if bbox is None or seed_xy is None:
            continue

        predictions = segment_all_methods(image, bbox, seed_xy)

        panel_tiles = [image]
        panel_titles = ["Original"]
        for method, pred_mask in predictions.items():
            save_mask(output_dir / "dataset" / method / "masks" / f"{image_path.stem}.png", pred_mask)
            overlay = draw_overlay(image, pred_mask, true_mask)
            cv2.imwrite(str(output_dir / "dataset" / method / "overlays" / image_path.name), overlay)

            metrics = compute_binary_metrics(pred_mask, true_mask)
            dataset_metrics_rows.append(
                {
                    "image": image_path.name,
                    "method": method,
                    **metrics,
                }
            )

            panel_tiles.append(overlay)
            panel_titles.append(method)

        gt_overlay = draw_overlay(image, true_mask, true_mask)
        panel_tiles.append(gt_overlay)
        panel_titles.append("ground truth")
        panel = make_panel(panel_tiles, panel_titles)
        cv2.imwrite(str(output_dir / "dataset" / "panels" / image_path.name), panel)
        print(f"Processed dataset image: {image_path.name}")

    save_csv(
        output_dir / "camera_metrics.csv",
        ["image", "method", "class_name", "mask_box_iou", "box_coverage", "leakage_ratio", "bbox_iou"],
        camera_metrics_rows,
    )
    save_csv(
        output_dir / "dataset_metrics.csv",
        ["image", "method", "iou", "dice", "precision", "recall", "pixel_accuracy"],
        dataset_metrics_rows,
    )

    write_summary(
        output_dir / "summary.txt",
        camera_images_processed=processed_camera_count,
        camera_images_skipped=skipped_camera_images,
        camera_metrics=camera_metrics_rows,
        dataset_metrics=dataset_metrics_rows,
        calibration_used=calibration is not None,
        dataset_found=bool(dataset_pairs),
    )

    print()
    print("Lab7 complete.")
    print(f"Camera metrics: {(output_dir / 'camera_metrics.csv').as_posix()}")
    print(f"Dataset metrics: {(output_dir / 'dataset_metrics.csv').as_posix()}")
    print(f"Summary: {(output_dir / 'summary.txt').as_posix()}")


if __name__ == "__main__":
    main()
