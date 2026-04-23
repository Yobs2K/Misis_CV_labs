from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np


TARGET_CLASSES = ["mouse", "keyboard", "monitor", "cell phone", "bottle"]

INPUT_DIR = Path("resources/Lab6/webcam_raw")
GT_DIR = Path("resources/Lab6/webcam_gt")
OUTPUT_DIR = Path("resources/Lab6/output_compare")
DEFAULT_YOLO_MODEL_PATH = Path("runs/detect/resources/Lab6/runs/yolo11m_coco_office5/weights/best.pt")
DEFAULT_HOG_MODEL_PATH = Path("resources/Lab6/hog_svm_models/hog_svm_bundle.joblib")
DEFAULT_TEMPLATES_DIR = Path("resources/Lab6/templates")
DEFAULT_TEST_LIST = Path("resources/Lab6/splits/test_images.txt")

CALIBRATION_CANDIDATES = [
    Path("resources/Lab1/output_chessboard/calibration_data.npz"),
    Path("resources/Lab1/output_circles/calibration_data.npz"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Template Matching, HOG+SVM and YOLO on Lab6 webcam images."
    )
    parser.add_argument("--input-dir", default=str(INPUT_DIR), help="Folder with webcam frames.")
    parser.add_argument("--gt-dir", default=str(GT_DIR), help="Folder with YOLO-format labels.")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="Folder to save comparison outputs.")
    parser.add_argument("--yolo-model", default=str(DEFAULT_YOLO_MODEL_PATH), help="Path to trained YOLO weights.")
    parser.add_argument("--hog-model", default=str(DEFAULT_HOG_MODEL_PATH), help="Path to trained HOG+SVM bundle.")
    parser.add_argument("--templates-dir", default=str(DEFAULT_TEMPLATES_DIR), help="Folder with template crops.")
    parser.add_argument("--test-list", default=str(DEFAULT_TEST_LIST), help="Optional list of image filenames to evaluate.")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU threshold.")
    parser.add_argument("--device", default=None, help="Inference device, e.g. 0 or cpu.")
    parser.add_argument("--template-threshold", type=float, default=0.45, help="Template matching acceptance threshold.")
    parser.add_argument("--eval-iou-threshold", type=float, default=0.5, help="IoU threshold for TP/FP/FN.")
    parser.add_argument(
        "--skip-undistort",
        action="store_true",
        help="Disable undistortion even if calibration data is found.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def check_dependencies():
    try:
        import joblib
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies. Install them first:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install ultralytics torch torchvision torchaudio scikit-learn joblib\n"
            f"Original import error: {exc}"
        ) from exc

    return joblib, torch, YOLO


def find_images(input_dir: Path, test_list_path: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_images = {p.name: p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts}

    if test_list_path.exists():
        selected = []
        for line in test_list_path.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if name and name in all_images:
                selected.append(all_images[name])
        if selected:
            return selected

    return list(all_images.values())


def choose_device(torch, requested_device: str | None) -> str:
    if requested_device:
        return requested_device
    if torch.cuda.is_available():
        return "0"
    return "cpu"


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
        boxes.append(
            {
                "class_id": class_id,
                "class_name": TARGET_CLASSES[class_id],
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


def non_max_suppression(boxes: list[dict], iou_threshold: float = 0.3) -> list[dict]:
    boxes = sorted(boxes, key=lambda item: float(item["confidence"]), reverse=True)
    selected = []

    while boxes:
        best = boxes.pop(0)
        selected.append(best)
        boxes = [
            box
            for box in boxes
            if box["class_id"] != best["class_id"] or compute_iou(box, best) < iou_threshold
        ]

    return selected


def evaluate_predictions(predictions: list[dict], ground_truth: list[dict], iou_threshold: float) -> dict[str, float]:
    matched_gt = set()
    tp = 0
    fp = 0
    ious = []

    predictions_sorted = sorted(predictions, key=lambda item: float(item["confidence"]), reverse=True)
    for pred in predictions_sorted:
        best_iou = 0.0
        best_idx = None
        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt or pred["class_id"] != gt["class_id"]:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx is not None and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            tp += 1
            ious.append(best_iou)
        else:
            fp += 1

    fn = len(ground_truth) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    mean_iou = float(sum(ious) / len(ious)) if ious else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "mean_iou": mean_iou,
    }


def draw_boxes(image: np.ndarray, detections: list[dict], gt_boxes: list[dict] | None = None) -> np.ndarray:
    annotated = image.copy()

    for det in detections:
        x1, y1, x2, y2 = map(int, [det["x1"], det["y1"], det["x2"], det["y2"]])
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    if gt_boxes:
        for gt in gt_boxes:
            x1, y1, x2, y2 = map(int, [gt["x1"], gt["y1"], gt["x2"], gt["y2"]])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 140, 255), 2)
            cv2.putText(
                annotated,
                f"GT {gt['class_name']}",
                (x1, min(annotated.shape[0] - 10, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

    return annotated


def detection_record(image_name: str, method: str, det: dict) -> dict[str, str | int | float]:
    width = det["x2"] - det["x1"]
    height = det["y2"] - det["y1"]
    return {
        "image": image_name,
        "method": method,
        "class_id": det["class_id"],
        "class_name": det["class_name"],
        "confidence": det["confidence"],
        "x1": det["x1"],
        "y1": det["y1"],
        "x2": det["x2"],
        "y2": det["y2"],
        "center_x": det["x1"] + width / 2.0,
        "center_y": det["y1"] + height / 2.0,
        "width": width,
        "height": height,
    }


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def make_hog(window_size: int) -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=(window_size, window_size),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def detect_with_template_matching(
    image: np.ndarray,
    templates: dict[str, np.ndarray],
    threshold: float,
) -> list[dict]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detections = []
    scales = [0.6, 0.8, 1.0, 1.2, 1.4]

    for class_name, template in templates.items():
        template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        best_score = -1.0
        best_box = None

        for scale in scales:
            scaled_w = max(8, int(round(template_gray.shape[1] * scale)))
            scaled_h = max(8, int(round(template_gray.shape[0] * scale)))
            if scaled_w >= gray.shape[1] or scaled_h >= gray.shape[0]:
                continue

            resized_template = cv2.resize(
                template_gray,
                (scaled_w, scaled_h),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
            )
            result = cv2.matchTemplate(gray, resized_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            if max_val > best_score:
                best_score = float(max_val)
                x1, y1 = max_loc
                best_box = {
                    "class_id": TARGET_CLASSES.index(class_name),
                    "class_name": class_name,
                    "confidence": best_score,
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x1 + scaled_w),
                    "y2": float(y1 + scaled_h),
                }

        if best_box is not None and best_score >= threshold:
            detections.append(best_box)

    return detections


def detect_with_hog_svm(image: np.ndarray, hog_bundle: dict) -> list[dict]:
    window_size = int(hog_bundle["window_size"])
    thresholds: dict = hog_bundle["thresholds"]
    models: dict = hog_bundle["models"]
    hog = make_hog(window_size)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    scales = [1.0, 0.9, 0.8, 0.7]
    stride = max(16, window_size // 4)
    candidates: list[dict] = []

    for scale in scales:
        scaled_w = int(round(gray.shape[1] * scale))
        scaled_h = int(round(gray.shape[0] * scale))
        if scaled_w < window_size or scaled_h < window_size:
            continue

        scaled = cv2.resize(gray, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        for y in range(0, scaled_h - window_size + 1, stride):
            for x in range(0, scaled_w - window_size + 1, stride):
                patch = scaled[y:y + window_size, x:x + window_size]
                feat = hog.compute(patch).reshape(1, -1)

                for class_name, clf in models.items():
                    score = float(clf.decision_function(feat)[0])
                    threshold = float(thresholds.get(class_name, 0.0))
                    if score <= threshold:
                        continue

                    x1 = x / scale
                    y1 = y / scale
                    x2 = (x + window_size) / scale
                    y2 = (y + window_size) / scale
                    candidates.append(
                        {
                            "class_id": TARGET_CLASSES.index(class_name),
                            "class_name": class_name,
                            "confidence": sigmoid(score),
                            "x1": float(x1),
                            "y1": float(y1),
                            "x2": float(x2),
                            "y2": float(y2),
                        }
                    )

    if not candidates:
        return []

    selected = non_max_suppression(candidates, iou_threshold=0.25)
    final = []
    per_class = {}
    for det in selected:
        cls = det["class_name"]
        per_class.setdefault(cls, 0)
        if per_class[cls] >= 3:
            continue
        final.append(det)
        per_class[cls] += 1

    return final


def detect_with_yolo(image: np.ndarray, yolo_model, imgsz: int, conf: float, iou: float, device: str) -> list[dict]:
    results = yolo_model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )

    detections = []
    for result in results:
        if result.boxes is None:
            continue

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, score, class_id in zip(xyxy, confs, class_ids):
            class_name = result.names[int(class_id)]
            x1, y1, x2, y2 = map(float, box.tolist())
            detections.append(
                {
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "confidence": float(score),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    return detections


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str | int | float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(
    path: Path,
    images_count: int,
    calibration_used: bool,
    available_methods: list[str],
    evaluation_rows: list[dict[str, str | int | float]],
) -> None:
    lines = [
        "Lab6 comparison summary",
        f"Images processed: {images_count}",
        f"Undistortion used: {'yes' if calibration_used else 'no'}",
        f"Methods: {', '.join(available_methods)}",
        "",
        "Folder convention:",
        "- images: resources/Lab6/webcam_raw/<image>.jpg",
        "- labels: resources/Lab6/webcam_gt/<image>.txt",
        "- label format: class_id x_center y_center width height",
        "- class order: 0 mouse, 1 keyboard, 2 monitor, 3 cell phone, 4 bottle",
    ]

    if evaluation_rows:
        lines.append("")
        lines.append("Average metrics by method:")
        for method in available_methods:
            method_rows = [row for row in evaluation_rows if row["method"] == method]
            if not method_rows:
                continue
            avg_precision = sum(float(r["precision"]) for r in method_rows) / len(method_rows)
            avg_recall = sum(float(r["recall"]) for r in method_rows) / len(method_rows)
            avg_iou = sum(float(r["mean_iou"]) for r in method_rows) / len(method_rows)
            lines.append(
                f"- {method}: precision={avg_precision:.4f}, recall={avg_recall:.4f}, mean_iou={avg_iou:.4f}"
            )
    else:
        lines.extend(
            [
                "",
                "No ground-truth labels found, so metrics were not computed.",
                "Create YOLO-format txt files in resources/Lab6/webcam_gt with the same stems as the images.",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def load_templates(templates_dir: Path) -> dict[str, np.ndarray]:
    templates = {}
    for class_name in TARGET_CLASSES:
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            candidate = templates_dir / f"{class_name}{ext}"
            if candidate.exists():
                image = cv2.imread(str(candidate))
                if image is not None:
                    templates[class_name] = image
                break
    return templates


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    gt_dir = Path(args.gt_dir)
    output_dir = Path(args.output_dir)
    yolo_model_path = Path(args.yolo_model)
    hog_model_path = Path(args.hog_model)
    templates_dir = Path(args.templates_dir)
    test_list_path = Path(args.test_list)

    ensure_dir(input_dir)
    ensure_dir(gt_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "undistorted")

    images = find_images(input_dir, test_list_path)
    if not images:
        print("No webcam images found.")
        print(f"Place images here: {input_dir.as_posix()}")
        return

    joblib, torch, YOLO = check_dependencies()
    device = choose_device(torch, args.device)
    calibration = load_calibration(args.skip_undistort)

    available_methods = []
    yolo_model = None
    if yolo_model_path.exists():
        yolo_model = YOLO(str(yolo_model_path))
        available_methods.append("yolo")

    hog_bundle = None
    if hog_model_path.exists():
        hog_bundle = joblib.load(hog_model_path)
        available_methods.append("hog_svm")

    templates = load_templates(templates_dir)
    if templates:
        available_methods.append("template")

    if not available_methods:
        raise SystemExit(
            "No detector assets found.\n"
            "To run detection you need at least one ready detector asset:\n"
            f"  YOLO weights: {yolo_model_path.as_posix()}\n"
            f"  HOG model: {hog_model_path.as_posix()}\n"
            f"  Template images in: {templates_dir.as_posix()}\n"
            "\n"
            "Ground-truth labels are optional.\n"
            "You can run with only webcam images in resources/Lab6/webcam_raw.\n"
            "If labels are missing, detections will still run, but precision/recall/IoU will not be computed."
        )

    for method in available_methods:
        ensure_dir(output_dir / method / "annotated")

    print(f"Images found: {len(images)}")
    print(f"Undistortion: {'enabled' if calibration is not None else 'disabled'}")
    print(f"Methods enabled: {', '.join(available_methods)}")

    detection_rows: list[dict[str, str | int | float]] = []
    evaluation_rows: list[dict[str, str | int | float]] = []

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        processed = undistort_image(image, calibration)
        cv2.imwrite(str(output_dir / "undistorted" / image_path.name), processed)
        gt_boxes = load_ground_truth(image_path, gt_dir, processed.shape)

        method_outputs: dict[str, list[dict]] = {}

        if "template" in available_methods:
            method_outputs["template"] = detect_with_template_matching(
                processed,
                templates=templates,
                threshold=args.template_threshold,
            )

        if "hog_svm" in available_methods and hog_bundle is not None:
            method_outputs["hog_svm"] = detect_with_hog_svm(processed, hog_bundle)

        if "yolo" in available_methods and yolo_model is not None:
            method_outputs["yolo"] = detect_with_yolo(
                processed,
                yolo_model=yolo_model,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
            )

        for method, detections in method_outputs.items():
            annotated = draw_boxes(processed, detections, gt_boxes if gt_boxes else None)
            cv2.imwrite(str(output_dir / method / "annotated" / image_path.name), annotated)

            for det in detections:
                detection_rows.append(detection_record(image_path.name, method, det))

            if gt_boxes:
                metrics = evaluate_predictions(detections, gt_boxes, args.eval_iou_threshold)
                evaluation_rows.append({"image": image_path.name, "method": method, **metrics})

        counts_text = ", ".join(f"{method}={len(dets)}" for method, dets in method_outputs.items())
        print(f"Processed {image_path.name}: {counts_text}")

    save_csv(
        output_dir / "detections.csv",
        [
            "image",
            "method",
            "class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "center_x",
            "center_y",
            "width",
            "height",
        ],
        detection_rows,
    )

    if evaluation_rows:
        save_csv(
            output_dir / "evaluation.csv",
            ["image", "method", "tp", "fp", "fn", "precision", "recall", "mean_iou"],
            evaluation_rows,
        )

    write_summary(
        output_dir / "summary.txt",
        images_count=len(images),
        calibration_used=calibration is not None,
        available_methods=available_methods,
        evaluation_rows=evaluation_rows,
    )

    print()
    print("Lab6 comparison complete.")
    print(f"Images folder: {input_dir.as_posix()}")
    print(f"Labels folder: {gt_dir.as_posix()}")
    print(f"Results folder: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
