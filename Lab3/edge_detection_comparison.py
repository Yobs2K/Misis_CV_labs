from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


CALIBRATION_CONFIGS = {
    "chessboard": {
        "image_dir": Path("resources/Lab1/chessboard_webcam"),
        "output_dir": Path("resources/Lab1/output_chessboard"),
        "pattern_size": (9, 6),
        "square_size": 25.0,
    },
    "circles": {
        "image_dir": Path("resources/Lab1/circlesgrid_webcam"),
        "output_dir": Path("resources/Lab1/output_circles"),
        "pattern_size": (7, 5),
        "spacing": 25.0,
    },
}

INPUT_DIR = Path("resources/Lab3/indoor_raw")
OUTPUT_DIR = Path("resources/Lab3/output")

ROBERTS_SETTINGS = [
    {"name": "t30", "threshold": 30},
    {"name": "t50", "threshold": 50},
    {"name": "t70", "threshold": 70},
]

PREWITT_SETTINGS = [
    {"name": "t35", "threshold": 35},
    {"name": "t55", "threshold": 55},
    {"name": "t75", "threshold": 75},
]

SOBEL_SETTINGS = [
    {"name": "t40", "threshold": 40},
    {"name": "t60", "threshold": 60},
    {"name": "t90", "threshold": 90},
]

CANNY_SETTINGS = [
    {"name": "t40_120", "low": 40, "high": 120},
    {"name": "t70_170", "low": 70, "high": 170},
    {"name": "t100_220", "low": 100, "high": 220},
]

LOG_SETTINGS = [
    {"name": "s08_t12", "sigma": 0.8, "threshold": 12},
    {"name": "s12_t18", "sigma": 1.2, "threshold": 18},
    {"name": "s18_t24", "sigma": 1.8, "threshold": 24},
]

DEFAULT_OVERVIEW_SETTINGS = {
    "roberts": ROBERTS_SETTINGS[1],
    "prewitt": PREWITT_SETTINGS[1],
    "sobel": SOBEL_SETTINGS[1],
    "canny": CANNY_SETTINGS[1],
    "log": LOG_SETTINGS[1],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Roberts, Sobel, Canny, Prewitt and LoG.")
    parser.add_argument(
        "--pattern",
        choices=("chessboard", "circles"),
        default="chessboard",
        help="Calibration source from Lab1.",
    )
    parser.add_argument(
        "--input-dir",
        default=str(INPUT_DIR),
        help="Folder with indoor photos from the calibrated camera.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Folder where all Lab3 outputs will be written.",
    )
    parser.add_argument(
        "--recompute-calibration",
        action="store_true",
        help="Recompute calibration from Lab1 images even if saved parameters already exist.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)


def threshold_binary(image: np.ndarray, threshold: int) -> np.ndarray:
    _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return binary


def center_crop(img: np.ndarray, scale: float = 0.88) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape[:2]
    nw = int(w * scale)
    nh = int(h * scale)
    x1 = (w - nw) // 2
    y1 = (h - nh) // 2
    x2 = x1 + nw
    y2 = y1 + nh
    return img[y1:y2, x1:x2], (x1, y1)


def preprocess_variants(gray: np.ndarray) -> list[tuple[str, np.ndarray]]:
    variants = [("gray", gray)]

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    variants.append(("blur", blur))

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))

    _, otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("otsu_inv", otsu_inv))

    adaptive = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    variants.append(("adaptive", adaptive))
    variants.append(("adaptive_inv", cv2.bitwise_not(adaptive)))

    small = cv2.resize(gray, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    large = cv2.resize(gray, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    variants.append(("small", small))
    variants.append(("large", large))

    crop, _ = center_crop(gray, 0.88)
    crop_blur = cv2.GaussianBlur(crop, (5, 5), 0)
    variants.append(("crop", crop))
    variants.append(("crop_blur", crop_blur))

    _, crop_otsu = cv2.threshold(crop_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, crop_otsu_inv = cv2.threshold(crop_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("crop_otsu", crop_otsu))
    variants.append(("crop_otsu_inv", crop_otsu_inv))

    return variants


def try_find_circles_grid(
    img_bgr: np.ndarray,
    pattern_size: tuple[int, int],
    blob_detector: cv2.SimpleBlobDetector,
) -> tuple[bool, np.ndarray | None]:
    search_flags = [
        cv2.CALIB_CB_SYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING,
        cv2.CALIB_CB_SYMMETRIC_GRID,
    ]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    variants = preprocess_variants(gray)

    for variant_name, variant in variants:
        for flags in search_flags:
            found, centers = cv2.findCirclesGrid(
                variant,
                pattern_size,
                flags=flags,
                blobDetector=blob_detector,
            )

            if not found:
                continue

            centers = centers.astype(np.float32)

            if variant_name.startswith("crop"):
                _, (x_off, y_off) = center_crop(gray, 0.88)
                centers[:, 0, 0] += x_off
                centers[:, 0, 1] += y_off
            elif variant_name == "small":
                centers[:, 0, 0] /= 0.75
                centers[:, 0, 1] /= 0.75
            elif variant_name == "large":
                centers[:, 0, 0] /= 1.25
                centers[:, 0, 1] /= 1.25

            if centers.shape[0] == pattern_size[0] * pattern_size[1]:
                return True, centers

    return False, None


def compute_chessboard_calibration(config: dict) -> tuple[np.ndarray, np.ndarray]:
    pattern_size = config["pattern_size"]
    square_size = config["square_size"]

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objpoints = []
    imgpoints = []
    image_size = None

    for filename in sorted(glob.glob(str(config["image_dir"] / "*.*"))):
        image = cv2.imread(filename)
        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        if not found:
            continue

        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(refined)

    if len(objpoints) < 3 or image_size is None:
        raise RuntimeError("Not enough successful chessboard images for calibration.")

    _, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )
    return camera_matrix, dist_coeffs


def create_blob_detector() -> cv2.SimpleBlobDetector:
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 5
    params.maxThreshold = 255
    params.thresholdStep = 5
    params.filterByArea = True
    params.minArea = 800
    params.maxArea = 50000
    params.filterByCircularity = True
    params.minCircularity = 0.55
    params.filterByConvexity = True
    params.minConvexity = 0.7
    params.filterByInertia = True
    params.minInertiaRatio = 0.3
    params.filterByColor = True
    params.blobColor = 0
    return cv2.SimpleBlobDetector_create(params)


def compute_circles_calibration(config: dict) -> tuple[np.ndarray, np.ndarray]:
    pattern_size = config["pattern_size"]
    spacing = config["spacing"]

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= spacing

    objpoints = []
    imgpoints = []
    image_size = None
    blob_detector = create_blob_detector()

    for filename in sorted(glob.glob(str(config["image_dir"] / "*.*"))):
        image = cv2.imread(filename)
        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, centers = try_find_circles_grid(image, pattern_size, blob_detector)

        if not found or centers is None:
            continue

        objpoints.append(objp)
        imgpoints.append(centers)

    if len(objpoints) < 3 or image_size is None:
        raise RuntimeError("Not enough successful circle grid images for calibration.")

    _, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )
    return camera_matrix, dist_coeffs


def save_calibration_data(output_dir: Path, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> Path:
    ensure_dir(output_dir)
    npz_path = output_dir / "calibration_data.npz"
    np.savez(npz_path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
    return npz_path


def load_or_compute_calibration(pattern: str, recompute: bool) -> tuple[np.ndarray, np.ndarray, Path]:
    config = CALIBRATION_CONFIGS[pattern]
    calibration_path = config["output_dir"] / "calibration_data.npz"

    if calibration_path.exists() and not recompute:
        data = np.load(calibration_path)
        return data["camera_matrix"], data["dist_coeffs"], calibration_path

    if pattern == "chessboard":
        camera_matrix, dist_coeffs = compute_chessboard_calibration(config)
    else:
        camera_matrix, dist_coeffs = compute_circles_calibration(config)

    calibration_path = save_calibration_data(config["output_dir"], camera_matrix, dist_coeffs)
    return camera_matrix, dist_coeffs, calibration_path


def undistort_image(image: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (width, height), 1, (width, height)
    )
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)


def roberts_edges(gray: np.ndarray, threshold: int) -> np.ndarray:
    kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
    kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    grad_x = cv2.filter2D(gray.astype(np.float32), -1, kernel_x)
    grad_y = cv2.filter2D(gray.astype(np.float32), -1, kernel_y)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return threshold_binary(normalize_to_uint8(magnitude), threshold)


def prewitt_edges(gray: np.ndarray, threshold: int) -> np.ndarray:
    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    grad_x = cv2.filter2D(gray.astype(np.float32), -1, kernel_x)
    grad_y = cv2.filter2D(gray.astype(np.float32), -1, kernel_y)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return threshold_binary(normalize_to_uint8(magnitude), threshold)


def sobel_edges(gray: np.ndarray, threshold: int) -> np.ndarray:
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return threshold_binary(normalize_to_uint8(magnitude), threshold)


def canny_edges(gray: np.ndarray, low: int, high: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    return cv2.Canny(blurred, low, high)


def log_edges(gray: np.ndarray, sigma: float, threshold: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    laplacian = cv2.Laplacian(blurred, cv2.CV_32F, ksize=3)
    return threshold_binary(normalize_to_uint8(np.abs(laplacian)), threshold)


def save_image(path: Path, image: np.ndarray) -> None:
    ensure_dir(path.parent)
    cv2.imwrite(str(path), image)


def save_overview_figure(
    output_path: Path,
    original_bgr: np.ndarray,
    undistorted_bgr: np.ndarray,
    results: dict[str, np.ndarray],
) -> None:
    panels = [
        ("Original", cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB), False),
        ("Undistorted", cv2.cvtColor(undistorted_bgr, cv2.COLOR_BGR2RGB), False),
        ("Roberts", results["roberts"], True),
        ("Prewitt", results["prewitt"], True),
        ("Sobel", results["sobel"], True),
        ("Canny", results["canny"], True),
        ("LoG", results["log"], True),
    ]

    plt.figure(figsize=(16, 8))
    for idx, (title, image, is_gray) in enumerate(panels, start=1):
        plt.subplot(2, 4, idx)
        if is_gray:
            plt.imshow(image, cmap="gray")
        else:
            plt.imshow(image)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    ensure_dir(output_path.parent)
    plt.savefig(output_path, dpi=180)
    plt.close()


def edge_ratio(edge_image: np.ndarray) -> float:
    return float(np.count_nonzero(edge_image) / edge_image.size)


def write_summary_files(output_dir: Path, rows: list[dict[str, str | float | int]]) -> None:
    csv_path = output_dir / "summary_metrics.csv"
    txt_path = output_dir / "summary_results.txt"

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        fieldnames = [
            "image",
            "method",
            "setting",
            "edge_pixels_ratio",
            "time_ms",
            "output_file",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, list[dict[str, str | float | int]]] = {}
    for row in rows:
        grouped.setdefault(str(row["method"]), []).append(row)

    lines = [
        "Summary results for Lab3 edge detector comparison",
        "",
        "General interpretation:",
        "- Canny usually gives the cleanest contours and the fewest false edges, but it is slower.",
        "- Sobel is simpler and faster, but often keeps more extra edges.",
        "- Prewitt is similar to Sobel, usually a bit rougher.",
        "- Roberts is sensitive to noise and thin details.",
        "- LoG reacts strongly to fine intensity changes and can amplify noise if sigma is too low.",
        "",
        "Average metrics by method:",
    ]

    for method_name, method_rows in grouped.items():
        avg_ratio = sum(float(row["edge_pixels_ratio"]) for row in method_rows) / len(method_rows)
        avg_time = sum(float(row["time_ms"]) for row in method_rows) / len(method_rows)
        lines.append(f"- {method_name}: avg edge ratio={avg_ratio:.4f}, avg time={avg_time:.2f} ms")

    txt_path.write_text("\n".join(lines), encoding="utf-8")


def process_image(
    image_path: Path,
    output_dir: Path,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> list[dict[str, str | float | int]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unable to read image: {image_path}")

    base_name = image_path.stem
    image_output_dir = output_dir / base_name
    ensure_dir(image_output_dir)

    undistorted = undistort_image(image, camera_matrix, dist_coeffs)
    gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)

    save_image(image_output_dir / "original.jpg", image)
    save_image(image_output_dir / "undistorted.jpg", undistorted)

    rows: list[dict[str, str | float | int]] = []

    method_specs = [
        ("roberts", ROBERTS_SETTINGS, lambda g, s: roberts_edges(g, s["threshold"])),
        ("prewitt", PREWITT_SETTINGS, lambda g, s: prewitt_edges(g, s["threshold"])),
        ("sobel", SOBEL_SETTINGS, lambda g, s: sobel_edges(g, s["threshold"])),
        ("canny", CANNY_SETTINGS, lambda g, s: canny_edges(g, s["low"], s["high"])),
        ("log", LOG_SETTINGS, lambda g, s: log_edges(g, s["sigma"], s["threshold"])),
    ]

    overview_results: dict[str, np.ndarray] = {}

    for method_name, settings, processor in method_specs:
        method_dir = image_output_dir / method_name
        ensure_dir(method_dir)

        for setting in settings:
            start = time.perf_counter()
            edge_image = processor(gray, setting)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            output_file = method_dir / f"{method_name}_{setting['name']}.png"
            save_image(output_file, edge_image)

            rows.append(
                {
                    "image": image_path.name,
                    "method": method_name,
                    "setting": setting["name"],
                    "edge_pixels_ratio": f"{edge_ratio(edge_image):.6f}",
                    "time_ms": f"{elapsed_ms:.3f}",
                    "output_file": output_file.as_posix(),
                }
            )

            if setting["name"] == DEFAULT_OVERVIEW_SETTINGS[method_name]["name"]:
                overview_results[method_name] = edge_image

    save_overview_figure(image_output_dir / "overview.png", image, undistorted, overview_results)
    return rows


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(input_dir)
    ensure_dir(output_dir)

    camera_matrix, dist_coeffs, calibration_path = load_or_compute_calibration(
        args.pattern, args.recompute_calibration
    )

    image_paths = sorted(
        [
            Path(path)
            for path in glob.glob(str(input_dir / "*.*"))
            if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    )

    if not image_paths:
        print("No input images found.")
        print(f"Place indoor photos here: {input_dir.as_posix()}")
        print("Recommended amount: at least 5 images from different viewpoints in the room.")
        return

    all_rows: list[dict[str, str | float | int]] = []
    for image_path in image_paths:
        print(f"Processing {image_path.name} ...")
        all_rows.extend(process_image(image_path, output_dir, camera_matrix, dist_coeffs))

    write_summary_files(output_dir, all_rows)

    print()
    print("Lab3 processing complete.")
    print(f"Calibration loaded from: {calibration_path.as_posix()}")
    print(f"Input images: {len(image_paths)}")
    print(f"Results saved to: {output_dir.as_posix()}")
    print("Generated outputs:")
    print("- original and undistorted images")
    print("- Roberts / Prewitt / Sobel / Canny / LoG edge maps with several settings")
    print("- overview.png for each image")
    print("- summary_metrics.csv and summary_results.txt")


if __name__ == "__main__":
    main()
