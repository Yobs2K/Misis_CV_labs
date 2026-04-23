from __future__ import annotations

import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


INPUT_DIR = Path("resources/Lab5")
OUTPUT_DIR = Path("resources/Lab5/output")
DEFAULT_LEVELS = 5
MASK_BLUR_RATIO = 0.06


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_color_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return image


def find_input_pairs(input_dir: Path) -> list[tuple[str, Path, Path]]:
    pattern = re.compile(r"^(Input\d+)_([AB])\.(png|jpg|jpeg)$", re.IGNORECASE)
    groups: dict[str, dict[str, Path]] = {}

    for file_path in sorted(input_dir.iterdir()):
        if not file_path.is_file():
            continue
        match = pattern.match(file_path.name)
        if not match:
            continue
        stem = match.group(1)
        suffix = match.group(2).upper()
        groups.setdefault(stem, {})[suffix] = file_path

    pairs = []
    for stem, items in sorted(groups.items()):
        if "A" in items and "B" in items:
            pairs.append((stem, items["A"], items["B"]))

    return pairs


def crop_to_aspect(image: np.ndarray, target_aspect: float) -> np.ndarray:
    height, width = image.shape[:2]
    aspect = width / height

    if abs(aspect - target_aspect) < 1e-6:
        return image.copy()

    if aspect > target_aspect:
        new_width = int(round(height * target_aspect))
        x0 = (width - new_width) // 2
        return image[:, x0:x0 + new_width].copy()

    new_height = int(round(width / target_aspect))
    y0 = (height - new_height) // 2
    return image[y0:y0 + new_height, :].copy()


def floor_to_multiple(value: int, divisor: int) -> int:
    return max(divisor, (value // divisor) * divisor)


def prepare_pair(image_a: np.ndarray, image_b: np.ndarray, levels: int) -> tuple[np.ndarray, np.ndarray]:
    min_width = min(image_a.shape[1], image_b.shape[1])
    min_height = min(image_a.shape[0], image_b.shape[0])
    target_aspect = min_width / min_height

    cropped_a = crop_to_aspect(image_a, target_aspect)
    cropped_b = crop_to_aspect(image_b, target_aspect)

    factor = 2 ** levels
    target_width = floor_to_multiple(min(cropped_a.shape[1], cropped_b.shape[1]), factor)
    target_height = floor_to_multiple(min(cropped_a.shape[0], cropped_b.shape[0]), factor)

    resized_a = cv2.resize(cropped_a, (target_width, target_height), interpolation=cv2.INTER_AREA)
    resized_b = cv2.resize(cropped_b, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return resized_a, resized_b


def build_gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [image.astype(np.float32)]
    current = pyramid[0]

    for _ in range(levels):
        current = cv2.pyrDown(current)
        pyramid.append(current)

    return pyramid


def build_laplacian_pyramid(image: np.ndarray, levels: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    gaussian = build_gaussian_pyramid(image, levels)
    laplacian = []

    for level in range(levels):
        expanded = cv2.pyrUp(
            gaussian[level + 1],
            dstsize=(gaussian[level].shape[1], gaussian[level].shape[0]),
        )
        laplacian.append(gaussian[level] - expanded)

    laplacian.append(gaussian[-1])
    return gaussian, laplacian


def reconstruct_from_laplacian(laplacian_pyramid: list[np.ndarray]) -> np.ndarray:
    current = laplacian_pyramid[-1]

    for level in range(len(laplacian_pyramid) - 2, -1, -1):
        current = cv2.pyrUp(
            current,
            dstsize=(laplacian_pyramid[level].shape[1], laplacian_pyramid[level].shape[0]),
        )
        current = current + laplacian_pyramid[level]

    return current


def create_half_mask(shape: tuple[int, int, int], blur_ratio: float = MASK_BLUR_RATIO) -> np.ndarray:
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    mask[:, : width // 2] = 1.0

    kernel = max(3, int(round(width * blur_ratio)))
    if kernel % 2 == 0:
        kernel += 1

    return cv2.GaussianBlur(mask, (kernel, kernel), 0)


def blend_with_mask(image_a: np.ndarray, image_b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        mask = mask[..., None]
    blended = image_a.astype(np.float32) * mask + image_b.astype(np.float32) * (1.0 - mask)
    return np.clip(blended, 0, 255).astype(np.uint8)


def pyramid_blend(
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask: np.ndarray,
    levels: int,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    _, lap_a = build_laplacian_pyramid(image_a, levels)
    _, lap_b = build_laplacian_pyramid(image_b, levels)
    mask_gaussian = build_gaussian_pyramid(mask.astype(np.float32), levels)

    blended_pyramid = []
    for la, lb, gm in zip(lap_a, lap_b, mask_gaussian):
        if gm.ndim == 2:
            gm = gm[..., None]
        blended_level = la * gm + lb * (1.0 - gm)
        blended_pyramid.append(blended_level)

    reconstructed = reconstruct_from_laplacian(blended_pyramid)
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
    return reconstructed, lap_a, lap_b, blended_pyramid


def opencv_tutorial_blend(image_a: np.ndarray, image_b: np.ndarray, levels: int) -> np.ndarray:
    gp_a = [image_a.astype(np.float32)]
    gp_b = [image_b.astype(np.float32)]

    for _ in range(levels):
        gp_a.append(cv2.pyrDown(gp_a[-1]))
        gp_b.append(cv2.pyrDown(gp_b[-1]))

    lp_a = [gp_a[-1]]
    lp_b = [gp_b[-1]]

    for level in range(levels, 0, -1):
        expanded_a = cv2.pyrUp(gp_a[level], dstsize=(gp_a[level - 1].shape[1], gp_a[level - 1].shape[0]))
        expanded_b = cv2.pyrUp(gp_b[level], dstsize=(gp_b[level - 1].shape[1], gp_b[level - 1].shape[0]))
        lp_a.append(gp_a[level - 1] - expanded_a)
        lp_b.append(gp_b[level - 1] - expanded_b)

    blended_levels = []
    for la, lb in zip(lp_a, lp_b):
        cols = la.shape[1]
        blended_levels.append(np.hstack((la[:, : cols // 2], lb[:, cols // 2 :])))

    current = blended_levels[0]
    for level in range(1, len(blended_levels)):
        current = cv2.pyrUp(
            current,
            dstsize=(blended_levels[level].shape[1], blended_levels[level].shape[0]),
        )
        current = current + blended_levels[level]

    return np.clip(current, 0, 255).astype(np.uint8)


def save_image(path: Path, image: np.ndarray) -> None:
    ensure_dir(path.parent)
    cv2.imwrite(str(path), image)


def normalize_vis(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)


def save_pyramid_levels(base_dir: Path, prefix: str, pyramid: list[np.ndarray]) -> None:
    for idx, level_image in enumerate(pyramid):
        level_path = base_dir / f"{prefix}_level_{idx}.png"
        if level_image.ndim == 3:
            save_image(level_path, np.clip(level_image, 0, 255).astype(np.uint8))
        else:
            save_image(level_path, normalize_vis(level_image))


def to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_overview(
    output_path: Path,
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask: np.ndarray,
    naive_blend: np.ndarray,
    custom_blend: np.ndarray,
    opencv_blend: np.ndarray,
) -> None:
    panels = [
        ("Image A", to_rgb(image_a)),
        ("Image B", to_rgb(image_b)),
        ("Mask", mask),
        ("Naive blend", to_rgb(naive_blend)),
        ("Pyramid blend", to_rgb(custom_blend)),
        ("OpenCV-style blend", to_rgb(opencv_blend)),
    ]

    plt.figure(figsize=(14, 8))
    for idx, (title, image) in enumerate(panels, start=1):
        plt.subplot(2, 3, idx)
        if image.ndim == 2:
            plt.imshow(image, cmap="gray", vmin=0, vmax=1)
        else:
            plt.imshow(image)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    ensure_dir(output_path.parent)
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_reconstruction_overview(
    output_path: Path,
    original: np.ndarray,
    reconstructed: np.ndarray,
    diff_image: np.ndarray,
) -> None:
    panels = [
        ("Original", to_rgb(original)),
        ("Reconstructed", to_rgb(np.clip(reconstructed, 0, 255).astype(np.uint8))),
        ("Abs diff x8", diff_image),
    ]

    plt.figure(figsize=(12, 4))
    for idx, (title, image) in enumerate(panels, start=1):
        plt.subplot(1, 3, idx)
        if image.ndim == 2:
            plt.imshow(image, cmap="gray")
        else:
            plt.imshow(image)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    ensure_dir(output_path.parent)
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_summary(
    output_path: Path,
    pair_name: str,
    path_a: Path,
    path_b: Path,
    prepared_a: np.ndarray,
    prepared_b: np.ndarray,
    reconstruction_error: float,
) -> None:
    lines = [
        f"Lab5 pyramid blending summary for {pair_name}",
        f"Input A: {path_a.name}",
        f"Input B: {path_b.name}",
        f"Prepared size: {prepared_a.shape[1]}x{prepared_a.shape[0]}",
        f"Pyramid levels: {DEFAULT_LEVELS}",
        f"Mean absolute reconstruction error: {reconstruction_error:.6f}",
        "",
        "Saved outputs:",
        "- prepared images",
        "- mask",
        "- naive blend",
        "- pyramid blend",
        "- OpenCV-style blend",
        "- Gaussian and Laplacian pyramid levels",
        "- reconstruction comparison",
        "",
        "Expected visual comparison:",
        "- naive blend should have a visible hard seam",
        "- pyramid blend should produce a smoother transition",
        "- OpenCV-style blend should be close to the custom result",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def process_pair(pair_name: str, path_a: Path, path_b: Path, levels: int) -> None:
    pair_dir = OUTPUT_DIR / pair_name
    ensure_dir(pair_dir)

    image_a = read_color_image(path_a)
    image_b = read_color_image(path_b)
    prepared_a, prepared_b = prepare_pair(image_a, image_b, levels)

    mask = create_half_mask(prepared_a.shape)
    naive_blend = blend_with_mask(prepared_a, prepared_b, mask)
    custom_blend, lap_a, lap_b, blended_pyramid = pyramid_blend(prepared_a, prepared_b, mask, levels)
    opencv_blend = opencv_tutorial_blend(prepared_a, prepared_b, levels)

    gaussian_a, _ = build_laplacian_pyramid(prepared_a, levels)
    gaussian_b, _ = build_laplacian_pyramid(prepared_b, levels)

    _, lap_for_reconstruction = build_laplacian_pyramid(prepared_a, levels)
    reconstructed_a = reconstruct_from_laplacian(lap_for_reconstruction)
    reconstruction_error = float(np.mean(np.abs(prepared_a.astype(np.float32) - reconstructed_a)))
    reconstruction_diff = np.clip(
        np.mean(np.abs(prepared_a.astype(np.float32) - reconstructed_a), axis=2) * 8.0,
        0,
        255,
    ).astype(np.uint8)

    save_image(pair_dir / "prepared_A.png", prepared_a)
    save_image(pair_dir / "prepared_B.png", prepared_b)
    save_image(pair_dir / "mask.png", (mask * 255).astype(np.uint8))
    save_image(pair_dir / "naive_blend.png", naive_blend)
    save_image(pair_dir / "pyramid_blend_custom.png", custom_blend)
    save_image(pair_dir / "pyramid_blend_opencv_style.png", opencv_blend)

    save_pyramid_levels(pair_dir / "pyramids", "gaussian_A", gaussian_a)
    save_pyramid_levels(pair_dir / "pyramids", "gaussian_B", gaussian_b)
    save_pyramid_levels(pair_dir / "pyramids", "laplacian_A", lap_a)
    save_pyramid_levels(pair_dir / "pyramids", "laplacian_B", lap_b)
    save_pyramid_levels(pair_dir / "pyramids", "blended_laplacian", blended_pyramid)

    save_overview(
        pair_dir / "overview.png",
        prepared_a,
        prepared_b,
        mask,
        naive_blend,
        custom_blend,
        opencv_blend,
    )
    save_reconstruction_overview(
        pair_dir / "reconstruction_check.png",
        prepared_a,
        reconstructed_a,
        reconstruction_diff,
    )
    write_summary(
        pair_dir / "summary.txt",
        pair_name,
        path_a,
        path_b,
        prepared_a,
        prepared_b,
        reconstruction_error,
    )


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    pairs = find_input_pairs(INPUT_DIR)

    if not pairs:
        print(f"No input pairs found in {INPUT_DIR.as_posix()}")
        print("Expected names like Input1_A.jpg and Input1_B.jpg")
        return

    for pair_name, path_a, path_b in pairs:
        print(f"Processing {pair_name}: {path_a.name} + {path_b.name}")
        process_pair(pair_name, path_a, path_b, DEFAULT_LEVELS)

    print()
    print("Lab5 pyramid blending complete.")
    print(f"Results saved to: {OUTPUT_DIR.as_posix()}")


if __name__ == "__main__":
    main()
