from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_PATH = Path("resources/Lab4/image.png")
OUTPUT_DIR = Path("resources/Lab4/output")

SCALES = {
    "x0_5": 0.5,
    "x0_6667": 2.0 / 3.0,
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Input image not found: {path}")
    return image


def clip_and_convert(image: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        image = np.clip(np.rint(image), info.min, info.max)
    else:
        image = np.clip(image, 0.0, 1.0)
    return image.astype(dtype)


def target_size(height: int, width: int, scale: float) -> tuple[int, int]:
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    return new_height, new_width


def nearest_neighbor_resample(image: np.ndarray, scale: float) -> np.ndarray:
    src = image.astype(np.float32)
    src_h, src_w = src.shape[:2]
    dst_h, dst_w = target_size(src_h, src_w, scale)

    y_coords = (np.arange(dst_h, dtype=np.float32) + 0.5) / scale - 0.5
    x_coords = (np.arange(dst_w, dtype=np.float32) + 0.5) / scale - 0.5

    y_idx = np.clip(np.rint(y_coords).astype(np.int32), 0, src_h - 1)
    x_idx = np.clip(np.rint(x_coords).astype(np.int32), 0, src_w - 1)

    if src.ndim == 2:
        dst = src[y_idx[:, None], x_idx[None, :]]
    else:
        dst = src[y_idx[:, None], x_idx[None, :], :]

    return clip_and_convert(dst, image.dtype)


def bilinear_resample(image: np.ndarray, scale: float) -> np.ndarray:
    src = image.astype(np.float32)
    src_h, src_w = src.shape[:2]
    dst_h, dst_w = target_size(src_h, src_w, scale)

    y_coords = (np.arange(dst_h, dtype=np.float32) + 0.5) / scale - 0.5
    x_coords = (np.arange(dst_w, dtype=np.float32) + 0.5) / scale - 0.5

    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.clip(y0 + 1, 0, src_h - 1)
    x1 = np.clip(x0 + 1, 0, src_w - 1)
    y0 = np.clip(y0, 0, src_h - 1)
    x0 = np.clip(x0, 0, src_w - 1)

    wy = (y_coords - y0).astype(np.float32)
    wx = (x_coords - x0).astype(np.float32)

    if src.ndim == 2:
        top_left = src[y0[:, None], x0[None, :]]
        top_right = src[y0[:, None], x1[None, :]]
        bottom_left = src[y1[:, None], x0[None, :]]
        bottom_right = src[y1[:, None], x1[None, :]]
    else:
        top_left = src[y0[:, None], x0[None, :], :]
        top_right = src[y0[:, None], x1[None, :], :]
        bottom_left = src[y1[:, None], x0[None, :], :]
        bottom_right = src[y1[:, None], x1[None, :], :]

    wx_2d = wx[None, :]
    wy_2d = wy[:, None]

    if src.ndim == 3:
        wx_2d = wx_2d[..., None]
        wy_2d = wy_2d[..., None]

    top = top_left * (1.0 - wx_2d) + top_right * wx_2d
    bottom = bottom_left * (1.0 - wx_2d) + bottom_right * wx_2d
    dst = top * (1.0 - wy_2d) + bottom * wy_2d

    return clip_and_convert(dst, image.dtype)


def anti_alias_filter(image: np.ndarray, scale: float) -> np.ndarray:
    sigma = max(0.6, 0.8 * (1.0 / scale - 1.0))
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def to_rgb_for_plot(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_image(path: Path, image: np.ndarray) -> None:
    ensure_dir(path.parent)
    cv2.imwrite(str(path), image)


def save_scale_overview(output_path: Path, original: np.ndarray, panels: list[tuple[str, np.ndarray]]) -> None:
    plt.figure(figsize=(15, 8))

    display_panels = [("Original", original)] + panels
    for idx, (title, image) in enumerate(display_panels, start=1):
        plt.subplot(2, 3, idx)
        if image.ndim == 2:
            plt.imshow(image, cmap="gray")
        else:
            plt.imshow(to_rgb_for_plot(image))
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    ensure_dir(output_path.parent)
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_reconstructed_overview(output_path: Path, original: np.ndarray, panels: list[tuple[str, np.ndarray]]) -> None:
    orig_h, orig_w = original.shape[:2]

    plt.figure(figsize=(15, 8))
    display_panels = [("Original", original)]

    for title, image in panels:
        upsampled = cv2.resize(image, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        display_panels.append((title, upsampled))

    for idx, (title, image) in enumerate(display_panels, start=1):
        plt.subplot(2, 3, idx)
        if image.ndim == 2:
            plt.imshow(image, cmap="gray")
        else:
            plt.imshow(to_rgb_for_plot(image))
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    ensure_dir(output_path.parent)
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_summary(path: Path, image: np.ndarray, results: dict[str, dict[str, np.ndarray]]) -> None:
    lines = [
        "Lab4: resampling and anti-aliasing comparison",
        f"Input file: {INPUT_PATH.as_posix()}",
        f"Original size: {image.shape[1]}x{image.shape[0]}",
        "",
        "Methods:",
        "- nearest_neighbor: nearest source pixel",
        "- bilinear: weighted average of four nearest source pixels",
        "- anti_aliasing: Gaussian low-pass filtering before downsampling",
        "",
        "Saved results:",
    ]

    for scale_name, method_images in results.items():
        sample = next(iter(method_images.values()))
        lines.append(f"- {scale_name}: {sample.shape[1]}x{sample.shape[0]}")
        for method_name in method_images:
            lines.append(f"  {method_name}")

    lines.extend(
        [
            "",
            "Expected comparison:",
            "- nearest without anti-aliasing should show the strongest jagged and moire artifacts",
            "- bilinear without anti-aliasing should be smoother, but aliasing may still remain",
            "- anti-aliasing should reduce false patterns before resampling",
            "- bilinear with anti-aliasing is usually the cleanest compromise",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    image = read_image(INPUT_PATH)

    all_results: dict[str, dict[str, np.ndarray]] = {}

    for scale_name, scale in SCALES.items():
        scale_dir = OUTPUT_DIR / scale_name
        ensure_dir(scale_dir)

        nearest = nearest_neighbor_resample(image, scale)
        bilinear = bilinear_resample(image, scale)

        filtered = anti_alias_filter(image, scale)
        nearest_aa = nearest_neighbor_resample(filtered, scale)
        bilinear_aa = bilinear_resample(filtered, scale)

        results = {
            "nearest": nearest,
            "bilinear": bilinear,
            "anti_alias_filtered": filtered,
            "nearest_aa": nearest_aa,
            "bilinear_aa": bilinear_aa,
        }
        all_results[scale_name] = results

        for method_name, method_image in results.items():
            file_name = f"{method_name}.png"
            save_image(scale_dir / file_name, method_image)

        comparison_panels = [
            ("Nearest", nearest),
            ("Bilinear", bilinear),
            ("AA + Nearest", nearest_aa),
            ("AA + Bilinear", bilinear_aa),
            ("Anti-aliased source", filtered),
        ]

        save_scale_overview(scale_dir / "overview_downsampled.png", image, comparison_panels)
        save_reconstructed_overview(scale_dir / "overview_reconstructed.png", image, comparison_panels)

    write_summary(OUTPUT_DIR / "summary.txt", image, all_results)

    print("Lab4 resampling comparison complete.")
    print(f"Input image: {INPUT_PATH.as_posix()}")
    print(f"Results saved to: {OUTPUT_DIR.as_posix()}")
    print("Generated outputs:")
    print("- nearest and bilinear downsampling for scales 0.5 and 2/3")
    print("- anti-aliased variants for both methods")
    print("- overview_downsampled.png and overview_reconstructed.png for each scale")
    print("- summary.txt")


if __name__ == "__main__":
    main()
