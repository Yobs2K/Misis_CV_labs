from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DATA_PATH = Path("resources/Lab2/camera_points.csv")
OUTPUT_DIR = Path("resources/Lab2/output")

# Edges of the calibration jig from the assignment figure.
# They are drawn for both observed and predicted image points.
SHAPE_EDGES = [
    ("A", "B"),
    ("B", "L"),
    ("L", "H"),
    ("H", "M"),
    ("M", "C"),
    ("A", "K"),
    ("K", "G"),
    ("G", "N"),
    ("N", "D"),
    ("K", "L"),
    ("G", "H"),
    ("N", "M"),
    ("D", "C"),
    ("G", "P"),
    ("P", "F"),
    ("F", "E"),
    ("E", "O"),
    ("O", "G"),
    ("A", "I"),
    ("I", "P"),
    ("D", "J"),
    ("J", "O"),
]


@dataclass
class CameraDataset:
    name: str
    labels: list[str]
    world_points: np.ndarray
    image_points: np.ndarray


def parse_optional_float(value: str) -> float | None:
    value = value.strip()
    if value == "" or value.upper() == "NA":
        return None
    return float(value)


def load_datasets(csv_path: Path) -> list[CameraDataset]:
    camera_rows: dict[str, list[tuple[str, list[float], list[float]]]] = {
        "camera1": [],
        "camera2": [],
    }

    with csv_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            label = row["point"]
            world = [float(row["w_x"]), float(row["w_y"]), float(row["w_z"])]

            img1_u = parse_optional_float(row["img1_u"])
            img1_v = parse_optional_float(row["img1_v"])
            if img1_u is not None and img1_v is not None:
                camera_rows["camera1"].append((label, world, [img1_u, img1_v]))

            img2_u = parse_optional_float(row["img2_u"])
            img2_v = parse_optional_float(row["img2_v"])
            if img2_u is not None and img2_v is not None:
                camera_rows["camera2"].append((label, world, [img2_u, img2_v]))

    datasets: list[CameraDataset] = []
    for camera_name, rows in camera_rows.items():
        labels = [label for label, _, _ in rows]
        world_points = np.array([world for _, world, _ in rows], dtype=np.float64)
        image_points = np.array([image for _, _, image in rows], dtype=np.float64)
        datasets.append(
            CameraDataset(
                name=camera_name,
                labels=labels,
                world_points=world_points,
                image_points=image_points,
            )
        )

    return datasets


def estimate_affine_camera_matrix(world_points: np.ndarray, image_points: np.ndarray) -> np.ndarray:
    if len(world_points) < 4:
        raise ValueError("For affine calibration at least 4 points are required.")

    system_matrix = []
    target_vector = []

    for (x, y, z), (u, v) in zip(world_points, image_points):
        system_matrix.append([x, y, z, 1.0, 0.0, 0.0, 0.0, 0.0])
        system_matrix.append([0.0, 0.0, 0.0, 0.0, x, y, z, 1.0])
        target_vector.append(u)
        target_vector.append(v)

    system_matrix = np.array(system_matrix, dtype=np.float64)
    target_vector = np.array(target_vector, dtype=np.float64)

    params, _, _, _ = np.linalg.lstsq(system_matrix, target_vector, rcond=None)

    return np.array(
        [
            [params[0], params[1], params[2], params[3]],
            [params[4], params[5], params[6], params[7]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def project_points(camera_matrix: np.ndarray, world_points: np.ndarray) -> np.ndarray:
    homogeneous_world = np.hstack([world_points, np.ones((len(world_points), 1), dtype=np.float64)])
    projected = homogeneous_world @ camera_matrix[:2, :].T
    return projected


def compute_error_metrics(observed: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, float, float]:
    residual_vectors = observed - predicted
    point_errors = np.linalg.norm(residual_vectors, axis=1)
    rms_error = float(np.sqrt(np.mean(np.sum(residual_vectors**2, axis=1))))
    mean_error = float(np.mean(point_errors))
    return point_errors, rms_error, mean_error


def draw_shape_edges(
    labels: list[str],
    points: np.ndarray,
    color: str,
    linestyle: str,
    linewidth: float,
    alpha: float,
) -> None:
    point_map = {label: point for label, point in zip(labels, points)}

    for start_label, end_label in SHAPE_EDGES:
        if start_label not in point_map or end_label not in point_map:
            continue

        start = point_map[start_label]
        end = point_map[end_label]
        plt.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            zorder=1,
        )


def save_projection_plot(
    dataset: CameraDataset,
    predicted_points: np.ndarray,
    point_errors: np.ndarray,
    output_path: Path,
) -> None:
    plt.figure(figsize=(8, 6))
    draw_shape_edges(
        dataset.labels,
        dataset.image_points,
        color="#1f77b4",
        linestyle="-",
        linewidth=1.5,
        alpha=0.5,
    )
    draw_shape_edges(
        dataset.labels,
        predicted_points,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        alpha=0.6,
    )
    plt.scatter(dataset.image_points[:, 0], dataset.image_points[:, 1], label="Observed", s=70, c="#1f77b4")
    plt.scatter(predicted_points[:, 0], predicted_points[:, 1], label="Predicted", s=70, c="#d62728", marker="x")

    for label, observed, predicted, error in zip(
        dataset.labels, dataset.image_points, predicted_points, point_errors
    ):
        plt.plot(
            [observed[0], predicted[0]],
            [observed[1], predicted[1]],
            color="#7f7f7f",
            linewidth=0.8,
            alpha=0.7,
        )
        plt.text(observed[0] + 4, observed[1] + 4, f"{label} ({error:.2f})", fontsize=8)

    plt.gca().invert_yaxis()
    plt.title(f"Affine calibration fit for {dataset.name}")
    plt.xlabel("u")
    plt.ylabel("v")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def format_matrix(matrix: np.ndarray) -> str:
    return np.array2string(matrix, precision=6, suppress_small=False)


def analyze_dataset(dataset: CameraDataset) -> str:
    camera_matrix = estimate_affine_camera_matrix(dataset.world_points, dataset.image_points)
    predicted_points = project_points(camera_matrix, dataset.world_points)
    point_errors, rms_error, mean_error = compute_error_metrics(dataset.image_points, predicted_points)

    plot_path = OUTPUT_DIR / f"{dataset.name}_projection_fit.png"
    save_projection_plot(dataset, predicted_points, point_errors, plot_path)

    lines = [
        f"=== {dataset.name} ===",
        f"Used points: {len(dataset.labels)}",
        f"Labels: {', '.join(dataset.labels)}",
        "Affine camera matrix P:",
        format_matrix(camera_matrix),
        f"RMS reprojection error: {rms_error:.6f}",
        f"Mean point error: {mean_error:.6f}",
        "Per-point errors:",
    ]

    for label, observed, predicted, error in zip(
        dataset.labels, dataset.image_points, predicted_points, point_errors
    ):
        lines.append(
            (
                f"  {label}: observed=({observed[0]:.3f}, {observed[1]:.3f}), "
                f"predicted=({predicted[0]:.3f}, {predicted[1]:.3f}), "
                f"error={error:.6f}"
            )
        )

    lines.append(f"Projection plot saved to: {plot_path.as_posix()}")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = load_datasets(DATA_PATH)
    report_blocks = []

    for dataset in datasets:
        report_blocks.append(analyze_dataset(dataset))

    report_text = "\n\n".join(report_blocks)
    report_path = OUTPUT_DIR / "affine_calibration_results.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print("Affine camera calibration from CSV data")
    print(f"Input file: {DATA_PATH.as_posix()}")
    print(f"Results file: {report_path.as_posix()}")
    print()
    print(report_text)


if __name__ == "__main__":
    main()
