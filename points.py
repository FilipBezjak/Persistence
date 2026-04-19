from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_points(file_path: Path) -> np.ndarray:
    points = np.loadtxt(file_path)

    if points.ndim == 1:
        points = points.reshape(1, -1)

    if points.shape[1] != 3:
        raise ValueError(f"Expected 3 columns per point, got {points.shape[1]}.")

    return points


def set_equal_axes(ax, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2
    radius = (maxs - mins).max() / 2

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def main() -> None:
    data_path = Path(__file__).with_name("data1.txt")
    points = load_points(data_path)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")

    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=points[:, 2],
        cmap="viridis",
        s=12,
        alpha=0.85,
    )

    ax.set_title(f"3D Point Cloud ({len(points)} points)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    set_equal_axes(ax, points)

    fig.colorbar(scatter, ax=ax, pad=0.1, label="Z value")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
