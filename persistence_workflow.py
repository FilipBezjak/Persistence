from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TOL = 1e-12
DEFAULT_HIGH_DIM_THRESHOLD = 0.05


@dataclass
class ReductionResult:
    reduced_matrix: coo_matrix
    column_pivots: np.ndarray
    pivot_to_column: dict[int, int]
    zero_columns: np.ndarray


def default_data_path() -> Path:
    here = Path(__file__).resolve().parent

    for name in ("data.txt", "data1.txt"):
        candidate = here / name
        if candidate.exists():
            return candidate

    return here / "data.txt"


def load_points(file_path: Path) -> np.ndarray:
    points = np.loadtxt(file_path)

    if points.ndim == 1:
        points = points.reshape(1, -1)

    if points.shape[0] < 2:
        raise ValueError("Need at least two points to compute persistence.")

    return np.asarray(points, dtype=float)


def edge_filtration(
    points: np.ndarray,
    threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_points = len(points)

    if threshold is None:
        rows, cols = np.triu_indices(n_points, k=1)
        distances = pdist(points, metric="euclidean")
    else:
        pairs = np.array(list(cKDTree(points).query_pairs(r=threshold)), dtype=np.int64)
        if pairs.size == 0:
            return (
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=float),
            )

        rows = pairs[:, 0]
        cols = pairs[:, 1]
        distances = np.linalg.norm(points[rows] - points[cols], axis=1)

    order = np.argsort(distances, kind="mergesort")
    return rows[order], cols[order], distances[order]


def build_edge_boundary_matrix(
    n_vertices: int,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
) -> coo_matrix:
    n_edges = len(edge_rows)
    column_indices = np.arange(n_edges)

    matrix_rows = np.concatenate([edge_rows, edge_cols])
    matrix_cols = np.concatenate([column_indices, column_indices])

    # Orientation: boundary([i, j]) = [j] - [i], so i gets -1 and j gets +1.
    values = np.concatenate([-np.ones(n_edges), np.ones(n_edges)])

    return coo_matrix((values, (matrix_rows, matrix_cols)), shape=(n_vertices, n_edges))


def left_to_right_reduce(M: coo_matrix, tol: float = TOL) -> ReductionResult:
    """Reduce a sparse boundary matrix over R using left-to-right column operations."""
    M = M.tocsc().astype(float)
    n_rows, n_cols = M.shape

    pivot_to_column: dict[int, int] = {}
    pivot_columns: dict[int, dict[int, float]] = {}
    column_pivots = np.full(n_cols, -1, dtype=int)
    reduced_columns: dict[int, dict[int, float]] = {}
    zero_columns = []

    for col in range(n_cols):
        # In CSC format, indptr tells where this column starts/ends in indices/data.
        start = M.indptr[col]
        end = M.indptr[col + 1]
        current_column: dict[int, float] = {}

        for row, value in zip(M.indices[start:end], M.data[start:end]):
            if abs(value) > tol:
                current_column[int(row)] = current_column.get(int(row), 0.0) + float(value)

        current_column = {
            row: value for row, value in current_column.items() if abs(value) > tol
        }

        while current_column:
            pivot = max(current_column)

            if pivot not in pivot_to_column:
                pivot_to_column[pivot] = col
                pivot_columns[pivot] = current_column
                column_pivots[col] = pivot
                reduced_columns[col] = current_column
                break

            previous_column = pivot_columns[pivot]
            factor = current_column[pivot] / previous_column[pivot]

            for row, value in previous_column.items():
                new_value = current_column.get(row, 0.0) - factor * value
                if abs(new_value) <= tol:
                    current_column.pop(row, None)
                else:
                    current_column[row] = new_value

        if not current_column:
            zero_columns.append(col)

    matrix_rows = []
    matrix_cols = []
    matrix_values = []

    for col, column in reduced_columns.items():
        for row, value in column.items():
            matrix_rows.append(row)
            matrix_cols.append(col)
            matrix_values.append(value)

    reduced_matrix = coo_matrix(
        (matrix_values, (matrix_rows, matrix_cols)),
        shape=(n_rows, n_cols),
    )

    return ReductionResult(
        reduced_matrix=reduced_matrix,
        column_pivots=column_pivots,
        pivot_to_column=pivot_to_column,
        zero_columns=np.array(zero_columns, dtype=int),
    )


def h0_from_matrix_reduction(
    n_vertices: int,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    edge_distances: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray, ReductionResult]:
    boundary = build_edge_boundary_matrix(n_vertices, edge_rows, edge_cols)
    reduction = left_to_right_reduce(boundary)

    intervals = []
    killed_vertices = set(reduction.pivot_to_column)

    for birth_vertex, death_edge_index in reduction.pivot_to_column.items():
        intervals.append(
            {
                "dimension": 0,
                "birth": 0.0,
                "death": float(edge_distances[death_edge_index]),
                "birth_vertex": int(birth_vertex),
                "death_edge_index": int(death_edge_index),
                "death_edge": [
                    int(edge_rows[death_edge_index]),
                    int(edge_cols[death_edge_index]),
                ],
                "method": "matrix",
            }
        )

    for vertex in range(n_vertices):
        if vertex not in killed_vertices:
            intervals.append(
                {
                    "dimension": 0,
                    "birth": 0.0,
                    "death": None,
                    "birth_vertex": int(vertex),
                    "death_edge_index": None,
                    "death_edge": None,
                    "method": "matrix",
                }
            )

    intervals.sort(key=lambda item: (item["death"] is None, item["death"] or np.inf))
    return intervals, reduction.zero_columns, reduction


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.birth_vertex = np.arange(n)

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = int(self.parent[root])

        while self.parent[item] != item:
            parent = int(self.parent[item])
            self.parent[item] = root
            item = parent

        return root

    def union_by_birth_order(self, left: int, right: int) -> tuple[int, int] | None:
        left_root = self.find(left)
        right_root = self.find(right)

        if left_root == right_root:
            return None

        if self.birth_vertex[left_root] <= self.birth_vertex[right_root]:
            survivor = left_root
            killed = right_root
        else:
            survivor = right_root
            killed = left_root

        self.parent[killed] = survivor
        return survivor, killed


def h0_from_union_find(
    n_vertices: int,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    edge_distances: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    uf = UnionFind(n_vertices)
    intervals = []
    zero_edge_columns = []

    for edge_index, (left, right, distance) in enumerate(
        zip(edge_rows, edge_cols, edge_distances)
    ):
        result = uf.union_by_birth_order(int(left), int(right))

        if result is None:
            zero_edge_columns.append(edge_index)
            continue

        _, killed_root = result
        intervals.append(
            {
                "dimension": 0,
                "birth": 0.0,
                "death": float(distance),
                "birth_vertex": int(uf.birth_vertex[killed_root]),
                "death_edge_index": int(edge_index),
                "death_edge": [int(left), int(right)],
                "method": "union_find_equivalent_to_h0_reduction",
            }
        )

    surviving_roots = sorted({uf.find(vertex) for vertex in range(n_vertices)})
    for root in surviving_roots:
        intervals.append(
            {
                "dimension": 0,
                "birth": 0.0,
                "death": None,
                "birth_vertex": int(uf.birth_vertex[root]),
                "death_edge_index": None,
                "death_edge": None,
                "method": "union_find_equivalent_to_h0_reduction",
            }
        )

    intervals.sort(key=lambda item: (item["death"] is None, item["death"] or np.inf))
    return intervals, np.array(zero_edge_columns, dtype=int)


def make_edge_lookup(
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    edge_distances: np.ndarray,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], float]]:
    edge_to_index = {}
    edge_to_distance = {}

    for index, (left, right, distance) in enumerate(zip(edge_rows, edge_cols, edge_distances)):
        pair = (int(left), int(right))
        edge_to_index[pair] = index
        edge_to_distance[pair] = float(distance)

    return edge_to_index, edge_to_distance


def triangle_filtration(
    n_vertices: int,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    edge_distances: np.ndarray,
    triangle_limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(edge_rows) == comb(n_vertices, 2) and comb(n_vertices, 3) > triangle_limit:
        raise ValueError(
            f"Full complex has {comb(n_vertices, 3)} triangles, which is above "
            f"triangle_limit={triangle_limit}."
        )

    edge_to_index, edge_to_distance = make_edge_lookup(edge_rows, edge_cols, edge_distances)
    neighbors = [set() for _ in range(n_vertices)]

    for left, right in zip(edge_rows, edge_cols):
        left = int(left)
        right = int(right)
        neighbors[left].add(right)
        neighbors[right].add(left)

    triangles = []
    triangle_times = []

    for i in range(n_vertices):
        for j in sorted(vertex for vertex in neighbors[i] if vertex > i):
            common_neighbors = neighbors[i].intersection(neighbors[j])

            for k in sorted(vertex for vertex in common_neighbors if vertex > j):
                ij = (i, j)
                ik = (i, k)
                jk = (j, k)
                filtration_value = max(
                    edge_to_distance[ij],
                    edge_to_distance[ik],
                    edge_to_distance[jk],
                )
                triangles.append((i, j, k))
                triangle_times.append(filtration_value)

                if len(triangles) > triangle_limit:
                    raise ValueError(
                        f"More than triangle_limit={triangle_limit} triangles were generated."
                    )

    if not triangles:
        return np.empty((0, 3), dtype=int), np.array([], dtype=float)

    triangles_array = np.asarray(triangles, dtype=int)
    triangle_times_array = np.asarray(triangle_times, dtype=float)
    order = np.argsort(triangle_times_array, kind="mergesort")

    return triangles_array[order], triangle_times_array[order]


def build_triangle_boundary_matrix(
    triangles: np.ndarray,
    edge_to_index: dict[tuple[int, int], int],
    n_edges: int,
) -> coo_matrix:
    matrix_rows = []
    matrix_cols = []
    matrix_values = []

    for col, (i, j, k) in enumerate(triangles):
        i = int(i)
        j = int(j)
        k = int(k)

        # boundary([i, j, k]) = [j, k] - [i, k] + [i, j]
        faces = [
            ((j, k), 1.0),
            ((i, k), -1.0),
            ((i, j), 1.0),
        ]

        for edge, sign in faces:
            matrix_rows.append(edge_to_index[edge])
            matrix_cols.append(col)
            matrix_values.append(sign)

    return coo_matrix(
        (matrix_values, (matrix_rows, matrix_cols)),
        shape=(n_edges, len(triangles)),
    )


def h1_from_triangle_reduction(
    zero_edge_columns: np.ndarray,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    edge_distances: np.ndarray,
    triangles: np.ndarray,
    triangle_times: np.ndarray,
) -> tuple[list[dict[str, Any]], ReductionResult | None]:
    if len(triangles) == 0:
        intervals = []
        for edge_index in zero_edge_columns:
            intervals.append(
                {
                    "dimension": 1,
                    "birth": float(edge_distances[edge_index]),
                    "death": None,
                    "birth_edge_index": int(edge_index),
                    "birth_edge": [int(edge_rows[edge_index]), int(edge_cols[edge_index])],
                    "death_triangle_index": None,
                    "death_triangle": None,
                    "method": "matrix",
                }
            )
        return intervals, None

    edge_to_index, _ = make_edge_lookup(edge_rows, edge_cols, edge_distances)
    boundary = build_triangle_boundary_matrix(triangles, edge_to_index, len(edge_rows))
    reduction = left_to_right_reduce(boundary)

    zero_edge_set = set(int(edge_index) for edge_index in zero_edge_columns)
    paired_birth_edges = set()
    intervals = []

    for birth_edge_index, death_triangle_index in reduction.pivot_to_column.items():
        if birth_edge_index not in zero_edge_set:
            continue

        paired_birth_edges.add(birth_edge_index)
        intervals.append(
            {
                "dimension": 1,
                "birth": float(edge_distances[birth_edge_index]),
                "death": float(triangle_times[death_triangle_index]),
                "birth_edge_index": int(birth_edge_index),
                "birth_edge": [
                    int(edge_rows[birth_edge_index]),
                    int(edge_cols[birth_edge_index]),
                ],
                "death_triangle_index": int(death_triangle_index),
                "death_triangle": [
                    int(value) for value in triangles[death_triangle_index]
                ],
                "method": "matrix",
            }
        )

    for birth_edge_index in sorted(zero_edge_set - paired_birth_edges):
        intervals.append(
            {
                "dimension": 1,
                "birth": float(edge_distances[birth_edge_index]),
                "death": None,
                "birth_edge_index": int(birth_edge_index),
                "birth_edge": [int(edge_rows[birth_edge_index]), int(edge_cols[birth_edge_index])],
                "death_triangle_index": None,
                "death_triangle": None,
                "method": "matrix",
            }
        )

    intervals.sort(key=lambda item: (item["death"] is None, item["death"] or np.inf))
    return intervals, reduction


def build_vr_filtration(
    points: np.ndarray,
    max_simplex_dim: int,
    threshold: float | None,
    simplex_limit: int,
) -> tuple[dict[int, list[tuple[int, ...]]], dict[int, np.ndarray]]:
    n_vertices = len(points)
    simplices: dict[int, list[tuple[int, ...]]] = {
        0: [(vertex,) for vertex in range(n_vertices)]
    }
    values: dict[int, np.ndarray] = {0: np.zeros(n_vertices, dtype=float)}

    if max_simplex_dim == 0:
        return simplices, values

    if threshold is None:
        for dim in range(1, max_simplex_dim + 1):
            count = comb(n_vertices, dim + 1)
            if count > simplex_limit:
                raise ValueError(
                    f"Need {count} simplices of dimension {dim}. "
                    "Use --threshold or --max-points, or raise --simplex-limit."
                )

    edge_rows, edge_cols, edge_distances = edge_filtration(points, threshold=threshold)
    edge_simplices = [
        (int(left), int(right)) for left, right in zip(edge_rows, edge_cols)
    ]
    simplices[1] = edge_simplices
    values[1] = edge_distances

    edge_distance: dict[tuple[int, int], float] = {}
    neighbors = [set() for _ in range(n_vertices)]

    for left, right, distance in zip(edge_rows, edge_cols, edge_distances):
        left = int(left)
        right = int(right)
        edge_distance[(left, right)] = float(distance)
        neighbors[left].add(right)
        neighbors[right].add(left)

    for dim in range(2, max_simplex_dim + 1):
        previous_simplices = simplices[dim - 1]
        previous_values = values[dim - 1]
        current_simplices: list[tuple[int, ...]] = []
        current_values = []

        for simplex, previous_value in zip(previous_simplices, previous_values):
            common_neighbors = set.intersection(*(neighbors[vertex] for vertex in simplex))

            for candidate in sorted(vertex for vertex in common_neighbors if vertex > simplex[-1]):
                new_simplex = (*simplex, candidate)
                new_edges = [
                    edge_distance[(min(vertex, candidate), max(vertex, candidate))]
                    for vertex in simplex
                ]
                current_simplices.append(new_simplex)
                current_values.append(max(float(previous_value), *new_edges))

                if len(current_simplices) > simplex_limit:
                    raise ValueError(
                        f"More than simplex_limit={simplex_limit} simplices "
                        f"were generated in dimension {dim}."
                    )

        if not current_simplices:
            simplices[dim] = []
            values[dim] = np.array([], dtype=float)
            continue

        current_values_array = np.asarray(current_values, dtype=float)
        order = np.argsort(current_values_array, kind="mergesort")
        simplices[dim] = [current_simplices[index] for index in order]
        values[dim] = current_values_array[order]

    return simplices, values


def build_boundary_matrix(
    row_simplices: list[tuple[int, ...]],
    column_simplices: list[tuple[int, ...]],
) -> coo_matrix:
    row_index = {simplex: index for index, simplex in enumerate(row_simplices)}
    matrix_rows = []
    matrix_cols = []
    matrix_values = []

    for col, simplex in enumerate(column_simplices):
        for omitted_position in range(len(simplex)):
            face = simplex[:omitted_position] + simplex[omitted_position + 1 :]
            matrix_rows.append(row_index[face])
            matrix_cols.append(col)
            matrix_values.append(-1.0 if omitted_position % 2 else 1.0)

    return coo_matrix(
        (matrix_values, (matrix_rows, matrix_cols)),
        shape=(len(row_simplices), len(column_simplices)),
    )


def reduce_vr_boundaries(
    simplices: dict[int, list[tuple[int, ...]]],
    max_simplex_dim: int,
) -> dict[int, ReductionResult]:
    reductions = {}

    for dim in range(1, max_simplex_dim + 1):
        boundary = build_boundary_matrix(simplices[dim - 1], simplices[dim])
        reductions[dim] = left_to_right_reduce(boundary)

    return reductions


def simplex_interval_record(
    dimension: int,
    birth: float,
    death: float | None,
    birth_simplex: tuple[int, ...],
    death_simplex: tuple[int, ...] | None,
    birth_index: int,
    death_index: int | None,
) -> dict[str, Any]:
    record = {
        "dimension": int(dimension),
        "birth": float(birth),
        "death": None if death is None else float(death),
        "birth_simplex": [int(vertex) for vertex in birth_simplex],
        "death_simplex": None
        if death_simplex is None
        else [int(vertex) for vertex in death_simplex],
        "birth_simplex_index": int(birth_index),
        "death_simplex_index": None if death_index is None else int(death_index),
        "method": "matrix",
    }

    if dimension == 0:
        record["birth_vertex"] = int(birth_simplex[0])
    elif dimension == 1:
        record["birth_edge"] = [int(vertex) for vertex in birth_simplex]

    if death_simplex is not None:
        if len(death_simplex) == 2:
            record["death_edge"] = [int(vertex) for vertex in death_simplex]
        elif len(death_simplex) == 3:
            record["death_triangle"] = [int(vertex) for vertex in death_simplex]

    return record


def extract_persistence_intervals(
    simplices: dict[int, list[tuple[int, ...]]],
    values: dict[int, np.ndarray],
    reductions: dict[int, ReductionResult],
    max_homology_dim: int,
) -> list[dict[str, Any]]:
    intervals = []

    for dim in range(max_homology_dim + 1):
        if dim == 0:
            birth_indices = np.arange(len(simplices[0]), dtype=int)
        else:
            birth_indices = reductions[dim].zero_columns

        killing_reduction = reductions.get(dim + 1)
        pivot_to_killing_column = (
            {} if killing_reduction is None else killing_reduction.pivot_to_column
        )

        for birth_index in birth_indices:
            birth_index = int(birth_index)
            birth_simplex = simplices[dim][birth_index]
            birth_value = float(values[dim][birth_index])

            if birth_index in pivot_to_killing_column:
                death_index = int(pivot_to_killing_column[birth_index])
                death_simplex = simplices[dim + 1][death_index]
                death_value = float(values[dim + 1][death_index])
            else:
                death_index = None
                death_simplex = None
                death_value = None

            intervals.append(
                simplex_interval_record(
                    dim,
                    birth_value,
                    death_value,
                    birth_simplex,
                    death_simplex,
                    birth_index,
                    death_index,
                )
            )

    intervals.sort(
        key=lambda item: (
            int(item["dimension"]),
            item["death"] is None,
            item["death"] if item["death"] is not None else np.inf,
            item["birth"],
        )
    )
    return intervals


def compute_vr_persistence(
    points: np.ndarray,
    max_homology_dim: int,
    threshold: float | None,
    simplex_limit: int,
) -> tuple[
    list[dict[str, Any]],
    dict[int, list[tuple[int, ...]]],
    dict[int, np.ndarray],
    dict[int, ReductionResult],
]:
    max_simplex_dim = max_homology_dim + 1
    simplices, values = build_vr_filtration(
        points,
        max_simplex_dim=max_simplex_dim,
        threshold=threshold,
        simplex_limit=simplex_limit,
    )
    reductions = reduce_vr_boundaries(simplices, max_simplex_dim=max_simplex_dim)
    intervals = extract_persistence_intervals(
        simplices,
        values,
        reductions,
        max_homology_dim=max_homology_dim,
    )
    return intervals, simplices, values, reductions


def write_intervals_csv(intervals: list[dict[str, Any]], output_path: Path) -> None:
    fieldnames = [
        "dimension",
        "birth",
        "death",
        "persistence",
        "birth_simplex",
        "death_simplex",
        "birth_simplex_index",
        "death_simplex_index",
        "birth_vertex",
        "birth_edge",
        "death_edge",
        "death_triangle",
        "method",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for interval in intervals:
            birth = float(interval["birth"])
            death = interval["death"]
            persistence = "inf" if death is None else float(death) - birth

            writer.writerow(
                {
                    "dimension": interval["dimension"],
                    "birth": birth,
                    "death": "inf" if death is None else float(death),
                    "persistence": persistence,
                    "birth_simplex": json.dumps(interval.get("birth_simplex", "")),
                    "death_simplex": json.dumps(interval.get("death_simplex", "")),
                    "birth_simplex_index": interval.get("birth_simplex_index", ""),
                    "death_simplex_index": interval.get("death_simplex_index", ""),
                    "birth_vertex": interval.get("birth_vertex", ""),
                    "birth_edge": json.dumps(interval.get("birth_edge", "")),
                    "death_edge": json.dumps(interval.get("death_edge", "")),
                    "death_triangle": json.dumps(interval.get("death_triangle", "")),
                    "method": interval.get("method", ""),
                }
            )


def finite_deaths(intervals: list[dict[str, Any]], dimension: int) -> np.ndarray:
    deaths = [
        float(interval["death"])
        for interval in intervals
        if interval["dimension"] == dimension and interval["death"] is not None
    ]
    return np.asarray(deaths, dtype=float)


def betti0_curve(intervals: list[dict[str, Any]], levels: int = 50) -> tuple[np.ndarray, np.ndarray]:
    h0_intervals = [interval for interval in intervals if interval["dimension"] == 0]
    deaths = finite_deaths(h0_intervals, dimension=0)

    if len(deaths) == 0:
        xs = np.array([0.0])
        ys = np.array([len(h0_intervals)])
        return xs, ys

    xs = np.linspace(0.0, float(deaths.max()), levels)
    essential = sum(interval["death"] is None for interval in h0_intervals)
    ys = np.array([essential + np.sum(deaths > value) for value in xs], dtype=int)
    return xs, ys


def write_betti0_curve(intervals: list[dict[str, Any]], output_path: Path) -> None:
    xs, ys = betti0_curve(intervals)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filtration_value", "betti_0"])
        for x_value, y_value in zip(xs, ys):
            writer.writerow([float(x_value), int(y_value)])


def plot_barcode(intervals: list[dict[str, Any]], output_path: Path, show: bool) -> None:
    if not intervals:
        return

    finite_values = [
        float(interval["death"])
        for interval in intervals
        if interval["death"] is not None
    ]
    max_finite = max(finite_values) if finite_values else 1.0
    infinity_plot_value = max_finite * 1.08 if max_finite > 0 else 1.0

    ordered = sorted(
        intervals,
        key=lambda item: (
            int(item["dimension"]),
            item["death"] is None,
            item["death"] if item["death"] is not None else infinity_plot_value,
        ),
    )

    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:green", 3: "tab:red"}
    fig_height = min(14.0, max(6.0, 0.0035 * len(ordered) + 4.0))
    fig, ax = plt.subplots(figsize=(10, fig_height))

    for y_pos, interval in enumerate(ordered):
        birth = float(interval["birth"])
        death = interval["death"]
        dimension = int(interval["dimension"])
        color = colors.get(dimension, "tab:gray")
        end = infinity_plot_value if death is None else float(death)

        ax.hlines(y_pos, birth, end, color=color, linewidth=0.8, alpha=0.75)
        if death is None:
            ax.plot(end, y_pos, marker=">", color=color, markersize=3)

    ax.set_title("Persistence Barcode")
    ax.set_xlabel("filtration value")
    ax.set_ylabel("interval")
    ax.set_xlim(left=0.0, right=infinity_plot_value * 1.03)

    legend_handles = []
    for dimension, color in colors.items():
        if any(int(interval["dimension"]) == dimension for interval in intervals):
            legend_handles.append(
                plt.Line2D([0], [0], color=color, lw=2, label=f"H{dimension}")
            )
    if legend_handles:
        ax.legend(handles=legend_handles)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)


def plot_persistence_diagram(
    intervals: list[dict[str, Any]],
    output_path: Path,
    show: bool,
) -> None:
    finite_intervals = [interval for interval in intervals if interval["death"] is not None]
    if not finite_intervals:
        return

    max_value = max(float(interval["death"]) for interval in finite_intervals)
    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:green", 3: "tab:red"}

    fig, ax = plt.subplots(figsize=(7, 7))
    for dimension in sorted({int(interval["dimension"]) for interval in finite_intervals}):
        xs = [
            float(interval["birth"])
            for interval in finite_intervals
            if int(interval["dimension"]) == dimension
        ]
        ys = [
            float(interval["death"])
            for interval in finite_intervals
            if int(interval["dimension"]) == dimension
        ]
        ax.scatter(
            xs,
            ys,
            s=18,
            alpha=0.75,
            color=colors.get(dimension, "tab:gray"),
            label=f"H{dimension}",
        )

    ax.plot([0.0, max_value], [0.0, max_value], color="black", linewidth=1, alpha=0.5)
    ax.set_title("Persistence Diagram")
    ax.set_xlabel("birth")
    ax.set_ylabel("death")
    ax.set_xlim(left=0.0, right=max_value * 1.05 if max_value > 0 else 1.0)
    ax.set_ylim(bottom=0.0, top=max_value * 1.05 if max_value > 0 else 1.0)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)


def plot_betti0_curve(
    intervals: list[dict[str, Any]],
    output_path: Path,
    show: bool,
) -> None:
    xs, ys = betti0_curve(intervals)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.step(xs, ys, where="post")
    ax.set_title("Betti 0 Curve")
    ax.set_xlabel("filtration value")
    ax.set_ylabel("number of connected components")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)


def summarize_intervals(intervals: list[dict[str, Any]], dimension: int) -> dict[str, Any]:
    dim_intervals = [interval for interval in intervals if interval["dimension"] == dimension]
    deaths = finite_deaths(dim_intervals, dimension)
    essential = sum(interval["death"] is None for interval in dim_intervals)

    summary: dict[str, Any] = {
        "intervals": len(dim_intervals),
        "finite_intervals": int(len(deaths)),
        "essential_intervals": int(essential),
    }

    if len(deaths) > 0:
        summary.update(
            {
                "min_finite_death": float(deaths.min()),
                "median_finite_death": float(np.median(deaths)),
                "max_finite_death": float(deaths.max()),
            }
        )

    return summary


def save_summary(
    output_path: Path,
    data_path: Path,
    points: np.ndarray,
    simplex_counts: dict[int, int],
    method: str,
    intervals: list[dict[str, Any]],
    status: str,
    max_homology_dim: int,
    threshold: float | None,
) -> dict[str, Any]:
    summary = {
        "data_path": str(data_path),
        "n_points": int(len(points)),
        "point_dimension": int(points.shape[1]),
        "max_homology_dim": int(max_homology_dim),
        "filtration_threshold": None if threshold is None else float(threshold),
        "truncated_filtration": threshold is not None,
        "method": method,
        "status": status,
        "simplex_counts": {
            str(dim): int(count) for dim, count in sorted(simplex_counts.items())
        },
    }

    for dim in range(max_homology_dim + 1):
        summary[f"h{dim}"] = summarize_intervals(intervals, dim)

    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute persistence from a point cloud stored in a text file."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to the point-cloud text file. Defaults to data.txt, then data1.txt.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for plots and CSV/JSON output.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional: use only the first N points.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Optional: keep only edges with distance <= threshold. "
            f"For default H0-H2 runs this defaults to {DEFAULT_HIGH_DIM_THRESHOLD}."
        ),
    )
    parser.add_argument(
        "--method",
        choices=("auto", "matrix", "union-find"),
        default="auto",
        help="H0 extraction method. auto uses explicit matrix reduction for small edge sets.",
    )
    parser.add_argument(
        "--explicit-matrix-limit",
        type=int,
        default=30_000,
        help="Max number of edge columns for explicit H0 matrix reduction in auto mode.",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        choices=(0, 1, 2, 3),
        default=2,
        help="Compute persistence up to H0, H1, H2, or H3.",
    )
    parser.add_argument(
        "--simplex-limit",
        type=int,
        default=500_000,
        help="Safety limit per simplex dimension. Raise this only if you expect a long run.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show plots interactively after saving them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data if args.data is not None else default_data_path()

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    points = load_points(data_path)
    if args.max_points is not None:
        points = points[: args.max_points]

    threshold = args.threshold
    if args.max_dim > 0 and threshold is None:
        threshold = DEFAULT_HIGH_DIM_THRESHOLD

    output_dir = args.out_dir or data_path.parent / "persistence_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(points)} points from {data_path}")
    if threshold is not None:
        print(f"Using filtration threshold {threshold}")

    if args.max_dim == 0:
        edge_rows, edge_cols, edge_distances = edge_filtration(points, threshold=threshold)
        print(f"Built edge filtration with {len(edge_rows)} edges")

        if args.method == "matrix":
            method = "matrix"
        elif args.method == "union-find":
            method = "union-find"
        elif len(edge_rows) <= args.explicit_matrix_limit:
            method = "matrix"
        else:
            method = "union-find"

        if method == "matrix":
            intervals, _, _ = h0_from_matrix_reduction(
                len(points),
                edge_rows,
                edge_cols,
                edge_distances,
            )
        else:
            intervals, _ = h0_from_union_find(
                len(points),
                edge_rows,
                edge_cols,
                edge_distances,
            )

        simplex_counts = {0: len(points), 1: len(edge_rows)}
        status = "computed"
    else:
        if args.method == "union-find":
            print("union-find is only an H0 shortcut; using matrix reduction for higher dimensions.")

        method = "matrix"
        try:
            intervals, simplices, _, _ = compute_vr_persistence(
            points,
            max_homology_dim=args.max_dim,
            threshold=threshold,
            simplex_limit=args.simplex_limit,
        )
        except ValueError as error:
            raise SystemExit(
                f"Could not compute H0..H{args.max_dim}: {error}\n"
                "Try a smaller --threshold, use --max-points, or raise --simplex-limit "
                "if you know the run is feasible."
            ) from error

        simplex_counts = {dim: len(simplex_list) for dim, simplex_list in simplices.items()}
        status = "computed"

        for dim in sorted(simplex_counts):
            print(f"Built {simplex_counts[dim]} simplices of dimension {dim}")

    intervals_csv = output_dir / "persistence_intervals.csv"
    betti_csv = output_dir / "betti0_curve.csv"
    summary_json = output_dir / "summary.json"
    barcode_png = output_dir / "barcode.png"
    diagram_png = output_dir / "persistence_diagram.png"
    betti_png = output_dir / "betti0_curve.png"

    write_intervals_csv(intervals, intervals_csv)
    write_betti0_curve(intervals, betti_csv)
    plot_barcode(intervals, barcode_png, show=args.show)
    plot_persistence_diagram(intervals, diagram_png, show=args.show)
    plot_betti0_curve(intervals, betti_png, show=args.show)

    summary = save_summary(
        summary_json,
        data_path,
        points,
        simplex_counts,
        method,
        intervals,
        status,
        args.max_dim,
        threshold,
    )

    print(json.dumps(summary, indent=2))
    print(f"Saved intervals to {intervals_csv}")
    print(f"Saved barcode to {barcode_png}")
    print(f"Saved persistence diagram to {diagram_png}")
    print(f"Saved Betti 0 curve to {betti_png}")


if __name__ == "__main__":
    main()
