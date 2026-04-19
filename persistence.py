import heapq
import numpy as np
import math
from pathlib import Path
from scipy.sparse import coo_matrix


def evklid(x, y):
    s = 0
    for a, b in zip(x, y):
        s += (a - b) ** 2
    return math.sqrt(s)


def neki(dimx, file_path):
    points = np.loadtxt(file_path)

    rows, cols = np.triu_indices(dimx, k=1)
    #rows[i], cols[i] je i-ti simplex, npr sx {a,b}, nato jih z argsort sortiramo po dist
    # rows je prva koordinata urejenih simplexov, cols pa druga
    #pri distances izracunamo razdalje med vsemi po tem vrstnem redu
    distances = np.linalg.norm(points[rows] - points[cols], axis=1)
    #dobimo razdalje med vsemi
    argsorted = np.argsort(distances)
    #argsorted[0] = prvi simplex
    print(argsorted)
    print(distances[argsorted])
    # rows[argsorted] so potem prva vozlisca v simpleksu, urejenih po razdalji,
    # torej po tem kdaj v filtraciji pridejo na vrsto
    return rows[argsorted], cols[argsorted], distances[argsorted]

def make_a_matrix(rows_sorted,cols_sorted, dimx):
    dimy=len(rows_sorted)
    # damo v coo zeros [1,1,1,1,1], rows_sorted[i], cols_sorted[i] je i-ti simplex, torej row[i], i = 1, col[i], i je -1 v boundry matrix
    cols_indices=np.arange(dimy)
    #simpleks 302,1573 ima najmanjso razdaljo
    # rows se zacne z nic, colls z 1, zato ima a1 eno vrstico manj, jo umetno dodamo z shape
    a1 = coo_matrix((np.ones(dimy),(rows_sorted, cols_indices)), shape=(dimx, dimy))
    print(a1)
    a2 = coo_matrix((np.ones(dimy),(cols_sorted,cols_indices)))
    print(a2)
    M= a1 - a2
    return M


def left_to_right_reduction(M, q, dimx, dimy):
    if q != 0:
        raise NotImplementedError("This reduction is currently implemented only for q=0.")

    tol = 1e-12
    # jo damo v csc format, torej lahko iteriramo po stolpcih
    M = M.tocsc().astype(float)
#[[5, 0, 8],
 #[0, 0, 9],
 #[7, 0, 0]]
#M.data    = [5, 7, 8, 9]
# data od zgoraj navzdol od leve proti desni 
#M.indices = [0, 2, 0, 1]
# indices je row position, torej data mamo v rowih 0,2
#M.indptr  = [0, 2, 2, 4]
# zacetek in konec vsakega stolpca
    pivot_columns = {}
    pivot_column_indices = {}
    column_pivots = np.full(dimy, -1, dtype=int)
    reduced_columns = {}

    for j in range(dimy):
        # In CSC format, indptr tells where column j starts and ends in indices/data.
        start = M.indptr[j]
        end = M.indptr[j + 1]
        
        
        
        
        
        # 
        column = {}

        for row, value in zip(M.indices[start:end], M.data[start:end]):
            if abs(value) > tol:
                column[int(row)] = float(value)

        while column:
            pivot = max(column)

            if pivot not in pivot_columns:
                pivot_columns[pivot] = column
                pivot_column_indices[pivot] = j
                column_pivots[j] = pivot
                reduced_columns[j] = column
                break

            previous_column = pivot_columns[pivot]
            factor = column[pivot] / previous_column[pivot]

            for row, value in previous_column.items():
                new_value = column.get(row, 0.0) - factor * value
                if abs(new_value) <= tol:
                    column.pop(row, None)
                else:
                    column[row] = new_value

    matrix_rows = []
    matrix_cols = []
    matrix_values = []

    for col, column in reduced_columns.items():
        for row, value in column.items():
            matrix_rows.append(row)
            matrix_cols.append(col)
            matrix_values.append(value)

    reduced = coo_matrix((matrix_values, (matrix_rows, matrix_cols)), shape=(dimx, dimy))
    return reduced, column_pivots, pivot_column_indices

def compose(i, j, N):
    if i == j:
        raise ValueError("Diagonal is not stored.")
    if i > j:
        i, j = j, i
    return N * i - i * (i + 1) // 2 + (j - i - 1)


def decompose(k, N):
    i = 0
    while k >= N - i - 1:
        k -= N - i - 1
        i += 1
    j = i + 1 + k
    return i, j


def decompose_many(indices, N):
    rows, cols = np.triu_indices(N, k=1)
    indices = np.asarray(indices)
    return rows[indices], cols[indices]


def load_points(file_path: Path) -> np.ndarray:
    points = np.loadtxt(file_path)

    if points.ndim == 1:
        points = points.reshape(1, -1)

    if points.shape[1] != 3:
        raise ValueError(f"Expected 3 columns per point, got {points.shape[1]}.")

    return points


def parse_numbers(raw: str) -> list[int | float]:
    values = []

    for part in raw.replace(",", " ").split():
        number = float(part)
        values.append(int(number) if number.is_integer() else number)

    return values


data_path = Path(__file__).with_name("data1.txt")
rows, cols, _ = neki(2500, data_path)
make_a_matrix(rows,cols,2500)
