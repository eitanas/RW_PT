"""
Metropolis Monte Carlo for random walkers with repulsive pair potential.
Periodic boundary conditions (torus) to eliminate surface bias.
Connectivity (for GCC) is geometric: links when d <= R_conn.
"""

import time
import numpy as np
import networkx as nx
from typing import Optional, Tuple


# --- Periodic distance (minimum image) ---

def periodic_dist_sq(x1: float, y1: float, x2: float, y2: float, L: float) -> float:
    """Squared minimum-image distance on torus [0,L)^2."""
    dx = x1 - x2
    dy = y1 - y2
    dx = dx - L * np.round(dx / L)
    dy = dy - L * np.round(dy / L)
    return dx * dx + dy * dy


# --- Energy (original: shell-end-linear) ---

def pair_energy(r_sq: float, R_int_sq: float, energy_constant: float) -> float:
    """E = E0 * (2 - r^2/R_int^2) for r < R_int, else 0. Repulsive."""
    if r_sq >= R_int_sq:
        return 0.0
    return energy_constant * (2.0 - r_sq / R_int_sq)


def calc_walker_energy(
    x: np.ndarray, y: np.ndarray, time: int, walker: int,
    walkers_in_cells: np.ndarray, R_int: float,
    xrange, yrange, energy_constant: float,
    xmin: float, ymin: float, xcell_size: float, ycell_size: float,
    num_x_cells: int, num_y_cells: int,
    L: float | None = None,
) -> float:
    """Total energy of walker due to neighbors in adjacent cells. L: periodic if set."""
    energy = 0.0
    R_int_sq = R_int * R_int
    xi, yi = x[time, walker], y[time, walker]
    for cx in xrange:
        for cy in yrange:
            for w2 in walkers_in_cells[cx, cy]:
                if w2 == walker:
                    continue
                if L is not None:
                    r_sq = periodic_dist_sq(xi, yi, x[time, w2], y[time, w2], L)
                else:
                    dx, dy = xi - x[time, w2], yi - y[time, w2]
                    r_sq = dx * dx + dy * dy
                energy += pair_energy(r_sq, R_int_sq, energy_constant)
    return energy


def calc_walker_energy_cells(
    x_1d: np.ndarray, y_1d: np.ndarray, walker: int,
    walkers_in_cells: np.ndarray, R_int: float,
    xrange, yrange, energy_constant: float,
    L: float | None = None,
) -> float:
    """Energy of walker from cell-based neighbor list. L: periodic if set."""
    energy = 0.0
    R_int_sq = R_int * R_int
    xi, yi = x_1d[walker], y_1d[walker]
    for cx in xrange:
        for cy in yrange:
            for w2 in walkers_in_cells[cx, cy]:
                if w2 == walker:
                    continue
                if L is not None:
                    r_sq = periodic_dist_sq(xi, yi, x_1d[w2], y_1d[w2], L)
                else:
                    dx, dy = xi - x_1d[w2], yi - y_1d[w2]
                    r_sq = dx * dx + dy * dy
                energy += pair_energy(r_sq, R_int_sq, energy_constant)
    return energy


def partition_cells_to_consider(
    x_cell: int, y_cell: int, num_x_cells: int, num_y_cells: int, is_periodic: bool = False
) -> Tuple[range, range]:
    """Adjacent cells for neighbor search (3x3). Hard walls: stop at boundaries."""
    if is_periodic:
        xr = [(x_cell - 1) % num_x_cells, x_cell, (x_cell + 1) % num_x_cells]
        yr = [(y_cell - 1) % num_y_cells, y_cell, (y_cell + 1) % num_y_cells]
        return xr, yr
    xr = range(max(0, x_cell - 1), min(num_x_cells, x_cell + 2))
    yr = range(max(0, y_cell - 1), min(num_y_cells, y_cell + 2))
    return xr, yr


def _copy_cells(cells: np.ndarray) -> np.ndarray:
    """Deep copy of cell array (each element is a list)."""
    out = np.empty_like(cells)
    for i in range(cells.shape[0]):
        for j in range(cells.shape[1]):
            out[i, j] = list(cells[i, j])
    return out


def sort_to_cells(
    x: np.ndarray, y: np.ndarray, time: int,
    xmin: float, ymin: float, num_x_cells: int, num_y_cells: int,
    xcell_size: float, ycell_size: float, num_walks: int,
    periodic: bool = True,
) -> np.ndarray:
    """Assign each walker to a cell. periodic: wrap indices with modulo."""
    cells = np.empty((num_x_cells, num_y_cells), dtype=object)
    for i in range(num_x_cells):
        for j in range(num_y_cells):
            cells[i, j] = []
    for w in range(num_walks):
        xc = int((x[time, w] - xmin) // xcell_size)
        yc = int((y[time, w] - ymin) // ycell_size)
        if periodic:
            xc, yc = xc % num_x_cells, yc % num_y_cells
        else:
            xc, yc = max(0, min(xc, num_x_cells - 1)), max(0, min(yc, num_y_cells - 1))
        cells[xc, yc].append(w)
    return cells


def sort_to_cells_1d(
    x: np.ndarray, y: np.ndarray,
    xmin: float, ymin: float, num_x_cells: int, num_y_cells: int,
    xcell_size: float, ycell_size: float, N: int,
    periodic: bool = True,
) -> np.ndarray:
    """Assign each walker to a cell. periodic: wrap indices with modulo."""
    cells = np.empty((num_x_cells, num_y_cells), dtype=object)
    for i in range(num_x_cells):
        for j in range(num_y_cells):
            cells[i, j] = []
    for w in range(N):
        xc = int((x[w] - xmin) // xcell_size)
        yc = int((y[w] - ymin) // ycell_size)
        if periodic:
            xc, yc = xc % num_x_cells, yc % num_y_cells
        else:
            xc, yc = max(0, min(xc, num_x_cells - 1)), max(0, min(yc, num_y_cells - 1))
        cells[xc, yc].append(w)
    return cells


# --- Connectivity (for GCC) ---

def euclidean_distance_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances (no periodic)."""
    N = x.shape[0]
    pos = np.column_stack([x, y])
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=2))


def build_connectivity_matrix(x: np.ndarray, y: np.ndarray, R_conn: float) -> np.ndarray:
    """1 if d(i,j) <= R_conn, 0 otherwise. Uses Euclidean distance (hard walls). O(N^2)."""
    d = euclidean_distance_matrix(x, y)
    return (d <= R_conn).astype(np.int32)


def largest_component_size_cells(
    x: np.ndarray, y: np.ndarray, R_conn: float,
    xmin: float, ymin: float, xmax: float, ymax: float,
    L: float | None = None,
) -> int:
    """GCC using cell-based neighbor search. L: periodic if set (min-image distance)."""
    N = len(x)
    if N == 0:
        return 0
    Lx, Ly = xmax - xmin, ymax - ymin
    cell_size = max(R_conn, 1e-10)
    num_x_cells = max(1, int(Lx // cell_size))
    num_y_cells = max(1, int(Ly // cell_size))
    xcell_size = Lx / num_x_cells
    ycell_size = Ly / num_y_cells
    periodic = L is not None
    cells = sort_to_cells_1d(x, y, xmin, ymin, num_x_cells, num_y_cells, xcell_size, ycell_size, N, periodic=periodic)
    R_sq = R_conn * R_conn
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for walker in range(N):
        xc = int((x[walker] - xmin) // xcell_size)
        yc = int((y[walker] - ymin) // ycell_size)
        if periodic:
            xc, yc = xc % num_x_cells, yc % num_y_cells
        else:
            xc, yc = max(0, min(xc, num_x_cells - 1)), max(0, min(yc, num_y_cells - 1))
        xr, yr = partition_cells_to_consider(xc, yc, num_x_cells, num_y_cells, is_periodic=periodic)
        for cx in xr:
            for cy in yr:
                for w2 in cells[cx, cy]:
                    if walker >= w2:
                        continue
                    if L is not None:
                        r_sq = periodic_dist_sq(x[walker], y[walker], x[w2], y[w2], L)
                    else:
                        dx, dy = x[walker] - x[w2], y[walker] - y[w2]
                        r_sq = dx * dx + dy * dy
                    if r_sq <= R_sq:
                        G.add_edge(walker, w2)
    comps = list(nx.connected_components(G))
    return max(len(c) for c in comps) if comps else 0


def periodic_distance(pos: np.ndarray, L: float) -> np.ndarray:
    """Pairwise periodic (minimum image) distances. For periodic BC variant."""
    N, D = pos.shape
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    diff = diff - L * np.round(diff / L)
    return np.sqrt(np.sum(diff**2, axis=2))


def build_connectivity_matrix_periodic(pos: np.ndarray, R_conn: float, L: float) -> np.ndarray:
    """1 if d(i,j) <= R_conn with periodic BC."""
    d = periodic_distance(pos, L)
    return (d <= R_conn).astype(np.int32)


def largest_component_size(adj: np.ndarray) -> int:
    """Size of largest connected component."""
    G = nx.from_numpy_array(adj)
    comps = list(nx.connected_components(G))
    return max(len(c) for c in comps) if comps else 0


# --- Metropolis dynamics ---

def metropolis_simulation(
    N: int, L: float, R_int: float,
    num_steps: int, beta: float = 1.0,
    step_probability: float = np.exp(-15),
    seed: Optional[int] = None,
    periodic: bool = True,
    quiet: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Metropolis MC: lattice steps ±1, periodic BC (torus), repulsive pair potential.
    Returns x, y of shape (num_steps+1, N).
    """
    t0 = time.perf_counter()
    if seed is not None:
        np.random.seed(seed)
    energy_constant = -np.log(step_probability) / beta

    xmin, ymin = 0.0, 0.0
    xmax, ymax = L, L
    num_x_cells = max(1, int((xmax - xmin) // R_int))
    num_y_cells = max(1, int((ymax - ymin) // R_int))
    xcell_size = (xmax - xmin) / num_x_cells
    ycell_size = (ymax - ymin) / num_y_cells

    x = np.zeros((num_steps + 1, N), dtype=np.float64)
    y = np.zeros((num_steps + 1, N), dtype=np.float64)
    x[0, :] = np.random.uniform(xmin, xmax, N)
    y[0, :] = np.random.uniform(ymin, ymax, N)
    L_eff = L if periodic else None

    for t in range(1, num_steps + 1):
        x[t, :] = x[t - 1, :]
        y[t, :] = y[t - 1, :]
        x_steps = np.random.randint(-1, 2, N)
        y_steps = np.random.randint(-1, 2, N)

        walkers_in_cells = sort_to_cells(
            x, y, t - 1, xmin, ymin, num_x_cells, num_y_cells,
            xcell_size, ycell_size, N, periodic=periodic,
        )

        for w in range(N):
            trial_x = x[t - 1, w] + x_steps[w]
            trial_y = y[t - 1, w] + y_steps[w]
            if periodic:
                trial_x, trial_y = trial_x % L, trial_y % L
            else:
                trial_x = np.clip(trial_x, xmin, xmax)
                trial_y = np.clip(trial_y, ymin, ymax)

            xc_old = int((x[t - 1, w] - xmin) // xcell_size)
            yc_old = int((y[t - 1, w] - ymin) // ycell_size)
            if periodic:
                xc_old, yc_old = xc_old % num_x_cells, yc_old % num_y_cells
            else:
                xc_old = max(0, min(xc_old, num_x_cells - 1))
                yc_old = max(0, min(yc_old, num_y_cells - 1))
            xr, yr = partition_cells_to_consider(xc_old, yc_old, num_x_cells, num_y_cells, is_periodic=periodic)

            oldE = calc_walker_energy(
                x, y, t - 1, w, walkers_in_cells, R_int,
                xr, yr, energy_constant,
                xmin, ymin, xcell_size, ycell_size, num_x_cells, num_y_cells,
                L=L_eff,
            )
            # Trial config: cell-based newE. Build cells_trial by moving w to trial cell.
            x_trial = x[t - 1, :].copy()
            y_trial = y[t - 1, :].copy()
            x_trial[w] = trial_x
            y_trial[w] = trial_y
            xc_new = int((trial_x - xmin) // xcell_size)
            yc_new = int((trial_y - ymin) // ycell_size)
            if periodic:
                xc_new, yc_new = xc_new % num_x_cells, yc_new % num_y_cells
            else:
                xc_new = max(0, min(xc_new, num_x_cells - 1))
                yc_new = max(0, min(yc_new, num_y_cells - 1))
            cells_trial = _copy_cells(walkers_in_cells)
            cells_trial[xc_old, yc_old].remove(w)
            cells_trial[xc_new, yc_new].append(w)
            xr_new, yr_new = partition_cells_to_consider(xc_new, yc_new, num_x_cells, num_y_cells, is_periodic=periodic)
            newE = calc_walker_energy_cells(x_trial, y_trial, w, cells_trial, R_int, xr_new, yr_new, energy_constant, L=L_eff)
            DeltaE = newE - oldE
            if DeltaE <= 0 or np.random.rand() <= np.exp(-beta * DeltaE):
                x[t, w] = trial_x
                y[t, w] = trial_y

    elapsed = time.perf_counter() - t0
    if not quiet:
        print(f"  Metropolis: N={N}, steps={num_steps}, time={elapsed:.1f}s")
    return x, y


def gcc_from_trajectory(
    x: np.ndarray, y: np.ndarray, R_conn: float,
    L: float,
    use_every_n: int = 1,
    periodic: bool = True,
) -> np.ndarray:
    """Compute GCC at each time step from trajectory (x, y). Uses cell-based search."""
    n_steps = x.shape[0]
    gcc = np.zeros(n_steps, dtype=np.int32)
    xmin, ymin, xmax, ymax = 0.0, 0.0, L, L
    L_per = L if periodic else None
    for i in range(0, n_steps, use_every_n):
        gcc[i] = largest_component_size_cells(x[i], y[i], R_conn, xmin, ymin, xmax, ymax, L=L_per)
    if use_every_n > 1:
        for i in range(n_steps):
            if i % use_every_n != 0:
                j = (i // use_every_n) * use_every_n
                gcc[i] = gcc[j]
    return gcc


def run_simulation(
    N: int, D: int, L: float,
    R_int: float, R_conn: float,
    num_steps: int, num_realizations: int = 1,
    beta: float = 1.0,
    seed: Optional[int] = None,
    use_every_n: int = 1,
    periodic: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run Metropolis dynamics; compute GCC at each step with connectivity range R_conn.
    Returns gcc (num_realizations, num_steps), pos_final (num_realizations, N, 2).
    """
    gcc = np.zeros((num_realizations, num_steps + 1), dtype=np.int32)
    pos_final = np.zeros((num_realizations, N, 2))

    for r in range(num_realizations):
        s = seed if seed is None else seed + r * 100000
        x, y = metropolis_simulation(N, L, R_int, num_steps, beta=beta, seed=s, periodic=periodic)
        gc = gcc_from_trajectory(x, y, R_conn, L, use_every_n=use_every_n, periodic=periodic)
        gcc[r, :] = gc[: num_steps + 1]
        pos_final[r, :, 0] = x[-1]
        pos_final[r, :, 1] = y[-1]

    return gcc, pos_final
