#!/usr/bin/env python3
"""
Generate network cluster visualizations at before/during/after the percolation transition.
Runs a short Metropolis simulation at N=2000, then builds connectivity graphs at three
lambda2 values around lambda2_c for each lambda1.

Outputs saved to critical_exponents_analysis/ (no existing files modified).
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
from simulation import (
    metropolis_simulation,
    build_connectivity_matrix_periodic,
    periodic_dist_sq,
    sort_to_cells_1d,
    partition_cells_to_consider,
)
from lambda_utils import lambda_to_ranges
from plot_style import apply_presentation_style, save_prl

OUT = Path(__file__).resolve().parent

# Critical points from our analysis
CRITICAL_POINTS = {
    0.2: 2.3656,
    0.3: 1.7911,
}

N = 2000
L = 500.0
STEPS = 30  # Enough for equilibration; pure Python MC is slow
SEED = 42
DELTA = 0.4  # offset from lambda2_c for before/after


def build_adjacency_cells(x, y, R_conn, L):
    """Build adjacency using cell-based search (fast for large N)."""
    N_pts = len(x)
    cell_size = max(R_conn, 1e-10)
    num_x = max(1, int(L // cell_size))
    num_y = max(1, int(L // cell_size))
    xcell = L / num_x
    ycell = L / num_y

    cells = sort_to_cells_1d(x, y, 0.0, 0.0, num_x, num_y, xcell, ycell, N_pts, periodic=True)
    R_sq = R_conn * R_conn

    G = nx.Graph()
    G.add_nodes_from(range(N_pts))

    for w in range(N_pts):
        xc = int(x[w] // xcell) % num_x
        yc = int(y[w] // ycell) % num_y
        xr, yr = partition_cells_to_consider(xc, yc, num_x, num_y, is_periodic=True)
        for cx in xr:
            for cy in yr:
                for w2 in cells[cx, cy]:
                    if w >= w2:
                        continue
                    r_sq = periodic_dist_sq(x[w], y[w], x[w2], y[w2], L)
                    if r_sq <= R_sq:
                        G.add_edge(w, w2)
    return G


def get_cluster_colors(G, N_pts):
    """Assign colors to nodes based on connected components. GCC gets a distinct color."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    labels = np.zeros(N_pts, dtype=int)
    sizes = np.zeros(N_pts, dtype=int)
    for cid, comp in enumerate(comps):
        for n in comp:
            labels[n] = cid
            sizes[n] = len(comp)

    # Color scheme: GCC in bold red/orange, others in varied colors
    gcc_size = len(comps[0]) if comps else 0
    n_clusters = len(comps)

    # Use a qualitative colormap for small clusters
    base_colors = plt.cm.Set3(np.linspace(0, 1, min(n_clusters, 12)))
    # Singletons and tiny clusters in light gray
    node_colors = np.zeros((N_pts, 4))
    node_sizes = np.zeros(N_pts)

    for i in range(N_pts):
        cid = labels[i]
        sz = sizes[i]
        if cid == 0:
            # GCC: bold color
            node_colors[i] = [0.84, 0.15, 0.16, 0.9]  # red
            node_sizes[i] = 8
        elif sz >= 5:
            node_colors[i] = base_colors[(cid - 1) % len(base_colors)]
            node_colors[i, 3] = 0.85
            node_sizes[i] = 5
        else:
            node_colors[i] = [0.6, 0.6, 0.6, 0.5]  # gray for tiny clusters
            node_sizes[i] = 2

    return node_colors, node_sizes, gcc_size, n_clusters


def draw_network(ax, x, y, G, L, title, max_edges=8000):
    """Draw the network with colored clusters."""
    N_pts = len(x)
    node_colors, node_sizes, gcc_size, n_clusters = get_cluster_colors(G, N_pts)

    # Draw edges first (only a subset for visual clarity)
    edges = list(G.edges())
    if len(edges) > max_edges:
        idx = np.random.choice(len(edges), max_edges, replace=False)
        edges = [edges[i] for i in idx]

    for i, j in edges:
        # Handle periodic wrapping: only draw if not wrapping
        dx = abs(x[i] - x[j])
        dy = abs(y[i] - y[j])
        if dx < L / 2 and dy < L / 2:
            ax.plot([x[i], x[j]], [y[i], y[j]], color="gray", alpha=0.08, lw=0.3, zorder=1)

    # Draw nodes
    ax.scatter(x, y, c=node_colors, s=node_sizes, zorder=2, edgecolors="none")

    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=20, fontweight="bold")

    # Stats text
    m = gcc_size / N_pts
    stats = f"GCC = {gcc_size} ({m:.1%})\n#clusters = {n_clusters}"
    ax.text(0.02, 0.98, stats, transform=ax.transAxes, fontsize=12,
            va="top", ha="left", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))


def generate_for_l1(l1, l2_c):
    """Generate before/during/after cluster visualization for one lambda1 value."""
    print(f"\n--- lambda1 = {l1}, lambda2_c = {l2_c:.4f} ---")

    R_int, _ = lambda_to_ranges(l1, 1.0, N, L, 2)
    print(f"  R_int = {R_int:.3f}")

    l2_before = l2_c - DELTA
    l2_during = l2_c
    l2_after = l2_c + DELTA

    print(f"  lambda2: before={l2_before:.3f}, during={l2_during:.3f}, after={l2_after:.3f}")
    print(f"  R_conn:  before={l2_before*R_int:.2f}, during={l2_during*R_int:.2f}, after={l2_after*R_int:.2f}")

    # Run simulation
    print(f"  Running Metropolis MC: N={N}, L={L}, steps={STEPS} ...")
    x, y = metropolis_simulation(N, L, R_int, STEPS, beta=1.0, seed=SEED, periodic=True)
    xf, yf = x[-1], y[-1]
    print(f"  Simulation complete.")

    # Build graphs at three lambda2 values
    l2_list = [l2_before, l2_during, l2_after]
    phase_labels = ["Subcritical", "Critical", "Supercritical"]
    graphs = []
    for l2v, label in zip(l2_list, phase_labels):
        R_conn = l2v * R_int
        G = build_adjacency_cells(xf, yf, R_conn, L)
        gcc = max(len(c) for c in nx.connected_components(G))
        n_edges = G.number_of_edges()
        print(f"  {label:14s} (l2={l2v:.3f}): GCC={gcc}/{N} ({gcc/N:.1%}), edges={n_edges}")
        graphs.append(G)

    # Plot
    apply_presentation_style()
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))

    titles = [
        f"Subcritical\n$\\lambda_2$ = {l2_before:.3f}",
        f"Critical\n$\\lambda_2$ = {l2_during:.3f} $\\approx \\lambda_{{2,c}}$",
        f"Supercritical\n$\\lambda_2$ = {l2_after:.3f}",
    ]

    for ax, G, title in zip(axes, graphs, titles):
        draw_network(ax, xf, yf, G, L, title)
        ax.set_xlabel("$x$", fontsize=14)
        ax.set_ylabel("$y$", fontsize=14)
        ax.tick_params(labelsize=10)

    fig.suptitle(
        f"Network Clusters: $\\lambda_1$ = {l1}, N = {N}\n"
        f"$\\lambda_{{2,c}}$ = {l2_c:.3f}  |  GCC shown in red",
        fontsize=22, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    fname = OUT / f"network_clusters_l1_{l1}.png"
    save_prl(fig, fname, dpi=300)
    plt.close()
    print(f"  Saved: {fname}")


def main():
    for l1, l2_c in CRITICAL_POINTS.items():
        generate_for_l1(l1, l2_c)
    print("\nDone. All cluster visualizations saved to:", OUT)


if __name__ == "__main__":
    main()
