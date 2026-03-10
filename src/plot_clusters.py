"""Plot connectivity clusters (before/after or before/during/after transition), each cluster distinct color."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml
import matplotlib.pyplot as plt
import networkx as nx
from simulation import metropolis_simulation, build_connectivity_matrix, build_connectivity_matrix_periodic
from lambda_utils import lambda_to_ranges
from phase_transition_analysis import estimate_lambda2_c_from_chi
from plot_style import apply_prl_style, apply_presentation_style, save_prl


def cluster_labels(adj):
    G = nx.from_numpy_array(adj)
    comps = list(nx.connected_components(G))
    labels = np.zeros(adj.shape[0], dtype=int)
    for cid, c in enumerate(comps):
        for n in c:
            labels[n] = cid
    return labels


def plot_clusters(x, y, adj, L, ax, title="", max_edges=5000):
    labels = cluster_labels(adj)
    n_c = len(set(labels))
    colors = [plt.cm.tab20(i % 20) for i in range(n_c)]
    node_colors = [colors[labels[i]] for i in range(len(labels))]
    ax.scatter(x, y, c=node_colors, s=2, alpha=0.8)
    n = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if adj[i, j] and n < max_edges:
                ax.plot([x[i], x[j]], [y[i], y[j]], "k-", alpha=0.3, lw=0.3)
                n += 1
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")
    ax.set_title(title)


def main(
    l1=None,
    l2_before=None,
    l2_during=None,
    l2_after=None,
    N=None,
    steps=None,
    L=None,
    seed=42,
    output_dir: Path | None = None,
    from_verify: bool = False,
    delta: float = 0.3,
):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text()) if (ROOT / "config.yaml").exists() else {}
    sim = cfg.get("simulation", {})
    cl = cfg.get("clusters", {})
    out_dir = output_dir or ROOT / "artifacts"
    L = L if L is not None else float(sim.get("L", 500))
    periodic = sim.get("periodic", True)

    if from_verify:
        from plot_pt import _load_and_merge_data
        l1_vals, l2_vals, N_vals, mean_gcc, binder, chi = _load_and_merge_data(out_dir)
        l1_vals = np.atleast_1d(l1_vals)
        l1 = float(l1) if l1 is not None else 0.3
        l1_idx = int(np.argmin(np.abs(l1_vals - l1)))
        l2_c = estimate_lambda2_c_from_chi(l2_vals, chi, l1_idx=l1_idx, N_idx=-1)
        l2_before = l2_c - delta
        l2_during = l2_c
        l2_after = l2_c + delta
        N = int(N_vals[-1])
        steps = steps if steps is not None else cl.get("steps", 80)
        print(f"From verify: λ₂,c={l2_c:.3f} (χ peak), l1={l1}, N={N}")
    else:
        l1 = l1 if l1 is not None else cl.get("l1", 0.3)
        l2_before = l2_before if l2_before is not None else cl.get("l2_before", 2.0)
        l2_after = l2_after if l2_after is not None else cl.get("l2_after", 2.8)
        l2_during = l2_during if l2_during is not None else (l2_before + l2_after) / 2
        N = N if N is not None else cl.get("N", 2000)
        steps = steps if steps is not None else cl.get("steps", 80)

    R_int, _ = lambda_to_ranges(l1, 1.0, N, L, 2)
    x, y = metropolis_simulation(N, L, R_int, steps, beta=1.0, seed=seed, periodic=periodic)
    xf, yf = x[-1], y[-1]

    l2_list = [l2_before, l2_during, l2_after]
    R_list = [l2 * R_int for l2 in l2_list]
    if periodic:
        pos = np.column_stack([xf, yf])
        adj_list = [build_connectivity_matrix_periodic(pos, R, L) for R in R_list]
    else:
        adj_list = [build_connectivity_matrix(xf, yf, R) for R in R_list]

    titles = ["Before (subcritical)", "During (critical)", "After (supercritical)"]
    for i, (l2v, t) in enumerate(zip(l2_list, titles)):
        titles[i] = f"{t} λ₂={l2v:.2f}"

    apply_presentation_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, adj, title in zip(axes, adj_list, titles):
        plot_clusters(xf, yf, adj, L, ax, title=title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle(f"Clusters: λ₁={l1}, N={N} (Metropolis)")
    plt.tight_layout()
    out = out_dir / f"clusters_l1{l1}_before{l2_before:.2f}_during{l2_during:.2f}_after{l2_after:.2f}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_prl(fig, out, dpi=600)
    plt.close()
    print(f"Saved {out}")
