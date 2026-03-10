"""Plot GCC vs lambda2, Binder, susceptibility, FSS. Saves pt_results.png."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt
from plot_style import apply_presentation_style, save_prl


def _load_and_merge_data(base: Path):
    """Load from base/verification_results.npz and all base/runs/*/, merge along N."""
    datasets = []
    primary = base / "verification_results.npz"
    if primary.exists():
        datasets.append((str(primary), np.load(primary, allow_pickle=True)))
    runs_dir = base / "runs"
    if runs_dir.exists():
        for d in sorted(runs_dir.iterdir()):
            if d.is_dir():
                f = d / "verification_results.npz"
                if f.exists():
                    datasets.append((str(f), np.load(f, allow_pickle=True)))
    if not datasets:
        raise FileNotFoundError(f"No verification_results.npz in {base} or {base}/runs/*/")
    # Merge: use first as base, add N from others when l1, l2 match
    l1 = np.atleast_1d(datasets[0][1]["lambda1_vals"])
    l2 = datasets[0][1]["lambda2_vals"]
    N_all = np.sort(np.unique(np.concatenate([np.atleast_1d(d[1]["N_vals"]) for d in datasets])))
    n1, n2, nN = len(l1), len(l2), len(N_all)
    mean_gcc = np.full((n1, n2, nN), np.nan)
    binder = np.full((n1, n2, nN), np.nan)
    chi = np.full((n1, n2, nN), np.nan)
    for _, d in datasets:
        l1_d = np.atleast_1d(d["lambda1_vals"])
        l2_d = d["lambda2_vals"]
        N_d = np.atleast_1d(d["N_vals"])
        if not (np.allclose(l1_d, l1) and np.allclose(l2_d, l2)):
            continue
        for j, Nv in enumerate(N_d):
            j_merged = np.where(N_all == Nv)[0][0]
            mean_gcc[:, :, j_merged] = d["mean_gcc"][:, :, j]
            binder[:, :, j_merged] = d["binder_cumulant"][:, :, j]
            chi[:, :, j_merged] = d["susceptibility"][:, :, j]
    return l1, l2, N_all, mean_gcc, binder, chi


def main(dpi: int = 600, output_dir: Path | None = None):
    out = output_dir or ROOT / "artifacts"
    l1, l2, N, mean_gcc, binder, chi = _load_and_merge_data(out)

    apply_presentation_style()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    m = mean_gcc  # order parameter: GCC fraction m = GCC/N
    for i, l1v in enumerate(l1):
        for j, Nv in enumerate(N):
            axes[0, 0].plot(l2, m[i, :, j], "o-", label=f"l1={l1v}, N={int(Nv)}")
            axes[0, 1].plot(l2, binder[i, :, j], "o-", label=f"l1={l1v}, N={int(Nv)}")
            axes[1, 0].plot(l2, chi[i, :, j], "o-", label=f"l1={l1v}, N={int(Nv)}")
    axes[0, 0].set_xlabel("lambda2"); axes[0, 0].set_ylabel("m (GCC fraction)"); axes[0, 0].set_title("GCC fraction vs lambda2 (PT search)")
    axes[0, 1].set_xlabel("lambda2"); axes[0, 1].set_ylabel("U"); axes[0, 1].set_title("Binder cumulant"); axes[0, 1].axhline(2/3, color="gray", ls="--")
    axes[1, 0].set_xlabel("lambda2"); axes[1, 0].set_ylabel("χ"); axes[1, 0].set_title("Susceptibility")
    for ax in axes.flat[:3]:
        ax.legend(fontsize=14)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fss = out / f"fss_collapse_l1{l1[0]}.npz"
    if not fss.exists() and (out / "runs").exists():
        for d in sorted((out / "runs").iterdir()):
            if d.is_dir() and (d / fss.name).exists():
                fss = d / fss.name
                break
    if fss.exists():
        d = np.load(fss)
        axes[1, 1].scatter(d["x_scaled"], d["y_scaled"], alpha=0.5, s=10)
    axes[1, 1].set_xlabel("(λ2-λ2_c) N^{1/ν}"); axes[1, 1].set_ylabel("m N^{β/ν}"); axes[1, 1].set_title("FSS collapse")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    for p in [out / "verification_plots.png", out / "pt_results.png"]:
        save_prl(fig, p, dpi=dpi)
    plt.close()

    from phase_transition_analysis import estimate_lambda2_c_per_l1
    lambda2_c = estimate_lambda2_c_per_l1(l2, chi, N_idx=-1)
    np.savez(out / "critical_points.npz", lambda1_vals=l1, lambda2_c=lambda2_c)
    np.savez(
        out / "critical_exponent_data.npz",
        lambda1_vals=l1,
        lambda2_vals=l2,
        N_vals=N,
        m=m,
        binder_cumulant=binder,
        susceptibility=chi,
        lambda2_c=lambda2_c,
    )
    np.savez(out / "verification_results.npz",
            lambda1_vals=l1, lambda2_vals=l2, N_vals=N,
            mean_gcc=mean_gcc, binder_cumulant=binder, susceptibility=chi)
    print(f"Saved pt_results.png, verification_plots.png ({dpi} dpi) to {out}")
    print(f"  Merged N: {list(N)}")
    print(f"  λ₂,c (χ peak) per λ₁: {dict(zip(l1, np.round(lambda2_c, 3)))}")
    print(f"  critical_exponent_data.npz: m, binder, χ, λ₂,c for exponent fitting")
