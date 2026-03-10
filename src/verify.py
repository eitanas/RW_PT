"""Parameter sweep: fix lambda1, sweep lambda2. Metropolis dynamics. Output to artifacts/."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml
from simulation import metropolis_simulation, gcc_from_trajectory
from lambda_utils import lambda_to_ranges
from phase_transition_analysis import binder_cumulant, susceptibility, finite_size_scaling_collapse, exponential_autocorrelation_time, thin_and_equilibrate


def load_config(p: Path) -> dict:
    with open(p) as f:
        return yaml.safe_load(f)


def _get_lambda2_vals(cfg: dict, mode: str) -> np.ndarray:
    """Get lambda2 values from config. mode: quick, fast, or full."""
    section = cfg.get("quick", {}) if mode == "quick" else (cfg.get("fast", {}) if mode == "fast" else cfg.get("verification", {}))
    if "lambda2_vals" in section:
        return np.array(section["lambda2_vals"])
    lo = section.get("lambda2_min", 1.5)
    hi = section.get("lambda2_max", 3.5)
    n = section.get("lambda2_count", 21)
    return np.linspace(lo, hi, int(n))


def _run_sweep(N_vals, steps, realizations, l1_vals, l2_vals, beta_vals, L, D, out: Path, l2_c_estimate, nu, beta_exp, periodic: bool, equil_discard: int, thin_by: int):
    """Core sweep logic. Returns mean_gcc, U, chi."""
    n1, n2, nN, nB = len(l1_vals), len(l2_vals), len(N_vals), len(beta_vals)
    gcc = np.zeros((n1, n2, nN, nB, realizations, steps + 1), dtype=np.float32)

    total_runs = n1 * nN * nB * realizations
    run_idx = [0]  # mutable for closure
    status_file = out / "verify_status.txt"

    def _log_progress(i_l1, i_N, i_beta, r):
        run_idx[0] += 1
        n = run_idx[0]
        pct = 100 * n / total_runs
        elapsed = time.perf_counter() - _log_progress.t0
        eta = (elapsed / n) * (total_runs - n) if n > 0 else 0
        msg = f"[{n}/{total_runs}] {pct:.1f}% | l1={l1_vals[i_l1]} N={N_vals[i_N]} beta={beta_vals[i_beta]} r={r+1}/{realizations} | elapsed {elapsed:.0f}s | ETA {eta:.0f}s"
        print(f"  {msg}", flush=True)
        try:
            status_file.write_text(msg + f"\nstarted: {_log_progress.start_iso}\n")
        except OSError:
            pass

    _log_progress.t0 = time.perf_counter()
    _log_progress.start_iso = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

    print(f"Running Metropolis: lambda1={l1_vals}, lambda2=[{l2_vals[0]:.2f}..{l2_vals[-1]:.2f}] ({len(l2_vals)} pts), N={N_vals}, beta={beta_vals}, periodic={periodic}")
    print(f"  Total runs: {total_runs} | status file: {status_file}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    try:
        status_file.write_text(f"verify: starting... {total_runs} runs\nstarted: {_log_progress.start_iso}\n")
    except OSError:
        pass
    for i, l1 in enumerate(l1_vals):
        for j, N in enumerate(N_vals):
            for b, beta in enumerate(beta_vals):
                R_int, _ = lambda_to_ranges(l1, 1.0, N, L, D)
                for r in range(realizations):
                    run_num = run_idx[0] + 1
                    msg_start = f"  Starting run {run_num}/{total_runs}: l1={l1} N={N} beta={beta} r={r+1}/{realizations}"
                    print(msg_start, flush=True)
                    try:
                        status_file.write_text(f"{msg_start}\nstarted: {_log_progress.start_iso}\n")
                    except OSError:
                        pass
                    seed = 42 + i * 10000 + j * 100 + b * 10 + r
                    x, y = metropolis_simulation(N, L, R_int, steps, beta=beta, seed=seed, periodic=periodic, quiet=True)
                    for k, l2 in enumerate(l2_vals):
                        R_conn = l2 * R_int
                        gc = gcc_from_trajectory(x, y, R_conn, L, use_every_n=1, periodic=periodic)
                        gcc[i, k, j, b, r, :] = gc[: steps + 1]
                    _log_progress(i, j, b, r)

    gcc_used = gcc[:, :, :, :, :, 1:]
    if equil_discard > 0 or thin_by > 1:
        gcc_used = gcc_used[..., equil_discard:]
        gcc_used = gcc_used[..., :: thin_by]
        print(f"  Autocorrelation: equil_discard={equil_discard}, thin_by={thin_by} -> {gcc_used.shape[-1]} samples")
    mean_gcc = np.zeros((n1, n2, nN))
    U = np.zeros((n1, n2, nN))
    chi = np.zeros((n1, n2, nN))
    for i in range(n1):
        for k in range(n2):
            for j in range(nN):
                n_steps = gcc_used.shape[-1]
                m = gcc_used[i, k, j].reshape(-1, n_steps) / N_vals[j]
                mean_gcc[i, k, j] = np.mean(m)
                U[i, k, j] = float(binder_cumulant(m, axis=(0, 1)))
                chi[i, k, j] = float(susceptibility(m, N_vals[j], axis=(0, 1)))

    out.mkdir(parents=True, exist_ok=True)
    try:
        (out / "verify_status.txt").write_text("verify: completed successfully\n")
    except OSError:
        pass

    np.savez(out / "verification_results.npz",
             lambda1_vals=np.array(l1_vals), lambda2_vals=np.array(l2_vals), N_vals=np.array(N_vals),
             mean_gcc=mean_gcc, binder_cumulant=U, susceptibility=chi, scan_mode="lambda")
    np.save(out / "gcc_raw_verification.npy", gcc)

    if nN >= 2:
        for i, l1 in enumerate(l1_vals):
            x, y = finite_size_scaling_collapse(np.array(l2_vals), mean_gcc[i], np.array(N_vals), l2_c_estimate, nu, beta_exp)
            np.savez(out / f"fss_collapse_l1{l1}.npz", x_scaled=x, y_scaled=y)

    return mean_gcc, U, chi


def main(quick: bool = False, fast: bool = False, output_dir: Path | None = None):
    cfg = load_config(ROOT / "config.yaml")
    sim = cfg.get("simulation", {})
    ver = cfg.get("verification", {})
    qk = cfg.get("quick", {})
    fast_cfg = cfg.get("fast", {})

    if quick:
        mode = "quick"
        N_vals = qk.get("system_sizes", [1000, 2000])
        steps = qk.get("num_steps", 100)
        realizations = qk.get("num_realizations", 3)
        l1_vals = qk.get("lambda1_vals", [0.2, 0.3])
        beta_vals = qk.get("beta_vals", [1.0])
    elif fast:
        mode = "fast"
        N_vals = fast_cfg.get("system_sizes", [2000, 4000, 10000])
        steps = fast_cfg.get("num_steps", 80)
        realizations = fast_cfg.get("num_realizations", 2)
        l1_vals = fast_cfg.get("lambda1_vals", [0.2, 0.3])
        beta_vals = fast_cfg.get("beta_vals", [1.0])
    else:
        mode = "full"
        N_vals = ver.get("system_sizes", [5000, 10000, 20000])
        steps = sim.get("num_steps", 200)
        realizations = sim.get("num_realizations", 4)
        l1_vals = ver.get("lambda1_vals", [0.2, 0.25, 0.3, 0.35, 0.4])
        beta_vals = ver.get("beta_vals", [0.1, 1.0, 10.0])

    l2_vals = _get_lambda2_vals(cfg, mode)
    D, L = sim.get("D", 2), float(sim.get("L", 500))
    base = ROOT / "artifacts"
    subdir = ver.get("output_subdir") if mode == "full" else None
    if output_dir is not None:
        out = output_dir
    else:
        run_id = f"{mode}_{time.strftime('%Y%m%d_%H%M%S')}"
        out = base / "runs" / run_id

    theory = ver.get("theory", {})
    nu = theory.get("nu", 4/3)
    beta_exp = theory.get("beta", 5/36)
    l2_c = ver.get("lambda2_c_estimate", 2.4)

    params_txt = f"""N = {N_vals}
steps = {steps}
realizations = {realizations}
lambda1 = {l1_vals}
lambda2 = [{l2_vals[0]:.2f}..{l2_vals[-1]:.2f}] ({len(l2_vals)} pts)
beta = {beta_vals}
L = {L}
"""
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.txt").write_text(params_txt)

    periodic = sim.get("periodic", True)
    ac = cfg.get("autocorrelation", {})
    equil_discard = ac.get("equilibration_discard", 0)
    thin_by = ac.get("thin_by", 1)

    t0 = time.perf_counter()
    mean_gcc, U, chi = _run_sweep(N_vals, steps, realizations, l1_vals, l2_vals, beta_vals, L, D, out, l2_c, nu, beta_exp, periodic=periodic, equil_discard=equil_discard, thin_by=thin_by)
    elapsed = time.perf_counter() - t0
    print(f"\nTotal run time: {elapsed:.1f}s")

    print("\n--- Results ---")
    for i, l1 in enumerate(l1_vals):
        print(f"  lambda1={l1}: GCC vs lambda2 = {mean_gcc[i, :, -1]}")
    print(f"Saved to {out}")
    return mean_gcc, U, chi
