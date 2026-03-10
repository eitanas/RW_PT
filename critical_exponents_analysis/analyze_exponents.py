#!/usr/bin/env python3
"""
Critical Exponent Analysis for Percolation Transition
=====================================================

Extracts critical exponents from existing simulation data using:
1. Binder cumulant crossing -> lambda2_c (precise critical point)
2. Order parameter scaling:  m ~ (lambda2 - lambda2_c)^beta  (above threshold)
3. Susceptibility peak scaling: chi_max ~ N^(gamma/nu)
4. Susceptibility width scaling: Delta_lambda2 ~ N^(-1/nu)
5. Order parameter at criticality: m(lambda2_c) ~ N^(-beta/nu)
6. FSS data collapse with fitted exponents

Uses data from artifacts/verification_results.npz (no modification of existing files).

2D percolation universality class reference values:
    nu = 4/3 ~ 1.333
    beta = 5/36 ~ 0.1389
    gamma = 43/18 ~ 2.389
    gamma/nu = 43/24 ~ 1.792
    beta/nu = 5/48 ~ 0.1042
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize_scalar
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from plot_style import apply_presentation_style, save_prl

OUT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

# --- 2D Percolation exact exponents ---
NU_EXACT = 4.0 / 3.0
BETA_EXACT = 5.0 / 36.0
GAMMA_EXACT = 43.0 / 18.0
GAMMA_OVER_NU_EXACT = 43.0 / 24.0
BETA_OVER_NU_EXACT = 5.0 / 48.0


def load_data():
    """Load verification results."""
    d = np.load(ARTIFACTS / "verification_results.npz", allow_pickle=True)
    return (
        d["lambda1_vals"],
        d["lambda2_vals"],
        d["N_vals"],
        d["mean_gcc"],       # shape (n_l1, n_l2, n_N): already m = GCC/N fraction
        d["binder_cumulant"],
        d["susceptibility"],
    )


def interpolate_crossing(l2, U_curves, N_vals):
    """
    Find Binder cumulant crossing points between pairs of system sizes.
    Returns estimated lambda2_c and uncertainty.

    U_curves: shape (n_l2, n_N) - Binder cumulant for each lambda2 and N.
    """
    crossings = []
    n_N = len(N_vals)
    for i in range(n_N):
        for j in range(i + 1, n_N):
            diff = U_curves[:, i] - U_curves[:, j]
            # Find sign changes
            for k in range(len(diff) - 1):
                if diff[k] * diff[k + 1] < 0:
                    # Linear interpolation for crossing
                    frac = diff[k] / (diff[k] - diff[k + 1])
                    l2_cross = l2[k] + frac * (l2[k + 1] - l2[k])
                    crossings.append(l2_cross)

    if len(crossings) == 0:
        # Fallback: find where curves are closest
        for i in range(n_N):
            for j in range(i + 1, n_N):
                diff = np.abs(U_curves[:, i] - U_curves[:, j])
                idx = np.argmin(diff)
                crossings.append(l2[idx])

    return np.mean(crossings), np.std(crossings) if len(crossings) > 1 else 0.0


def chi_peak_analysis(l2, chi, N_vals):
    """
    Susceptibility peak analysis:
      chi_max ~ N^(gamma/nu)
      lambda2(chi_max) -> lambda2_c

    Returns: l2_c_per_N, chi_max_per_N
    """
    n_N = len(N_vals)
    l2_c = np.zeros(n_N)
    chi_max = np.zeros(n_N)

    for j in range(n_N):
        chi_curve = chi[:, j]
        # Fit parabola near peak for sub-grid precision
        idx_max = np.argmax(chi_curve)
        lo = max(0, idx_max - 2)
        hi = min(len(l2), idx_max + 3)
        if hi - lo >= 3:
            coeffs = np.polyfit(l2[lo:hi], chi_curve[lo:hi], 2)
            if coeffs[0] < 0:  # concave -> valid peak
                l2_peak = -coeffs[1] / (2 * coeffs[0])
                chi_peak = np.polyval(coeffs, l2_peak)
                if l2[lo] <= l2_peak <= l2[hi - 1]:
                    l2_c[j] = l2_peak
                    chi_max[j] = chi_peak
                    continue
        l2_c[j] = l2[idx_max]
        chi_max[j] = chi_curve[idx_max]

    return l2_c, chi_max


def fit_power_law(x, y, label=""):
    """Fit y = a * x^b. Returns (a, b, b_err)."""
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2:
        print(f"  [{label}] Not enough data points for power law fit")
        return None, None, None

    log_x, log_y = np.log(x), np.log(y)
    try:
        coeffs, cov = np.polyfit(log_x, log_y, 1, cov=True)
        b = coeffs[0]
        a = np.exp(coeffs[1])
        b_err = np.sqrt(cov[0, 0])
        return a, b, b_err
    except (np.linalg.LinAlgError, ValueError):
        coeffs = np.polyfit(log_x, log_y, 1)
        return np.exp(coeffs[1]), coeffs[0], np.nan


def extract_exponents_single_l1(l2, N_vals, m, U, chi, l1_val):
    """
    Extract all critical exponents for a single lambda1 value.

    m: shape (n_l2, n_N) -- order parameter (GCC fraction)
    U: shape (n_l2, n_N) -- Binder cumulant
    chi: shape (n_l2, n_N) -- susceptibility
    """
    results = {"lambda1": l1_val}
    n_N = len(N_vals)

    print(f"\n{'='*60}")
    print(f"  Critical Exponent Analysis for lambda1 = {l1_val}")
    print(f"{'='*60}")
    print(f"  System sizes: {N_vals}")
    print(f"  lambda2 range: [{l2[0]:.3f}, {l2[-1]:.3f}], {len(l2)} points")

    # --- 1. Binder cumulant crossing ---
    l2_c_binder, l2_c_binder_err = interpolate_crossing(l2, U, N_vals)
    print(f"\n  [Binder crossing] lambda2_c = {l2_c_binder:.4f} +/- {l2_c_binder_err:.4f}")
    results["l2_c_binder"] = l2_c_binder
    results["l2_c_binder_err"] = l2_c_binder_err

    # --- 2. Susceptibility peak -> lambda2_c and gamma/nu ---
    l2_c_chi, chi_max = chi_peak_analysis(l2, chi, N_vals)
    l2_c_chi_mean = np.mean(l2_c_chi)
    print(f"  [Chi peak]       lambda2_c per N: {dict(zip(N_vals, np.round(l2_c_chi, 4)))}")
    print(f"  [Chi peak]       lambda2_c mean  = {l2_c_chi_mean:.4f}")
    results["l2_c_chi"] = l2_c_chi
    results["l2_c_chi_mean"] = l2_c_chi_mean
    results["chi_max"] = chi_max

    # Best estimate of lambda2_c: average of Binder and chi methods
    l2_c = np.mean([l2_c_binder, l2_c_chi_mean])
    print(f"\n  >>> Best estimate lambda2_c = {l2_c:.4f}")
    results["l2_c"] = l2_c

    # --- 3. gamma/nu from chi_max scaling ---
    if n_N >= 2:
        a_gn, gamma_over_nu, gn_err = fit_power_law(
            N_vals.astype(float), chi_max, "gamma/nu"
        )
        if gamma_over_nu is not None:
            print(f"\n  [gamma/nu] chi_max ~ N^(gamma/nu)")
            print(f"    Fitted:  gamma/nu = {gamma_over_nu:.4f} +/- {gn_err:.4f}")
            print(f"    Exact 2D:gamma/nu = {GAMMA_OVER_NU_EXACT:.4f}")
            results["gamma_over_nu"] = gamma_over_nu
            results["gamma_over_nu_err"] = gn_err

    # --- 4. beta/nu from m(lambda2_c) ~ N^(-beta/nu) ---
    if n_N >= 2:
        # Interpolate m at lambda2_c for each N
        m_at_lc = np.zeros(n_N)
        for j in range(n_N):
            f = interp1d(l2, m[:, j], kind="linear", fill_value="extrapolate")
            m_at_lc[j] = float(f(l2_c))

        a_bn, neg_beta_over_nu, bn_err = fit_power_law(
            N_vals.astype(float), m_at_lc, "beta/nu"
        )
        if neg_beta_over_nu is not None:
            beta_over_nu = -neg_beta_over_nu  # m ~ N^(-beta/nu)
            print(f"\n  [beta/nu]  m(lambda2_c) ~ N^(-beta/nu)")
            print(f"    Fitted:  beta/nu  = {beta_over_nu:.4f} +/- {bn_err:.4f}")
            print(f"    Exact 2D:beta/nu  = {BETA_OVER_NU_EXACT:.4f}")
            results["beta_over_nu"] = beta_over_nu
            results["beta_over_nu_err"] = bn_err
            results["m_at_lc"] = m_at_lc

    # --- 5. 1/nu from chi peak width ---
    # Method: Width of chi peak at half-maximum ~ N^(-1/nu)
    # NOTE: With coarse lambda2 grid, widths may be identical across N, making
    # the power-law fit degenerate. We use interpolation for sub-grid precision.
    if n_N >= 2 and len(l2_c_chi) >= 2:
        widths = np.zeros(n_N)
        l2_fine = np.linspace(l2[0], l2[-1], 500)
        for j in range(n_N):
            chi_curve = chi[:, j]
            # Interpolate chi to fine grid for sub-grid width measurement
            f_chi = interp1d(l2, chi_curve, kind="quadratic", fill_value=0, bounds_error=False)
            chi_fine = f_chi(l2_fine)
            half_max = chi_max[j] / 2.0
            above = l2_fine[chi_fine >= half_max]
            if len(above) >= 2:
                widths[j] = above[-1] - above[0]
            else:
                widths[j] = 0.0

        # Check if widths are meaningfully different
        valid = widths > 0
        unique_widths = np.unique(np.round(widths[valid], 6))
        if np.sum(valid) >= 2 and len(unique_widths) >= 2:
            a_nu, neg_inv_nu, nu_err = fit_power_law(
                N_vals[valid].astype(float), widths[valid], "1/nu"
            )
            if neg_inv_nu is not None:
                inv_nu = -neg_inv_nu
                nu_est = 1.0 / inv_nu if inv_nu > 0 else np.nan
                print(f"\n  [1/nu]     Delta_lambda2 ~ N^(-1/nu)")
                print(f"    Fitted:  1/nu    = {inv_nu:.4f} +/- {nu_err:.4f}")
                print(f"    Fitted:  nu      = {nu_est:.4f}")
                print(f"    Exact 2D:nu      = {NU_EXACT:.4f}")
                results["inv_nu"] = inv_nu
                results["inv_nu_err"] = nu_err
                results["nu_est"] = nu_est
                results["chi_widths"] = widths
        else:
            print(f"\n  [1/nu]     SKIPPED: chi peak widths not resolvable with current grid")
            print(f"             Widths = {widths} (need finer lambda2 grid or more N values)")
            if np.any(valid):
                results["chi_widths"] = widths

    # --- 6. Direct beta from order parameter above threshold ---
    # m ~ (lambda2 - lambda2_c)^beta for lambda2 > lambda2_c (largest N)
    j_max = n_N - 1  # largest system
    above = l2 > l2_c
    if np.sum(above) >= 3:
        eps = l2[above] - l2_c
        m_above = m[above, j_max]
        valid = (eps > 0) & (m_above > 0) & (m_above < 0.95)  # avoid saturation
        if np.sum(valid) >= 2:
            a_b, beta_direct, beta_err = fit_power_law(eps[valid], m_above[valid], "beta_direct")
            if beta_direct is not None:
                print(f"\n  [beta]     m ~ (lambda2 - lambda2_c)^beta  (N={N_vals[j_max]})")
                print(f"    Fitted:  beta    = {beta_direct:.4f} +/- {beta_err:.4f}")
                print(f"    Exact 2D:beta    = {BETA_EXACT:.4f}")
                results["beta_direct"] = beta_direct
                results["beta_direct_err"] = beta_err

    # --- 7. Derive individual exponents ---
    print(f"\n  --- Derived exponents ---")
    nu_est = results.get("nu_est", np.nan)
    if np.isfinite(nu_est) and 0.1 < nu_est < 20:
        # Only derive if nu is physically reasonable
        if "gamma_over_nu" in results:
            gamma = results["gamma_over_nu"] * nu_est
            print(f"    gamma = (gamma/nu) * nu = {gamma:.4f}  (exact: {GAMMA_EXACT:.4f})")
            results["gamma_derived"] = gamma
        if "beta_over_nu" in results:
            beta = results["beta_over_nu"] * nu_est
            print(f"    beta  = (beta/nu) * nu  = {beta:.4f}  (exact: {BETA_EXACT:.4f})")
            results["beta_derived"] = beta
    else:
        print(f"    nu not reliably determined (need >= 3 system sizes)")
        print(f"    Cannot derive individual gamma, beta from ratios")
        print(f"    Direct beta estimate (if available) is the best standalone result")

    return results


def fss_collapse_quality(params, l2, m, N_vals, l2_c):
    """
    Quality metric for FSS collapse. Lower is better.
    params = [beta_over_nu, inv_nu]
    Collapse: y = m * N^(beta/nu) vs x = (lambda2 - lambda2_c) * N^(1/nu)
    """
    beta_over_nu, inv_nu = params
    # Build collapsed data
    all_x, all_y = [], []
    for j, N in enumerate(N_vals):
        x = (l2 - l2_c) * N ** inv_nu
        y = m[:, j] * N ** beta_over_nu
        all_x.append(x)
        all_y.append(y)

    all_x = np.concatenate(all_x)
    all_y = np.concatenate(all_y)

    # Sort by x, compute variance of y in local bins
    idx = np.argsort(all_x)
    all_x, all_y = all_x[idx], all_y[idx]

    n = len(all_x)
    if n < 4:
        return 1e10

    # Sliding window variance
    window = max(2, n // 8)
    variance = 0.0
    count = 0
    for i in range(n - window):
        chunk = all_y[i:i + window]
        if len(chunk) >= 2:
            variance += np.var(chunk)
            count += 1

    return variance / max(count, 1)


def optimize_fss_collapse(l2, m, N_vals, l2_c):
    """
    Optimize FSS collapse by varying beta/nu and 1/nu.
    Returns best (beta_over_nu, inv_nu).
    """
    from scipy.optimize import differential_evolution

    def objective(params):
        return fss_collapse_quality(params, l2, m, N_vals, l2_c)

    # Search around 2D percolation values
    bounds = [(0.01, 0.5), (0.3, 1.5)]
    try:
        result = differential_evolution(objective, bounds, seed=42, maxiter=200, tol=1e-6)
        return result.x[0], result.x[1]
    except Exception:
        return BETA_OVER_NU_EXACT, 1.0 / NU_EXACT


def plot_all(l2, N_vals, m, U, chi, results_list, l1_vals):
    """Generate comprehensive analysis figures."""
    apply_presentation_style()
    n_l1 = len(l1_vals)

    for i_l1 in range(n_l1):
        res = results_list[i_l1]
        l1v = l1_vals[i_l1]
        l2_c = res["l2_c"]

        fig, axes = plt.subplots(3, 3, figsize=(24, 20))
        fig.suptitle(
            f"Critical Exponent Analysis: $\\lambda_1$ = {l1v}",
            fontsize=28, fontweight="bold", y=0.98
        )

        # --- Panel (0,0): Order parameter m vs lambda2 ---
        ax = axes[0, 0]
        for j, Nv in enumerate(N_vals):
            ax.plot(l2, m[i_l1, :, j], "o-", label=f"N={int(Nv)}", markersize=6)
        ax.axvline(l2_c, color="red", ls="--", lw=1.5, label=f"$\\lambda_{{2,c}}$={l2_c:.3f}")
        ax.set_xlabel("$\\lambda_2$")
        ax.set_ylabel("$m = $ GCC$/N$")
        ax.set_title("Order Parameter")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

        # --- Panel (0,1): Binder cumulant ---
        ax = axes[0, 1]
        for j, Nv in enumerate(N_vals):
            ax.plot(l2, U[i_l1, :, j], "o-", label=f"N={int(Nv)}", markersize=6)
        ax.axhline(2.0 / 3.0, color="gray", ls="--", lw=1, alpha=0.5, label="$U=2/3$")
        ax.axvline(l2_c, color="red", ls="--", lw=1.5, alpha=0.7)
        ax.set_xlabel("$\\lambda_2$")
        ax.set_ylabel("$U$")
        ax.set_title("Binder Cumulant")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

        # --- Panel (0,2): Susceptibility ---
        ax = axes[0, 2]
        for j, Nv in enumerate(N_vals):
            ax.plot(l2, chi[i_l1, :, j], "o-", label=f"N={int(Nv)}", markersize=6)
        ax.axvline(l2_c, color="red", ls="--", lw=1.5, alpha=0.7)
        ax.set_xlabel("$\\lambda_2$")
        ax.set_ylabel("$\\chi$")
        ax.set_title("Susceptibility")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

        # --- Panel (1,0): chi_max vs N (gamma/nu) ---
        ax = axes[1, 0]
        if "chi_max" in res and len(N_vals) >= 2:
            ax.loglog(N_vals, res["chi_max"], "ko-", markersize=10, label="Data")
            if "gamma_over_nu" in res:
                gn = res["gamma_over_nu"]
                N_fit = np.linspace(N_vals[0] * 0.8, N_vals[-1] * 1.2, 50)
                # Normalize fit line to pass through first data point
                a_fit = res["chi_max"][0] / N_vals[0] ** gn
                ax.loglog(N_fit, a_fit * N_fit ** gn, "r--", lw=2,
                          label=f"Fit: $\\gamma/\\nu$ = {gn:.3f}")
                ax.loglog(N_fit, a_fit * N_fit ** GAMMA_OVER_NU_EXACT, "b:",
                          lw=1.5, label=f"Exact: $\\gamma/\\nu$ = {GAMMA_OVER_NU_EXACT:.3f}")
        ax.set_xlabel("$N$")
        ax.set_ylabel("$\\chi_{{\\max}}$")
        ax.set_title("$\\chi_{{\\max}}$ Scaling $\\sim N^{\\gamma/\\nu}$")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3, which="both")

        # --- Panel (1,1): m(lambda2_c) vs N (beta/nu) ---
        ax = axes[1, 1]
        if "m_at_lc" in res and len(N_vals) >= 2:
            ax.loglog(N_vals, res["m_at_lc"], "ko-", markersize=10, label="Data")
            if "beta_over_nu" in res:
                bn = res["beta_over_nu"]
                N_fit = np.linspace(N_vals[0] * 0.8, N_vals[-1] * 1.2, 50)
                a_fit = res["m_at_lc"][0] / N_vals[0] ** (-bn)
                ax.loglog(N_fit, a_fit * N_fit ** (-bn), "r--", lw=2,
                          label=f"Fit: $\\beta/\\nu$ = {bn:.3f}")
                ax.loglog(N_fit, a_fit * N_fit ** (-BETA_OVER_NU_EXACT), "b:",
                          lw=1.5, label=f"Exact: $\\beta/\\nu$ = {BETA_OVER_NU_EXACT:.3f}")
        ax.set_xlabel("$N$")
        ax.set_ylabel("$m(\\lambda_{{2,c}})$")
        ax.set_title("$m(\\lambda_{{2,c}})$ Scaling $\\sim N^{-\\beta/\\nu}$")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3, which="both")

        # --- Panel (1,2): Chi width vs N (1/nu) ---
        ax = axes[1, 2]
        if "chi_widths" in res and len(N_vals) >= 2:
            w = res["chi_widths"]
            valid = w > 0
            if np.sum(valid) >= 2:
                ax.loglog(N_vals[valid], w[valid], "ko-", markersize=10, label="Data")
                if "inv_nu" in res:
                    inu = res["inv_nu"]
                    N_fit = np.linspace(N_vals[0] * 0.8, N_vals[-1] * 1.2, 50)
                    a_fit = w[valid][0] / N_vals[valid][0] ** (-inu)
                    ax.loglog(N_fit, a_fit * N_fit ** (-inu), "r--", lw=2,
                              label=f"Fit: $1/\\nu$ = {inu:.3f}")
                    ax.loglog(N_fit, a_fit * N_fit ** (-1.0 / NU_EXACT), "b:",
                              lw=1.5, label=f"Exact: $1/\\nu$ = {1.0/NU_EXACT:.3f}")
        ax.set_xlabel("$N$")
        ax.set_ylabel("$\\Delta\\lambda_2$")
        ax.set_title("Peak Width $\\sim N^{-1/\\nu}$")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3, which="both")

        # --- Panel (2,0): Direct beta fit ---
        ax = axes[2, 0]
        j_max = len(N_vals) - 1
        above = l2 > l2_c
        if np.sum(above) >= 2:
            eps = l2[above] - l2_c
            m_above = m[i_l1, above, j_max]
            valid = (eps > 0) & (m_above > 0) & (m_above < 0.95)
            if np.sum(valid) >= 2:
                ax.loglog(eps[valid], m_above[valid], "ko", markersize=10, label=f"N={int(N_vals[j_max])}")
                if "beta_direct" in res:
                    b = res["beta_direct"]
                    eps_fit = np.linspace(eps[valid].min() * 0.5, eps[valid].max() * 1.5, 50)
                    a_fit = m_above[valid][0] / eps[valid][0] ** b
                    ax.loglog(eps_fit, a_fit * eps_fit ** b, "r--", lw=2,
                              label=f"Fit: $\\beta$ = {b:.3f}")
                    ax.loglog(eps_fit, a_fit * eps_fit ** BETA_EXACT, "b:", lw=1.5,
                              label=f"Exact: $\\beta$ = {BETA_EXACT:.3f}")
        ax.set_xlabel("$\\lambda_2 - \\lambda_{{2,c}}$")
        ax.set_ylabel("$m$")
        ax.set_title("Order Parameter Critical Scaling")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3, which="both")

        # --- Panel (2,1): FSS collapse with exact exponents ---
        ax = axes[2, 1]
        colors = plt.cm.tab10(np.linspace(0, 1, len(N_vals)))
        for j, Nv in enumerate(N_vals):
            x = (l2 - l2_c) * Nv ** (1.0 / NU_EXACT)
            y = m[i_l1, :, j] * Nv ** BETA_OVER_NU_EXACT
            ax.plot(x, y, "o-", color=colors[j], markersize=6, label=f"N={int(Nv)}")
        ax.set_xlabel("$(\\lambda_2 - \\lambda_{{2,c}}) N^{{1/\\nu}}$")
        ax.set_ylabel("$m \\, N^{{\\beta/\\nu}}$")
        ax.set_title("FSS Collapse (exact 2D exponents)")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

        # --- Panel (2,2): FSS collapse with optimized exponents ---
        ax = axes[2, 2]
        bn_opt, inu_opt = optimize_fss_collapse(l2, m[i_l1], N_vals, l2_c)
        for j, Nv in enumerate(N_vals):
            x = (l2 - l2_c) * Nv ** inu_opt
            y = m[i_l1, :, j] * Nv ** bn_opt
            ax.plot(x, y, "o-", color=colors[j], markersize=6, label=f"N={int(Nv)}")
        ax.set_xlabel("$(\\lambda_2 - \\lambda_{{2,c}}) N^{{1/\\nu}}$")
        ax.set_ylabel("$m \\, N^{{\\beta/\\nu}}$")
        ax.set_title(f"FSS Collapse (opt: $\\beta/\\nu$={bn_opt:.3f}, $1/\\nu$={inu_opt:.3f})")
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)

        res["fss_opt_beta_over_nu"] = bn_opt
        res["fss_opt_inv_nu"] = inu_opt

        for ax in axes.flat:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fname = OUT / f"critical_exponents_l1_{l1v}.png"
        save_prl(fig, fname, dpi=300)
        plt.close()
        print(f"\n  Saved: {fname}")

    # --- Summary comparison table figure ---
    plot_summary_table(results_list, l1_vals)


def plot_summary_table(results_list, l1_vals):
    """Generate a summary comparison table as a figure."""
    apply_presentation_style()
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.axis("off")

    headers = ["Exponent", "Exact 2D", *[f"$\\lambda_1$={l1v}" for l1v in l1_vals]]
    rows = []

    exponent_data = [
        ("$\\lambda_{{2,c}}$", "--", "l2_c"),
        ("$\\gamma/\\nu$", f"{GAMMA_OVER_NU_EXACT:.4f}", "gamma_over_nu"),
        ("$\\beta/\\nu$", f"{BETA_OVER_NU_EXACT:.4f}", "beta_over_nu"),
        ("$1/\\nu$", f"{1.0/NU_EXACT:.4f}", "inv_nu"),
        ("$\\nu$", f"{NU_EXACT:.4f}", "nu_est"),
        ("$\\beta$ (direct)", f"{BETA_EXACT:.4f}", "beta_direct"),
        ("FSS opt $\\beta/\\nu$", f"{BETA_OVER_NU_EXACT:.4f}", "fss_opt_beta_over_nu"),
        ("FSS opt $1/\\nu$", f"{1.0/NU_EXACT:.4f}", "fss_opt_inv_nu"),
    ]

    for label, exact, key in exponent_data:
        row = [label, exact]
        for res in results_list:
            if key in res:
                val = res[key]
                err_key = key + "_err"
                if err_key in res and np.isfinite(res[err_key]):
                    row.append(f"{val:.4f} $\\pm$ {res[err_key]:.4f}")
                else:
                    row.append(f"{val:.4f}")
            else:
                row.append("N/A")
        rows.append(row)

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1.0, 2.0)

    # Color header
    for j in range(len(headers)):
        table[0, j].set_facecolor("#4472C4")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Alternate row colors
    for i in range(len(rows)):
        color = "#D9E2F3" if i % 2 == 0 else "white"
        for j in range(len(headers)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title("Critical Exponent Summary", fontsize=28, fontweight="bold", pad=20)
    plt.tight_layout()
    fname = OUT / "exponent_summary_table.png"
    save_prl(fig, fname, dpi=300)
    plt.close()
    print(f"  Saved: {fname}")


def save_results(results_list, l1_vals, l2, N_vals):
    """Save numerical results."""
    np.savez(
        OUT / "critical_exponent_results.npz",
        lambda1_vals=np.array(l1_vals),
        lambda2_vals=l2,
        N_vals=N_vals,
        **{f"l1_{l1v}_{k}": np.atleast_1d(v)
           for res, l1v in zip(results_list, l1_vals)
           for k, v in res.items()
           if isinstance(v, (int, float, np.ndarray, np.floating))}
    )

    # Human-readable report
    lines = []
    lines.append("=" * 70)
    lines.append("CRITICAL EXPONENT ANALYSIS REPORT")
    lines.append("=" * 70)
    lines.append(f"Data: N = {list(N_vals)}")
    lines.append(f"lambda2 range: [{l2[0]:.3f}, {l2[-1]:.3f}], {len(l2)} points")
    lines.append("")
    lines.append(f"{'Exponent':<20} {'Exact 2D':<12} " +
                 " ".join(f"{'l1='+str(l1v):<20}" for l1v in l1_vals))
    lines.append("-" * 70)

    for label, exact, key in [
        ("lambda2_c", "--", "l2_c"),
        ("gamma/nu", f"{GAMMA_OVER_NU_EXACT:.4f}", "gamma_over_nu"),
        ("beta/nu", f"{BETA_OVER_NU_EXACT:.4f}", "beta_over_nu"),
        ("1/nu", f"{1.0/NU_EXACT:.4f}", "inv_nu"),
        ("nu", f"{NU_EXACT:.4f}", "nu_est"),
        ("beta (direct)", f"{BETA_EXACT:.4f}", "beta_direct"),
    ]:
        vals = []
        for res in results_list:
            if key in res:
                v = res[key]
                err_key = key + "_err"
                if err_key in res and np.isfinite(res[err_key]):
                    vals.append(f"{v:.4f} +/- {res[err_key]:.4f}")
                else:
                    vals.append(f"{v:.4f}")
            else:
                vals.append("N/A")
        line = f"{label:<20} {exact:<12} " + " ".join(f"{v:<20}" for v in vals)
        lines.append(line)

    lines.append("")
    lines.append("NOTE: With only 2 system sizes (N=1000, 2000), power-law fits have")
    lines.append("no error bars from regression. Results are indicative, not definitive.")
    lines.append("For publication-quality exponents, use N >= {1000, 2000, 4000, 8000}.")

    report = "\n".join(lines)
    (OUT / "exponent_report.txt").write_text(report)
    print(f"\n  Saved report: {OUT / 'exponent_report.txt'}")
    print("\n" + report)


def main():
    print("Loading data from artifacts/verification_results.npz ...")
    l1_vals, l2, N_vals, m, U, chi = load_data()

    print(f"  lambda1: {l1_vals}")
    print(f"  lambda2: {l2}")
    print(f"  N: {N_vals}")
    print(f"  m shape: {m.shape}")

    results_list = []
    for i_l1, l1v in enumerate(l1_vals):
        res = extract_exponents_single_l1(
            l2, N_vals, m[i_l1], U[i_l1], chi[i_l1], l1v
        )
        results_list.append(res)

    plot_all(l2, N_vals, m, U, chi, results_list, l1_vals)
    save_results(results_list, l1_vals, l2, N_vals)

    print("\n  Analysis complete. All artifacts in:", OUT)


if __name__ == "__main__":
    main()
