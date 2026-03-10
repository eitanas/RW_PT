"""FSS, Binder cumulant, susceptibility, autocorrelation."""

import numpy as np
from typing import Optional, Tuple


def autocorrelation_function(m: np.ndarray, axis: int = -1) -> np.ndarray:
    """Autocorrelation C(t)/C(0) along axis. m shape (..., T). Returns 1D array of length T//2."""
    m = np.asarray(m)
    if axis != -1:
        m = np.moveaxis(m, axis, -1)
    n = m.shape[-1]
    mean_m = np.mean(m, axis=-1)
    m_c = m - mean_m[..., np.newaxis]
    c = np.zeros(min(n // 2, 100))
    for t in range(len(c)):
        c[t] = np.mean(m_c[..., :-t or n] * m_c[..., t:])
    c0 = np.mean(m_c**2)
    return c / (c0 + 1e-12)


def exponential_autocorrelation_time(m: np.ndarray, axis: int = -1, threshold: float = 1.0 / np.e) -> float:
    """
    Estimate exponential autocorrelation time: first lag t where C(t)/C(0) < threshold.
    Returns tau (in units of steps). Use for equilibration_discard and thin_by.
    """
    c = autocorrelation_function(m, axis=axis)
    for t in range(1, len(c)):
        if c[t] < threshold:
            return float(t)
    return float(len(c))


def thin_and_equilibrate(m: np.ndarray, equil_discard: int, thin_by: int, axis: int = -1) -> np.ndarray:
    """Discard first equil_discard steps, then take every thin_by-th sample along axis."""
    m = np.asarray(m)
    if axis != -1:
        m = np.moveaxis(m, axis, -1)
    m = m[..., equil_discard:]
    m = m[..., :: max(1, thin_by)]
    if axis != -1:
        m = np.moveaxis(m, -1, axis)
    return m


def binder_cumulant(m: np.ndarray, axis: Optional[int] = -1) -> np.ndarray:
    """U = 1 - <m^4> / (3 <m^2>^2)."""
    m2, m4 = np.mean(m**2, axis=axis), np.mean(m**4, axis=axis)
    return 1 - m4 / (3 * m2**2 + 1e-12)


def susceptibility(m: np.ndarray, N: int, axis: Optional[int] = -1) -> np.ndarray:
    """χ = N * ( <m^2> - <m>^2 )."""
    mean_m = np.mean(m, axis=axis, keepdims=True)
    mean_m2 = np.mean(m**2, axis=axis, keepdims=True)
    return (N * (mean_m2 - mean_m**2)).squeeze()


def estimate_lambda2_c_from_chi(
    l2_vals: np.ndarray,
    chi: np.ndarray,
    l1_idx: int = 0,
    N_idx: int = -1,
) -> float:
    """λ₂,c ≈ argmax χ (susceptibility peak). chi shape (n_l1, n_l2, n_N)."""
    chi_curve = chi[l1_idx, :, N_idx]
    return float(l2_vals[np.argmax(chi_curve)])


def estimate_lambda2_c_per_l1(
    l2_vals: np.ndarray,
    chi: np.ndarray,
    N_idx: int = -1,
) -> np.ndarray:
    """λ₂,c for each λ₁. Returns array of length n_l1."""
    n_l1 = chi.shape[0]
    return np.array([estimate_lambda2_c_from_chi(l2_vals, chi, i, N_idx) for i in range(n_l1)])


def finite_size_scaling_collapse(lambda_vals, gcc_mean, N_vals, lambda_c: float, nu: float, beta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Scaled x = (λ-λ_c)*N^(1/ν), y = m*N^(β/ν)."""
    x_list, y_list = [], []
    for j, N in enumerate(N_vals):
        m = gcc_mean[:, j] / N
        x_list.append((lambda_vals - lambda_c) * N**(1/nu))
        y_list.append(m * N**(beta/nu))
    return np.concatenate(x_list), np.concatenate(y_list)
