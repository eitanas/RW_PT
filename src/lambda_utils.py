"""
Lambda conversions matching original: N = lambda1 * A / R_int^2, lambda2 = R_conn / R_int.
"""

import numpy as np
from typing import Tuple


def lambda_to_ranges(lambda1: float, lambda2: float, N: int, L: float, D: int = 2) -> Tuple[float, float]:
    """(lambda1, lambda2, N, L) → (R_int, R_conn). Original: N = lambda1 * A / R_int^2."""
    A = L ** D
    R_int_sq = lambda1 * A / N
    R_int = np.sqrt(R_int_sq)
    R_conn = lambda2 * R_int
    return float(R_int), float(R_conn)


def ranges_to_lambda(R_int: float, R_conn: float, N: int, L: float, D: int = 2) -> Tuple[float, float]:
    """(R_int, R_conn, N, L) → (lambda1, lambda2)."""
    A = L ** D
    lambda1 = N * R_int ** 2 / A
    lambda2 = R_conn / R_int
    return float(lambda1), float(lambda2)
