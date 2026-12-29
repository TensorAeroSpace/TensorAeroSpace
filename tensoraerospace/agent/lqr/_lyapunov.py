"""Lyapunov matrices for discrete adaptive feedback models."""

import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def lyapunov_matrix(dynamics: np.ndarray) -> np.ndarray:
    """Solve P - F.T @ P @ F = I for a strictly stable transition F."""
    eps = np.finfo(float).eps
    if np.max(np.abs(np.linalg.eigvals(dynamics))) >= 1 - 32 * eps:
        raise ValueError("Adaptive control requires strictly stable dynamics")
    identity = np.eye(len(dynamics))
    p = solve_discrete_lyapunov(dynamics.T, identity)
    p = (p + p.T) * 0.5
    if not np.isfinite(p).all() or np.linalg.eigvalsh(p).min() <= 0:
        raise ValueError("Expected a finite positive definite Lyapunov matrix")
    residual = p - dynamics.T @ p @ dynamics - identity
    scale = np.linalg.norm(p) * (1 + np.linalg.norm(dynamics) ** 2)
    if np.linalg.norm(residual) > 1e-10 * scale:
        raise ValueError("Inaccurate discrete Lyapunov solution")
    return np.asarray(p)
