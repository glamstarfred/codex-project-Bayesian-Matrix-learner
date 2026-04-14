#!/usr/bin/env python3
"""Time-aware Bayesian inference for all elements of an n x n matrix.

This module provides in-memory functions (no input/output paths) to run
Bayesian inference over matrix-valued observations collected at different
time points.

Core model:
- For each matrix element (i, j), values across time are modeled by a
  Gaussian Process indexed by time.
- Observations are noisy with Gaussian noise (known std: obs_std).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm

KernelType = str | Callable[[np.ndarray, np.ndarray, float, float], np.ndarray]


def _validate_square_matrices(observations: np.ndarray) -> np.ndarray:
    """Normalize observations to shape (m, n, n) and validate square matrices."""
    obs = np.asarray(observations, dtype=float)

    if obs.ndim == 2:
        n, d = obs.shape
        if n != d:
            raise ValueError(f"Input matrix must be square, got {n}x{d}.")
        return obs[np.newaxis, :, :]

    if obs.ndim == 3:
        m, n, d = obs.shape
        if n != d:
            raise ValueError(
                f"Each observed matrix must be square, got shape ({m}, {n}, {d})."
            )
        return obs

    raise ValueError("observations must have shape (n,n) or (m,n,n).")


def _validate_time_index(time_index: np.ndarray, m: int) -> np.ndarray:
    """Validate and return 1D time index with length m."""
    t = np.asarray(time_index, dtype=float).reshape(-1)
    if t.shape[0] != m:
        raise ValueError(
            f"time_index length must match number of observations ({m}), got {t.shape[0]}."
        )
    return t


def _kernel_matrix(
    x: np.ndarray,
    y: np.ndarray,
    kernel: KernelType,
    length_scale: float,
    signal_variance: float,
) -> np.ndarray:
    """Build kernel matrix K(x, y)."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)

    if callable(kernel):
        return np.asarray(kernel(x, y, length_scale, signal_variance), dtype=float)

    dx = np.abs(x[:, None] - y[None, :])

    if kernel == "rbf":
        return signal_variance * np.exp(-0.5 * (dx / length_scale) ** 2)

    if kernel == "matern32":
        r = np.sqrt(3.0) * dx / length_scale
        return signal_variance * (1.0 + r) * np.exp(-r)

    if kernel == "linear":
        x0 = np.mean(x)
        y0 = np.mean(y)
        return signal_variance * ((x[:, None] - x0) * (y[None, :] - y0))

    raise ValueError("Unsupported kernel. Use 'rbf', 'matern32', 'linear', or a callable.")


def bayesian_infer_matrix_over_time(
    observations: np.ndarray,
    time_index: np.ndarray,
    target_time_index: np.ndarray | float | None = None,
    kernel: KernelType = "rbf",
    obs_std: float = 1.0,
    length_scale: float = 1.0,
    signal_variance: float = 1.0,
    credible_mass: float = 0.95,
    jitter: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Bayesian inference on all matrix elements with time-aware GP prior.

    Parameters
    ----------
    observations
        Matrix observations with shape (m, n, n) for m time points,
        or (n, n) for a single time point.
    time_index
        1D array of length m with observed time coordinates.
    target_time_index
        Times where posterior is evaluated. If None, uses `time_index`.
    kernel
        Kernel name ('rbf', 'matern32', 'linear') or custom callable.
    obs_std
        Observation noise standard deviation.
    length_scale
        Kernel length-scale parameter.
    signal_variance
        Kernel signal variance parameter.
    credible_mass
        Credible interval mass in (0,1), e.g., 0.95.
    jitter
        Small diagonal stabilization term.

    Returns
    -------
    dict
        Keys:
        - posterior_mean: shape (t, n, n) or (n, n) if one target time
        - posterior_variance: shape (t, n, n) or (n, n)
        - ci_lower: shape (t, n, n) or (n, n)
        - ci_upper: shape (t, n, n) or (n, n)
        - posterior_time_cov: shape (t, t)
    """
    if obs_std <= 0:
        raise ValueError("obs_std must be > 0")
    if length_scale <= 0:
        raise ValueError("length_scale must be > 0")
    if signal_variance <= 0:
        raise ValueError("signal_variance must be > 0")
    if jitter < 0:
        raise ValueError("jitter must be >= 0")
    if not 0 < credible_mass < 1:
        raise ValueError("credible_mass must be in (0, 1)")

    obs = _validate_square_matrices(observations)
    m, n, _ = obs.shape
    t_obs = _validate_time_index(time_index, m)

    if target_time_index is None:
        t_target = t_obs
    else:
        t_target = np.asarray(target_time_index, dtype=float).reshape(-1)

    k_xx = _kernel_matrix(t_obs, t_obs, kernel, length_scale, signal_variance)
    k_xx = k_xx + (obs_std**2 + jitter) * np.eye(m)

    # Solve once, then apply to all n*n element-wise time series.
    y = obs.reshape(m, n * n)
    k_xs = _kernel_matrix(t_obs, t_target, kernel, length_scale, signal_variance)
    alpha = np.linalg.solve(k_xx, y)
    mean_flat = k_xs.T @ alpha  # shape (t, n*n)

    v = np.linalg.solve(k_xx, k_xs)
    k_ss = _kernel_matrix(t_target, t_target, kernel, length_scale, signal_variance)
    cov_t = k_ss - k_xs.T @ v
    var_t = np.clip(np.diag(cov_t), a_min=0.0, a_max=None)

    posterior_mean = mean_flat.reshape(-1, n, n)
    posterior_variance = np.broadcast_to(var_t[:, None, None], posterior_mean.shape).copy()

    z = norm.ppf(0.5 + credible_mass / 2.0)
    posterior_std = np.sqrt(posterior_variance)
    ci_lower = posterior_mean - z * posterior_std
    ci_upper = posterior_mean + z * posterior_std

    # Return 2D matrices when only one target time is requested.
    squeeze = posterior_mean.shape[0] == 1

    results: dict[str, np.ndarray] = {
        "posterior_mean": posterior_mean[0] if squeeze else posterior_mean,
        "posterior_variance": posterior_variance[0] if squeeze else posterior_variance,
        "ci_lower": ci_lower[0] if squeeze else ci_lower,
        "ci_upper": ci_upper[0] if squeeze else ci_upper,
        "posterior_time_cov": cov_t,
    }

    return results


def run_bayesian_matrix_inference(
    observations: np.ndarray,
    time_index: np.ndarray,
    target_time_index: np.ndarray | float | None = None,
    kernel: KernelType = "rbf",
    obs_std: float = 1.0,
    length_scale: float = 1.0,
    signal_variance: float = 1.0,
    credible_mass: float = 0.95,
    jitter: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Convenience wrapper for in-script usage."""
    return bayesian_infer_matrix_over_time(
        observations=observations,
        time_index=time_index,
        target_time_index=target_time_index,
        kernel=kernel,
        obs_std=obs_std,
        length_scale=length_scale,
        signal_variance=signal_variance,
        credible_mass=credible_mass,
        jitter=jitter,
    )
