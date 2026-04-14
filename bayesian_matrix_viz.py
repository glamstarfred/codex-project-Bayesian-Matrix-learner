"""Visualization utilities for Bayesian matrix inference results.

These plotting helpers are designed for the output dict returned by
`run_bayesian_matrix_inference` in `bayesian_matrix_inference.py`.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def _as_3d(arr: np.ndarray) -> np.ndarray:
    """Convert (n,n) or (t,n,n) arrays into (t,n,n)."""
    a = np.asarray(arr)
    if a.ndim == 2:
        return a[np.newaxis, :, :]
    if a.ndim == 3:
        return a
    raise ValueError("Expected array with shape (n,n) or (t,n,n).")


def plot_matrix_heatmap(
    matrix: np.ndarray,
    title: str = "Matrix Heatmap",
    cmap: str = "viridis",
    annotate: bool = False,
    fmt: str = ".2f",
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot a single n x n matrix as a heatmap."""
    m = np.asarray(matrix)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("matrix must be square with shape (n,n).")

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    im = ax.imshow(m, cmap=cmap, aspect="equal")
    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if annotate:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, format(m[i, j], fmt), ha="center", va="center", color="white")

    fig.tight_layout()
    return fig, ax


def plot_posterior_snapshot(
    results: dict[str, np.ndarray],
    time_step: int = 0,
    cmap: str = "viridis",
) -> tuple[plt.Figure, np.ndarray]:
    """Plot posterior mean, variance, and CI width at one time step."""
    mean_3d = _as_3d(results["posterior_mean"])
    var_3d = _as_3d(results["posterior_variance"])
    lo_3d = _as_3d(results["ci_lower"])
    hi_3d = _as_3d(results["ci_upper"])

    t = mean_3d.shape[0]
    if not 0 <= time_step < t:
        raise IndexError(f"time_step out of range [0, {t - 1}].")

    ci_width = hi_3d[time_step] - lo_3d[time_step]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, data, title in [
        (axes[0], mean_3d[time_step], f"Posterior Mean (t={time_step})"),
        (axes[1], var_3d[time_step], f"Posterior Variance (t={time_step})"),
        (axes[2], ci_width, f"Credible Interval Width (t={time_step})"),
    ]:
        im = ax.imshow(data, cmap=cmap, aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig, axes


def plot_entry_posterior_over_time(
    results: dict[str, np.ndarray],
    row: int,
    col: int,
    target_time_index: np.ndarray | None = None,
    observed_matrices: np.ndarray | None = None,
    observed_time_index: np.ndarray | None = None,
    align_posterior_to_observed: bool = True,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot posterior mean/credible band and optionally compare observed data."""
    mean_3d = _as_3d(results["posterior_mean"])
    lo_3d = _as_3d(results["ci_lower"])
    hi_3d = _as_3d(results["ci_upper"])

    t, n, d = mean_3d.shape
    if n != d:
        raise ValueError("posterior matrices must be square.")
    if not (0 <= row < n and 0 <= col < n):
        raise IndexError(f"(row, col)=({row}, {col}) out of bounds for {n}x{n} matrix.")

    if target_time_index is None:
        x_post = np.arange(t, dtype=float)
        x_label = "Time Step"
    else:
        x_post = np.asarray(target_time_index, dtype=float).reshape(-1)
        if x_post.shape[0] != t:
            raise ValueError("target_time_index length must match posterior time dimension.")
        x_label = "Time Index"

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure

    y_post = mean_3d[:, row, col]
    lo_post = lo_3d[:, row, col]
    hi_post = hi_3d[:, row, col]
    x_plot = x_post
    y_plot = y_post
    lo_plot = lo_post
    hi_plot = hi_post

    if observed_matrices is not None:
        obs = np.asarray(observed_matrices)
        if obs.ndim == 2:
            obs = obs[np.newaxis, :, :]
        if obs.ndim != 3 or obs.shape[1] != obs.shape[2]:
            raise ValueError("observed_matrices must have shape (n,n) or (m,n,n).")
        if not (0 <= row < obs.shape[1] and 0 <= col < obs.shape[2]):
            raise IndexError(
                f"(row, col)=({row}, {col}) out of bounds for "
                f"{obs.shape[1]}x{obs.shape[2]} observed matrices."
            )

        y_obs = obs[:, row, col]
        if observed_time_index is None:
            x_obs = np.arange(obs.shape[0], dtype=float)
        else:
            x_obs = np.asarray(observed_time_index, dtype=float).reshape(-1)
            if x_obs.shape[0] != obs.shape[0]:
                raise ValueError(
                    "observed_time_index length must match observed_matrices time dimension."
                )

        if align_posterior_to_observed:
            order = np.argsort(x_post)
            x_post_sorted = x_post[order]
            y_post_sorted = y_post[order]
            lo_post_sorted = lo_post[order]
            hi_post_sorted = hi_post[order]

            in_range = (x_obs >= x_post_sorted[0]) & (x_obs <= x_post_sorted[-1])
            x_plot = x_obs
            y_plot = np.full_like(x_obs, np.nan, dtype=float)
            lo_plot = np.full_like(x_obs, np.nan, dtype=float)
            hi_plot = np.full_like(x_obs, np.nan, dtype=float)
            y_plot[in_range] = np.interp(x_obs[in_range], x_post_sorted, y_post_sorted)
            lo_plot[in_range] = np.interp(x_obs[in_range], x_post_sorted, lo_post_sorted)
            hi_plot[in_range] = np.interp(x_obs[in_range], x_post_sorted, hi_post_sorted)
            x_label = "Observed Time Index"

        ax.plot(
            x_obs,
            y_obs,
            linestyle="--",
            marker="o",
            linewidth=1.5,
            alpha=0.9,
            label=f"Observed [{row},{col}]",
        )

    ax.plot(x_plot, y_plot, linewidth=2, label=f"Posterior mean [{row},{col}]")
    ax.fill_between(x_plot, lo_plot, hi_plot, alpha=0.25, label="Credible interval")
    ax.set_title(f"Posterior Over Time for Entry ({row}, {col})")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    return fig, ax


def show_all() -> None:
    """Convenience wrapper to display pending figures."""
    plt.show()
