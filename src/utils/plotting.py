"""Plotting helpers for learning curves, Q-value traces, greedy strip plots, and bias plots."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def moving_average(values: Sequence[float] | np.ndarray, window: int = 20) -> np.ndarray:
    """Compute a causal rolling mean matching the experimental notebooks."""
    return pd.Series(values).rolling(window, min_periods=1).mean().to_numpy()


def compute_seed_band(
    seed_series: Sequence[Sequence[float] | np.ndarray],
    window: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean, min, and max bands across smoothed per-seed trajectories."""
    smoothed = np.array([moving_average(s, window) for s in seed_series])
    return smoothed.mean(axis=0), smoothed.min(axis=0), smoothed.max(axis=0)


def plot_learning_curves(
    ax: plt.Axes,
    series_by_variant: Mapping[str, Sequence[Sequence[float]]],
    colors: Mapping[str, str],
    ylabel: str,
    title: str,
    window: int = 20,
    xlabel: str = "episode",
    target_score: float | None = None,
) -> None:
    """Plot mean learning curves with shaded min-max seed bands."""
    for name, curves in series_by_variant.items():
        mean, lo, hi = compute_seed_band(curves, window=window)
        x = np.arange(1, len(mean) + 1)
        color = colors.get(name)
        ax.plot(x, mean, lw=2, color=color, label=name)
        ax.fill_between(x, lo, hi, color=color, alpha=0.2)
    if target_score is not None:
        ax.axhline(target_score, ls="--", c="k", lw=1, label=f"solved ({target_score:g})")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(loc="upper left", fontsize=8)


def plot_greedy_strip(
    ax: plt.Axes,
    returns_by_variant: Mapping[str, Iterable[np.ndarray]],
    colors: Mapping[str, str],
    title: str,
    target_score: float | None = None,
    seed: int = 0,
) -> None:
    """Plot per-episode greedy evaluation returns alongside the across-seed mean diamond."""
    rng = np.random.default_rng(seed)
    names = list(returns_by_variant.keys())
    for k, name in enumerate(names):
        r = np.concatenate([np.asarray(arr) for arr in returns_by_variant[name]])
        ax.scatter(r, k + rng.uniform(-0.15, 0.15, len(r)), s=14, color=colors.get(name), alpha=0.6)
        ax.plot(r.mean(), k, "D", ms=8, mfc="white", mec="k")
    if target_score is not None:
        ax.axvline(target_score, c="k", ls="--", lw=1, label=f"solved ({target_score:g})")
        ax.legend(loc="best", fontsize=8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set(xlabel="greedy return", title=title)


def plot_bias_scatter(
    ax: plt.Axes,
    bias_by_variant: Mapping[str, Sequence[float]],
    colors: Mapping[str, str],
    title: str = "Value-estimation bias of the greedy policy",
) -> None:
    """Plot per-seed value-estimation bias dots and across-seed mean diamond."""
    names = list(bias_by_variant.keys())
    for k, name in enumerate(names):
        vals = bias_by_variant[name]
        ax.scatter(vals, [k] * len(vals), color=colors.get(name), s=40)
        ax.plot(np.mean(vals), k, "D", ms=9, mfc="white", mec="k")
    ax.axvline(0, c="k", lw=1)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set(xlabel="bias = mean(Q(s, a) - G)   (> 0: overestimation)", title=title)
