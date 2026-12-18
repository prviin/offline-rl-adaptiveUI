from __future__ import annotations
import numpy as np
import pandas as pd


def add_causal_workload_history(df: pd.DataFrame, history_steps: int) -> pd.DataFrame:
    """Compute a rolling mean and slope from current and earlier observations."""
    if history_steps < 1:
        raise ValueError("--workload-history-steps must be >= 1")
    out = df.copy()
    out["mental_workload_recent_mean"] = np.nan
    out["mental_workload_recent_slope"] = np.nan
    for _, indices in out.groupby("episode_id", sort=False).groups.items():
        idx = list(indices)
        values = out.loc[idx, "mental_workload_current"].to_numpy(dtype=float)
        means = np.full(len(values), np.nan, dtype=float)
        slopes = np.full(len(values), np.nan, dtype=float)
        for i in range(len(values)):
            start = max(0, i - history_steps + 1)
            history = values[start : i + 1]
            finite = np.isfinite(history)
            if finite.any():
                means[i] = float(np.mean(history[finite]))
            if finite.sum() >= 2:
                x = np.arange(len(history), dtype=float)[finite]
                y = history[finite]
                x_centered = x - x.mean()
                denom = float(np.sum(x_centered**2))
                if denom > 0:
                    slopes[i] = float(np.sum(x_centered * (y - y.mean())) / denom)
        out.loc[idx, "mental_workload_recent_mean"] = means
        out.loc[idx, "mental_workload_recent_slope"] = slopes
    return out
