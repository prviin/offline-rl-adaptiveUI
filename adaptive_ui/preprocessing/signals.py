from __future__ import annotations
import numpy as np
import pandas as pd

SIGNALS = {
    "pupil": ["pupil"],
    "pupilcorr": ["pupilcorr"],
    "eeg": ["eeg"],
    "fused": ["eeg", "pupil"],
    "fusedcorr": ["eeg", "pupilcorr"],
}
# The paper workflow sets alpha to 1 for unsmoothed signals.
EWMA_ALPHA = 0.4


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "yes", "y", "t", "1.0"})
    )


def flagged(df: pd.DataFrame, flags: list[str]) -> np.ndarray:
    bad = np.zeros(len(df), dtype=bool)
    for flag in flags:
        if flag in df.columns:
            bad |= as_bool(df[flag]).to_numpy()
    return bad


def ewma_by_episode(df: pd.DataFrame, values: pd.Series, alpha: float) -> pd.Series:
    """Smooth within each episode, carrying forward the last available value."""
    out = pd.Series(np.nan, index=df.index)
    for _, idx in df.groupby("episode_id", sort=False).groups.items():
        previous = np.nan
        for i in idx:
            raw = values.at[i]
            if not np.isfinite(raw):
                out.at[i] = previous
                continue
            previous = (
                raw
                if not np.isfinite(previous)
                else alpha * raw + (1 - alpha) * previous
            )
            out.at[i] = previous
    return out


def signal_features(w: pd.DataFrame, comps: pd.DataFrame, signal: str) -> pd.DataFrame:
    df = w[
        [
            "dataset",
            "condition",
            "participant_id",
            "task_id",
            "episode_id",
            "step_index",
            "is_terminal_decision",
        ]
    ].copy()
    df["p_raw_t"] = (comps[SIGNALS[signal]].mean(axis=1) + 1.0) / 2.0
    df["w_t"] = ewma_by_episode(df, df["p_raw_t"], EWMA_ALPHA)
    g = df.groupby("episode_id")
    terminal = as_bool(df["is_terminal_decision"]).to_numpy()
    df["w_next"] = g["w_t"].shift(-1).where(~terminal)
    df["w_lag1"] = g["w_t"].shift(1)
    df["w_lag2"] = g["w_t"].shift(2)
    df["p_raw_lag1"] = g["p_raw_t"].shift(1)
    df["task_num"] = df["task_id"].str.extract("(\\d+)", expand=False).astype(float)
    df["site_ucl"] = df["dataset"].eq("UCL").astype(float)
    df["observed_change"] = df["w_t"] - df["w_next"]
    df["raw_change"] = g["p_raw_t"].shift(-1) - df["p_raw_t"]
    return df
