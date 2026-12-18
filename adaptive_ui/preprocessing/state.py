from __future__ import annotations
from .history import add_causal_workload_history

COLS = ["state_mental_workload_current", "state_mental_workload_recent_slope"]
NEXT = [c.replace("state_", "next_state_", 1) for c in COLS]


def workload_history(df):
    return add_causal_workload_history(df, history_steps=3)


def state_lookup(w, comp, reward_builder, alpha):
    """Return workload level and slope for current and next states."""
    reward_builder.EWMA_ALPHA = alpha
    values = reward_builder.signal_features(w, comp, "fused")
    values = workload_history(values.rename(columns={"w_t": "mental_workload_current"}))
    values[COLS[0]] = values.mental_workload_current
    values[COLS[1]] = values.mental_workload_recent_slope
    for col, nxt in zip(COLS, NEXT):
        values[nxt] = values.groupby("episode_id")[col].shift(-1)
        # Terminal decisions have no next observed state.
        values.loc[reward_builder.as_bool(w.is_terminal_decision), nxt] = 0.0
    return values.set_index(["episode_id", "step_index"])[COLS + NEXT]
