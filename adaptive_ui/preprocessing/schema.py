from __future__ import annotations
import re
from collections.abc import Mapping, Sequence

STATE_SCHEMA_VERSION = "react_state_compact_v4"
STATE_DIMENSION = 49
N_POLICY_ENCODINGS = 16
STATE_GROUP_ORDER = (
    "context",
    "interface",
    "history",
    "workload",
    "eye",
    "eeg",
    "quality",
)
STATE_GROUP_SIZES = {
    "context": 4,
    "interface": 16,
    "history": 14,
    "workload": 2,
    "eye": 5,
    "eeg": 4,
    "quality": 4,
}
TARGET_WIDGETS = ("distributionChart", "networkChart", "timelineChart")
COMPACT_EYE_FEATURES = (
    "eye_fixation_rate_baseline_delta",
    "eye_mean_fixation_duration_baseline_delta",
    "eye_scanpath_length_baseline_delta",
    "eye_mean_distance_from_centroid_baseline_delta",
    "eye_pupil_log_lfhf_bw_baseline_delta",
)
COMPACT_EEG_FEATURES = (
    "eeg_theta_frontal_central_log_baseline_delta",
    "eeg_alpha_posterior_log_baseline_delta",
    "eeg_tar_baseline_delta",
    "eeg_engagement_index_log_baseline_delta",
)
COMPACT_QUALITY_FEATURES = (
    "eye_window_missing",
    "eye_window_low_coverage",
    "eeg_window_missing",
    "eeg_window_low_coverage",
)
FORBIDDEN_STATE_TERMS = (
    "participant",
    "condition",
    "assigned_frequency",
    "accuracy",
    "completion_time",
    "reaction_time",
    "outcome",
    "future",
    "schedule",
    "protocol_phase",
    "decision_grid_phase",
)


def sanitized_feature_name(name: str) -> str:
    value = re.sub("[^A-Za-z0-9_]+", "_", name)
    return re.sub("_+", "_", value).strip("_")


def state_name(name: str) -> str:
    return "state_" + sanitized_feature_name(name)


def _unchecked_feature_groups(
    interface_encoding_ids: Sequence[str], family_action_labels: Sequence[str]
) -> dict[str, list[str]]:
    return {
        "context": [
            state_name("is_absorbing"),
            *(state_name(f"target_widget_{widget}") for widget in TARGET_WIDGETS),
        ],
        "interface": [
            state_name(f"interface_{encoding_id}")
            for encoding_id in interface_encoding_ids
        ],
        "history": [
            state_name("time_since_last_effective_change_normalized"),
            state_name("time_since_last_effective_change_missing"),
            state_name("recent_effective_change_rate"),
            *(
                state_name(f"previous_family_action_{label}")
                for label in family_action_labels
            ),
        ],
        "workload": [
            state_name("mental_workload_current"),
            state_name("mental_workload_recent_slope"),
        ],
        "eye": [state_name(column) for column in COMPACT_EYE_FEATURES],
        "eeg": [state_name(column) for column in COMPACT_EEG_FEATURES],
        "quality": [state_name(column) for column in COMPACT_QUALITY_FEATURES],
    }


def validate_feature_groups(
    feature_groups: Mapping[str, Sequence[str]],
    *,
    interface_encoding_ids: Sequence[str],
    family_action_labels: Sequence[str],
) -> list[str]:
    actual_group_order = tuple(feature_groups)
    if actual_group_order != STATE_GROUP_ORDER:
        raise ValueError(
            f"State group order {actual_group_order} != {STATE_GROUP_ORDER}."
        )
    if len(interface_encoding_ids) != N_POLICY_ENCODINGS:
        raise ValueError(
            f"The compact policy state requires exactly {N_POLICY_ENCODINGS} registered interface encodings; observed {len(interface_encoding_ids)}."
        )
    if len(set(interface_encoding_ids)) != len(interface_encoding_ids):
        raise ValueError("The encoding registry contains duplicate policy encodings.")
    if len(family_action_labels) != 11 or len(set(family_action_labels)) != 11:
        raise ValueError(
            "The compact policy state requires exactly 11 unique semantic actions for previous-action history."
        )
    expected = _unchecked_feature_groups(interface_encoding_ids, family_action_labels)
    for group in STATE_GROUP_ORDER:
        actual = [str(value) for value in feature_groups[group]]
        if actual != expected[group]:
            raise ValueError(
                f"Compact state group {group!r} differs from the canonical order. Expected={expected[group]}, observed={actual}."
            )
        if len(actual) != STATE_GROUP_SIZES[group]:
            raise ValueError(
                f"Compact state group {group!r} has {len(actual)} features; expected {STATE_GROUP_SIZES[group]}."
            )
    columns = [
        str(column) for group in STATE_GROUP_ORDER for column in feature_groups[group]
    ]
    if len(columns) != STATE_DIMENSION:
        raise ValueError(
            f"Compact state has {len(columns)} features; expected {STATE_DIMENSION}."
        )
    if len(columns) != len(set(columns)):
        raise ValueError("Compact state contains duplicate feature names.")
    leakage = [
        column
        for column in columns
        if any((term in column.lower() for term in FORBIDDEN_STATE_TERMS))
    ]
    if leakage:
        raise ValueError(f"Potential leakage fields in compact state: {leakage}")
    return columns
