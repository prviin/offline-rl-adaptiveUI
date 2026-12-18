from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import numpy as np
import pandas as pd
from .schema import (
    FORBIDDEN_STATE_TERMS,
    STATE_DIMENSION,
    STATE_SCHEMA_VERSION,
    validate_feature_groups,
)

KEEP_COLUMNS = [
    "dataset",
    "condition",
    "participant_id",
    "task_id",
    "episode_id",
    "transition_id",
    "step_index",
    "state_target_widget",
    "decision_time_seconds",
    "primary_action_id",
    "primary_action_label",
    "family_action_id",
    "family_action_label",
    "family_valid_action_mask_json",
    "exact_action_id",
    "exact_action_label",
    "exact_action_direction",
    "exact_action_encoding_id",
    "exact_action_target_widget",
    "exact_valid_action_mask_json",
    "exact_selector_required",
    "exact_selector_target_encoding_id",
    "exact_selector_target_encoding_index",
    "exact_selector_candidate_encoding_ids_json",
    "reward_workload_change",
    "cost_adaptation",
    "cost_magnitude",
    "reward_total",
    "workload_change",
    "terminal_workload_component_omitted",
    "done",
]


@dataclass(frozen=True)
class FeatureStat:
    name: str
    feature_group: str
    feature_type: str
    fill_value: float
    center: float
    scale: float
    train_missing_count: int
    train_missing_fraction: float
    all_missing_in_train: bool
    constant_after_imputation: bool
    scale_source: str


def require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def as_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.map(
        lambda value: (
            False
            if value is None or (isinstance(value, float) and np.isnan(value))
            else str(value).strip().lower() in {"1", "true", "yes", "y", "t"}
        )
    ).astype(bool)


def read_transitions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError("Transitions must be Parquet or CSV.")
    require_columns(
        df,
        [
            "participant_id",
            "episode_id",
            "transition_id",
            "step_index",
            "family_action_id",
            "family_action_label",
            "family_valid_action_mask_json",
            "exact_action_id",
            "exact_action_label",
            "exact_valid_action_mask_json",
            "exact_selector_required",
            "exact_selector_target_encoding_index",
            "exact_selector_candidate_encoding_ids_json",
            "reward_total",
            "done",
        ],
        "transitions",
    )
    if df["transition_id"].duplicated().any():
        raise ValueError("transition_id is not unique.")
    if df[["episode_id", "step_index"]].duplicated().any():
        raise ValueError("(episode_id, step_index) is not unique.")
    df = df.copy()
    df["participant_id"] = df["participant_id"].astype(str)
    df["exact_selector_required"] = as_bool_series(df["exact_selector_required"])
    return df


def manifest_state_columns(
    manifest: Mapping[str, Any],
    df: pd.DataFrame,
    *,
    interface_encoding_ids: Sequence[str],
    family_action_labels: Sequence[str],
) -> tuple[list[str], dict[str, list[str]]]:
    observed_schema = str(manifest.get("state_schema_version", ""))
    if observed_schema != STATE_SCHEMA_VERSION:
        raise ValueError(
            f"Dataset state schema {observed_schema!r} is incompatible with the required compact schema {STATE_SCHEMA_VERSION!r}. Regenerate the prepared transition inputs with the required schema."
        )
    state = manifest.get("state")
    if not isinstance(state, dict):
        raise ValueError("Manifest is missing the top-level state object.")
    groups = state.get("feature_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Manifest is missing state.feature_groups.")
    feature_groups: dict[str, list[str]] = {}
    columns: list[str] = []
    for group, values in groups.items():
        if not isinstance(values, list):
            raise ValueError(f"State group {group!r} is not a list.")
        clean = [str(value) for value in values]
        feature_groups[str(group)] = clean
        columns.extend(clean)
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate state columns in dataset manifest.")
    expected_dimension = state.get("dimension")
    if expected_dimension is not None and int(expected_dimension) != len(columns):
        raise ValueError(
            f"Manifest state dimension {expected_dimension} != listed columns {len(columns)}."
        )
    validated_columns = validate_feature_groups(
        feature_groups,
        interface_encoding_ids=interface_encoding_ids,
        family_action_labels=family_action_labels,
    )
    if columns != validated_columns or len(columns) != STATE_DIMENSION:
        raise ValueError(
            "Manifest does not contain the exact compact 49-feature order."
        )
    explicit_order = state.get("feature_order")
    if explicit_order is not None and [str(v) for v in explicit_order] != columns:
        raise ValueError(
            "Manifest state.feature_order differs from feature_groups order."
        )
    next_columns = ["next_" + column for column in columns]
    require_columns(df, columns + next_columns, "transitions")
    leakage = [
        column
        for column in columns
        if any((term in column.lower() for term in FORBIDDEN_STATE_TERMS))
    ]
    if leakage:
        raise ValueError(f"Potential state leakage: {leakage}")
    return (columns, feature_groups)


def manifest_action_schemas(
    manifest: Mapping[str, Any],
) -> tuple[list[str], list[str], list[str], dict[str, int]]:
    family = manifest.get("family_action_schema", {})
    exact = manifest.get("exact_action_schema", {})
    family_labels = [str(v) for v in family.get("labels_in_id_order", [])]
    exact_labels = [str(v) for v in exact.get("labels_in_id_order", [])]
    if not family_labels or not exact_labels:
        raise ValueError("Manifest action schemas are empty.")
    encoding_ids = [
        label.split(":", 1)[1] for label in exact_labels if label.startswith("ADD:")
    ]
    if 2 * len(encoding_ids) + 3 != len(exact_labels):
        raise ValueError("Unexpected exact action schema layout.")
    return (
        family_labels,
        exact_labels,
        encoding_ids,
        {encoding_id: index for (index, encoding_id) in enumerate(encoding_ids)},
    )


def feature_group_lookup(groups: Mapping[str, Sequence[str]]) -> dict[str, str]:
    return {
        str(column): str(group)
        for (group, columns) in groups.items()
        for column in columns
    }


def binary_name_hint(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered == "state_is_absorbing"
        or lowered.startswith("state_target_widget_")
        or lowered.startswith("state_interface_")
        or lowered.startswith("state_previous_family_action_")
        or lowered.endswith("_missing")
        or lowered.endswith("_low_coverage")
        or lowered.endswith("_valid")
        or lowered.endswith("_available")
        or ("_is_" in lowered)
    )


def infer_type(name: str, finite: np.ndarray) -> str:
    if finite.size == 0:
        return "all_missing"
    unique = np.unique(finite)
    if np.isin(unique, [0.0, 1.0]).all() and (
        binary_name_hint(name) or unique.size == 2
    ):
        return "binary"
    return "continuous"


def binary_mode(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    zeros = int(np.sum(values == 0.0))
    ones = int(np.sum(values == 1.0))
    return 1.0 if ones > zeros else 0.0


def fit_preprocessor(
    train: pd.DataFrame, state_columns: Sequence[str], group_lookup: Mapping[str, str]
) -> list[FeatureStat]:
    """Learn fill values and scaling from training states only."""
    stats: list[FeatureStat] = []
    for column in state_columns:
        numeric = pd.to_numeric(train[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        values = numeric.to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        missing = int(np.sum(~np.isfinite(values)))
        feature_type = infer_type(column, finite)
        if feature_type == "all_missing":
            (fill, center, scale, source) = (0.0, 0.0, 1.0, "all_missing_zero")
        elif feature_type == "binary":
            (fill, center, scale, source) = (
                binary_mode(finite),
                0.0,
                1.0,
                "not_scaled",
            )
        else:
            fill = float(np.median(finite))
            center = fill
            (q25, q75) = np.quantile(finite, [0.25, 0.75])
            iqr = float(q75 - q25)
            if math.isfinite(iqr) and iqr > 1e-12:
                (scale, source) = (iqr, "iqr")
            else:
                std = float(np.std(finite, ddof=0))
                if math.isfinite(std) and std > 1e-12:
                    (scale, source) = (std, "std")
                else:
                    (scale, source) = (1.0, "unit")
        imputed = np.where(np.isfinite(values), values, fill)
        stats.append(
            FeatureStat(
                name=column,
                feature_group=group_lookup[column],
                feature_type=feature_type,
                fill_value=float(fill),
                center=float(center),
                scale=float(scale),
                train_missing_count=missing,
                train_missing_fraction=float(missing / len(values))
                if len(values)
                else 0.0,
                all_missing_in_train=feature_type == "all_missing",
                constant_after_imputation=bool(np.unique(imputed).size <= 1),
                scale_source=source,
            )
        )
    return stats


def transform_matrix(
    df: pd.DataFrame, source_columns: Sequence[str], stats: Sequence[FeatureStat]
) -> np.ndarray:
    """Apply saved preprocessing without fitting on the supplied data."""
    if len(source_columns) != len(stats):
        raise ValueError("Feature and preprocessor dimensions disagree.")
    matrix = np.empty((len(df), len(source_columns)), dtype=np.float32)
    for index, (column, stat) in enumerate(zip(source_columns, stats)):
        values = (
            pd.to_numeric(df[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .to_numpy(dtype=float)
        )
        values = np.where(np.isfinite(values), values, stat.fill_value)
        transformed = (values - stat.center) / stat.scale
        if not np.isfinite(transformed).all():
            raise ValueError(f"Non-finite values after transforming {column}.")
        matrix[:, index] = transformed.astype(np.float32)
    return matrix


def parse_json_list(value: Any, name: str) -> list[Any]:
    if isinstance(value, list):
        parsed = value
    elif isinstance(value, np.ndarray):
        parsed = value.tolist()
    elif value is None or (isinstance(value, float) and np.isnan(value)):
        parsed = []
    else:
        text = str(value).strip()
        parsed = [] if not text else json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError(f"{name} must decode to a list.")
    return parsed


def parse_binary_masks(
    series: pd.Series, expected_length: int, name: str
) -> np.ndarray:
    masks: list[np.ndarray] = []
    for value in series:
        parsed = parse_json_list(value, name)
        if len(parsed) != expected_length:
            raise ValueError(
                f"{name} length {len(parsed)} != expected {expected_length}."
            )
        mask = np.asarray(parsed, dtype=np.int8)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{name} contains values outside {{0,1}}.")
        masks.append(mask)
    return np.stack(masks) if masks else np.zeros((0, expected_length), dtype=np.int8)


def selector_masks(
    series: pd.Series, encoding_to_index: Mapping[str, int]
) -> np.ndarray:
    masks: list[np.ndarray] = []
    for value in series:
        mask = np.zeros(len(encoding_to_index), dtype=np.int8)
        for candidate in parse_json_list(
            value, "exact_selector_candidate_encoding_ids_json"
        ):
            encoding_id = str(candidate)
            if encoding_id not in encoding_to_index:
                raise ValueError(f"Unknown selector encoding: {encoding_id}")
            mask[encoding_to_index[encoding_id]] = 1
        masks.append(mask)
    return (
        np.stack(masks)
        if masks
        else np.zeros((0, len(encoding_to_index)), dtype=np.int8)
    )


def safe_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for (key, value) in series.value_counts().items()}


def prepare_role(
    raw: pd.DataFrame,
    fold: int,
    role: str,
    participants: set[str],
    state_columns: Sequence[str],
    stats: Sequence[FeatureStat],
    family_labels: Sequence[str],
    exact_labels: Sequence[str],
    encoding_ids: Sequence[str],
    encoding_to_index: Mapping[str, int],
    family_support: np.ndarray,
    exact_support: np.ndarray,
    selector_support: np.ndarray,
    output_dir: Path,
) -> dict[str, Any]:
    df = raw.loc[raw["participant_id"].isin(participants)].copy()
    df = df.sort_values(["participant_id", "episode_id", "step_index"]).reset_index(
        drop=True
    )
    observed = set(df["participant_id"])
    if observed != participants:
        raise ValueError(
            f"Fold {fold} {role} participant mismatch: missing={sorted(participants - observed)}, extra={sorted(observed - participants)}"
        )
    next_columns = ["next_" + column for column in state_columns]
    state = transform_matrix(df, state_columns, stats)
    next_state = transform_matrix(df, next_columns, stats)
    expected_shape = (len(df), STATE_DIMENSION)
    if state.shape != expected_shape or next_state.shape != expected_shape:
        raise RuntimeError(
            f"Fold {fold} {role}: expected state/next_state shape {expected_shape}, observed {state.shape}/{next_state.shape}."
        )
    family_logical = parse_binary_masks(
        df["family_valid_action_mask_json"], len(family_labels), "family mask"
    )
    exact_logical = parse_binary_masks(
        df["exact_valid_action_mask_json"], len(exact_labels), "exact mask"
    )
    selector_logical = selector_masks(
        df["exact_selector_candidate_encoding_ids_json"], encoding_to_index
    )
    family_available = family_logical * family_support.reshape(1, -1)
    exact_available = exact_logical * exact_support.reshape(1, -1)
    selector_available = selector_logical * selector_support.reshape(1, -1)
    family_action = (
        pd.to_numeric(df["family_action_id"], errors="raise").astype(int).to_numpy()
    )
    exact_action = (
        pd.to_numeric(df["exact_action_id"], errors="raise").astype(int).to_numpy()
    )
    rows = np.arange(len(df))
    family_logically_valid = family_logical[rows, family_action].astype(bool)
    exact_logically_valid = exact_logical[rows, exact_action].astype(bool)
    if not family_logically_valid.all():
        raise ValueError(f"Fold {fold} {role}: family target outside logical mask.")
    if not exact_logically_valid.all():
        raise ValueError(f"Fold {fold} {role}: exact target outside logical mask.")
    family_target_supported = family_support[family_action].astype(bool)
    exact_target_supported = exact_support[exact_action].astype(bool)
    selector_required = as_bool_series(df["exact_selector_required"]).to_numpy(
        dtype=bool
    )
    selector_target = (
        pd.to_numeric(df["exact_selector_target_encoding_index"], errors="coerce")
        .fillna(-1)
        .astype(int)
        .to_numpy()
    )
    selector_target_supported = np.ones(len(df), dtype=bool)
    required_rows = np.flatnonzero(selector_required)
    if len(required_rows):
        required_targets = selector_target[required_rows]
        if required_targets.min() < 0 or required_targets.max() >= len(encoding_ids):
            raise ValueError(f"Fold {fold} {role}: selector target outside schema.")
        if not selector_logical[required_rows, required_targets].astype(bool).all():
            raise ValueError(
                f"Fold {fold} {role}: selector target outside candidate set."
            )
        selector_target_supported[required_rows] = selector_support[
            required_targets
        ].astype(bool)
    keep = [column for column in KEEP_COLUMNS if column in df.columns]
    table = df[keep].copy()
    table.insert(0, "fold", fold)
    table.insert(1, "split_role", role)
    table["family_available_action_mask_json"] = [
        json.dumps(row.astype(int).tolist(), separators=(",", ":"))
        for row in family_available
    ]
    table["exact_available_action_mask_json"] = [
        json.dumps(row.astype(int).tolist(), separators=(",", ":"))
        for row in exact_available
    ]
    table["selector_logical_candidate_mask_json"] = [
        json.dumps(row.astype(int).tolist(), separators=(",", ":"))
        for row in selector_logical
    ]
    table["selector_available_candidate_mask_json"] = [
        json.dumps(row.astype(int).tolist(), separators=(",", ":"))
        for row in selector_available
    ]
    table["family_target_supported"] = family_target_supported
    table["exact_target_supported"] = exact_target_supported
    table["selector_target_supported"] = selector_target_supported
    table = pd.concat(
        [
            table,
            pd.DataFrame(state, columns=state_columns),
            pd.DataFrame(next_state, columns=next_columns),
        ],
        axis=1,
    )
    parquet_path = output_dir / f"{role}.parquet"
    table.to_parquet(parquet_path, index=False)
    reward = pd.to_numeric(df["reward_total"], errors="raise").to_numpy(
        dtype=np.float32
    )
    done = pd.to_numeric(df["done"], errors="raise").to_numpy(dtype=np.int8)
    npz_path = output_dir / f"{role}_arrays.npz"
    np.savez_compressed(
        npz_path,
        state=state,
        next_state=next_state,
        reward=reward,
        done=done,
        family_action=family_action.astype(np.int64),
        family_logical_mask=family_logical,
        family_support_mask=family_support.astype(np.int8),
        family_available_mask=family_available.astype(np.int8),
        family_target_supported=family_target_supported.astype(np.int8),
        exact_action=exact_action.astype(np.int64),
        exact_logical_mask=exact_logical,
        exact_support_mask=exact_support.astype(np.int8),
        exact_available_mask=exact_available.astype(np.int8),
        exact_target_supported=exact_target_supported.astype(np.int8),
        selector_required=selector_required.astype(np.int8),
        selector_target=selector_target.astype(np.int64),
        selector_logical_mask=selector_logical,
        selector_support_mask=selector_support.astype(np.int8),
        selector_available_mask=selector_available.astype(np.int8),
        selector_target_supported=selector_target_supported.astype(np.int8),
        transition_id=np.asarray(df["transition_id"].astype(str), dtype=str),
        episode_id=np.asarray(df["episode_id"].astype(str), dtype=str),
        participant_id=np.asarray(df["participant_id"].astype(str), dtype=str),
        state_feature_names=np.asarray(state_columns, dtype=str),
        family_action_labels=np.asarray(family_labels, dtype=str),
        exact_action_labels=np.asarray(exact_labels, dtype=str),
        selector_encoding_ids=np.asarray(encoding_ids, dtype=str),
        state_schema_version=np.asarray([STATE_SCHEMA_VERSION], dtype=str),
    )
    return {
        "fold": fold,
        "role": role,
        "n_rows": int(len(df)),
        "n_participants": int(df["participant_id"].nunique()),
        "n_episodes": int(df["episode_id"].nunique()),
        "n_terminal": int(done.sum()),
        "reward_mean": float(np.mean(reward)),
        "reward_std": float(np.std(reward, ddof=1)),
        "family_target_unsupported_rows": int((~family_target_supported).sum()),
        "exact_target_unsupported_rows": int((~exact_target_supported).sum()),
        "selector_required_rows": int(selector_required.sum()),
        "selector_target_unsupported_rows": int(
            (selector_required & ~selector_target_supported).sum()
        ),
        "family_action_counts": safe_counts(df["family_action_label"]),
        "exact_action_counts": safe_counts(df["exact_action_label"]),
        "all_transformed_values_finite": bool(
            np.isfinite(state).all() and np.isfinite(next_state).all()
        ),
        "output_parquet": str(parquet_path),
        "output_npz": str(npz_path),
    }
