from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise ImportError(
        "PyTorch is required for policy training. Install it in the active environment."
    ) from exc
SCRIPT_VERSION = "1.0.0"
RESULT_SCHEMA_VERSION = "react_masked_offline_rl_v1"
DEFAULT_FOLDS_DIR = Path("data/model_folds")
DEFAULT_OUTPUT_DIR = Path("results/offline_rl")
DEFAULT_ALGORITHMS = "cql,iql"
DEFAULT_SEEDS = "42,43,44"
SUPPORTED_ALGORITHMS = ("cql", "iql")
ROLE_NAMES = ("train", "validation")


@dataclass(frozen=True)
class TrainConfig:
    hidden_sizes: tuple[int, ...]
    learning_rate: float
    actor_learning_rate: float
    weight_decay: float
    batch_size: int
    training_steps: int
    validation_every: int
    checkpoint_every: int
    gamma: float
    target_tau: float
    gradient_clip_norm: float
    sampling: str
    reward_scale: float
    cql_alpha: float
    expectile_tau: float
    awr_beta: float
    awr_max_weight: float
    policy_temperature: float


@dataclass
class FoldArrays:
    """One split with N decisions, F features, and A actions (F=49, A=11).

    States have shape (N, F). Masks have shape (N, A), with True allowing an action.
    Rewards, terminal flags, action IDs, and row identifiers have shape (N,).
    target_supported marks logged actions seen in the training fold.
    """

    state: np.ndarray
    next_state: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    action: np.ndarray
    available_mask: np.ndarray
    next_available_mask: np.ndarray
    target_supported: np.ndarray
    transition_id: np.ndarray
    episode_id: np.ndarray
    participant_id: np.ndarray
    feature_names: list[str]
    action_labels: list[str]
    noop_action_id: int


@dataclass
class TorchFold:
    """FoldArrays as device tensors, plus a sampling probability for each row."""

    state: torch.Tensor
    next_state: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    action: torch.Tensor
    available_mask: torch.Tensor
    next_available_mask: torch.Tensor
    target_supported: torch.Tensor
    sampling_probabilities: torch.Tensor


class MLP(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, hidden_sizes: Sequence[int]
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(previous, hidden))
            layers.append(nn.ReLU())
            previous = hidden
        layers.append(nn.Linear(previous, output_dim))
        self.network = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(module.bias)
        final = self.network[-1]
        if isinstance(final, nn.Linear):
            nn.init.orthogonal_(final.weight, gain=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class CQLBundle:
    def __init__(
        self, input_dim: int, n_actions: int, config: TrainConfig, device: torch.device
    ) -> None:
        self.q1 = MLP(input_dim, n_actions, config.hidden_sizes).to(device)
        self.q2 = MLP(input_dim, n_actions, config.hidden_sizes).to(device)
        self.target_q1 = copy.deepcopy(self.q1).to(device)
        self.target_q2 = copy.deepcopy(self.q2).to(device)
        self.target_q1.requires_grad_(False)
        self.target_q2.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )


class IQLBundle:
    def __init__(
        self, input_dim: int, n_actions: int, config: TrainConfig, device: torch.device
    ) -> None:
        self.q1 = MLP(input_dim, n_actions, config.hidden_sizes).to(device)
        self.q2 = MLP(input_dim, n_actions, config.hidden_sizes).to(device)
        self.target_q1 = copy.deepcopy(self.q1).to(device)
        self.target_q2 = copy.deepcopy(self.q2).to(device)
        self.target_q1.requires_grad_(False)
        self.target_q2.requires_grad_(False)
        self.value = MLP(input_dim, 1, config.hidden_sizes).to(device)
        self.actor = MLP(input_dim, n_actions, config.hidden_sizes).to(device)
        self.q_optimizer = torch.optim.AdamW(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.value_optimizer = torch.optim.AdamW(
            self.value.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=config.actor_learning_rate,
            weight_decay=config.weight_decay,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train masked CQL and IQL policies.")
    parser.add_argument("--folds-dir", type=Path, default=DEFAULT_FOLDS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--folds", type=str, default="all", help="Comma-separated fold IDs, or 'all'."
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default=DEFAULT_ALGORITHMS,
        help="Comma-separated algorithms from: cql,iql; or 'all'.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=DEFAULT_SEEDS,
        help="Comma-separated random seeds. Default: 42,43,44.",
    )
    parser.add_argument(
        "--hidden-sizes",
        type=str,
        default="256,256",
        help="Comma-separated hidden dimensions. Default: 256,256.",
    )
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--actor-learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--training-steps", type=int, default=3000)
    parser.add_argument("--validation-every", type=int, default=250)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-tau", type=float, default=0.005)
    parser.add_argument("--gradient-clip-norm", type=float, default=10.0)
    parser.add_argument(
        "--sampling",
        choices=["participant_balanced", "transition_uniform"],
        default="participant_balanced",
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=1.0,
        help="Multiplicative scale applied to reward during optimization only.",
    )
    parser.add_argument(
        "--cql-alpha",
        type=float,
        default=0.1,
        help="Conservative penalty weight for CQL.",
    )
    parser.add_argument("--expectile-tau", type=float, default=0.7)
    parser.add_argument("--awr-beta", type=float, default=3.0)
    parser.add_argument("--awr-max-weight", type=float, default=100.0)
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=1.0,
        help="Temperature used only to save diagnostic policy probabilities. The primary deployment policy is masked argmax.",
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing result directory."
    )
    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for (key, item) in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_int_list(text: str, name: str) -> list[int]:
    values: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"{name} must contain integers: {text!r}") from exc
        values.append(value)
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} contains duplicates: {values}")
    return values


def parse_hidden_sizes(text: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"--hidden-sizes must contain integers: {text!r}") from exc
        if value <= 0:
            raise ValueError("Every hidden size must be positive.")
        values.append(value)
    if not values:
        raise ValueError("--hidden-sizes cannot be empty.")
    return tuple(values)


def parse_algorithms(text: str) -> list[str]:
    if text.strip().lower() == "all":
        return list(SUPPORTED_ALGORITHMS)
    values = [token.strip().lower() for token in text.split(",") if token.strip()]
    if not values:
        raise ValueError("--algorithms cannot be empty.")
    unknown = sorted(set(values) - set(SUPPORTED_ALGORITHMS))
    if unknown:
        raise ValueError(f"Unsupported algorithms: {unknown}")
    if len(values) != len(set(values)):
        raise ValueError(f"--algorithms contains duplicates: {values}")
    return values


def discover_folds(folds_dir: Path, requested: str) -> list[int]:
    available: list[int] = []
    for path in folds_dir.glob("fold_*"):
        if not path.is_dir():
            continue
        suffix = path.name.removeprefix("fold_")
        if suffix.isdigit():
            available.append(int(suffix))
    available = sorted(set(available))
    if not available:
        raise FileNotFoundError(f"No fold_* directories found in {folds_dir}.")
    if requested.strip().lower() == "all":
        return available
    selected = parse_int_list(requested, "--folds")
    missing = sorted(set(selected) - set(available))
    if missing:
        raise ValueError(f"Requested folds do not exist: {missing}")
    return selected


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but is unavailable.")
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")
    return torch.device(requested)


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def participant_sampling_probabilities(
    participants: np.ndarray, eligible: np.ndarray, sampling: str
) -> np.ndarray:
    """Give participants equal sampling weight despite different episode lengths."""
    probabilities = np.zeros(len(participants), dtype=np.float64)
    eligible_indices = np.flatnonzero(eligible)
    if len(eligible_indices) == 0:
        raise ValueError("No eligible training transitions.")
    if sampling == "transition_uniform":
        probabilities[eligible_indices] = 1.0 / len(eligible_indices)
        return probabilities
    selected_participants = participants[eligible_indices]
    (unique, counts) = np.unique(selected_participants, return_counts=True)
    count_lookup = dict(zip(unique.tolist(), counts.tolist()))
    weights = np.asarray(
        [1.0 / count_lookup[value] for value in selected_participants], dtype=np.float64
    )
    weights /= weights.sum()
    probabilities[eligible_indices] = weights
    return probabilities


def derive_next_masks(
    available_mask: np.ndarray,
    episode_id: np.ndarray,
    done: np.ndarray,
    noop_action_id: int,
) -> np.ndarray:
    next_mask = np.zeros_like(available_mask, dtype=np.int8)
    next_mask[:, noop_action_id] = 1
    for index in range(len(available_mask)):
        if done[index] == 1:
            continue
        next_index = index + 1
        if next_index >= len(available_mask):
            raise ValueError("Non-terminal transition is the final array row.")
        if episode_id[next_index] != episode_id[index]:
            raise ValueError(
                f"Non-terminal transition is not followed by the next row from the same episode: {episode_id[index]}"
            )
        next_mask[index] = available_mask[next_index]
    if (next_mask.sum(axis=1) == 0).any():
        raise ValueError("A derived next-state mask contains no available action.")
    return next_mask


def load_fold_arrays(path: Path, sampling: str) -> tuple[FoldArrays, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    required = {
        "state",
        "next_state",
        "reward",
        "done",
        "family_action",
        "family_available_mask",
        "family_target_supported",
        "transition_id",
        "episode_id",
        "participant_id",
        "state_feature_names",
        "family_action_labels",
    }
    with np.load(path, allow_pickle=False) as payload:
        missing = sorted(required - set(payload.files))
        if missing:
            raise ValueError(f"{path} is missing arrays: {missing}")
        state = np.asarray(payload["state"], dtype=np.float32)
        next_state = np.asarray(payload["next_state"], dtype=np.float32)
        reward = np.asarray(payload["reward"], dtype=np.float32)
        done = np.asarray(payload["done"], dtype=np.int8)
        action = np.asarray(payload["family_action"], dtype=np.int64)
        available_mask = np.asarray(payload["family_available_mask"], dtype=np.int8)
        target_supported = np.asarray(
            payload["family_target_supported"], dtype=np.int8
        ).astype(bool)
        transition_id = np.asarray(payload["transition_id"], dtype=str)
        episode_id = np.asarray(payload["episode_id"], dtype=str)
        participant_id = np.asarray(payload["participant_id"], dtype=str)
        feature_names = [str(value) for value in payload["state_feature_names"]]
        action_labels = [str(value) for value in payload["family_action_labels"]]
    if "NOOP" not in action_labels:
        raise ValueError(f"{path}: family action schema has no NOOP action.")
    noop_action_id = action_labels.index("NOOP")
    if state.ndim != 2 or next_state.shape != state.shape:
        raise ValueError(f"{path}: invalid state or next_state shape.")
    (n_rows, n_features) = state.shape
    n_actions = len(action_labels)
    expected_vector = (n_rows,)
    for name, values in {
        "reward": reward,
        "done": done,
        "action": action,
        "target_supported": target_supported,
        "transition_id": transition_id,
        "episode_id": episode_id,
        "participant_id": participant_id,
    }.items():
        if values.shape != expected_vector:
            raise ValueError(f"{path}: {name} has shape {values.shape}.")
    if available_mask.shape != (n_rows, n_actions):
        raise ValueError(f"{path}: family_available_mask has invalid shape.")
    if n_features != len(feature_names):
        raise ValueError(f"{path}: feature-name dimension mismatch.")
    if not np.isfinite(state).all() or not np.isfinite(next_state).all():
        raise ValueError(f"{path}: state arrays contain non-finite values.")
    if not np.isfinite(reward).all():
        raise ValueError(f"{path}: reward contains non-finite values.")
    if not np.isin(done, [0, 1]).all():
        raise ValueError(f"{path}: done is not binary.")
    if not np.isin(available_mask, [0, 1]).all():
        raise ValueError(f"{path}: action mask is not binary.")
    if (available_mask.sum(axis=1) == 0).any():
        raise ValueError(f"{path}: a row has no available family action.")
    if n_rows and (action.min() < 0 or action.max() >= n_actions):
        raise ValueError(f"{path}: action ID outside schema.")
    row_index = np.arange(n_rows)
    action_available = available_mask[row_index, action].astype(bool)
    if (target_supported & ~action_available).any():
        raise ValueError(f"{path}: a supported target is outside the action mask.")
    terminal_counts = pd.Series(done).groupby(pd.Series(episode_id)).sum()
    if not terminal_counts.eq(1).all():
        raise ValueError(f"{path}: every episode must have exactly one terminal row.")
    next_available_mask = derive_next_masks(
        available_mask, episode_id, done, noop_action_id
    )
    probabilities = participant_sampling_probabilities(
        participant_id, target_supported, sampling
    )
    return (
        FoldArrays(
            state=state,
            next_state=next_state,
            reward=reward,
            done=done,
            action=action,
            available_mask=available_mask,
            next_available_mask=next_available_mask,
            target_supported=target_supported,
            transition_id=transition_id,
            episode_id=episode_id,
            participant_id=participant_id,
            feature_names=feature_names,
            action_labels=action_labels,
            noop_action_id=noop_action_id,
        ),
        probabilities,
    )


def validate_fold_schemas(train: FoldArrays, validation: FoldArrays, fold: int) -> None:
    if train.feature_names != validation.feature_names:
        raise ValueError(f"Fold {fold}: feature order differs across roles.")
    if train.action_labels != validation.action_labels:
        raise ValueError(f"Fold {fold}: action schema differs across roles.")
    if set(train.participant_id) & set(validation.participant_id):
        raise ValueError(
            f"Fold {fold}: participant leakage between train and validation."
        )


def to_torch_fold(
    arrays: FoldArrays, sampling_probabilities: np.ndarray, device: torch.device
) -> TorchFold:
    return TorchFold(
        state=torch.as_tensor(arrays.state, dtype=torch.float32, device=device),
        next_state=torch.as_tensor(
            arrays.next_state, dtype=torch.float32, device=device
        ),
        reward=torch.as_tensor(arrays.reward, dtype=torch.float32, device=device),
        done=torch.as_tensor(arrays.done, dtype=torch.float32, device=device),
        action=torch.as_tensor(arrays.action, dtype=torch.long, device=device),
        available_mask=torch.as_tensor(
            arrays.available_mask, dtype=torch.bool, device=device
        ),
        next_available_mask=torch.as_tensor(
            arrays.next_available_mask, dtype=torch.bool, device=device
        ),
        target_supported=torch.as_tensor(
            arrays.target_supported, dtype=torch.bool, device=device
        ),
        sampling_probabilities=torch.as_tensor(
            sampling_probabilities, dtype=torch.float64, device=device
        ),
    )


def masked_values(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if torch.any(mask.sum(dim=1) == 0):
        raise RuntimeError("A batch contains a row with no available action.")
    return values.masked_fill(~mask, -1000000000.0)


def masked_logsumexp(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(masked_values(values, mask), dim=1)


def gather_action(values: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return values.gather(1, action.unsqueeze(1)).squeeze(1)


def expectile_loss(difference: torch.Tensor, expectile_tau: float) -> torch.Tensor:
    weights = torch.where(
        difference > 0,
        torch.full_like(difference, expectile_tau),
        torch.full_like(difference, 1.0 - expectile_tau),
    )
    return (weights * difference.square()).mean()


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_parameter, source_parameter in zip(
            target.parameters(), source.parameters()
        ):
            target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)


def clip_grad(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    parameters = [parameter for parameter in parameters if parameter.grad is not None]
    if not parameters:
        return 0.0
    value = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
    return float(value.detach().cpu())


def sample_batch_indices(
    data: TorchFold, batch_size: int, generator: torch.Generator
) -> torch.Tensor:
    probabilities = data.sampling_probabilities
    if probabilities.sum() <= 0:
        raise RuntimeError("Training sampling probabilities sum to zero.")
    return torch.multinomial(
        probabilities, num_samples=batch_size, replacement=True, generator=generator
    )


def batch_from_indices(
    data: TorchFold, indices: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Select B decisions: states (B, F), masks (B, A), and other fields (B,).

    action is the logged action index. done=1 marks the end of an episode.
    next_state and next_mask describe the following decision.
    """

    return {
        "state": data.state[indices],
        "next_state": data.next_state[indices],
        "reward": data.reward[indices],
        "done": data.done[indices],
        "action": data.action[indices],
        "mask": data.available_mask[indices],
        "next_mask": data.next_available_mask[indices],
    }


def cql_update(
    bundle: CQLBundle, batch: Mapping[str, torch.Tensor], config: TrainConfig
) -> dict[str, float]:
    """Update Q-values with the CQL penalty on unsupported high action values."""
    q1_all = bundle.q1(batch["state"])
    q2_all = bundle.q2(batch["state"])
    q1_action = gather_action(q1_all, batch["action"])
    q2_action = gather_action(q2_all, batch["action"])
    with torch.no_grad():
        next_q_online = torch.minimum(
            bundle.q1(batch["next_state"]), bundle.q2(batch["next_state"])
        )
        next_action = torch.argmax(
            masked_values(next_q_online, batch["next_mask"]), dim=1
        )
        next_q_target = torch.minimum(
            bundle.target_q1(batch["next_state"]), bundle.target_q2(batch["next_state"])
        )
        next_value = gather_action(next_q_target, next_action)
        target = (
            config.reward_scale * batch["reward"]
            + config.gamma * (1.0 - batch["done"]) * next_value
        )
    td1 = F.smooth_l1_loss(q1_action, target)
    td2 = F.smooth_l1_loss(q2_action, target)
    cql1 = (masked_logsumexp(q1_all, batch["mask"]) - q1_action).mean()
    cql2 = (masked_logsumexp(q2_all, batch["mask"]) - q2_action).mean()
    cql_penalty = 0.5 * (cql1 + cql2)
    td_loss = td1 + td2
    total_loss = td_loss + config.cql_alpha * cql_penalty
    bundle.optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    gradient_norm = clip_grad(
        list(bundle.q1.parameters()) + list(bundle.q2.parameters()),
        config.gradient_clip_norm,
    )
    bundle.optimizer.step()
    soft_update(bundle.target_q1, bundle.q1, config.target_tau)
    soft_update(bundle.target_q2, bundle.q2, config.target_tau)
    return {
        "loss_total": float(total_loss.detach().cpu()),
        "loss_td": float(td_loss.detach().cpu()),
        "loss_cql": float(cql_penalty.detach().cpu()),
        "gradient_norm": gradient_norm,
        "q_data_mean": float(torch.minimum(q1_action, q2_action).detach().mean().cpu()),
        "target_mean": float(target.detach().mean().cpu()),
    }


def iql_update(
    bundle: IQLBundle,
    batch: Mapping[str, torch.Tensor],
    config: TrainConfig,
    conservative_alpha: float,
) -> dict[str, float]:
    """Update the value function, Q-functions, and advantage-weighted policy."""
    with torch.no_grad():
        target_q1_action = gather_action(
            bundle.target_q1(batch["state"]), batch["action"]
        )
        target_q2_action = gather_action(
            bundle.target_q2(batch["state"]), batch["action"]
        )
        target_min_q = torch.minimum(target_q1_action, target_q2_action)
    value = bundle.value(batch["state"]).squeeze(1)
    value_difference = target_min_q - value
    value_loss = expectile_loss(value_difference, config.expectile_tau)
    bundle.value_optimizer.zero_grad(set_to_none=True)
    value_loss.backward()
    value_gradient_norm = clip_grad(
        bundle.value.parameters(), config.gradient_clip_norm
    )
    bundle.value_optimizer.step()
    q1_all = bundle.q1(batch["state"])
    q2_all = bundle.q2(batch["state"])
    q1_action = gather_action(q1_all, batch["action"])
    q2_action = gather_action(q2_all, batch["action"])
    with torch.no_grad():
        next_value = bundle.value(batch["next_state"]).squeeze(1)
        q_target = (
            config.reward_scale * batch["reward"]
            + config.gamma * (1.0 - batch["done"]) * next_value
        )
    q_td1 = F.smooth_l1_loss(q1_action, q_target)
    q_td2 = F.smooth_l1_loss(q2_action, q_target)
    q_td_loss = q_td1 + q_td2
    if conservative_alpha > 0:
        cql1 = (masked_logsumexp(q1_all, batch["mask"]) - q1_action).mean()
        cql2 = (masked_logsumexp(q2_all, batch["mask"]) - q2_action).mean()
        cql_penalty = 0.5 * (cql1 + cql2)
    else:
        cql_penalty = torch.zeros((), device=q_td_loss.device)
    q_loss = q_td_loss + conservative_alpha * cql_penalty
    bundle.q_optimizer.zero_grad(set_to_none=True)
    q_loss.backward()
    q_gradient_norm = clip_grad(
        list(bundle.q1.parameters()) + list(bundle.q2.parameters()),
        config.gradient_clip_norm,
    )
    bundle.q_optimizer.step()
    soft_update(bundle.target_q1, bundle.q1, config.target_tau)
    soft_update(bundle.target_q2, bundle.q2, config.target_tau)
    with torch.no_grad():
        updated_target_q1 = gather_action(
            bundle.target_q1(batch["state"]), batch["action"]
        )
        updated_target_q2 = gather_action(
            bundle.target_q2(batch["state"]), batch["action"]
        )
        updated_min_q = torch.minimum(updated_target_q1, updated_target_q2)
        updated_value = bundle.value(batch["state"]).squeeze(1)
        advantage = updated_min_q - updated_value
        actor_weight = torch.exp(config.awr_beta * advantage).clamp(
            max=config.awr_max_weight
        )
    actor_logits = masked_values(bundle.actor(batch["state"]), batch["mask"])
    actor_nll = F.cross_entropy(actor_logits, batch["action"], reduction="none")
    actor_loss = (actor_weight * actor_nll).mean()
    bundle.actor_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_gradient_norm = clip_grad(
        bundle.actor.parameters(), config.gradient_clip_norm
    )
    bundle.actor_optimizer.step()
    total_loss = value_loss + q_loss + actor_loss
    return {
        "loss_total": float(total_loss.detach().cpu()),
        "loss_value": float(value_loss.detach().cpu()),
        "loss_q_td": float(q_td_loss.detach().cpu()),
        "loss_cql": float(cql_penalty.detach().cpu()),
        "loss_actor": float(actor_loss.detach().cpu()),
        "value_gradient_norm": value_gradient_norm,
        "q_gradient_norm": q_gradient_norm,
        "actor_gradient_norm": actor_gradient_norm,
        "q_data_mean": float(updated_min_q.detach().mean().cpu()),
        "value_mean": float(updated_value.detach().mean().cpu()),
        "advantage_mean": float(advantage.detach().mean().cpu()),
        "advantage_weight_mean": float(actor_weight.detach().mean().cpu()),
        "target_mean": float(q_target.detach().mean().cpu()),
    }


def policy_scores(algorithm: str, bundle: Any, state: torch.Tensor) -> torch.Tensor:
    if algorithm == "cql":
        return torch.minimum(bundle.q1(state), bundle.q2(state))
    if algorithm == "iql":
        return bundle.actor(state)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def validation_losses(
    algorithm: str, bundle: Any, data: TorchFold, config: TrainConfig
) -> dict[str, float]:
    eligible = data.target_supported
    state = data.state[eligible]
    next_state = data.next_state[eligible]
    reward = data.reward[eligible]
    done = data.done[eligible]
    action = data.action[eligible]
    mask = data.available_mask[eligible]
    next_mask = data.next_available_mask[eligible]
    with torch.no_grad():
        if algorithm == "cql":
            q1_all = bundle.q1(state)
            q2_all = bundle.q2(state)
            q1_action = gather_action(q1_all, action)
            q2_action = gather_action(q2_all, action)
            next_online = torch.minimum(bundle.q1(next_state), bundle.q2(next_state))
            next_action = torch.argmax(masked_values(next_online, next_mask), dim=1)
            next_target = torch.minimum(
                bundle.target_q1(next_state), bundle.target_q2(next_state)
            )
            target = config.reward_scale * reward + config.gamma * (
                1 - done
            ) * gather_action(next_target, next_action)
            td_loss = F.smooth_l1_loss(q1_action, target) + F.smooth_l1_loss(
                q2_action, target
            )
            cql_gap = 0.5 * (
                (masked_logsumexp(q1_all, mask) - q1_action).mean()
                + (masked_logsumexp(q2_all, mask) - q2_action).mean()
            )
            return {
                "validation_td_loss": float(td_loss.cpu()),
                "validation_cql_gap": float(cql_gap.cpu()),
            }
        if algorithm == "iql":
            q1_all = bundle.q1(state)
            q2_all = bundle.q2(state)
            q1_action = gather_action(q1_all, action)
            q2_action = gather_action(q2_all, action)
            value = bundle.value(state).squeeze(1)
            next_value = bundle.value(next_state).squeeze(1)
            q_target = (
                config.reward_scale * reward + config.gamma * (1 - done) * next_value
            )
            q_td_loss = F.smooth_l1_loss(q1_action, q_target) + F.smooth_l1_loss(
                q2_action, q_target
            )
            target_min_q = torch.minimum(
                gather_action(bundle.target_q1(state), action),
                gather_action(bundle.target_q2(state), action),
            )
            value_loss = expectile_loss(target_min_q - value, config.expectile_tau)
            actor_logits = masked_values(bundle.actor(state), mask)
            actor_nll = F.cross_entropy(actor_logits, action)
            cql_gap = 0.5 * (
                (masked_logsumexp(q1_all, mask) - q1_action).mean()
                + (masked_logsumexp(q2_all, mask) - q2_action).mean()
            )
            return {
                "validation_q_td_loss": float(q_td_loss.cpu()),
                "validation_value_loss": float(value_loss.cpu()),
                "validation_actor_nll": float(actor_nll.cpu()),
                "validation_cql_gap": float(cql_gap.cpu()),
            }
    raise ValueError(f"Unknown algorithm: {algorithm}")


def policy_diagnostics(
    algorithm: str,
    bundle: Any,
    arrays: FoldArrays,
    data: TorchFold,
    config: TrainConfig,
) -> tuple[dict[str, float], pd.DataFrame]:
    with torch.no_grad():
        scores = policy_scores(algorithm, bundle, data.state)
        masked = masked_values(scores / config.policy_temperature, data.available_mask)
        probabilities = torch.softmax(masked, dim=1)
        prediction = torch.argmax(masked, dim=1)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(
            dim=1
        )
    prediction_np = prediction.cpu().numpy().astype(np.int64)
    probabilities_np = probabilities.cpu().numpy()
    mask_np = data.available_mask.cpu().numpy().astype(bool)
    invalid = ~mask_np[np.arange(len(prediction_np)), prediction_np]
    agreement = prediction_np == arrays.action
    action_rows: list[dict[str, Any]] = []
    for action_id, label in enumerate(arrays.action_labels):
        count = int(np.sum(prediction_np == action_id))
        action_rows.append(
            {
                "action_id": action_id,
                "action_label": label,
                "predicted_count": count,
                "predicted_rate": count / len(prediction_np)
                if len(prediction_np)
                else 0.0,
                "mean_probability": float(probabilities_np[:, action_id].mean()),
                "logged_count": int(np.sum(arrays.action == action_id)),
                "logged_rate": float(np.mean(arrays.action == action_id)),
            }
        )
    metrics = {
        "validation_rows": int(len(prediction_np)),
        "validation_invalid_action_rate": float(invalid.mean()),
        "validation_noop_rate": float(np.mean(prediction_np == arrays.noop_action_id)),
        "validation_adaptation_rate": float(
            np.mean(prediction_np != arrays.noop_action_id)
        ),
        "validation_logged_action_agreement": float(agreement.mean()),
        "validation_policy_entropy": float(entropy.mean().cpu()),
        "validation_max_action_probability": float(
            probabilities.max(dim=1).values.mean().cpu()
        ),
        "validation_mean_available_actions": float(mask_np.sum(axis=1).mean()),
    }
    return (metrics, pd.DataFrame(action_rows))


def build_bundle(
    algorithm: str,
    input_dim: int,
    n_actions: int,
    config: TrainConfig,
    device: torch.device,
) -> Any:
    if algorithm == "cql":
        return CQLBundle(input_dim, n_actions, config, device)
    if algorithm == "iql":
        return IQLBundle(input_dim, n_actions, config, device)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def set_bundle_mode(bundle: Any, training: bool) -> None:
    modules: list[nn.Module] = []
    for value in vars(bundle).values():
        if isinstance(value, nn.Module):
            modules.append(value)
    for module in modules:
        module.train(training)


def checkpoint_payload(
    algorithm: str,
    bundle: Any,
    *,
    fold: int,
    seed: int,
    step: int,
    config: TrainConfig,
    arrays: FoldArrays,
    source_files: Mapping[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "algorithm": algorithm,
        "fold": fold,
        "seed": seed,
        "step": step,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_config": asdict(config),
        "state_dimension": int(arrays.state.shape[1]),
        "n_actions": len(arrays.action_labels),
        "feature_names": arrays.feature_names,
        "action_labels": arrays.action_labels,
        "noop_action_id": arrays.noop_action_id,
        "policy": {
            "primary_action_selection": "masked_argmax",
            "probability_temperature": config.policy_temperature,
            "mask": "family_available_mask",
        },
        "source_files": source_files,
    }
    if algorithm == "cql":
        payload["model_state"] = {
            "q1": bundle.q1.state_dict(),
            "q2": bundle.q2.state_dict(),
            "target_q1": bundle.target_q1.state_dict(),
            "target_q2": bundle.target_q2.state_dict(),
        }
    else:
        payload["model_state"] = {
            "q1": bundle.q1.state_dict(),
            "q2": bundle.q2.state_dict(),
            "target_q1": bundle.target_q1.state_dict(),
            "target_q2": bundle.target_q2.state_dict(),
            "value": bundle.value.state_dict(),
            "actor": bundle.actor.state_dict(),
        }
    return payload


def save_checkpoint(
    algorithm: str,
    bundle: Any,
    run_dir: Path,
    *,
    fold: int,
    seed: int,
    step: int,
    config: TrainConfig,
    arrays: FoldArrays,
    source_files: Mapping[str, Any],
) -> Path:
    path = run_dir / f"checkpoint_step_{step:06d}.pt"
    torch.save(
        checkpoint_payload(
            algorithm,
            bundle,
            fold=fold,
            seed=seed,
            step=step,
            config=config,
            arrays=arrays,
            source_files=source_files,
        ),
        path,
    )
    return path


def train_one_run(
    algorithm: str,
    fold: int,
    seed: int,
    train_arrays: FoldArrays,
    validation_arrays: FoldArrays,
    train_sampling_probabilities: np.ndarray,
    validation_sampling_probabilities: np.ndarray,
    config: TrainConfig,
    device: torch.device,
    run_dir: Path,
    source_files: Mapping[str, Any],
) -> dict[str, Any]:
    """Train one algorithm and seed, saving checkpoints for later selection."""
    set_global_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_data = to_torch_fold(train_arrays, train_sampling_probabilities, device)
    validation_data = to_torch_fold(
        validation_arrays, validation_sampling_probabilities, device
    )
    bundle = build_bundle(
        algorithm,
        input_dim=train_arrays.state.shape[1],
        n_actions=len(train_arrays.action_labels),
        config=config,
        device=device,
    )
    generator_device = device.type if device.type in {"cpu", "cuda"} else "cpu"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)
    history: list[dict[str, Any]] = []
    checkpoint_paths: list[str] = []
    rolling: dict[str, list[float]] = {}
    for step in range(1, config.training_steps + 1):
        set_bundle_mode(bundle, training=True)
        indices = sample_batch_indices(train_data, config.batch_size, generator)
        batch = batch_from_indices(train_data, indices)
        if algorithm == "cql":
            update_metrics = cql_update(bundle, batch, config)
        elif algorithm == "iql":
            update_metrics = iql_update(bundle, batch, config, conservative_alpha=0.0)
        else:
            raise ValueError(algorithm)
        for name, value in update_metrics.items():
            rolling.setdefault(name, []).append(float(value))
        should_validate = (
            step == 1
            or step % config.validation_every == 0
            or step == config.training_steps
        )
        if should_validate:
            set_bundle_mode(bundle, training=False)
            diagnostics = validation_losses(algorithm, bundle, validation_data, config)
            (policy_metrics, _) = policy_diagnostics(
                algorithm, bundle, validation_arrays, validation_data, config
            )
            row: dict[str, Any] = {
                "fold": fold,
                "algorithm": algorithm,
                "seed": seed,
                "step": step,
            }
            for name, values in rolling.items():
                row[f"train_{name}_mean_since_last_validation"] = float(np.mean(values))
            row.update(diagnostics)
            row.update(policy_metrics)
            history.append(row)
            rolling = {}
        should_checkpoint = (
            step % config.checkpoint_every == 0 or step == config.training_steps
        )
        if should_checkpoint:
            checkpoint = save_checkpoint(
                algorithm,
                bundle,
                run_dir,
                fold=fold,
                seed=seed,
                step=step,
                config=config,
                arrays=train_arrays,
                source_files=source_files,
            )
            checkpoint_paths.append(str(checkpoint))
    history_table = pd.DataFrame(history)
    history_table.to_csv(run_dir / "training_history.csv", index=False)
    set_bundle_mode(bundle, training=False)
    (final_policy_metrics, action_table) = policy_diagnostics(
        algorithm, bundle, validation_arrays, validation_data, config
    )
    final_losses = validation_losses(algorithm, bundle, validation_data, config)
    action_table.to_csv(
        run_dir / "final_validation_action_distribution.csv", index=False
    )
    final_checkpoint = Path(checkpoint_paths[-1])
    shutil.copy2(final_checkpoint, run_dir / "final.pt")
    run_manifest = {
        "script_version": SCRIPT_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": algorithm,
        "fold": fold,
        "seed": seed,
        "device": str(device),
        "train_config": asdict(config),
        "source_files": source_files,
        "train": {
            "n_rows": len(train_arrays.state),
            "n_participants": int(np.unique(train_arrays.participant_id).size),
            "n_episodes": int(np.unique(train_arrays.episode_id).size),
            "reward_mean": float(train_arrays.reward.mean()),
            "reward_std": float(train_arrays.reward.std(ddof=1)),
        },
        "validation": {
            "n_rows": len(validation_arrays.state),
            "n_participants": int(np.unique(validation_arrays.participant_id).size),
            "n_episodes": int(np.unique(validation_arrays.episode_id).size),
            **final_losses,
            **final_policy_metrics,
        },
        "checkpoints": checkpoint_paths,
        "checkpoint_selection": "Performed after training using validation FQE.",
        "test_partition_used": False,
        "scientific_notes": [
            "Logged randomized actions are outcome-bearing treatments, not imitation targets for policy quality.",
            "Behavior agreement is diagnostic only and must not select the policy.",
            "Final policy value must be estimated with held-out-participant FQE.",
            "The primary action rule is masked argmax.",
        ],
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(json_safe(run_manifest), indent=2), encoding="utf-8"
    )
    summary = {
        "fold": fold,
        "algorithm": algorithm,
        "seed": seed,
        "training_steps": config.training_steps,
        "n_checkpoints": len(checkpoint_paths),
        "final_checkpoint": str(run_dir / "final.pt"),
        **final_losses,
        **final_policy_metrics,
    }
    return summary


def validate_args(args: argparse.Namespace) -> TrainConfig:
    hidden_sizes = parse_hidden_sizes(args.hidden_sizes)
    positive_values = {
        "--learning-rate": args.learning_rate,
        "--actor-learning-rate": args.actor_learning_rate,
        "--batch-size": args.batch_size,
        "--training-steps": args.training_steps,
        "--validation-every": args.validation_every,
        "--checkpoint-every": args.checkpoint_every,
        "--gradient-clip-norm": args.gradient_clip_norm,
        "--reward-scale": args.reward_scale,
        "--policy-temperature": args.policy_temperature,
        "--awr-max-weight": args.awr_max_weight,
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
    nonnegative_values = {
        "--weight-decay": args.weight_decay,
        "--cql-alpha": args.cql_alpha,
        "--awr-beta": args.awr_beta,
    }
    for name, value in nonnegative_values.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative.")
    if not 0 < args.gamma <= 1:
        raise ValueError("--gamma must be in (0, 1].")
    if not 0 < args.target_tau <= 1:
        raise ValueError("--target-tau must be in (0, 1].")
    if not 0 < args.expectile_tau < 1:
        raise ValueError("--expectile-tau must be in (0, 1).")
    return TrainConfig(
        hidden_sizes=hidden_sizes,
        learning_rate=float(args.learning_rate),
        actor_learning_rate=float(args.actor_learning_rate),
        weight_decay=float(args.weight_decay),
        batch_size=int(args.batch_size),
        training_steps=int(args.training_steps),
        validation_every=int(args.validation_every),
        checkpoint_every=int(args.checkpoint_every),
        gamma=float(args.gamma),
        target_tau=float(args.target_tau),
        gradient_clip_norm=float(args.gradient_clip_norm),
        sampling=str(args.sampling),
        reward_scale=float(args.reward_scale),
        cql_alpha=float(args.cql_alpha),
        expectile_tau=float(args.expectile_tau),
        awr_beta=float(args.awr_beta),
        awr_max_weight=float(args.awr_max_weight),
        policy_temperature=float(args.policy_temperature),
    )


def main() -> None:
    args = parse_args()
    config = validate_args(args)
    folds = discover_folds(args.folds_dir, args.folds)
    algorithms = parse_algorithms(args.algorithms)
    seeds = parse_int_list(args.seeds, "--seeds")
    device = resolve_device(args.device)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"{args.output_dir} is not empty. Use --overwrite to replace it."
            )
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Folds: {folds}")
    print(f"Algorithms: {algorithms}")
    print(f"Seeds: {seeds}")
    print(f"Training steps: {config.training_steps}")
    print()
    summaries: list[dict[str, Any]] = []
    source_hashes: dict[str, Any] = {}
    for fold in folds:
        fold_dir = args.folds_dir / f"fold_{fold}"
        train_path = fold_dir / "train_arrays.npz"
        validation_path = fold_dir / "validation_arrays.npz"
        fold_manifest_path = fold_dir / "fold_manifest.json"
        (train_arrays, train_probabilities) = load_fold_arrays(
            train_path, config.sampling
        )
        (validation_arrays, validation_probabilities) = load_fold_arrays(
            validation_path, "transition_uniform"
        )
        validate_fold_schemas(train_arrays, validation_arrays, fold)
        source_files = {
            "train_arrays": {
                "path": str(train_path),
                "sha256": sha256_file(train_path),
            },
            "validation_arrays": {
                "path": str(validation_path),
                "sha256": sha256_file(validation_path),
            },
            "fold_manifest": {
                "path": str(fold_manifest_path),
                "sha256": sha256_file(fold_manifest_path)
                if fold_manifest_path.exists()
                else None,
            },
        }
        source_hashes[str(fold)] = source_files
        for algorithm in algorithms:
            for seed in seeds:
                run_dir = args.output_dir / f"fold_{fold}" / algorithm / f"seed_{seed}"
                summary = train_one_run(
                    algorithm=algorithm,
                    fold=fold,
                    seed=seed,
                    train_arrays=train_arrays,
                    validation_arrays=validation_arrays,
                    train_sampling_probabilities=train_probabilities,
                    validation_sampling_probabilities=validation_probabilities,
                    config=config,
                    device=device,
                    run_dir=run_dir,
                    source_files=source_files,
                )
                summaries.append(summary)
                print(
                    f"Fold {fold}, {algorithm}, seed {seed}: noop={summary['validation_noop_rate']:.4f}, adapt={summary['validation_adaptation_rate']:.4f}, invalid={summary['validation_invalid_action_rate']:.4f}"
                )
    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(args.output_dir / "run_summary.csv", index=False)
    aggregate_columns = [
        "validation_noop_rate",
        "validation_adaptation_rate",
        "validation_logged_action_agreement",
        "validation_policy_entropy",
        "validation_max_action_probability",
        "validation_invalid_action_rate",
    ]
    available_aggregate = [
        column for column in aggregate_columns if column in summary_table.columns
    ]
    aggregate_rows: list[dict[str, Any]] = []
    for algorithm, group in summary_table.groupby("algorithm", sort=True):
        row: dict[str, Any] = {"algorithm": algorithm, "n_runs": int(len(group))}
        for column in available_aggregate:
            row[column + "_mean"] = float(group[column].mean())
            row[column + "_std"] = (
                float(group[column].std(ddof=1)) if len(group) > 1 else 0.0
            )
        aggregate_rows.append(row)
    aggregate_table = pd.DataFrame(aggregate_rows)
    aggregate_table.to_csv(
        args.output_dir / "validation_diagnostic_summary.csv", index=False
    )
    manifest = {
        "script_version": SCRIPT_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "folds": folds,
        "algorithms": algorithms,
        "seeds": seeds,
        "train_config": asdict(config),
        "source_files": source_hashes,
        "outputs": {
            "run_summary": str(args.output_dir / "run_summary.csv"),
            "validation_diagnostic_summary": str(
                args.output_dir / "validation_diagnostic_summary.csv"
            ),
        },
        "selection_protocol": {
            "step_08": "Train fixed-step checkpoints; do not select by imitation or TD loss.",
            "step_09": "Use validation FQE to select checkpoint and hyperparameters.",
            "final": "Use the selected frozen policy once on the held-out test partition with final FQE.",
        },
        "test_partition_used": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(json_safe(manifest), indent=2), encoding="utf-8"
    )
    print()
    print("Validation policy diagnostics only; these are not policy-value results:")
    print(aggregate_table.to_string(index=False))
    print()
    print(f"Saved offline-RL policies: {args.output_dir}")
    print("Policy training completed successfully.")
    print("Next: run validation/test FQE with evaluate_policies.py.")


if __name__ == "__main__":
    main()
