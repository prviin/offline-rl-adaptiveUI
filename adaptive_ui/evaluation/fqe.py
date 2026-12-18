from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import numpy as np
import pandas as pd
import warnings

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise ImportError(
        "PyTorch is required for FQE. Install it in the active environment."
    ) from exc
SCRIPT_VERSION = "1.2.0"
RESULT_SCHEMA_VERSION = "react_fqe_checkpoint_selection_v3"
DEFAULT_FOLDS_DIR = Path("data/model_folds")
DEFAULT_POLICIES_DIR = Path("results/offline_rl")
DEFAULT_OUTPUT_DIR = Path("results/fqe")
SUPPORTED_FLAT_ALGORITHMS = ("bc", "dqn_bc", "cql", "iql", "c2iql")
BASELINE_POLICIES = ("always_noop", "uniform_available", "train_frequency")
HIERARCHICAL_ARCHITECTURES = ("hierarchical_v1", "hierarchical_family_v1")
COMPONENT_NAMES = ("workload", "adaptation_penalty", "magnitude_penalty")


@dataclass(frozen=True)
class FQEConfig:
    hidden_sizes: tuple[int, ...]
    learning_rate: float
    weight_decay: float
    batch_size: int
    training_steps: int
    gamma: float
    target_tau: float
    gradient_clip_norm: float
    sampling: str
    log_every: int


@dataclass
class EvalArrays:
    """Evaluation rows: states (N, F), action masks (N, A), and scalar fields (N,).

    reward_components is (N, 3): base reward, negative adaptation cost,
    and negative magnitude cost. Their sum is reward_total.
    The paper uses F=49, A=11, and zero magnitude cost.
    """

    state: np.ndarray
    next_state: np.ndarray
    reward_components: np.ndarray
    reward_total: np.ndarray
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
    collection_arm: np.ndarray


@dataclass(frozen=True)
class PolicyRun:
    fold: int
    algorithm: str
    policy_seed: int
    run_dir: Path
    checkpoints: tuple[Path, ...]


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int],
        *,
        final_gain: float = 0.01,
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
            nn.init.orthogonal_(final.weight, gain=final_gain)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class FQENetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_actions: int,
        hidden_sizes: Sequence[int],
        penalty_lower_bounds: Sequence[float],
    ) -> None:
        super().__init__()
        self.n_actions = int(n_actions)
        self.n_components = len(COMPONENT_NAMES)
        bounds = torch.as_tensor(penalty_lower_bounds, dtype=torch.float32)
        if bounds.shape != (2,):
            raise ValueError("Expected two penalty lower bounds.")
        if torch.any(bounds >= 0):
            raise ValueError("Penalty lower bounds must be negative.")
        self.register_buffer("penalty_lower_bounds", bounds)
        self.model = MLP(
            input_dim, self.n_actions * self.n_components, hidden_sizes, final_gain=0.01
        )
        final = self.model.network[-1]
        if isinstance(final, nn.Linear):
            with torch.no_grad():
                bias = final.bias.view(self.n_actions, self.n_components)
                bias[:, 1] = -5.0
                bias[:, 2] = -5.0

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        raw = self.model(state).reshape(-1, self.n_actions, self.n_components)
        workload = raw[..., 0:1]
        penalty_fraction = torch.sigmoid(raw[..., 1:])
        penalties = self.penalty_lower_bounds.view(1, 1, 2) * penalty_fraction
        return torch.cat([workload, penalties], dim=-1)


class Policy:
    name: str
    policy_seed: int
    checkpoint_step: int
    checkpoint_path: str

    def probabilities(
        self, state: torch.Tensor, available_mask: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError


class AlwaysNoopPolicy(Policy):
    def __init__(self, noop_action_id: int) -> None:
        self.name = "always_noop"
        self.policy_seed = -1
        self.checkpoint_step = -1
        self.checkpoint_path = ""
        self.noop_action_id = int(noop_action_id)

    def probabilities(
        self, state: torch.Tensor, available_mask: torch.Tensor
    ) -> torch.Tensor:
        if not torch.all(available_mask[:, self.noop_action_id]):
            raise RuntimeError("NOOP is unavailable for at least one state.")
        probabilities = torch.zeros_like(available_mask, dtype=torch.float32)
        probabilities[:, self.noop_action_id] = 1.0
        return probabilities


class UniformAvailablePolicy(Policy):
    def __init__(self) -> None:
        self.name = "uniform_available"
        self.policy_seed = -1
        self.checkpoint_step = -1
        self.checkpoint_path = ""

    def probabilities(
        self, state: torch.Tensor, available_mask: torch.Tensor
    ) -> torch.Tensor:
        weights = available_mask.to(dtype=torch.float32)
        denominator = weights.sum(dim=1, keepdim=True)
        if torch.any(denominator <= 0):
            raise RuntimeError("A state has no available action.")
        return weights / denominator


class TrainFrequencyPolicy(Policy):
    def __init__(self, action_probabilities: np.ndarray, noop_action_id: int) -> None:
        self.name = "train_frequency"
        self.policy_seed = -1
        self.checkpoint_step = -1
        self.checkpoint_path = ""
        probabilities = np.asarray(action_probabilities, dtype=np.float32)
        if probabilities.ndim != 1:
            raise ValueError("Training action probabilities must be one-dimensional.")
        if np.any(probabilities < 0) or not np.isfinite(probabilities).all():
            raise ValueError("Invalid training action probabilities.")
        if probabilities.sum() <= 0:
            raise ValueError("Training action probabilities sum to zero.")
        self.action_probabilities = probabilities / probabilities.sum()
        self.noop_action_id = int(noop_action_id)

    def probabilities(
        self, state: torch.Tensor, available_mask: torch.Tensor
    ) -> torch.Tensor:
        base = torch.as_tensor(
            self.action_probabilities, dtype=torch.float32, device=state.device
        ).unsqueeze(0)
        weights = base * available_mask.to(dtype=torch.float32)
        denominator = weights.sum(dim=1, keepdim=True)
        zero_rows = denominator.squeeze(1) <= 0
        if torch.any(zero_rows):
            weights = weights.clone()
            weights[zero_rows] = 0.0
            weights[zero_rows, self.noop_action_id] = 1.0
            denominator = weights.sum(dim=1, keepdim=True)
        return weights / denominator


class LearnedCheckpointPolicy(Policy):
    def __init__(
        self, checkpoint: Mapping[str, Any], checkpoint_path: Path, device: torch.device
    ) -> None:
        self.name = checkpoint_policy_name(checkpoint)
        self.policy_seed = int(checkpoint["seed"])
        self.checkpoint_step = int(checkpoint["step"])
        self.checkpoint_path = str(checkpoint_path)
        self.algorithm = str(checkpoint.get("base_algorithm", checkpoint["algorithm"]))
        self.device = device
        if self.algorithm not in SUPPORTED_FLAT_ALGORITHMS:
            raise ValueError(
                f"Unsupported flat checkpoint algorithm {self.algorithm!r}: {checkpoint_path}"
            )
        input_dim = int(checkpoint["state_dimension"])
        n_actions = int(checkpoint["n_actions"])
        train_config = checkpoint.get("train_config", {})
        hidden_sizes = tuple((int(value) for value in train_config["hidden_sizes"]))
        model_state = checkpoint["model_state"]
        self.modules: list[nn.Module] = []
        if self.algorithm == "dqn_bc":
            self.q = MLP(input_dim, n_actions, hidden_sizes).to(device)
            self.q.load_state_dict(model_state["q"])
            self.modules = [self.q]
        elif self.algorithm == "cql":
            self.q1 = MLP(input_dim, n_actions, hidden_sizes).to(device)
            self.q2 = MLP(input_dim, n_actions, hidden_sizes).to(device)
            self.q1.load_state_dict(model_state["q1"])
            self.q2.load_state_dict(model_state["q2"])
            self.modules = [self.q1, self.q2]
        else:
            self.actor = MLP(input_dim, n_actions, hidden_sizes).to(device)
            self.actor.load_state_dict(model_state["actor"])
            self.modules = [self.actor]
        for module in self.modules:
            module.eval()
            module.requires_grad_(False)

    def scores(self, state: torch.Tensor) -> torch.Tensor:
        if self.algorithm == "dqn_bc":
            return self.q(state)
        if self.algorithm == "cql":
            return torch.minimum(self.q1(state), self.q2(state))
        return self.actor(state)

    def probabilities(
        self, state: torch.Tensor, available_mask: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            scores = self.scores(state)
            masked = scores.masked_fill(~available_mask, -1000000000.0)
            actions = torch.argmax(masked, dim=1)
            probabilities = F.one_hot(actions, num_classes=available_mask.shape[1]).to(
                dtype=torch.float32
            )
        return probabilities


class HierarchicalHead:
    def __init__(
        self,
        algorithm: str,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int],
        model_state: Mapping[str, Any],
        device: torch.device,
    ) -> None:
        self.algorithm = algorithm
        self.modules: list[nn.Module] = []
        if algorithm == "dqn_bc":
            self.q = MLP(input_dim, output_dim, hidden_sizes).to(device)
            self.q.load_state_dict(model_state["q"])
            self.modules = [self.q]
        elif algorithm == "cql":
            self.q1 = MLP(input_dim, output_dim, hidden_sizes).to(device)
            self.q2 = MLP(input_dim, output_dim, hidden_sizes).to(device)
            self.q1.load_state_dict(model_state["q1"])
            self.q2.load_state_dict(model_state["q2"])
            self.modules = [self.q1, self.q2]
        elif algorithm in {"iql", "c2iql"}:
            self.actor = MLP(input_dim, output_dim, hidden_sizes).to(device)
            self.actor.load_state_dict(model_state["actor"])
            self.modules = [self.actor]
        else:
            raise ValueError(f"Unsupported hierarchical base algorithm: {algorithm}")
        for module in self.modules:
            module.eval()
            module.requires_grad_(False)

    def scores(self, state: torch.Tensor) -> torch.Tensor:
        if self.algorithm == "dqn_bc":
            return self.q(state)
        if self.algorithm == "cql":
            return torch.minimum(self.q1(state), self.q2(state))
        return self.actor(state)


class HierarchicalCheckpointPolicy(Policy):
    def __init__(
        self, checkpoint: Mapping[str, Any], checkpoint_path: Path, device: torch.device
    ) -> None:
        self.name = checkpoint_policy_name(checkpoint)
        self.policy_seed = int(checkpoint["seed"])
        self.checkpoint_step = int(checkpoint["step"])
        self.checkpoint_path = str(checkpoint_path)
        self.algorithm = str(checkpoint.get("base_algorithm", checkpoint["algorithm"]))
        self.device = device
        self.action_labels = [str(value) for value in checkpoint["action_labels"]]
        input_dim = int(checkpoint["state_dimension"])
        labels = checkpoint.get("head_labels")
        model_state = checkpoint.get("model_state")
        train_config = checkpoint.get("train_config", {})
        if not isinstance(labels, Mapping) or not isinstance(model_state, Mapping):
            raise ValueError(
                f"Hierarchical checkpoint requires head_labels and model_state: {checkpoint_path}"
            )
        required_heads = {"timing", "direction", "family"}
        missing = sorted(
            required_heads - set(labels) | required_heads - set(model_state)
        )
        if missing:
            raise ValueError(
                f"Hierarchical checkpoint missing heads {missing}: {checkpoint_path}"
            )
        common_hidden = train_config.get("hidden_sizes", (256, 256))
        head_hidden = train_config.get("head_hidden_sizes", {})
        self.head_labels: dict[str, list[str]] = {}
        self.heads: dict[str, HierarchicalHead] = {}
        for head_name in sorted(set(labels) & set(model_state)):
            head_labels = [str(value).upper() for value in labels[head_name]]
            hidden = head_hidden.get(head_name, common_hidden)
            hidden_sizes = tuple((int(value) for value in hidden))
            self.head_labels[head_name] = head_labels
            self.heads[head_name] = HierarchicalHead(
                self.algorithm,
                input_dim,
                len(head_labels),
                hidden_sizes,
                model_state[head_name],
                device,
            )
        timing = set(self.head_labels["timing"])
        direction = set(self.head_labels["direction"])
        if not {"NOOP", "ADAPT"}.issubset(timing):
            raise ValueError("Timing head labels must include NOOP and ADAPT.")
        if not {"ADD", "REMOVE"}.issubset(direction):
            raise ValueError("Direction head labels must include ADD and REMOVE.")
        if "magnitude" in self.heads:
            if not {"SINGLE", "ALL"}.issubset(set(self.head_labels["magnitude"])):
                raise ValueError("Magnitude head labels must include SINGLE and ALL.")
        elif "ALL" not in set(self.head_labels["family"]):
            raise ValueError(
                "Three-head hierarchy requires ALL in family labels; otherwise provide a magnitude head."
            )

    @staticmethod
    def _index(labels: Sequence[str], value: str) -> int:
        try:
            return list(labels).index(value)
        except ValueError as exc:
            raise ValueError(
                f"Missing hierarchical label {value!r} in {labels}"
            ) from exc

    def probabilities(
        self, state: torch.Tensor, available_mask: torch.Tensor
    ) -> torch.Tensor:
        with torch.no_grad():
            head_probabilities = {
                name: torch.softmax(head.scores(state), dim=1)
                for (name, head) in self.heads.items()
            }
            timing_labels = self.head_labels["timing"]
            direction_labels = self.head_labels["direction"]
            family_labels = self.head_labels["family"]
            p_noop = head_probabilities["timing"][:, self._index(timing_labels, "NOOP")]
            p_adapt = head_probabilities["timing"][
                :, self._index(timing_labels, "ADAPT")
            ]
            composed = torch.zeros_like(available_mask, dtype=torch.float32)
            for action_id, raw_label in enumerate(self.action_labels):
                label = raw_label.upper()
                if label == "NOOP":
                    composed[:, action_id] = p_noop
                    continue
                match = re.fullmatch(
                    "(ADD|REMOVE)_(SHAPE|SIZE|COLOR|PROXIMITY|ALL)", label
                )
                if match is None:
                    continue
                (direction, family) = match.groups()
                probability = (
                    p_adapt
                    * head_probabilities["direction"][
                        :, self._index(direction_labels, direction)
                    ]
                )
                if "magnitude" in self.heads:
                    magnitude_labels = self.head_labels["magnitude"]
                    magnitude = "ALL" if family == "ALL" else "SINGLE"
                    probability = (
                        probability
                        * head_probabilities["magnitude"][
                            :, self._index(magnitude_labels, magnitude)
                        ]
                    )
                    if family != "ALL":
                        probability = (
                            probability
                            * head_probabilities["family"][
                                :, self._index(family_labels, family)
                            ]
                        )
                else:
                    probability = (
                        probability
                        * head_probabilities["family"][
                            :, self._index(family_labels, family)
                        ]
                    )
                composed[:, action_id] = probability
            composed = composed * available_mask.to(dtype=torch.float32)
            row_sum = composed.sum(dim=1, keepdim=True)
            zero_rows = row_sum.squeeze(1) <= 0
            if torch.any(zero_rows):
                composed = composed.clone()
                composed[zero_rows] = available_mask[zero_rows].to(dtype=torch.float32)
                row_sum = composed.sum(dim=1, keepdim=True)
            composed = composed / row_sum.clamp_min(1e-12)
            actions = torch.argmax(composed, dim=1)
            return F.one_hot(actions, num_classes=available_mask.shape[1]).to(
                dtype=torch.float32
            )


def checkpoint_policy_name(checkpoint: Mapping[str, Any]) -> str:
    return str(checkpoint.get("policy_name", checkpoint["algorithm"]))


def checkpoint_architecture(checkpoint: Mapping[str, Any]) -> str:
    return str(checkpoint.get("policy_architecture", "flat_v1")).lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select policy checkpoints by validation FQE and evaluate the selected frozen policies on held-out test participants."
    )
    parser.add_argument("--folds-dir", type=Path, default=DEFAULT_FOLDS_DIR)
    parser.add_argument("--policies-dir", type=Path, default=DEFAULT_POLICIES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--folds", type=str, default="all", help="Comma-separated fold IDs, or 'all'."
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default="all",
        help="Comma-separated policy algorithms, or 'all'.",
    )
    parser.add_argument(
        "--policy-seeds",
        type=str,
        default="all",
        help="Comma-separated policy seeds, or 'all'.",
    )
    parser.add_argument(
        "--checkpoint-steps",
        type=str,
        default="all",
        help="Comma-separated policy checkpoint steps to evaluate, or 'all'. Useful for FQE stability checks on a fixed policy checkpoint.",
    )
    parser.add_argument(
        "--selection-fqe-seeds",
        type=str,
        default="101,102",
        help="FQE ensemble seeds used for validation checkpoint selection.",
    )
    parser.add_argument(
        "--final-fqe-seeds",
        type=str,
        default="201,202,203",
        help="Independent FQE ensemble seeds used for final test evaluation.",
    )
    parser.add_argument("--fqe-hidden-sizes", type=str, default="256,256")
    parser.add_argument("--fqe-learning-rate", type=float, default=0.0003)
    parser.add_argument("--fqe-weight-decay", type=float, default=0.0001)
    parser.add_argument("--fqe-batch-size", type=int, default=512)
    parser.add_argument("--fqe-training-steps", type=int, default=1000)
    parser.add_argument("--fqe-target-tau", type=float, default=0.005)
    parser.add_argument("--fqe-gradient-clip-norm", type=float, default=10.0)
    parser.add_argument(
        "--fqe-sampling",
        choices=["participant_balanced", "transition_uniform"],
        default="participant_balanced",
    )
    parser.add_argument("--fqe-log-every", type=int, default=250)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Discount factor. By default, read it from the policy-training manifest and verify that all checkpoints use the same value.",
    )
    parser.add_argument(
        "--selection-rule",
        choices=["mean", "lcb"],
        default="mean",
        help="Select checkpoint by mean validation FQE or a conservative lower confidence score: mean - coefficient × FQE-seed SD.",
    )
    parser.add_argument("--selection-lcb-coefficient", type=float, default=1.0)
    parser.add_argument(
        "--low-support-min-transitions",
        type=int,
        default=25,
        help="Diagnostic threshold; it does not change the action mask.",
    )
    parser.add_argument(
        "--low-support-min-participants",
        type=int,
        default=3,
        help="Diagnostic threshold; it does not change the action mask.",
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument(
        "--support-audit-dir",
        type=Path,
        default=None,
        help="Optional local-support audit directory. Validation local-support metrics are merged into checkpoint reliability checks.",
    )
    parser.add_argument(
        "--reliability-mode",
        choices=["report", "select", "strict"],
        default="report",
        help="report: annotate only; select: prefer reliable checkpoints and fall back when none pass; strict: stop before test if any run has no reliable checkpoint.",
    )
    parser.add_argument("--max-reliable-fqe-seed-sd", type=float, default=0.5)
    parser.add_argument(
        "--max-reliable-validation-bellman-rmse", type=float, default=2.0
    )
    parser.add_argument("--penalty-positive-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--min-reliable-adaptation-support-rate", type=float, default=0.5
    )
    parser.add_argument(
        "--max-reliable-adaptation-zero-support-rate", type=float, default=0.25
    )
    parser.add_argument(
        "--comparison-references",
        type=str,
        default="always_noop,train_frequency",
        help="Comma-separated baseline policies used for paired participant differences.",
    )
    parser.add_argument(
        "--comparison-pairs",
        type=str,
        default="",
        help="Optional comma-separated target:reference policy pairs, for example hierarchical_iql:iql.",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Run validation FQE and checkpoint selection only. Test arrays are never loaded and final-test FQE is skipped.",
    )
    parser.add_argument(
        "--save-final-fqe-models",
        action="store_true",
        help="Save the independently trained final-test FQE ensemble models.",
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace a non-empty output directory."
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


def parse_int_list(text: str, name: str) -> list[int]:
    values: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(int(token))
        except ValueError as exc:
            raise ValueError(f"{name} must contain integers: {text!r}") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} contains duplicate values: {values}")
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
            raise ValueError(
                f"--fqe-hidden-sizes must contain integers: {text!r}"
            ) from exc
        if value <= 0:
            raise ValueError("FQE hidden dimensions must be positive.")
        values.append(value)
    if not values:
        raise ValueError("--fqe-hidden-sizes cannot be empty.")
    return tuple(values)


def parse_requested_algorithms(text: str, available: Sequence[str]) -> list[str]:
    available_set = set(available)
    if text.strip().lower() == "all":
        return sorted(available_set)
    values = [token.strip().lower() for token in text.split(",") if token.strip()]
    unknown = sorted(set(values) - available_set)
    if unknown:
        raise ValueError(f"Requested algorithms are unavailable: {unknown}")
    return values


def parse_requested_values(text: str, available: Sequence[int], name: str) -> list[int]:
    available_set = set((int(value) for value in available))
    if text.strip().lower() == "all":
        return sorted(available_set)
    selected = parse_int_list(text, name)
    missing = sorted(set(selected) - available_set)
    if missing:
        raise ValueError(f"{name} values are unavailable: {missing}")
    return selected


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch("checkpoint_step_(\\d+)\\.pt", path.name)
    if match is None:
        raise ValueError(f"Invalid checkpoint filename: {path}")
    return int(match.group(1))


def discover_policy_runs(policies_dir: Path) -> list[PolicyRun]:
    runs: list[PolicyRun] = []
    for fold_dir in sorted(policies_dir.glob("fold_*")):
        if not fold_dir.is_dir():
            continue
        suffix = fold_dir.name.removeprefix("fold_")
        if not suffix.isdigit():
            continue
        fold = int(suffix)
        for algorithm_dir in sorted(fold_dir.iterdir()):
            if not algorithm_dir.is_dir() or algorithm_dir.name.startswith("."):
                continue
            for seed_dir in sorted(algorithm_dir.glob("seed_*")):
                seed_suffix = seed_dir.name.removeprefix("seed_")
                if not seed_suffix.lstrip("-").isdigit():
                    continue
                checkpoints = sorted(
                    seed_dir.glob("checkpoint_step_*.pt"), key=checkpoint_step
                )
                if not checkpoints:
                    continue
                runs.append(
                    PolicyRun(
                        fold=fold,
                        algorithm=algorithm_dir.name,
                        policy_seed=int(seed_suffix),
                        run_dir=seed_dir,
                        checkpoints=tuple(checkpoints),
                    )
                )
    if not runs:
        raise FileNotFoundError(
            f"No policy checkpoint runs found under {policies_dir}."
        )
    return runs


def safe_torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint is not a dictionary: {path}")
    return payload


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
            raise ValueError("A non-terminal transition is the final array row.")
        if episode_id[next_index] != episode_id[index]:
            raise ValueError(
                f"A non-terminal transition is not followed by the next row of the same episode: {episode_id[index]}"
            )
        next_mask[index] = available_mask[next_index]
    if (next_mask.sum(axis=1) == 0).any():
        raise ValueError("A derived next-state mask has no available action.")
    return next_mask


def load_reward_components(
    parquet_path: Path, transition_ids: np.ndarray, expected_total: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    csv_path = parquet_path.with_suffix(".csv")
    if not parquet_path.exists() and (not csv_path.exists()):
        raise FileNotFoundError(parquet_path)
    columns = [
        "transition_id",
        "reward_total",
        "reward_workload_change",
        "cost_adaptation",
        "cost_magnitude",
    ]
    if parquet_path.exists():
        table = pd.read_parquet(parquet_path, columns=columns)
        source_path = parquet_path
    else:
        table = pd.read_csv(csv_path, usecols=columns, low_memory=False)
        source_path = csv_path
    if table["transition_id"].duplicated().any():
        raise ValueError(f"Duplicate transition IDs in {source_path}.")
    table["transition_id"] = table["transition_id"].astype(str)
    aligned = table.set_index("transition_id").reindex(transition_ids.astype(str))
    if aligned.isna().any().any():
        missing = aligned.index[aligned.isna().any(axis=1)].tolist()[:20]
        raise ValueError(
            f"Reward components could not be aligned in {source_path}: {missing}"
        )
    total = pd.to_numeric(aligned["reward_total"], errors="raise").to_numpy(
        dtype=np.float32
    )
    workload = pd.to_numeric(
        aligned["reward_workload_change"], errors="raise"
    ).to_numpy(dtype=np.float32)
    adaptation_penalty = -pd.to_numeric(
        aligned["cost_adaptation"], errors="raise"
    ).to_numpy(dtype=np.float32)
    magnitude_penalty = -pd.to_numeric(
        aligned["cost_magnitude"], errors="raise"
    ).to_numpy(dtype=np.float32)
    components = np.column_stack(
        [workload, adaptation_penalty, magnitude_penalty]
    ).astype(np.float32)
    reconstructed_total = components.sum(axis=1)
    if not np.allclose(total, expected_total, atol=1e-06, rtol=1e-06):
        raise ValueError(
            f"NPZ and reward-table reward_total disagree in {source_path}."
        )
    if not np.allclose(total, reconstructed_total, atol=1e-06, rtol=1e-06):
        max_error = float(np.max(np.abs(total - reconstructed_total)))
        raise ValueError(
            f"Reward components do not sum to reward_total in {source_path}; maximum error={max_error}."
        )
    return (components, total)


def load_collection_arm(parquet_path: Path, transition_ids: np.ndarray) -> np.ndarray:
    csv_path = parquet_path.with_suffix(".csv")
    source_path = parquet_path if parquet_path.exists() else csv_path
    if not source_path.exists():
        return np.asarray(["UNKNOWN"] * len(transition_ids), dtype=str)
    candidates = ("collection_arm", "condition")
    table: pd.DataFrame | None = None
    selected_column: str | None = None
    for column in candidates:
        try:
            if source_path.suffix.lower() == ".parquet":
                table = pd.read_parquet(source_path, columns=["transition_id", column])
            else:
                table = pd.read_csv(
                    source_path, usecols=["transition_id", column], low_memory=False
                )
            selected_column = column
            break
        except (KeyError, ValueError, OSError, ImportError):
            continue
    if table is None or selected_column is None:
        return np.asarray(["UNKNOWN"] * len(transition_ids), dtype=str)
    if table["transition_id"].duplicated().any():
        raise ValueError(f"Duplicate transition IDs in {source_path}.")
    table["transition_id"] = table["transition_id"].astype(str)
    aligned = table.set_index("transition_id").reindex(transition_ids.astype(str))
    values = aligned[selected_column].fillna("UNKNOWN").astype(str).to_numpy(dtype=str)
    return values


def load_eval_arrays(fold_dir: Path, role: str) -> EvalArrays:
    npz_path = fold_dir / f"{role}_arrays.npz"
    parquet_path = fold_dir / f"{role}.parquet"
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)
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
    with np.load(npz_path, allow_pickle=False) as payload:
        missing = sorted(required - set(payload.files))
        if missing:
            raise ValueError(f"{npz_path} is missing arrays: {missing}")
        state = np.asarray(payload["state"], dtype=np.float32)
        next_state = np.asarray(payload["next_state"], dtype=np.float32)
        reward_total_npz = np.asarray(payload["reward"], dtype=np.float32)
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
        raise ValueError(f"{npz_path}: action schema has no NOOP.")
    noop_action_id = action_labels.index("NOOP")
    n_rows = len(state)
    n_actions = len(action_labels)
    if state.ndim != 2 or next_state.shape != state.shape:
        raise ValueError(f"{npz_path}: state shapes are invalid.")
    if available_mask.shape != (n_rows, n_actions):
        raise ValueError(f"{npz_path}: action-mask shape is invalid.")
    for name, values in {
        "reward": reward_total_npz,
        "done": done,
        "action": action,
        "target_supported": target_supported,
        "transition_id": transition_id,
        "episode_id": episode_id,
        "participant_id": participant_id,
    }.items():
        if values.shape != (n_rows,):
            raise ValueError(f"{npz_path}: {name} has shape {values.shape}.")
    if not np.isfinite(state).all() or not np.isfinite(next_state).all():
        raise ValueError(f"{npz_path}: state arrays contain non-finite values.")
    if not np.isfinite(reward_total_npz).all():
        raise ValueError(f"{npz_path}: rewards contain non-finite values.")
    if not np.isin(done, [0, 1]).all():
        raise ValueError(f"{npz_path}: done is not binary.")
    if not np.isin(available_mask, [0, 1]).all():
        raise ValueError(f"{npz_path}: action mask is not binary.")
    if (available_mask.sum(axis=1) == 0).any():
        raise ValueError(f"{npz_path}: a row has no available action.")
    if n_rows and (action.min() < 0 or action.max() >= n_actions):
        raise ValueError(f"{npz_path}: action ID lies outside the schema.")
    row_index = np.arange(n_rows)
    action_available = available_mask[row_index, action].astype(bool)
    if (target_supported & ~action_available).any():
        raise ValueError(f"{npz_path}: a supported target is outside its mask.")
    terminal_counts = pd.Series(done).groupby(pd.Series(episode_id)).sum()
    if not terminal_counts.eq(1).all():
        raise ValueError(f"{npz_path}: every episode must contain one terminal row.")
    (reward_components, reward_total) = load_reward_components(
        parquet_path, transition_id, reward_total_npz
    )
    collection_arm = load_collection_arm(parquet_path, transition_id)
    next_available_mask = derive_next_masks(
        available_mask, episode_id, done, noop_action_id
    )
    return EvalArrays(
        state=state,
        next_state=next_state,
        reward_components=reward_components,
        reward_total=reward_total,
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
        collection_arm=collection_arm,
    )


def validate_role_schemas(reference: EvalArrays, other: EvalArrays, label: str) -> None:
    if reference.feature_names != other.feature_names:
        raise ValueError(f"Feature schema differs for {label}.")
    if reference.action_labels != other.action_labels:
        raise ValueError(f"Action schema differs for {label}.")
    overlap = set(reference.participant_id) & set(other.participant_id)
    if overlap:
        raise ValueError(
            f"Participant leakage between partitions for {label}: {sorted(overlap)}"
        )


def participant_sampling_probabilities(
    participants: np.ndarray, eligible: np.ndarray, sampling: str
) -> np.ndarray:
    probabilities = np.zeros(len(participants), dtype=np.float64)
    indices = np.flatnonzero(eligible)
    if len(indices) == 0:
        raise ValueError("No eligible FQE training transitions.")
    if sampling == "transition_uniform":
        probabilities[indices] = 1.0 / len(indices)
        return probabilities
    selected = participants[indices]
    (unique, counts) = np.unique(selected, return_counts=True)
    lookup = dict(zip(unique.tolist(), counts.tolist()))
    weights = np.asarray([1.0 / lookup[value] for value in selected], dtype=np.float64)
    weights /= weights.sum()
    probabilities[indices] = weights
    return probabilities


def action_support_statistics(arrays: EvalArrays) -> tuple[np.ndarray, np.ndarray]:
    n_actions = len(arrays.action_labels)
    eligible = arrays.target_supported
    counts = (
        pd.Series(arrays.action[eligible])
        .value_counts()
        .reindex(range(n_actions), fill_value=0)
        .sort_index()
        .to_numpy(dtype=np.int64)
    )
    participant_counts = np.zeros(n_actions, dtype=np.int64)
    for action_id in range(n_actions):
        participant_counts[action_id] = np.unique(
            arrays.participant_id[eligible & (arrays.action == action_id)]
        ).size
    return (counts, participant_counts)


def train_action_probabilities(arrays: EvalArrays) -> np.ndarray:
    (counts, _) = action_support_statistics(arrays)
    probabilities = counts.astype(np.float64)
    if probabilities.sum() <= 0:
        raise ValueError("Training action counts sum to zero.")
    return probabilities / probabilities.sum()


def masked_policy_probabilities(
    policy: Policy,
    states: np.ndarray,
    masks: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for start in range(0, len(states), batch_size):
        end = min(len(states), start + batch_size)
        state_tensor = torch.as_tensor(
            states[start:end], dtype=torch.float32, device=device
        )
        mask_tensor = torch.as_tensor(masks[start:end], dtype=torch.bool, device=device)
        probabilities = policy.probabilities(state_tensor, mask_tensor)
        if probabilities.shape != mask_tensor.shape:
            raise RuntimeError("Policy probability shape does not match action mask.")
        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Policy produced non-finite probabilities.")
        if torch.any(probabilities < -1e-08):
            raise RuntimeError("Policy produced negative probabilities.")
        if not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(len(probabilities), device=device),
            atol=1e-05,
            rtol=1e-05,
        ):
            raise RuntimeError("Policy probabilities do not sum to one.")
        unavailable_mass = probabilities.masked_select(~mask_tensor).sum()
        if float(unavailable_mass.detach().cpu()) > 1e-06:
            raise RuntimeError("Policy assigned mass to an unavailable action.")
        outputs.append(probabilities.detach().cpu().numpy().astype(np.float32))
    if not outputs:
        return np.zeros((0, masks.shape[1]), dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def build_baselines(train: EvalArrays) -> list[Policy]:
    return [
        AlwaysNoopPolicy(train.noop_action_id),
        UniformAvailablePolicy(),
        TrainFrequencyPolicy(train_action_probabilities(train), train.noop_action_id),
    ]


def load_learned_policy(
    checkpoint_path: Path, arrays: EvalArrays, device: torch.device
) -> tuple[Policy, dict[str, Any]]:
    checkpoint = safe_torch_load(checkpoint_path, device)
    required = {
        "algorithm",
        "fold",
        "seed",
        "step",
        "train_config",
        "state_dimension",
        "n_actions",
        "feature_names",
        "action_labels",
        "model_state",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"{checkpoint_path} is missing keys: {missing}")
    if int(checkpoint["state_dimension"]) != arrays.state.shape[1]:
        raise ValueError(f"State dimension mismatch for {checkpoint_path}.")
    if int(checkpoint["n_actions"]) != len(arrays.action_labels):
        raise ValueError(f"Action dimension mismatch for {checkpoint_path}.")
    if [str(value) for value in checkpoint["feature_names"]] != arrays.feature_names:
        raise ValueError(f"Feature order mismatch for {checkpoint_path}.")
    if [str(value) for value in checkpoint["action_labels"]] != arrays.action_labels:
        raise ValueError(f"Action schema mismatch for {checkpoint_path}.")
    architecture = checkpoint_architecture(checkpoint)
    if architecture in HIERARCHICAL_ARCHITECTURES:
        policy: Policy = HierarchicalCheckpointPolicy(
            checkpoint, checkpoint_path, device
        )
    elif architecture in {"flat", "flat_v1", "semantic_family_flat_v1"}:
        policy = LearnedCheckpointPolicy(checkpoint, checkpoint_path, device)
    else:
        raise ValueError(
            f"Unsupported policy_architecture={architecture!r}: {checkpoint_path}"
        )
    return (policy, checkpoint)


def clip_grad(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    parameters = [parameter for parameter in parameters if parameter.grad is not None]
    if not parameters:
        return 0.0
    value = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
    return float(value.detach().cpu())


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_parameter, source_parameter in zip(
            target.parameters(), source.parameters()
        ):
            target_parameter.mul_(1.0 - tau).add_(source_parameter, alpha=tau)


def gather_q_components(q_values: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    row_index = torch.arange(len(actions), device=actions.device)
    return q_values[row_index, actions]


def train_fqe(
    train: EvalArrays,
    policy: Policy,
    config: FQEConfig,
    seed: int,
    device: torch.device,
) -> tuple[FQENetwork, list[dict[str, float]]]:
    """Fit a value estimator while keeping the evaluated policy fixed."""
    penalty_min_immediate = np.min(train.reward_components[:, 1:], axis=0)
    penalty_lower_bounds = penalty_min_immediate / (1.0 - config.gamma)
    set_global_seed(seed)
    q = FQENetwork(
        train.state.shape[1],
        len(train.action_labels),
        config.hidden_sizes,
        penalty_lower_bounds,
    ).to(device)
    target_q = FQENetwork(
        train.state.shape[1],
        len(train.action_labels),
        config.hidden_sizes,
        penalty_lower_bounds,
    ).to(device)
    target_q.load_state_dict(q.state_dict())
    target_q.requires_grad_(False)
    target_q.eval()
    optimizer = torch.optim.AdamW(
        q.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    sampling_probabilities = participant_sampling_probabilities(
        train.participant_id, train.target_supported, config.sampling
    )
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    rolling_losses: list[float] = []
    rolling_gradients: list[float] = []
    q.train()
    for step in range(1, config.training_steps + 1):
        indices_np = rng.choice(
            len(train.state),
            size=config.batch_size,
            replace=True,
            p=sampling_probabilities,
        )
        state = torch.as_tensor(
            train.state[indices_np], dtype=torch.float32, device=device
        )
        next_state = torch.as_tensor(
            train.next_state[indices_np], dtype=torch.float32, device=device
        )
        rewards = torch.as_tensor(
            train.reward_components[indices_np], dtype=torch.float32, device=device
        )
        done = torch.as_tensor(
            train.done[indices_np], dtype=torch.float32, device=device
        )
        actions = torch.as_tensor(
            train.action[indices_np], dtype=torch.long, device=device
        )
        next_mask = torch.as_tensor(
            train.next_available_mask[indices_np], dtype=torch.bool, device=device
        )
        q_all = q(state)
        q_action = gather_q_components(q_all, actions)
        with torch.no_grad():
            next_probabilities = policy.probabilities(next_state, next_mask)
            next_q_all = target_q(next_state)
            next_value = (next_probabilities.unsqueeze(-1) * next_q_all).sum(dim=1)
            target = rewards + config.gamma * (1.0 - done.unsqueeze(1)) * next_value
        loss = F.smooth_l1_loss(q_action, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = clip_grad(q.parameters(), config.gradient_clip_norm)
        optimizer.step()
        soft_update(target_q, q, config.target_tau)
        rolling_losses.append(float(loss.detach().cpu()))
        rolling_gradients.append(gradient_norm)
        if step == 1 or step % config.log_every == 0 or step == config.training_steps:
            history.append(
                {
                    "step": float(step),
                    "loss_mean_since_last_log": float(np.mean(rolling_losses)),
                    "gradient_norm_mean_since_last_log": float(
                        np.mean(rolling_gradients)
                    ),
                }
            )
            rolling_losses = []
            rolling_gradients = []
    q.eval()
    return (q, history)


def bellman_rmse(
    q: FQENetwork,
    policy: Policy,
    arrays: EvalArrays,
    gamma: float,
    device: torch.device,
    batch_size: int = 4096,
) -> dict[str, float]:
    component_errors: list[np.ndarray] = []
    eligible_indices = np.flatnonzero(arrays.target_supported)
    with torch.no_grad():
        for start in range(0, len(eligible_indices), batch_size):
            indices = eligible_indices[start : start + batch_size]
            state = torch.as_tensor(
                arrays.state[indices], dtype=torch.float32, device=device
            )
            next_state = torch.as_tensor(
                arrays.next_state[indices], dtype=torch.float32, device=device
            )
            reward = torch.as_tensor(
                arrays.reward_components[indices], dtype=torch.float32, device=device
            )
            done = torch.as_tensor(
                arrays.done[indices], dtype=torch.float32, device=device
            )
            action = torch.as_tensor(
                arrays.action[indices], dtype=torch.long, device=device
            )
            next_mask = torch.as_tensor(
                arrays.next_available_mask[indices], dtype=torch.bool, device=device
            )
            q_action = gather_q_components(q(state), action)
            next_probabilities = policy.probabilities(next_state, next_mask)
            next_value = (next_probabilities.unsqueeze(-1) * q(next_state)).sum(dim=1)
            target = reward + gamma * (1.0 - done.unsqueeze(1)) * next_value
            component_errors.append((q_action - target).cpu().numpy())
    if not component_errors:
        return {
            "bellman_rmse_total": float("nan"),
            **{f"bellman_rmse_{name}": float("nan") for name in COMPONENT_NAMES},
        }
    errors = np.concatenate(component_errors, axis=0)
    component_rmse = np.sqrt(np.mean(errors**2, axis=0))
    total_error = errors.sum(axis=1)
    result = {"bellman_rmse_total": float(np.sqrt(np.mean(total_error**2)))}
    for index, name in enumerate(COMPONENT_NAMES):
        result[f"bellman_rmse_{name}"] = float(component_rmse[index])
    return result


def initial_indices(episode_ids: np.ndarray) -> np.ndarray:
    seen: set[str] = set()
    indices: list[int] = []
    for index, episode_id in enumerate(episode_ids.astype(str)):
        if episode_id not in seen:
            seen.add(episode_id)
            indices.append(index)
    return np.asarray(indices, dtype=np.int64)


def evaluate_initial_values(
    q: FQENetwork,
    policy: Policy,
    arrays: EvalArrays,
    fold: int,
    fqe_seed: int,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate returns at episode starts for the supplied policy."""
    indices = initial_indices(arrays.episode_id)
    state = torch.as_tensor(arrays.state[indices], dtype=torch.float32, device=device)
    mask = torch.as_tensor(
        arrays.available_mask[indices], dtype=torch.bool, device=device
    )
    with torch.no_grad():
        probabilities = policy.probabilities(state, mask)
        q_components = q(state)
        values = (probabilities.unsqueeze(-1) * q_components).sum(dim=1)
    components = values.cpu().numpy().astype(np.float64)
    totals = components.sum(axis=1)
    rows = pd.DataFrame(
        {
            "fold": int(fold),
            "policy": policy.name,
            "policy_seed": int(policy.policy_seed),
            "checkpoint_step": int(policy.checkpoint_step),
            "checkpoint_path": policy.checkpoint_path,
            "fqe_seed": int(fqe_seed),
            "participant_id": arrays.participant_id[indices].astype(str),
            "episode_id": arrays.episode_id[indices].astype(str),
            "collection_arm": arrays.collection_arm[indices].astype(str),
            "value_total": totals,
            "value_workload": components[:, 0],
            "value_adaptation_penalty": components[:, 1],
            "value_magnitude_penalty": components[:, 2],
        }
    )
    participant = rows.groupby("participant_id", as_index=False)[
        [
            "value_total",
            "value_workload",
            "value_adaptation_penalty",
            "value_magnitude_penalty",
        ]
    ].mean()
    metrics = {
        "n_initial_episodes": int(len(rows)),
        "n_initial_participants": int(len(participant)),
        "episode_mean_total": float(rows["value_total"].mean()),
        "participant_mean_total": float(participant["value_total"].mean()),
        "participant_mean_workload": float(participant["value_workload"].mean()),
        "participant_mean_adaptation_penalty": float(
            participant["value_adaptation_penalty"].mean()
        ),
        "participant_mean_magnitude_penalty": float(
            participant["value_magnitude_penalty"].mean()
        ),
        "participant_sd_total": float(participant["value_total"].std(ddof=1))
        if len(participant) > 1
        else 0.0,
    }
    return (rows, metrics)


def policy_diagnostics(
    policy: Policy,
    arrays: EvalArrays,
    train_action_counts: np.ndarray,
    train_participant_counts: np.ndarray,
    low_support_min_transitions: int,
    low_support_min_participants: int,
    fold: int,
    role: str,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame]:
    probabilities = masked_policy_probabilities(
        policy, arrays.state, arrays.available_mask, device
    )
    n_actions = len(arrays.action_labels)
    if probabilities.shape != (len(arrays.state), n_actions):
        raise RuntimeError("Policy diagnostic probability shape mismatch.")
    mask = arrays.available_mask.astype(bool)
    invalid_mass = float(np.sum(probabilities[~mask]))
    predicted = probabilities.argmax(axis=1)
    invalid_argmax = ~mask[np.arange(len(predicted)), predicted]
    low_support_actions = (train_action_counts < low_support_min_transitions) | (
        train_participant_counts < low_support_min_participants
    )
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1
    )
    metrics: dict[str, Any] = {
        "fold": int(fold),
        "role": role,
        "policy": policy.name,
        "policy_seed": int(policy.policy_seed),
        "checkpoint_step": int(policy.checkpoint_step),
        "checkpoint_path": policy.checkpoint_path,
        "n_rows": int(len(arrays.state)),
        "expected_noop_rate": float(probabilities[:, arrays.noop_action_id].mean()),
        "expected_adaptation_rate": float(
            1.0 - probabilities[:, arrays.noop_action_id].mean()
        ),
        "argmax_noop_rate": float(np.mean(predicted == arrays.noop_action_id)),
        "invalid_probability_mass": invalid_mass,
        "invalid_argmax_rate": float(invalid_argmax.mean()),
        "policy_entropy_mean": float(entropy.mean()),
        "max_action_probability_mean": float(probabilities.max(axis=1).mean()),
        "expected_low_support_action_rate": float(
            probabilities[:, low_support_actions].sum(axis=1).mean()
        ),
        "expected_selected_train_transition_count": float(
            (probabilities * train_action_counts.reshape(1, -1)).sum(axis=1).mean()
        ),
        "expected_selected_train_participant_count": float(
            (probabilities * train_participant_counts.reshape(1, -1)).sum(axis=1).mean()
        ),
    }
    action_rows: list[dict[str, Any]] = []
    for action_id, action_label in enumerate(arrays.action_labels):
        action_rows.append(
            {
                "fold": int(fold),
                "role": role,
                "policy": policy.name,
                "policy_seed": int(policy.policy_seed),
                "checkpoint_step": int(policy.checkpoint_step),
                "action_id": int(action_id),
                "action_label": action_label,
                "expected_selection_rate": float(probabilities[:, action_id].mean()),
                "argmax_selection_rate": float(np.mean(predicted == action_id)),
                "train_transition_count": int(train_action_counts[action_id]),
                "train_participant_count": int(train_participant_counts[action_id]),
                "low_support": bool(low_support_actions[action_id]),
            }
        )
    return (metrics, pd.DataFrame(action_rows))


def direct_logged_returns(
    arrays: EvalArrays, fold: int, role: str, gamma: float
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    start = 0
    while start < len(arrays.episode_id):
        episode_id = arrays.episode_id[start]
        end = start + 1
        while end < len(arrays.episode_id) and arrays.episode_id[end] == episode_id:
            end += 1
        rewards = arrays.reward_components[start:end].astype(np.float64)
        discounts = gamma ** np.arange(end - start, dtype=np.float64)
        components = (rewards * discounts[:, None]).sum(axis=0)
        records.append(
            {
                "fold": int(fold),
                "role": role,
                "participant_id": str(arrays.participant_id[start]),
                "episode_id": str(episode_id),
                "collection_arm": str(arrays.collection_arm[start]),
                "logged_return_total": float(components.sum()),
                "logged_return_workload": float(components[0]),
                "logged_return_adaptation_penalty": float(components[1]),
                "logged_return_magnitude_penalty": float(components[2]),
            }
        )
        start = end
    return pd.DataFrame(records)


def evaluate_policy_with_fqe_seed(
    train: EvalArrays,
    evaluation: EvalArrays,
    policy: Policy,
    config: FQEConfig,
    fqe_seed: int,
    fold: int,
    role: str,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame, FQENetwork, list[dict[str, float]]]:
    (q, history) = train_fqe(train, policy, config, fqe_seed, device)
    (episode_values, initial_metrics) = evaluate_initial_values(
        q, policy, evaluation, fold, fqe_seed, device
    )
    train_residual = bellman_rmse(q, policy, train, config.gamma, device)
    evaluation_residual = bellman_rmse(q, policy, evaluation, config.gamma, device)
    record: dict[str, Any] = {
        "fold": int(fold),
        "role": role,
        "policy": policy.name,
        "policy_seed": int(policy.policy_seed),
        "checkpoint_step": int(policy.checkpoint_step),
        "checkpoint_path": policy.checkpoint_path,
        "fqe_seed": int(fqe_seed),
        **initial_metrics,
        **{f"train_{key}": value for (key, value) in train_residual.items()},
        **{f"{role}_{key}": value for (key, value) in evaluation_residual.items()},
        "final_fqe_loss": float(history[-1]["loss_mean_since_last_log"]),
    }
    return (record, episode_values, q, history)


def aggregate_validation_checkpoints(
    validation_runs: pd.DataFrame, selection_rule: str, lcb_coefficient: float
) -> pd.DataFrame:
    group_columns = [
        "fold",
        "policy",
        "policy_seed",
        "checkpoint_step",
        "checkpoint_path",
    ]
    metric_columns = [
        "participant_mean_total",
        "participant_mean_workload",
        "participant_mean_adaptation_penalty",
        "participant_mean_magnitude_penalty",
        "validation_bellman_rmse_total",
        "train_bellman_rmse_total",
        "final_fqe_loss",
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in validation_runs.groupby(group_columns, sort=False):
        row = dict(zip(group_columns, keys))
        row["n_fqe_seeds"] = int(group["fqe_seed"].nunique())
        for column in metric_columns:
            row[column + "_mean"] = float(group[column].mean())
            row[column + "_std"] = (
                float(group[column].std(ddof=1)) if len(group) > 1 else 0.0
            )
        mean_value = row["participant_mean_total_mean"]
        seed_sd = row["participant_mean_total_std"]
        if selection_rule == "mean":
            selection_score = mean_value
        else:
            selection_score = mean_value - lcb_coefficient * seed_sd
        row["selection_rule"] = selection_rule
        row["selection_score"] = float(selection_score)
        rows.append(row)
    return pd.DataFrame(rows)


def select_checkpoints(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, group in summary.groupby(["fold", "policy", "policy_seed"], sort=True):
        ordered = group.sort_values(
            ["selection_score", "participant_mean_total_std", "checkpoint_step"],
            ascending=[False, True, True],
        )
        rows.append(ordered.iloc[0])
    selected = pd.DataFrame(rows).reset_index(drop=True)
    selected["selected"] = True
    return selected


def bootstrap_mean_ci(
    values: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (float("nan"), float("nan"))
    if repetitions <= 0 or len(values) == 1:
        value = float(values.mean())
        return (value, value)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repetitions, len(values)))
    means = values[draws].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def aggregate_test_participant_values(episode_values: pd.DataFrame) -> pd.DataFrame:
    """Average evaluation seeds and episodes within each participant."""
    value_columns = [
        "value_total",
        "value_workload",
        "value_adaptation_penalty",
        "value_magnitude_penalty",
    ]
    per_fqe_seed = episode_values.groupby(
        [
            "fold",
            "policy",
            "policy_seed",
            "checkpoint_step",
            "fqe_seed",
            "participant_id",
            "collection_arm",
        ],
        as_index=False,
    )[value_columns].mean()
    participant = per_fqe_seed.groupby(
        [
            "fold",
            "policy",
            "policy_seed",
            "checkpoint_step",
            "participant_id",
            "collection_arm",
        ],
        as_index=False,
    )[value_columns].agg(["mean", "std"])
    participant.columns = [
        "_".join([part for part in column if part])
        if isinstance(column, tuple)
        else column
        for column in participant.columns
    ]
    rename = {
        "fold_": "fold",
        "policy_": "policy",
        "policy_seed_": "policy_seed",
        "checkpoint_step_": "checkpoint_step",
        "participant_id_": "participant_id",
        "collection_arm_": "collection_arm",
    }
    participant = participant.rename(columns=rename)
    return participant


def summarize_by_policy_seed(
    participant_values: pd.DataFrame, bootstrap_repetitions: int, bootstrap_seed: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (policy, policy_seed), group in participant_values.groupby(
        ["policy", "policy_seed"], sort=True
    ):
        values = group["value_total_mean"].to_numpy(dtype=float)
        (lower, upper) = bootstrap_mean_ci(
            values, bootstrap_repetitions, bootstrap_seed + int(policy_seed) + 10000
        )
        rows.append(
            {
                "policy": policy,
                "policy_seed": int(policy_seed),
                "n_participants": int(group["participant_id"].nunique()),
                "n_folds": int(group["fold"].nunique()),
                "participant_mean_total": float(np.mean(values)),
                "participant_sd_total": float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0,
                "participant_bootstrap_ci_lower": lower,
                "participant_bootstrap_ci_upper": upper,
                "participant_mean_workload": float(group["value_workload_mean"].mean()),
                "participant_mean_adaptation_penalty": float(
                    group["value_adaptation_penalty_mean"].mean()
                ),
                "participant_mean_magnitude_penalty": float(
                    group["value_magnitude_penalty_mean"].mean()
                ),
                "mean_fqe_ensemble_sd_total": float(
                    group["value_total_std"].fillna(0.0).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_algorithms(
    participant_values: pd.DataFrame, bootstrap_repetitions: int, bootstrap_seed: int
) -> pd.DataFrame:
    value_mean_columns = [
        "value_total_mean",
        "value_workload_mean",
        "value_adaptation_penalty_mean",
        "value_magnitude_penalty_mean",
    ]
    averaged = participant_values.groupby(["policy", "participant_id"], as_index=False)[
        value_mean_columns
    ].mean()
    seed_level = participant_values.groupby(["policy", "policy_seed"], as_index=False)[
        "value_total_mean"
    ].mean()
    rows: list[dict[str, Any]] = []
    for policy, group in averaged.groupby("policy", sort=True):
        total = group["value_total_mean"].to_numpy(dtype=float)
        policy_seed_means = seed_level.loc[
            seed_level["policy"] == policy, "value_total_mean"
        ].to_numpy(dtype=float)
        (lower, upper) = bootstrap_mean_ci(
            total,
            bootstrap_repetitions,
            bootstrap_seed + sum((ord(character) for character in policy)),
        )
        rows.append(
            {
                "policy": policy,
                "n_participants": int(group["participant_id"].nunique()),
                "n_policy_seeds": int(len(policy_seed_means)),
                "participant_mean_total": float(total.mean()),
                "participant_sd_total": float(total.std(ddof=1))
                if len(total) > 1
                else 0.0,
                "participant_bootstrap_ci_lower": lower,
                "participant_bootstrap_ci_upper": upper,
                "participant_mean_workload": float(group["value_workload_mean"].mean()),
                "participant_mean_adaptation_penalty": float(
                    group["value_adaptation_penalty_mean"].mean()
                ),
                "participant_mean_magnitude_penalty": float(
                    group["value_magnitude_penalty_mean"].mean()
                ),
                "policy_seed_value_sd": float(policy_seed_means.std(ddof=1))
                if len(policy_seed_means) > 1
                else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("participant_mean_total", ascending=False)


def parse_csv_strings(text: str) -> list[str]:
    return [token.strip() for token in text.split(",") if token.strip()]


def parse_comparison_pairs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for token in parse_csv_strings(text):
        if ":" not in token:
            raise ValueError(
                f"--comparison-pairs entries must use target:reference syntax: {token!r}"
            )
        (target, reference) = [part.strip() for part in token.split(":", 1)]
        if not target or not reference:
            raise ValueError(f"Invalid comparison pair: {token!r}")
        pairs.append((target, reference))
    return pairs


def summarize_by_collection_arm(
    participant_values: pd.DataFrame, bootstrap_repetitions: int, bootstrap_seed: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    value_columns = [
        "value_total_mean",
        "value_workload_mean",
        "value_adaptation_penalty_mean",
        "value_magnitude_penalty_mean",
    ]
    averaged = participant_values.groupby(
        ["collection_arm", "policy", "participant_id"], as_index=False
    )[value_columns].mean()
    for (arm, policy), group in averaged.groupby(
        ["collection_arm", "policy"], sort=True
    ):
        values = group["value_total_mean"].to_numpy(dtype=float)
        (lower, upper) = bootstrap_mean_ci(
            values,
            bootstrap_repetitions,
            bootstrap_seed + sum((ord(c) for c in f"{arm}:{policy}")),
        )
        rows.append(
            {
                "collection_arm": arm,
                "policy": policy,
                "n_participants": int(group["participant_id"].nunique()),
                "participant_mean_total": float(values.mean()),
                "participant_bootstrap_ci_lower": lower,
                "participant_bootstrap_ci_upper": upper,
                "participant_mean_workload": float(group["value_workload_mean"].mean()),
                "participant_mean_adaptation_penalty": float(
                    group["value_adaptation_penalty_mean"].mean()
                ),
                "participant_mean_magnitude_penalty": float(
                    group["value_magnitude_penalty_mean"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def paired_policy_comparisons(
    participant_values: pd.DataFrame,
    references: Sequence[str],
    explicit_pairs: Sequence[tuple[str, str]],
    bootstrap_repetitions: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    value_columns = [
        "value_total_mean",
        "value_workload_mean",
        "value_adaptation_penalty_mean",
        "value_magnitude_penalty_mean",
    ]
    available = set(participant_values["policy"].astype(str))
    baseline_set = set(BASELINE_POLICIES)
    pairs: set[tuple[str, str]] = set(explicit_pairs)
    learned = sorted(available - baseline_set)
    for target in learned:
        for reference in references:
            if reference in available and target != reference:
                pairs.add((target, reference))
    details: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for target, reference in sorted(pairs):
        if target not in available or reference not in available:
            warnings.warn(
                f"Skipping unavailable paired comparison {target}:{reference}",
                RuntimeWarning,
            )
            continue
        target_seeds = sorted(
            participant_values.loc[
                participant_values["policy"] == target, "policy_seed"
            ].unique()
        )
        for policy_seed in target_seeds:
            target_rows = (
                participant_values[
                    (participant_values["policy"] == target)
                    & (participant_values["policy_seed"] == policy_seed)
                ]
                .groupby(["fold", "participant_id"], as_index=False)[value_columns]
                .mean()
            )
            reference_rows = (
                participant_values[participant_values["policy"] == reference]
                .groupby(["fold", "participant_id"], as_index=False)[value_columns]
                .mean()
            )
            merged = target_rows.merge(
                reference_rows,
                on=["fold", "participant_id"],
                suffixes=("_target", "_reference"),
                validate="one_to_one",
            )
            if merged.empty:
                continue
            merged.insert(0, "target_policy", target)
            merged.insert(1, "reference_policy", reference)
            merged.insert(2, "target_policy_seed", int(policy_seed))
            for column in value_columns:
                component = column.removeprefix("value_").removesuffix("_mean")
                merged[f"difference_{component}"] = (
                    merged[f"{column}_target"] - merged[f"{column}_reference"]
                )
            details.append(merged)
            total = merged["difference_total"].to_numpy(dtype=float)
            (lower, upper) = bootstrap_mean_ci(
                total,
                bootstrap_repetitions,
                bootstrap_seed
                + int(policy_seed)
                + sum((ord(c) for c in f"{target}:{reference}")),
            )
            summaries.append(
                {
                    "aggregation_level": "policy_seed",
                    "target_policy": target,
                    "reference_policy": reference,
                    "target_policy_seed": int(policy_seed),
                    "n_participants": int(merged["participant_id"].nunique()),
                    "mean_difference_total": float(total.mean()),
                    "bootstrap_ci_lower": lower,
                    "bootstrap_ci_upper": upper,
                    "mean_difference_workload": float(
                        merged["difference_workload"].mean()
                    ),
                    "mean_difference_adaptation_penalty": float(
                        merged["difference_adaptation_penalty"].mean()
                    ),
                    "mean_difference_magnitude_penalty": float(
                        merged["difference_magnitude_penalty"].mean()
                    ),
                }
            )
        target_rows = (
            participant_values[participant_values["policy"] == target]
            .groupby(["fold", "participant_id"], as_index=False)[value_columns]
            .mean()
        )
        reference_rows = (
            participant_values[participant_values["policy"] == reference]
            .groupby(["fold", "participant_id"], as_index=False)[value_columns]
            .mean()
        )
        merged = target_rows.merge(
            reference_rows,
            on=["fold", "participant_id"],
            suffixes=("_target", "_reference"),
            validate="one_to_one",
        )
        if not merged.empty:
            for column in value_columns:
                component = column.removeprefix("value_").removesuffix("_mean")
                merged[f"difference_{component}"] = (
                    merged[f"{column}_target"] - merged[f"{column}_reference"]
                )
            total = merged["difference_total"].to_numpy(dtype=float)
            (lower, upper) = bootstrap_mean_ci(
                total,
                bootstrap_repetitions,
                bootstrap_seed
                + sum((ord(c) for c in f"algorithm:{target}:{reference}")),
            )
            summaries.append(
                {
                    "aggregation_level": "algorithm",
                    "target_policy": target,
                    "reference_policy": reference,
                    "target_policy_seed": -999,
                    "n_participants": int(merged["participant_id"].nunique()),
                    "mean_difference_total": float(total.mean()),
                    "bootstrap_ci_lower": lower,
                    "bootstrap_ci_upper": upper,
                    "mean_difference_workload": float(
                        merged["difference_workload"].mean()
                    ),
                    "mean_difference_adaptation_penalty": float(
                        merged["difference_adaptation_penalty"].mean()
                    ),
                    "mean_difference_magnitude_penalty": float(
                        merged["difference_magnitude_penalty"].mean()
                    ),
                }
            )
    detail_table = pd.concat(details, ignore_index=True) if details else pd.DataFrame()
    return (detail_table, pd.DataFrame(summaries))


def load_support_audit_metrics(directory: Path | None) -> pd.DataFrame:
    if directory is None:
        return pd.DataFrame()
    row_path = directory / "row_support.csv"
    summary_path = directory / "policy_summary.csv"
    if row_path.exists():
        rows = pd.read_csv(row_path, low_memory=False)
        for column in ["selected_is_adaptation", "selected_action_local_support_pass"]:
            if column in rows.columns and rows[column].dtype != bool:
                rows[column] = (
                    rows[column].astype(str).str.lower().isin(["true", "1", "yes"])
                )
        group_columns = ["fold", "role", "algorithm", "policy_seed", "checkpoint_step"]
        records: list[dict[str, Any]] = []
        for keys, group in rows.groupby(group_columns, dropna=False, sort=True):
            adaptation = group[group["selected_is_adaptation"].astype(bool)]
            record = dict(zip(group_columns, keys))
            record.update(
                {
                    "audit_local_support_pass_rate": float(
                        group["selected_action_local_support_pass"].mean()
                    ),
                    "audit_zero_support_rate": float(
                        (group["selected_action_matching_neighbors"] == 0).mean()
                    ),
                    "audit_adaptation_support_pass_rate": float(
                        adaptation["selected_action_local_support_pass"].mean()
                    )
                    if len(adaptation)
                    else float("nan"),
                    "audit_adaptation_zero_support_rate": float(
                        (adaptation["selected_action_matching_neighbors"] == 0).mean()
                    )
                    if len(adaptation)
                    else float("nan"),
                    "audit_adaptation_outside_opportunity_rate": float(
                        adaptation[
                            "selected_adaptation_outside_estimated_opportunity"
                        ].mean()
                    )
                    if len(adaptation)
                    else float("nan"),
                }
            )
            records.append(record)
        audit = pd.DataFrame(records)
    elif summary_path.exists():
        audit = pd.read_csv(summary_path, low_memory=False).rename(
            columns={
                "local_support_pass_rate": "audit_local_support_pass_rate",
                "local_support_none_rate": "audit_zero_support_rate",
                "adaptation_outside_estimated_opportunity_rate": "audit_adaptation_outside_opportunity_rate",
            }
        )
    else:
        raise FileNotFoundError(
            f"No row_support.csv or policy_summary.csv under {directory}"
        )
    audit = audit.rename(columns={"algorithm": "policy"})
    if "role" in audit.columns:
        audit = audit[audit["role"].astype(str).str.startswith("validation")]
    return audit


def apply_reliability_checks(
    checkpoint_summary: pd.DataFrame,
    support_audit: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    summary = checkpoint_summary.copy()
    if not support_audit.empty:
        merge_columns = ["fold", "policy", "policy_seed", "checkpoint_step"]
        available_columns = [
            column
            for column in support_audit.columns
            if column in merge_columns or column.startswith("audit_")
        ]
        summary = summary.merge(
            support_audit[available_columns].drop_duplicates(merge_columns),
            on=merge_columns,
            how="left",
            validate="one_to_one",
        )
    summary["reliable_fqe_seed_stability"] = (
        summary["participant_mean_total_std"] <= args.max_reliable_fqe_seed_sd
    )
    summary["reliable_validation_bellman_rmse"] = (
        summary["validation_bellman_rmse_total_mean"]
        <= args.max_reliable_validation_bellman_rmse
    )
    summary["reliable_penalty_signs"] = (
        summary["participant_mean_adaptation_penalty_mean"]
        <= args.penalty_positive_tolerance
    ) & (
        summary["participant_mean_magnitude_penalty_mean"]
        <= args.penalty_positive_tolerance
    )
    support_required = args.support_audit_dir is not None
    if "audit_adaptation_support_pass_rate" in summary:
        known = summary["audit_adaptation_support_pass_rate"].notna()
        summary["reliable_local_adaptation_support"] = (
            known
            & (
                summary["audit_adaptation_support_pass_rate"]
                >= args.min_reliable_adaptation_support_rate
            )
            if support_required
            else ~known
            | (
                summary["audit_adaptation_support_pass_rate"]
                >= args.min_reliable_adaptation_support_rate
            )
        )
    else:
        summary["reliable_local_adaptation_support"] = not support_required
    if "audit_adaptation_zero_support_rate" in summary:
        known = summary["audit_adaptation_zero_support_rate"].notna()
        summary["reliable_local_adaptation_zero_support"] = (
            known
            & (
                summary["audit_adaptation_zero_support_rate"]
                <= args.max_reliable_adaptation_zero_support_rate
            )
            if support_required
            else ~known
            | (
                summary["audit_adaptation_zero_support_rate"]
                <= args.max_reliable_adaptation_zero_support_rate
            )
        )
    else:
        summary["reliable_local_adaptation_zero_support"] = not support_required
    checks = [
        "reliable_fqe_seed_stability",
        "reliable_validation_bellman_rmse",
        "reliable_penalty_signs",
        "reliable_local_adaptation_support",
        "reliable_local_adaptation_zero_support",
    ]
    summary["reliability_pass"] = summary[checks].all(axis=1)
    summary["reliability_failure_reasons"] = summary.apply(
        lambda row: ";".join(
            (
                column.removeprefix("reliable_")
                for column in checks
                if not bool(row[column])
            )
        ),
        axis=1,
    )
    summary["support_audit_available"] = not support_audit.empty
    return summary


def select_checkpoints_with_reliability(
    summary: pd.DataFrame, reliability_mode: str
) -> pd.DataFrame:
    selected_rows: list[pd.Series] = []
    failures: list[str] = []
    for keys, group in summary.groupby(["fold", "policy", "policy_seed"], sort=True):
        candidates = group
        fallback = False
        if reliability_mode in {"select", "strict"}:
            reliable = group[group["reliability_pass"].astype(bool)]
            if reliable.empty:
                fallback = True
                failures.append(f"fold={keys[0]}, policy={keys[1]}, seed={keys[2]}")
            else:
                candidates = reliable
        ordered = candidates.sort_values(
            ["selection_score", "participant_mean_total_std", "checkpoint_step"],
            ascending=[False, True, True],
        )
        row = ordered.iloc[0].copy()
        row["selected"] = True
        row["reliability_fallback_used"] = fallback
        selected_rows.append(row)
    if failures and reliability_mode == "strict":
        raise RuntimeError(
            "No reliable validation checkpoint for: " + ", ".join(failures)
        )
    if failures and reliability_mode == "select":
        warnings.warn(
            "No reliable checkpoint for some runs; selected best available as a flagged fallback: "
            + ", ".join(failures),
            RuntimeWarning,
        )
    return pd.DataFrame(selected_rows).reset_index(drop=True)


def summarize_test_reliability(
    test_runs: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["fold", "policy", "policy_seed", "checkpoint_step"]
    for keys, group in test_runs.groupby(group_columns, sort=True):
        record = dict(zip(group_columns, keys))
        record.update(
            {
                "n_fqe_seeds": int(group["fqe_seed"].nunique()),
                "participant_mean_total_mean": float(
                    group["participant_mean_total"].mean()
                ),
                "participant_mean_total_std": float(
                    group["participant_mean_total"].std(ddof=1)
                )
                if len(group) > 1
                else 0.0,
                "test_bellman_rmse_total_mean": float(
                    group["test_bellman_rmse_total"].mean()
                ),
                "participant_mean_adaptation_penalty_mean": float(
                    group["participant_mean_adaptation_penalty"].mean()
                ),
                "participant_mean_magnitude_penalty_mean": float(
                    group["participant_mean_magnitude_penalty"].mean()
                ),
            }
        )
        record["reliable_fqe_seed_stability"] = (
            record["participant_mean_total_std"] <= args.max_reliable_fqe_seed_sd
        )
        record["reliable_test_bellman_rmse"] = (
            record["test_bellman_rmse_total_mean"]
            <= args.max_reliable_validation_bellman_rmse
        )
        record["reliable_penalty_signs"] = (
            record["participant_mean_adaptation_penalty_mean"]
            <= args.penalty_positive_tolerance
            and record["participant_mean_magnitude_penalty_mean"]
            <= args.penalty_positive_tolerance
        )
        record["reliability_pass"] = bool(
            record["reliable_fqe_seed_stability"]
            and record["reliable_test_bellman_rmse"]
            and record["reliable_penalty_signs"]
        )
        rows.append(record)
    return pd.DataFrame(rows)


def build_paper_results_table(
    algorithm_summary: pd.DataFrame,
    policy_diagnostics: pd.DataFrame,
    selected: pd.DataFrame,
    paired_summary: pd.DataFrame,
    test_reliability: pd.DataFrame,
) -> pd.DataFrame:
    table = algorithm_summary.copy()
    if not policy_diagnostics.empty:
        diagnostics = policy_diagnostics.groupby("policy", as_index=False).agg(
            adaptation_rate=("expected_adaptation_rate", "mean"),
            expected_low_support_action_rate=(
                "expected_low_support_action_rate",
                "mean",
            ),
            invalid_argmax_rate=("invalid_argmax_rate", "mean"),
        )
        table = table.merge(diagnostics, on="policy", how="left")
    if not selected.empty:
        validation_reliability = selected.groupby("policy", as_index=False).agg(
            validation_checkpoint_reliability_rate=("reliability_pass", "mean"),
            validation_reliability_fallback_rate=("reliability_fallback_used", "mean"),
        )
        table = table.merge(validation_reliability, on="policy", how="left")
    if not test_reliability.empty:
        final_reliability = test_reliability.groupby("policy", as_index=False).agg(
            test_fqe_reliability_rate=("reliability_pass", "mean"),
            test_fqe_seed_sd_mean=("participant_mean_total_std", "mean"),
            test_bellman_rmse_mean=("test_bellman_rmse_total_mean", "mean"),
        )
        table = table.merge(final_reliability, on="policy", how="left")
    if not paired_summary.empty:
        noop = paired_summary[
            (paired_summary["aggregation_level"] == "algorithm")
            & (paired_summary["reference_policy"] == "always_noop")
        ][
            [
                "target_policy",
                "mean_difference_total",
                "bootstrap_ci_lower",
                "bootstrap_ci_upper",
            ]
        ].rename(
            columns={
                "target_policy": "policy",
                "mean_difference_total": "delta_vs_noop",
                "bootstrap_ci_lower": "delta_vs_noop_ci_lower",
                "bootstrap_ci_upper": "delta_vs_noop_ci_upper",
            }
        )
        table = table.merge(noop, on="policy", how="left")
    return table


def resolve_gamma(args: argparse.Namespace, runs: Sequence[PolicyRun]) -> float:
    if args.gamma is not None:
        if not 0 < args.gamma <= 1:
            raise ValueError("--gamma must be in (0,1].")
        requested = float(args.gamma)
    else:
        manifest_path = args.policies_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No --gamma was supplied and the policy-training manifest is missing: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        requested = float(manifest["train_config"]["gamma"])
    for run in runs:
        checkpoint = safe_torch_load(run.checkpoints[0], torch.device("cpu"))
        train_config = checkpoint.get("train_config", {})
        checkpoint_gamma = train_config.get("gamma")
        if checkpoint_gamma is None:
            algorithm = str(
                checkpoint.get("base_algorithm", checkpoint.get("algorithm", ""))
            ).lower()
            if algorithm == "bc":
                continue
            raise ValueError(
                f"Checkpoint is missing train_config.gamma: {run.checkpoints[0]}"
            )
        checkpoint_gamma = float(checkpoint_gamma)
        if not math.isclose(checkpoint_gamma, requested, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Checkpoint gamma mismatch for {run.checkpoints[0]}: {checkpoint_gamma} != {requested}"
            )
    return requested


def validate_args(args: argparse.Namespace, gamma: float) -> FQEConfig:
    positive = {
        "--fqe-learning-rate": args.fqe_learning_rate,
        "--fqe-batch-size": args.fqe_batch_size,
        "--fqe-training-steps": args.fqe_training_steps,
        "--fqe-target-tau": args.fqe_target_tau,
        "--fqe-gradient-clip-norm": args.fqe_gradient_clip_norm,
        "--fqe-log-every": args.fqe_log_every,
        "--low-support-min-transitions": args.low_support_min_transitions,
        "--low-support-min-participants": args.low_support_min_participants,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
    if args.fqe_weight_decay < 0:
        raise ValueError("--fqe-weight-decay must be non-negative.")
    if not 0 < args.fqe_target_tau <= 1:
        raise ValueError("--fqe-target-tau must be in (0,1].")
    if args.selection_lcb_coefficient < 0:
        raise ValueError("--selection-lcb-coefficient must be non-negative.")
    if args.bootstrap_repetitions < 0:
        raise ValueError("--bootstrap-repetitions must be non-negative.")
    if args.max_reliable_fqe_seed_sd < 0:
        raise ValueError("--max-reliable-fqe-seed-sd must be non-negative.")
    if args.max_reliable_validation_bellman_rmse <= 0:
        raise ValueError("--max-reliable-validation-bellman-rmse must be positive.")
    if not 0 <= args.min_reliable_adaptation_support_rate <= 1:
        raise ValueError("--min-reliable-adaptation-support-rate must be in [0,1].")
    if not 0 <= args.max_reliable_adaptation_zero_support_rate <= 1:
        raise ValueError(
            "--max-reliable-adaptation-zero-support-rate must be in [0,1]."
        )
    return FQEConfig(
        hidden_sizes=parse_hidden_sizes(args.fqe_hidden_sizes),
        learning_rate=float(args.fqe_learning_rate),
        weight_decay=float(args.fqe_weight_decay),
        batch_size=int(args.fqe_batch_size),
        training_steps=int(args.fqe_training_steps),
        gamma=float(gamma),
        target_tau=float(args.fqe_target_tau),
        gradient_clip_norm=float(args.fqe_gradient_clip_norm),
        sampling=str(args.fqe_sampling),
        log_every=int(args.fqe_log_every),
    )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    all_runs = discover_policy_runs(args.policies_dir)
    available_folds = sorted({run.fold for run in all_runs})
    available_algorithms = sorted({run.algorithm for run in all_runs})
    available_policy_seeds = sorted({run.policy_seed for run in all_runs})
    folds = parse_requested_values(args.folds, available_folds, "--folds")
    algorithms = parse_requested_algorithms(args.algorithms, available_algorithms)
    policy_seeds = parse_requested_values(
        args.policy_seeds, available_policy_seeds, "--policy-seeds"
    )
    checkpoint_steps: set[int] | None
    if args.checkpoint_steps.strip().lower() == "all":
        checkpoint_steps = None
    else:
        checkpoint_steps = set(
            parse_int_list(args.checkpoint_steps, "--checkpoint-steps")
        )
    runs = [
        run
        for run in all_runs
        if run.fold in folds
        and run.algorithm in algorithms
        and (run.policy_seed in policy_seeds)
    ]
    if not runs:
        raise ValueError("No policy runs remain after filtering.")
    selection_fqe_seeds = parse_int_list(
        args.selection_fqe_seeds, "--selection-fqe-seeds"
    )
    final_fqe_seeds = parse_int_list(args.final_fqe_seeds, "--final-fqe-seeds")
    gamma = resolve_gamma(args, runs)
    config = validate_args(args, gamma)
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
    print(f"Policy seeds: {policy_seeds}")
    print(
        "Checkpoint steps: "
        + ("all" if checkpoint_steps is None else str(sorted(checkpoint_steps)))
    )
    print(f"Selection FQE seeds: {selection_fqe_seeds}")
    if not args.validation_only:
        print(f"Final FQE seeds: {final_fqe_seeds}")
    print(f"Mode: {('validation-only' if args.validation_only else 'validation+test')}")
    print(f"FQE training steps: {config.training_steps}")
    print(f"Gamma: {config.gamma}")
    print()
    validation_run_records: list[dict[str, Any]] = []
    validation_policy_diagnostics: list[dict[str, Any]] = []
    validation_action_distributions: list[pd.DataFrame] = []
    fold_train_cache: dict[int, EvalArrays] = {}
    fold_validation_cache: dict[int, EvalArrays] = {}
    fold_support_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fold in folds:
        fold_dir = args.folds_dir / f"fold_{fold}"
        train = load_eval_arrays(fold_dir, "train")
        validation = load_eval_arrays(fold_dir, "validation")
        validate_role_schemas(train, validation, f"fold {fold} train/validation")
        fold_train_cache[fold] = train
        fold_validation_cache[fold] = validation
        support_counts = action_support_statistics(train)
        fold_support_cache[fold] = support_counts
    for run in runs:
        train = fold_train_cache[run.fold]
        validation = fold_validation_cache[run.fold]
        (train_counts, train_participant_counts) = fold_support_cache[run.fold]
        evaluated_checkpoint_count = 0
        for checkpoint_path in run.checkpoints:
            if (
                checkpoint_steps is not None
                and checkpoint_step(checkpoint_path) not in checkpoint_steps
            ):
                continue
            evaluated_checkpoint_count += 1
            (policy, checkpoint) = load_learned_policy(checkpoint_path, train, device)
            if int(checkpoint["fold"]) != run.fold:
                raise ValueError(f"Checkpoint fold mismatch: {checkpoint_path}")
            if int(checkpoint["seed"]) != run.policy_seed:
                raise ValueError(f"Checkpoint policy seed mismatch: {checkpoint_path}")
            checkpoint_name = checkpoint_policy_name(checkpoint)
            if (
                checkpoint_name != run.algorithm
                and str(checkpoint["algorithm"]) != run.algorithm
            ):
                raise ValueError(
                    f"Checkpoint directory/name mismatch: directory={run.algorithm}, checkpoint_policy={checkpoint_name}, checkpoint_algorithm={checkpoint['algorithm']}: {checkpoint_path}"
                )
            for fqe_seed in selection_fqe_seeds:
                (record, _, _, _) = evaluate_policy_with_fqe_seed(
                    train,
                    validation,
                    policy,
                    config,
                    fqe_seed,
                    run.fold,
                    "validation",
                    device,
                )
                validation_run_records.append(record)
                print(
                    f"Validation FQE fold={run.fold} policy={policy.name} policy_seed={run.policy_seed} step={policy.checkpoint_step} fqe_seed={fqe_seed}: value={record['participant_mean_total']:.6f}"
                )
            (diagnostic, action_table) = policy_diagnostics(
                policy,
                validation,
                train_counts,
                train_participant_counts,
                args.low_support_min_transitions,
                args.low_support_min_participants,
                run.fold,
                "validation_candidate",
                device,
            )
            validation_policy_diagnostics.append(diagnostic)
            validation_action_distributions.append(action_table)
            del policy
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if evaluated_checkpoint_count == 0:
            requested = "all" if checkpoint_steps is None else sorted(checkpoint_steps)
            raise ValueError(
                f"No requested checkpoints found for fold={run.fold}, algorithm={run.algorithm}, policy_seed={run.policy_seed}; requested steps={requested}."
            )
    validation_runs = pd.DataFrame(validation_run_records)
    validation_runs.to_csv(args.output_dir / "validation_fqe_runs.csv", index=False)
    checkpoint_summary = aggregate_validation_checkpoints(
        validation_runs, args.selection_rule, args.selection_lcb_coefficient
    )
    support_audit = load_support_audit_metrics(args.support_audit_dir)
    checkpoint_summary = apply_reliability_checks(
        checkpoint_summary, support_audit, args
    )
    checkpoint_summary.to_csv(
        args.output_dir / "validation_checkpoint_summary.csv", index=False
    )
    selected = select_checkpoints_with_reliability(
        checkpoint_summary, args.reliability_mode
    )
    selected.to_csv(args.output_dir / "selected_checkpoints.csv", index=False)
    pd.DataFrame(validation_policy_diagnostics).to_csv(
        args.output_dir / "validation_policy_diagnostics.csv", index=False
    )
    print()
    print("Selected checkpoints by validation FQE:")
    print(
        selected[
            [
                "fold",
                "policy",
                "policy_seed",
                "checkpoint_step",
                "participant_mean_total_mean",
                "participant_mean_total_std",
                "selection_score",
                "reliability_pass",
                "reliability_failure_reasons",
                "reliability_fallback_used",
            ]
        ].to_string(index=False)
    )
    print()
    if args.validation_only:
        validation_actions = pd.concat(
            validation_action_distributions, ignore_index=True
        )
        validation_actions.to_csv(
            args.output_dir / "validation_policy_action_distributions.csv", index=False
        )
        manifest = {
            "script_version": SCRIPT_VERSION,
            "result_schema_version": RESULT_SCHEMA_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "validation_only",
            "test_partition_used": False,
            "device": str(device),
            "folds": folds,
            "algorithms": algorithms,
            "policy_seeds": policy_seeds,
            "checkpoint_steps": "all"
            if checkpoint_steps is None
            else sorted(checkpoint_steps),
            "selection_fqe_seeds": selection_fqe_seeds,
            "fqe_config": asdict(config),
            "selection_rule": {
                "name": args.selection_rule,
                "lcb_coefficient": args.selection_lcb_coefficient,
                "metric": "participant-weighted mean validation FQE total value",
            },
            "reliability": {
                "mode": args.reliability_mode,
                "max_fqe_seed_sd": args.max_reliable_fqe_seed_sd,
                "max_validation_bellman_rmse": args.max_reliable_validation_bellman_rmse,
                "penalty_positive_tolerance": args.penalty_positive_tolerance,
                "min_adaptation_support_rate": args.min_reliable_adaptation_support_rate,
                "max_adaptation_zero_support_rate": args.max_reliable_adaptation_zero_support_rate,
                "support_audit_dir": str(args.support_audit_dir)
                if args.support_audit_dir
                else None,
            },
            "outputs": {
                "validation_fqe_runs": str(args.output_dir / "validation_fqe_runs.csv"),
                "validation_checkpoint_summary": str(
                    args.output_dir / "validation_checkpoint_summary.csv"
                ),
                "selected_checkpoints": str(
                    args.output_dir / "selected_checkpoints.csv"
                ),
                "validation_policy_diagnostics": str(
                    args.output_dir / "validation_policy_diagnostics.csv"
                ),
                "validation_policy_action_distributions": str(
                    args.output_dir / "validation_policy_action_distributions.csv"
                ),
            },
            "scientific_notes": [
                "FQE critics are fitted on training participants only.",
                "Validation initial states are used for stability analysis and checkpoint selection.",
                "The test arrays were not loaded by this run.",
                "Reward components are evaluated separately and summed exactly.",
            ],
        }
        (args.output_dir / "manifest.json").write_text(
            json.dumps(json_safe(manifest), indent=2), encoding="utf-8"
        )
        print(f"Saved validation FQE results: {args.output_dir}")
        print("Validation-only FQE completed successfully.")
        return
    test_run_records: list[dict[str, Any]] = []
    test_episode_tables: list[pd.DataFrame] = []
    policy_diagnostic_records: list[dict[str, Any]] = []
    action_distribution_tables: list[pd.DataFrame] = []
    logged_reference_tables: list[pd.DataFrame] = []
    for selected_row in selected.itertuples(index=False):
        fold = int(selected_row.fold)
        train = fold_train_cache[fold]
        validation = fold_validation_cache[fold]
        fold_dir = args.folds_dir / f"fold_{fold}"
        test = load_eval_arrays(fold_dir, "test")
        validate_role_schemas(train, test, f"fold {fold} train/test")
        if set(validation.participant_id) & set(test.participant_id):
            raise ValueError(f"Fold {fold}: validation/test participant leakage.")
        checkpoint_path = Path(str(selected_row.checkpoint_path))
        (policy, _) = load_learned_policy(checkpoint_path, train, device)
        (train_counts, train_participant_counts) = fold_support_cache[fold]
        (diagnostic, action_table) = policy_diagnostics(
            policy,
            test,
            train_counts,
            train_participant_counts,
            args.low_support_min_transitions,
            args.low_support_min_participants,
            fold,
            "test",
            device,
        )
        policy_diagnostic_records.append(diagnostic)
        action_distribution_tables.append(action_table)
        for fqe_seed in final_fqe_seeds:
            (record, episode_values, q, history) = evaluate_policy_with_fqe_seed(
                train, test, policy, config, fqe_seed, fold, "test", device
            )
            test_run_records.append(record)
            test_episode_tables.append(episode_values)
            print(
                f"Test FQE fold={fold} policy={policy.name} policy_seed={policy.policy_seed} step={policy.checkpoint_step} fqe_seed={fqe_seed}: value={record['participant_mean_total']:.6f}"
            )
            if args.save_final_fqe_models:
                model_dir = (
                    args.output_dir
                    / "final_fqe_models"
                    / f"fold_{fold}"
                    / policy.name
                    / f"policy_seed_{policy.policy_seed}"
                )
                model_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "script_version": SCRIPT_VERSION,
                        "fqe_config": asdict(config),
                        "fold": fold,
                        "policy": policy.name,
                        "policy_seed": policy.policy_seed,
                        "checkpoint_step": policy.checkpoint_step,
                        "checkpoint_path": policy.checkpoint_path,
                        "fqe_seed": fqe_seed,
                        "component_names": list(COMPONENT_NAMES),
                        "state_dimension": train.state.shape[1],
                        "n_actions": len(train.action_labels),
                        "state_dict": q.state_dict(),
                        "history": history,
                    },
                    model_dir / f"fqe_seed_{fqe_seed}.pt",
                )
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for fold in folds:
        train = fold_train_cache[fold]
        fold_dir = args.folds_dir / f"fold_{fold}"
        test = load_eval_arrays(fold_dir, "test")
        (train_counts, train_participant_counts) = fold_support_cache[fold]
        logged_reference_tables.append(
            direct_logged_returns(test, fold, "test", config.gamma)
        )
        for policy in build_baselines(train):
            (diagnostic, action_table) = policy_diagnostics(
                policy,
                test,
                train_counts,
                train_participant_counts,
                args.low_support_min_transitions,
                args.low_support_min_participants,
                fold,
                "test",
                device,
            )
            policy_diagnostic_records.append(diagnostic)
            action_distribution_tables.append(action_table)
            for fqe_seed in final_fqe_seeds:
                (record, episode_values, q, history) = evaluate_policy_with_fqe_seed(
                    train, test, policy, config, fqe_seed, fold, "test", device
                )
                test_run_records.append(record)
                test_episode_tables.append(episode_values)
                print(
                    f"Test FQE fold={fold} baseline={policy.name} fqe_seed={fqe_seed}: value={record['participant_mean_total']:.6f}"
                )
                if args.save_final_fqe_models:
                    model_dir = (
                        args.output_dir
                        / "final_fqe_models"
                        / f"fold_{fold}"
                        / policy.name
                    )
                    model_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "script_version": SCRIPT_VERSION,
                            "fqe_config": asdict(config),
                            "fold": fold,
                            "policy": policy.name,
                            "policy_seed": -1,
                            "checkpoint_step": -1,
                            "checkpoint_path": "",
                            "fqe_seed": fqe_seed,
                            "component_names": list(COMPONENT_NAMES),
                            "state_dimension": train.state.shape[1],
                            "n_actions": len(train.action_labels),
                            "state_dict": q.state_dict(),
                            "history": history,
                        },
                        model_dir / f"fqe_seed_{fqe_seed}.pt",
                    )
    test_runs = pd.DataFrame(test_run_records)
    test_runs.to_csv(args.output_dir / "test_fqe_runs.csv", index=False)
    test_episode_values = pd.concat(test_episode_tables, ignore_index=True)
    test_episode_values.to_csv(args.output_dir / "test_episode_values.csv", index=False)
    participant_values = aggregate_test_participant_values(test_episode_values)
    participant_values.to_csv(
        args.output_dir / "test_participant_values.csv", index=False
    )
    summary_by_seed = summarize_by_policy_seed(
        participant_values, args.bootstrap_repetitions, args.bootstrap_seed
    )
    summary_by_seed.to_csv(
        args.output_dir / "test_summary_by_policy_seed.csv", index=False
    )
    algorithm_summary = summarize_algorithms(
        participant_values, args.bootstrap_repetitions, args.bootstrap_seed
    )
    algorithm_summary.to_csv(
        args.output_dir / "test_algorithm_summary.csv", index=False
    )
    collection_arm_summary = summarize_by_collection_arm(
        participant_values, args.bootstrap_repetitions, args.bootstrap_seed
    )
    collection_arm_summary.to_csv(
        args.output_dir / "test_collection_arm_summary.csv", index=False
    )
    (paired_details, paired_summary) = paired_policy_comparisons(
        participant_values,
        parse_csv_strings(args.comparison_references),
        parse_comparison_pairs(args.comparison_pairs),
        args.bootstrap_repetitions,
        args.bootstrap_seed,
    )
    paired_details.to_csv(
        args.output_dir / "test_paired_participant_differences.csv", index=False
    )
    paired_summary.to_csv(args.output_dir / "test_paired_comparisons.csv", index=False)
    test_reliability = summarize_test_reliability(test_runs, args)
    test_reliability.to_csv(args.output_dir / "test_fqe_reliability.csv", index=False)
    policy_diagnostics_table = pd.DataFrame(policy_diagnostic_records)
    policy_diagnostics_table.to_csv(
        args.output_dir / "policy_support_diagnostics.csv", index=False
    )
    action_distributions = pd.concat(
        validation_action_distributions + action_distribution_tables, ignore_index=True
    )
    action_distributions.to_csv(
        args.output_dir / "policy_action_distributions.csv", index=False
    )
    logged_reference = pd.concat(logged_reference_tables, ignore_index=True)
    logged_reference.to_csv(
        args.output_dir / "logged_behavior_reference.csv", index=False
    )
    paper_results = build_paper_results_table(
        algorithm_summary,
        policy_diagnostics_table,
        selected,
        paired_summary,
        test_reliability,
    )
    paper_results.to_csv(args.output_dir / "paper_results_table.csv", index=False)
    manifest = {
        "script_version": SCRIPT_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "folds": folds,
        "algorithms": algorithms,
        "policy_seeds": policy_seeds,
        "checkpoint_steps": "all"
        if checkpoint_steps is None
        else sorted(checkpoint_steps),
        "mode": "validation_and_test",
        "test_partition_used": True,
        "selection_fqe_seeds": selection_fqe_seeds,
        "final_fqe_seeds": final_fqe_seeds,
        "fqe_config": asdict(config),
        "selection_rule": {
            "name": args.selection_rule,
            "lcb_coefficient": args.selection_lcb_coefficient,
            "metric": "participant-weighted mean validation FQE total value",
        },
        "reliability": {
            "mode": args.reliability_mode,
            "max_fqe_seed_sd": args.max_reliable_fqe_seed_sd,
            "max_validation_bellman_rmse": args.max_reliable_validation_bellman_rmse,
            "penalty_positive_tolerance": args.penalty_positive_tolerance,
            "min_adaptation_support_rate": args.min_reliable_adaptation_support_rate,
            "max_adaptation_zero_support_rate": args.max_reliable_adaptation_zero_support_rate,
            "support_audit_dir": str(args.support_audit_dir)
            if args.support_audit_dir
            else None,
        },
        "support_diagnostics": {
            "low_support_min_transitions": args.low_support_min_transitions,
            "low_support_min_participants": args.low_support_min_participants,
            "note": "These thresholds are diagnostic and do not alter preprocessing masks.",
        },
        "bootstrap": {
            "unit": "participant",
            "repetitions": args.bootstrap_repetitions,
            "seed": args.bootstrap_seed,
        },
        "source_files": {
            "policies_dir": str(args.policies_dir),
            "policies_manifest_sha256": sha256_file(args.policies_dir / "manifest.json")
            if (args.policies_dir / "manifest.json").exists()
            else None,
            "folds_dir": str(args.folds_dir),
        },
        "outputs": {
            "validation_fqe_runs": str(args.output_dir / "validation_fqe_runs.csv"),
            "validation_checkpoint_summary": str(
                args.output_dir / "validation_checkpoint_summary.csv"
            ),
            "selected_checkpoints": str(args.output_dir / "selected_checkpoints.csv"),
            "test_fqe_runs": str(args.output_dir / "test_fqe_runs.csv"),
            "test_episode_values": str(args.output_dir / "test_episode_values.csv"),
            "test_participant_values": str(
                args.output_dir / "test_participant_values.csv"
            ),
            "test_summary_by_policy_seed": str(
                args.output_dir / "test_summary_by_policy_seed.csv"
            ),
            "test_algorithm_summary": str(
                args.output_dir / "test_algorithm_summary.csv"
            ),
            "policy_support_diagnostics": str(
                args.output_dir / "policy_support_diagnostics.csv"
            ),
            "policy_action_distributions": str(
                args.output_dir / "policy_action_distributions.csv"
            ),
            "logged_behavior_reference": str(
                args.output_dir / "logged_behavior_reference.csv"
            ),
            "test_collection_arm_summary": str(
                args.output_dir / "test_collection_arm_summary.csv"
            ),
            "test_paired_participant_differences": str(
                args.output_dir / "test_paired_participant_differences.csv"
            ),
            "test_paired_comparisons": str(
                args.output_dir / "test_paired_comparisons.csv"
            ),
            "test_fqe_reliability": str(args.output_dir / "test_fqe_reliability.csv"),
            "paper_results_table": str(args.output_dir / "paper_results_table.csv"),
        },
        "scientific_notes": [
            "FQE critics are fitted on training participants only.",
            "Validation initial states select checkpoints; test does not select anything.",
            "Final test FQE uses independent ensemble seeds from checkpoint selection.",
            "The learned deployment rule is masked argmax.",
            "Reward components are evaluated separately and summed exactly.",
            "Participant bootstrap intervals do not treat transitions as independent.",
            "Reported values are offline estimates and are not online causal effects.",
            "Training-time balancing must not be applied to validation or test arrays.",
            "collection_arm is audit metadata only and is never passed to a policy.",
            "Hierarchical checkpoints are composed into the same final 11-action schema.",
            "Reliability gates are reported separately from estimated policy value.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(json_safe(manifest), indent=2), encoding="utf-8"
    )
    print()
    print("Final held-out test FQE summary:")
    print(
        algorithm_summary[
            [
                "policy",
                "n_participants",
                "n_policy_seeds",
                "participant_mean_total",
                "participant_bootstrap_ci_lower",
                "participant_bootstrap_ci_upper",
                "participant_mean_workload",
                "participant_mean_adaptation_penalty",
                "participant_mean_magnitude_penalty",
                "policy_seed_value_sd",
            ]
        ].to_string(index=False)
    )
    if not paired_summary.empty:
        print()
        print("Paired algorithm-level comparisons:")
        print(
            paired_summary[paired_summary["aggregation_level"] == "algorithm"][
                [
                    "target_policy",
                    "reference_policy",
                    "mean_difference_total",
                    "bootstrap_ci_lower",
                    "bootstrap_ci_upper",
                ]
            ].to_string(index=False)
        )
    print()
    print(f"Saved FQE results: {args.output_dir}")
    print("FQE completed successfully.")


if __name__ == "__main__":
    main()
