from __future__ import annotations
import torch

from . import fqe as fqe_core

_original_init = fqe_core.FQENetwork.__init__


def _init_with_negative_bounds(
    self, input_dim, n_actions, hidden_sizes, penalty_lower_bounds
):
    bounds = torch.as_tensor(penalty_lower_bounds, dtype=torch.float32)
    # Use a near-zero bound when the reward has no penalty component.
    bounds = torch.where(bounds >= 0, torch.full_like(bounds, -1e-08), bounds)
    _original_init(self, input_dim, n_actions, hidden_sizes, bounds.tolist())


fqe_core.FQENetwork.__init__ = _init_with_negative_bounds
if __name__ == "__main__":
    fqe_core.main()
