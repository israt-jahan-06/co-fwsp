"""Core numerical tools for Co-FWSP experiments."""

from cofwsp.linalg import (
    LowRankMetric,
    activation_covariance,
    apply_c0_power,
    entanglement_residual,
    fast_whitened_projection,
    fisher_snr,
    fit_low_rank_metric,
    invariance_gate,
    joint_protected_basis,
    metric_overlap,
    principal_angle,
    relative_activation_shift,
    ridge_merge,
    whitened_protected_projection,
    woodbury_ridge_solve,
)
from cofwsp.allocation import LayerAllocation, allocate_layers

__all__ = [
    "LayerAllocation",
    "LowRankMetric",
    "allocate_layers",
    "activation_covariance",
    "apply_c0_power",
    "entanglement_residual",
    "fast_whitened_projection",
    "fisher_snr",
    "fit_low_rank_metric",
    "invariance_gate",
    "joint_protected_basis",
    "metric_overlap",
    "principal_angle",
    "relative_activation_shift",
    "ridge_merge",
    "whitened_protected_projection",
    "woodbury_ridge_solve",
]