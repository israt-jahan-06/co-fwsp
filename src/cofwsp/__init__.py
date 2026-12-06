"""Core numerical tools for Co-FWSP experiments."""

from cofwsp.linalg import (
    activation_covariance,
    entanglement_residual,
    fisher_snr,
    invariance_gate,
    joint_protected_basis,
    metric_overlap,
    principal_angle,
    relative_activation_shift,
    ridge_merge,
    whitened_protected_projection,
)
from cofwsp.allocation import LayerAllocation, allocate_layers

__all__ = [
    "LayerAllocation",
    "allocate_layers",
    "activation_covariance",
    "entanglement_residual",
    "fisher_snr",
    "invariance_gate",
    "joint_protected_basis",
    "metric_overlap",
    "principal_angle",
    "relative_activation_shift",
    "ridge_merge",
    "whitened_protected_projection",
]