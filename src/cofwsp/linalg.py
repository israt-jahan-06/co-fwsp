"""Float32 linear-algebra primitives used by the Co-FWSP compiler."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class LowRankMetric:
    """Thin-SVD representation of C = (1/N) X^T X + gamma * I_d."""

    basis: Tensor        # [d, r] orthonormal right singular vectors
    eigenvalues: Tensor  # [r] unshrunk eigenvalues S^2
    gamma: float         # trace-scaled shrinkage
    dim: int             # feature dimension d


def fit_low_rank_metric(activations: Tensor, *, shrinkage: float = 0.05) -> LowRankMetric:
    """Fit an uncentered shrunk second-moment metric without forming a d x d matrix."""
    matrix = _float_matrix(activations, "activations")
    n_samples, dim = matrix.shape
    if n_samples == 0 or dim == 0:
        raise ValueError("activations must have nonzero sample and feature dimensions")
    if shrinkage < 0:
        raise ValueError("shrinkage must be nonnegative")
    scaled = matrix / math.sqrt(n_samples)
    _, singular_values, vh = torch.linalg.svd(scaled, full_matrices=False)
    eigenvalues = singular_values.square()
    gamma = float(shrinkage * eigenvalues.sum().item() / dim) if shrinkage else 0.0
    return LowRankMetric(
        basis=vh.transpose(0, 1).contiguous(),
        eigenvalues=eigenvalues,
        gamma=max(gamma, 1e-12),
        dim=dim,
    )


def apply_c0_power(
    tensor: Tensor,
    metric: LowRankMetric,
    power: float,
    *,
    side: str = "right",
) -> Tensor:
    """Apply C^power to a matrix/vector via Woodbury/SVD without forming d x d."""
    value = torch.as_tensor(tensor, dtype=torch.float32)
    basis = metric.basis.to(device=value.device, dtype=torch.float32)
    lam = metric.eigenvalues.to(device=value.device, dtype=torch.float32)
    gamma = metric.gamma
    base_scale = gamma ** power
    delta_scale = (lam + gamma).clamp_min(1e-12).pow(power) - base_scale

    if value.ndim == 1:
        proj = value @ basis
        return base_scale * value + (proj * delta_scale) @ basis.transpose(0, 1)
    if value.ndim != 2:
        raise ValueError("tensor must be 1D or 2D")
    if side == "right":
        if value.shape[1] != metric.dim:
            raise ValueError(f"expected trailing dim {metric.dim}, got {value.shape[1]}")
        proj = value @ basis
        return base_scale * value + (proj * delta_scale) @ basis.transpose(0, 1)
    if side == "left":
        if value.shape[0] != metric.dim:
            raise ValueError(f"expected leading dim {metric.dim}, got {value.shape[0]}")
        proj = basis.transpose(0, 1) @ value
        return base_scale * value + basis @ (delta_scale[:, None] * proj)
    raise ValueError(f"side must be 'right' or 'left', got {side!r}")


def woodbury_ridge_solve(
    rhs: Tensor,
    task_activations: Tensor,
    background_metric: LowRankMetric,
    *,
    mu: float = 1.0,
) -> Tensor:
    """Solve X @ (S_task + mu * C_0) = rhs via Woodbury in O(N_task^3 + d * r_0 * N_task)."""
    if mu <= 0:
        raise ValueError("mu must be positive")
    rhs_m = _float_matrix(rhs, "rhs")
    x_task = _float_matrix(task_activations, "task_activations")
    n_t, dim = x_task.shape
    if rhs_m.shape[1] != dim or dim != background_metric.dim:
        raise ValueError("incompatible feature dimensions for woodbury_ridge_solve")
    u = x_task.transpose(0, 1) / math.sqrt(n_t)  # [d, N_t]
    a_inv_rhs = apply_c0_power(rhs_m, background_metric, -1.0, side="right") / mu
    a_inv_u = apply_c0_power(u, background_metric, -1.0, side="left") / mu  # [d, N_t]
    inner = torch.eye(n_t, dtype=torch.float32, device=rhs_m.device) + u.transpose(0, 1) @ a_inv_u
    rhs_u = a_inv_rhs @ u  # [out, N_t]
    solved_inner = torch.linalg.solve(inner.transpose(0, 1), rhs_u.transpose(0, 1)).transpose(0, 1)
    return a_inv_rhs - solved_inner @ a_inv_u.transpose(0, 1)


def _float_matrix(value: Tensor, name: str) -> Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 matrix")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def activation_covariance(
    activations: Tensor,
    *,
    shrinkage: float = 0.0,
    center: bool = False,
) -> Tensor:
    """Return the second moment (or centered covariance) with trace-scaled shrinkage.

    Activations use [samples, features] layout. By default this estimates the
    uncentered activation metric, Sigma = X.T @ X / n, used by weight edits.
    Shrinkage adds beta * trace(Sigma) / d times the identity.
    """
    matrix = _float_matrix(activations, "activations")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("activations must have nonzero sample and feature dimensions")
    if shrinkage < 0:
        raise ValueError("shrinkage must be nonnegative")
    if center:
        if matrix.shape[0] < 2:
            raise ValueError("at least two samples are required for centered covariance")
        matrix = matrix - matrix.mean(dim=0, keepdim=True)
    covariance = matrix.transpose(0, 1) @ matrix / matrix.shape[0]
    if shrinkage:
        scale = covariance.trace() / covariance.shape[0]
        covariance = covariance + (shrinkage * scale) * torch.eye(
            covariance.shape[0], dtype=covariance.dtype, device=covariance.device
        )
    return (covariance + covariance.transpose(0, 1)) * 0.5


def fisher_snr(
    positive_activations: Tensor,
    negative_activations: Tensor,
    background_covariance: Tensor,
    *,
    eigenvalue_floor: float = 1e-6,
) -> Tensor:
    """Estimate per-feature squared Mahalanobis separation of contrast means."""
    positive = _float_matrix(positive_activations, "positive_activations")
    negative = _float_matrix(negative_activations, "negative_activations")
    covariance = _float_matrix(background_covariance, "background_covariance")
    if positive.shape[1] != negative.shape[1]:
        raise ValueError("positive and negative activations must have matching feature dimensions")
    if covariance.shape != (positive.shape[1], positive.shape[1]):
        raise ValueError("background_covariance has an incompatible shape")
    if eigenvalue_floor <= 0:
        raise ValueError("eigenvalue_floor must be positive")
    mean_delta = positive.mean(dim=0) - negative.mean(dim=0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    inverse = (eigenvectors * eigenvalues.clamp_min(eigenvalue_floor).reciprocal()) @ eigenvectors.T
    return (mean_delta @ inverse @ mean_delta) / positive.shape[1]


def metric_overlap(
    first_basis: Tensor,
    second_basis: Tensor,
    *,
    metric: Tensor | LowRankMetric | None = None,
    eigenvalue_floor: float = 1e-6,
) -> Tensor:
    """Normalized overlap between column subspaces, optionally whitened by metric^(1/2)."""
    first = _float_matrix(first_basis, "first_basis")
    second = _float_matrix(second_basis, "second_basis")
    if first.shape[0] != second.shape[0]:
        raise ValueError("bases must have the same feature dimension")
    if min(first.shape[1], second.shape[1]) == 0:
        raise ValueError("bases must each contain at least one vector")
    if metric is not None:
        if isinstance(metric, LowRankMetric):
            first = apply_c0_power(first, metric, 0.5, side="left")
            second = apply_c0_power(second, metric, 0.5, side="left")
        else:
            cov = _float_matrix(metric, "metric")
            if cov.shape != (first.shape[0], first.shape[0]):
                raise ValueError("metric covariance has an incompatible shape")
            evals, evecs = torch.linalg.eigh(cov)
            half = (evecs * evals.clamp_min(eigenvalue_floor).sqrt()) @ evecs.T
            first = half @ first
            second = half @ second
    first_q, _ = torch.linalg.qr(first, mode="reduced")
    second_q, _ = torch.linalg.qr(second, mode="reduced")
    overlap = (first_q.transpose(0, 1) @ second_q).square().sum()
    return overlap / min(first_q.shape[1], second_q.shape[1])


def ridge_merge(
    edits: Sequence[Tensor],
    task_covariances: Sequence[Tensor],
    background_covariance: Tensor,
    *,
    weights: Sequence[float] | None = None,
    ridge: float = 1e-3,
) -> Tensor:
    """Solve the multi-task data-metric ridge merge without forming an inverse.

    Implements (sum_k w_k DeltaW_k Sigma_k) @
    (sum_k w_k Sigma_k + ridge * Sigma_0)^(-1).
    """
    if not edits or len(edits) != len(task_covariances):
        raise ValueError("edits and task_covariances must have the same nonzero length")
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    coefficients = list(weights) if weights is not None else [1.0] * len(edits)
    if len(coefficients) != len(edits) or any(weight < 0 for weight in coefficients):
        raise ValueError("weights must be nonnegative and match the number of edits")

    converted_edits = [_float_matrix(edit, "edit") for edit in edits]
    output_dim, input_dim = converted_edits[0].shape
    if any(edit.shape != (output_dim, input_dim) for edit in converted_edits):
        raise ValueError("all edits must have matching [output, input] shapes")
    background = _float_matrix(background_covariance, "background_covariance")
    if background.shape != (input_dim, input_dim):
        raise ValueError("background_covariance has an incompatible shape")

    numerator = torch.zeros_like(converted_edits[0])
    denominator = ridge * background
    for edit, covariance, weight in zip(converted_edits, task_covariances, coefficients):
        task_cov = _float_matrix(covariance, "task_covariance")
        if task_cov.shape != (input_dim, input_dim):
            raise ValueError("a task covariance has an incompatible shape")
        if task_cov.device != background.device or edit.device != background.device:
            raise ValueError("edits and covariances must be on the same device")
        numerator = numerator + weight * (edit @ task_cov)
        denominator = denominator + weight * task_cov
    return torch.linalg.solve(denominator.transpose(0, 1), numerator.transpose(0, 1)).transpose(0, 1)


def joint_protected_basis(
    bases: Sequence[Tensor],
    *,
    max_rank: int | None = None,
    relative_tolerance: float | None = None,
) -> Tensor:
    """Build an orthonormal basis for the joint protected span using SVD."""
    if not bases:
        raise ValueError("at least one basis is required")
    matrices = [_float_matrix(basis, "basis") for basis in bases]
    feature_dim = matrices[0].shape[0]
    if any(matrix.shape[0] != feature_dim for matrix in matrices):
        raise ValueError("all bases must have the same feature dimension")
    concatenated = torch.cat(matrices, dim=1)
    if concatenated.shape[1] == 0:
        return concatenated
    left, singular_values, _ = torch.linalg.svd(concatenated, full_matrices=False)
    if relative_tolerance is None:
        relative_tolerance = max(concatenated.shape) * torch.finfo(torch.float32).eps
    rank = int((singular_values > singular_values[0] * relative_tolerance).sum().item())
    if max_rank is not None:
        if max_rank < 0:
            raise ValueError("max_rank must be nonnegative")
        rank = min(rank, max_rank)
    return left[:, :rank]


def whitened_protected_projection(
    edit: Tensor,
    protected_basis: Tensor,
    metric_covariance: Tensor,
    *,
    eigenvalue_floor: float = 1e-6,
) -> Tensor:
    """Remove protected input directions after whitening by the data metric.

    The edit is transformed as DeltaW_white = DeltaW @ Sigma^(1/2), projected
    off the protected span, then mapped back with Sigma^(-1/2).
    """
    update = _float_matrix(edit, "edit")
    basis = _float_matrix(protected_basis, "protected_basis")
    covariance = _float_matrix(metric_covariance, "metric_covariance")
    input_dim = update.shape[1]
    if basis.shape[0] != input_dim or covariance.shape != (input_dim, input_dim):
        raise ValueError("protected basis or metric covariance has an incompatible shape")
    if eigenvalue_floor <= 0:
        raise ValueError("eigenvalue_floor must be positive")
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    roots = eigenvalues.clamp_min(eigenvalue_floor).sqrt()
    metric_root = (eigenvectors * roots) @ eigenvectors.T
    metric_inverse_root = (eigenvectors * roots.reciprocal()) @ eigenvectors.T
    if basis.shape[1] == 0:
        return update
    orthonormal_basis, _ = torch.linalg.qr(basis, mode="reduced")
    whitened_edit = update @ metric_root
    protected_component = (whitened_edit @ orthonormal_basis) @ orthonormal_basis.T
    return (whitened_edit - protected_component) @ metric_inverse_root


def fast_whitened_projection(
    edit: Tensor,
    protected_basis: Tensor,
    metric: LowRankMetric,
) -> Tensor:
    """Fast O(d_out * d_in * r) whitened null-space projection using LowRankMetric."""
    update = _float_matrix(edit, "edit")
    basis = _float_matrix(protected_basis, "protected_basis")
    if basis.shape[0] != metric.dim or update.shape[1] != metric.dim:
        raise ValueError("protected basis or edit has an incompatible dimension")
    if basis.shape[1] == 0:
        return update
    orthonormal_basis, _ = torch.linalg.qr(basis, mode="reduced")
    whitened_edit = apply_c0_power(update, metric, 0.5, side="right")
    protected_component = (whitened_edit @ orthonormal_basis) @ orthonormal_basis.transpose(0, 1)
    return apply_c0_power(whitened_edit - protected_component, metric, -0.5, side="right")


def relative_activation_shift(before: Tensor, after: Tensor, *, epsilon: float = 1e-12) -> Tensor:
    """Relative Frobenius shift between activation batches."""
    before_matrix = _float_matrix(before, "before")
    after_matrix = _float_matrix(after, "after")
    if before_matrix.shape != after_matrix.shape:
        raise ValueError("before and after activations must have matching shapes")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    return torch.linalg.norm(after_matrix - before_matrix) / torch.linalg.norm(before_matrix).clamp_min(epsilon)


def principal_angle(first_basis: Tensor, second_basis: Tensor) -> Tensor:
    """Return the largest principal angle, in radians, between two subspaces."""
    first = _float_matrix(first_basis, "first_basis")
    second = _float_matrix(second_basis, "second_basis")
    if first.shape[0] != second.shape[0] or not first.shape[1] or not second.shape[1]:
        raise ValueError("bases must have a shared feature dimension and nonempty spans")
    first_q, _ = torch.linalg.qr(first, mode="reduced")
    second_q, _ = torch.linalg.qr(second, mode="reduced")
    singular_values = torch.linalg.svdvals(first_q.transpose(0, 1) @ second_q)
    smallest = singular_values.min().clamp(0.0, 1.0)
    return torch.acos(smallest)


def entanglement_residual(
    raw_edit: Tensor,
    compiled_edit: Tensor,
    activations: Tensor,
    *,
    epsilon: float = 1e-12,
) -> Tensor:
    """Return 1 - compiled signal energy / raw signal energy on held activations."""
    raw = _float_matrix(raw_edit, "raw_edit")
    compiled = _float_matrix(compiled_edit, "compiled_edit")
    samples = _float_matrix(activations, "activations")
    if raw.shape != compiled.shape or raw.shape[1] != samples.shape[1]:
        raise ValueError("edit and activation dimensions do not match")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    raw_energy = torch.linalg.norm(samples @ raw.transpose(0, 1)).square()
    compiled_energy = torch.linalg.norm(samples @ compiled.transpose(0, 1)).square()
    return 1.0 - compiled_energy / raw_energy.clamp_min(epsilon)


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    reasons: tuple[str, ...]


def invariance_gate(
    *,
    canonical_gain: float,
    paraphrase_gain: float,
    short_budget_gain: float,
    long_budget_gain: float,
    perplexity_ratio: float,
    max_paraphrase_drop: float = 0.30,
    max_perplexity_ratio: float = 1.05,
) -> GateResult:
    """Apply the proposal's paraphrase, longer-budget, and collateral checks."""
    if max_paraphrase_drop < 0 or max_perplexity_ratio <= 0:
        raise ValueError("gate thresholds must be nonnegative and positive, respectively")
    metrics = (canonical_gain, paraphrase_gain, short_budget_gain, long_budget_gain, perplexity_ratio)
    if any(not torch.isfinite(torch.tensor(value)) for value in metrics):
        raise ValueError("gate metrics must be finite")
    reasons: list[str] = []
    minimum_paraphrase_gain = canonical_gain * (1.0 - max_paraphrase_drop)
    if paraphrase_gain < minimum_paraphrase_gain:
        reasons.append("paraphrase_gain_drop")
    if long_budget_gain < short_budget_gain:
        reasons.append("long_budget_regression")
    if perplexity_ratio > max_perplexity_ratio:
        reasons.append("perplexity_limit")
    return GateResult(accepted=not reasons, reasons=tuple(reasons))