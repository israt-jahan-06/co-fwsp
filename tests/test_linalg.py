import torch

from cofwsp.allocation import allocate_layers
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


def test_activation_covariance_uses_trace_scaled_shrinkage():
    activations = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    covariance = activation_covariance(activations, shrinkage=0.5)
    torch.testing.assert_close(covariance, torch.tensor([[1.125, 0.0], [0.0, 2.625]]))


def test_fisher_snr_detects_separated_contrast_means():
    positive = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    negative = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    score = fisher_snr(positive, negative, torch.eye(2))
    torch.testing.assert_close(score, torch.tensor(2.0))


def test_ridge_merge_matches_single_task_closed_form():
    edit = torch.tensor([[1.0, 2.0]])
    task_covariance = torch.diag(torch.tensor([2.0, 1.0]))
    background = torch.eye(2)
    merged = ridge_merge([edit], [task_covariance], background, ridge=1.0)
    expected = edit @ task_covariance @ torch.linalg.inv(task_covariance + background)
    torch.testing.assert_close(merged, expected)


def test_whitened_projection_removes_protected_direction():
    edit = torch.tensor([[1.0, 2.0]])
    protected = torch.tensor([[1.0], [0.0]])
    projected = whitened_protected_projection(edit, protected, torch.eye(2))
    torch.testing.assert_close(projected, torch.tensor([[0.0, 2.0]]), atol=1e-6, rtol=0.0)


def test_joint_basis_and_overlap_are_orthonormal_and_bounded():
    basis = joint_protected_basis([torch.tensor([[1.0], [0.0]]), torch.tensor([[2.0], [0.0]])])
    torch.testing.assert_close(basis.transpose(0, 1) @ basis, torch.eye(1))
    overlap = metric_overlap(basis, torch.tensor([[1.0], [1.0]]))
    assert 0.49 < overlap.item() < 0.51


def test_diagnostics_measure_shift_angle_and_entanglement():
    before = torch.tensor([[1.0, 0.0]])
    after = torch.tensor([[0.0, 1.0]])
    assert relative_activation_shift(before, after).item() > 1.4
    assert principal_angle(before.T, after.T).item() > 1.5
    residual = entanglement_residual(
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[0.0, 0.0]]),
        torch.tensor([[1.0, 0.0]]),
    )
    torch.testing.assert_close(residual, torch.tensor(1.0))


def test_invariance_gate_reports_all_failed_conditions():
    result = invariance_gate(
        canonical_gain=1.0,
        paraphrase_gain=0.5,
        short_budget_gain=0.8,
        long_budget_gain=0.7,
        perplexity_ratio=1.1,
    )
    assert not result.accepted
    assert result.reasons == (
        "paraphrase_gain_drop",
        "long_budget_regression",
        "perplexity_limit",
    )


def test_layer_allocator_separates_high_overlap_tasks_when_worthwhile():
    utilities = torch.tensor([[10.0, 9.0], [10.0, 9.0]], requires_grad=True)
    overlaps = torch.zeros((2, 2, 2))
    overlaps[0, 1, 0] = overlaps[1, 0, 0] = 1.0
    overlaps.requires_grad_()
    allocation = allocate_layers(utilities, overlaps, overlap_penalty=5.0)
    assert set(allocation.layers) == {0, 1}
    assert allocation.objective == 19.0


def test_layer_allocator_keeps_tasks_together_when_utility_dominates():
    utilities = torch.tensor([[10.0, 0.0], [10.0, 0.0]])
    overlaps = torch.zeros((2, 2, 2))
    overlaps[0, 1, 0] = overlaps[1, 0, 0] = 1.0
    allocation = allocate_layers(utilities, overlaps, overlap_penalty=2.0)
    assert allocation.layers == (0, 0)
    assert allocation.objective == 18.0