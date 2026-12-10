import torch

from cofwsp.allocation import allocate_layers
from cofwsp.linalg import (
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


def test_low_rank_metric_apply_c0_power_matches_dense():
    gen = torch.Generator().manual_seed(11)
    bg = torch.randn((12, 24), generator=gen)
    mat = torch.randn((8, 24), generator=gen)
    dense_cov = activation_covariance(bg, shrinkage=0.05)
    metric = fit_low_rank_metric(bg, shrinkage=0.05)
    evals, evecs = torch.linalg.eigh(dense_cov)
    for power in (-1.0, -0.5, 0.5):
        dense_pow = (evecs * evals.pow(power)) @ evecs.T
        torch.testing.assert_close(apply_c0_power(mat, metric, power, side="right"), mat @ dense_pow, atol=1e-4, rtol=1e-4)


def test_woodbury_and_fast_projection_match_dense():
    gen = torch.Generator().manual_seed(23)
    bg = torch.randn((16, 20), generator=gen)
    x_task = torch.randn((10, 20), generator=gen)
    rhs = torch.randn((6, 20), generator=gen)
    metric = fit_low_rank_metric(bg, shrinkage=0.05)
    dense_c0 = activation_covariance(bg, shrinkage=0.05)
    dense_st = activation_covariance(x_task, shrinkage=0.0)
    solved_fast = woodbury_ridge_solve(rhs, x_task, metric, mu=2.0)
    solved_dense = torch.linalg.solve((dense_st + 2.0 * dense_c0).T, rhs.T).T
    torch.testing.assert_close(solved_fast, solved_dense, atol=1e-4, rtol=1e-4)

    prot = torch.linalg.eigh(dense_c0)[1][:, -4:]
    proj_fast = fast_whitened_projection(rhs, prot, metric)
    proj_dense = whitened_protected_projection(rhs, prot, dense_c0)
    torch.testing.assert_close(proj_fast, proj_dense, atol=1e-4, rtol=1e-4)


def test_metric_overlap_with_metric_is_non_constant_for_distinct_bases():
    gen = torch.Generator().manual_seed(31)
    bg = torch.randn((24, 16), generator=gen)
    cov = activation_covariance(bg, shrinkage=0.05)
    b1 = torch.eye(16, 4)
    b2 = torch.cat([torch.zeros((4, 4)), torch.eye(4), torch.zeros((8, 4))], dim=0)
    ov_dense = metric_overlap(b1, b2, metric=cov)
    ov_lr = metric_overlap(b1, b2, metric=fit_low_rank_metric(bg, shrinkage=0.05))
    torch.testing.assert_close(ov_dense, ov_lr, atol=1e-4, rtol=1e-4)
    assert ov_dense.item() < 0.99