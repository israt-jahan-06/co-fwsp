"""Minimum-crosstalk task-to-layer routing for Co-FWSP Stage 2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from torch import Tensor


@dataclass(frozen=True)
class LayerAllocation:
    layers: tuple[int, ...]
    objective: float
    solver_message: str


def allocate_layers(
    utilities: Tensor,
    pairwise_overlap: Tensor,
    *,
    overlap_penalty: float,
) -> LayerAllocation:
    """Assign each task to one layer, maximizing utility minus collision cost.

    ``utilities`` has shape [tasks, layers]. ``pairwise_overlap`` has shape
    [tasks, tasks, layers], with each entry charging the cost of placing that
    task pair together at that layer. The objective is
    sum(k,l) utility[k,l] * x[k,l] - overlap_penalty * overlap[a,b,l] * y[a,b,l].
    """
    utility_tensor = torch.as_tensor(utilities, dtype=torch.float32).detach().cpu()
    overlap_tensor = torch.as_tensor(pairwise_overlap, dtype=torch.float32).detach().cpu()
    if utility_tensor.ndim != 2 or not utility_tensor.numel():
        raise ValueError("utilities must be a nonempty [tasks, layers] matrix")
    task_count, layer_count = utility_tensor.shape
    if overlap_tensor.shape != (task_count, task_count, layer_count):
        raise ValueError("pairwise_overlap must have shape [tasks, tasks, layers]")
    if not torch.isfinite(utility_tensor).all() or not torch.isfinite(overlap_tensor).all():
        raise ValueError("utilities and overlaps must be finite")
    if torch.any(overlap_tensor < 0):
        raise ValueError("pairwise overlaps must be nonnegative costs")
    if overlap_penalty < 0 or not np.isfinite(overlap_penalty):
        raise ValueError("overlap_penalty must be finite and nonnegative")
    if not torch.allclose(overlap_tensor, overlap_tensor.transpose(0, 1)):
        raise ValueError("pairwise_overlap must be symmetric across task pairs")

    pairs = [(first, second) for first in range(task_count) for second in range(first + 1, task_count)]
    assignment_count = task_count * layer_count
    collision_count = len(pairs) * layer_count
    variable_count = assignment_count + collision_count
    objective = np.zeros(variable_count, dtype=np.float64)
    objective[:assignment_count] = -utility_tensor.numpy().reshape(-1)

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    row_index = 0

    def add_constraint(terms: list[tuple[int, float]], lower: float, upper: float) -> None:
        nonlocal row_index
        for column, value in terms:
            rows.append(row_index)
            columns.append(column)
            values.append(value)
        lower_bounds.append(lower)
        upper_bounds.append(upper)
        row_index += 1

    for task in range(task_count):
        add_constraint(
            [(task * layer_count + layer, 1.0) for layer in range(layer_count)],
            1.0,
            1.0,
        )

    for pair_index, (first, second) in enumerate(pairs):
        for layer in range(layer_count):
            collision_index = assignment_count + pair_index * layer_count + layer
            objective[collision_index] = overlap_penalty * overlap_tensor[first, second, layer].item()
            first_assignment = first * layer_count + layer
            second_assignment = second * layer_count + layer
            add_constraint([(collision_index, 1.0), (first_assignment, -1.0)], -np.inf, 0.0)
            add_constraint([(collision_index, 1.0), (second_assignment, -1.0)], -np.inf, 0.0)
            add_constraint(
                [(first_assignment, 1.0), (second_assignment, 1.0), (collision_index, -1.0)],
                -np.inf,
                1.0,
            )

    constraints = LinearConstraint(
        coo_matrix((values, (rows, columns)), shape=(row_index, variable_count)).tocsr(),
        np.asarray(lower_bounds),
        np.asarray(upper_bounds),
    )
    result = milp(
        objective,
        integrality=np.ones(variable_count, dtype=np.int8),
        bounds=Bounds(np.zeros(variable_count), np.ones(variable_count)),
        constraints=constraints,
        options={"presolve": True},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"layer allocation failed: {result.message}")
    assignment = result.x[:assignment_count].reshape(task_count, layer_count)
    layers = tuple(int(layer) for layer in assignment.argmax(axis=1))
    return LayerAllocation(
        layers=layers,
        objective=float(-result.fun),
        solver_message=str(result.message),
    )