"""Budget-compatible QAOA differentiation of scalar objectives.

Exact gate-wise parameter shift applies to expectation values, not nonlinear
distribution aggregations such as CVaR. Every probe uses the solver's normal
execution guard; no simulator-only state access or authentication bypass occurs.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ...circuit import Circuit
from ...icr.circuitoperation import CircuitOperation, OperationType
from ...icr.parameter import ParameterExpression, used_parameters
from .parameters import bind_parameters, circuit_parameters

Objective = Callable[[np.ndarray], float]
Gradient = Callable[[np.ndarray, Objective], np.ndarray]


@dataclass
class CircuitObjective:
    """Scalar objective with a separate budgeted gate-probe execution path."""

    evaluate: Callable[[np.ndarray, Circuit | None, bool], float]

    def __call__(self, parameters: np.ndarray) -> float:
        """Evaluate an ordinary candidate parameter vector."""
        return self.evaluate(parameters, None, False)

    def probe(self, parameters: np.ndarray, circuit: Circuit) -> float:
        """Evaluate a gate-shifted circuit that is not a candidate solution."""
        return self.evaluate(parameters, circuit, True)


def finite_difference(
    parameters: np.ndarray, objective: Objective, step: float
) -> np.ndarray:
    """Central differences, with two budgeted probes per logical parameter."""
    gradient = np.zeros_like(parameters, dtype=float)
    for index in range(len(parameters)):
        plus, minus = parameters.copy(), parameters.copy()
        plus[index] += step
        minus[index] -= step
        gradient[index] = (objective(plus) - objective(minus)) / (2.0 * step)
    return gradient


def spsa_gradient(
    parameters: np.ndarray,
    objective: Objective,
    step: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Two-probe simultaneous perturbation with a caller-owned random stream."""
    direction = rng.choice([-1.0, 1.0], size=parameters.shape)
    difference = objective(parameters + step * direction) - objective(
        parameters - step * direction
    )
    return np.asarray(difference / (2.0 * step) * direction, dtype=float)


_SHIFT_ROTATIONS = {"RX", "RY", "RZ", "RXX", "RYY", "RZZ"}


def _shift_terms(
    circuit: Circuit,
) -> tuple[int, list[tuple[int, list[tuple[int, float]]]]]:
    """Find the gates the parameter-shift rule moves.

    Returns the number of parameters, and for each gate whose angle is a
    formula ``(gate position, [(parameter position, coefficient), ...])``.
    The formula's constant does not change the derivative.

    Raises:
        ValueError: If a formula sits anywhere but in the single angle of a
            top-level RX, RY, RZ, RXX, RYY or RZZ gate.
    """
    order = circuit_parameters(circuit)
    position = {parameter: index for index, parameter in enumerate(order)}
    active: list[tuple[int, list[tuple[int, float]]]] = []
    for index, operation in enumerate(circuit.icr.evolve):
        if not used_parameters([operation]):
            continue
        angle = (operation.params or [None])[0]
        if (
            operation.operation_type != OperationType.N_QUBIT_PARAMETRIC
            or operation.gate_name.upper() not in _SHIFT_ROTATIONS
            or getattr(operation, "base_operation", None) is not None
            or len(operation.params or []) != 1
            or not isinstance(angle, ParameterExpression)
        ):
            raise ValueError(
                "parameter_shift requires supported single-angle Pauli rotations"
            )
        active.append(
            (
                index,
                [
                    (position[parameter], angle.coefficient(parameter))
                    for parameter in angle.parameters
                ],
            )
        )
    return len(order), active


def supports_parameter_shift(circuit: Circuit) -> bool:
    """Return whether :func:`parameter_shift` can differentiate ``circuit``."""
    try:
        _shift_terms(circuit)
    except ValueError:
        return False
    return True


def parameter_shift(
    parameters: np.ndarray,
    circuit: Circuit,
    evaluate: Callable[[np.ndarray, Circuit], float],
) -> np.ndarray:
    """Shift each rotation whose angle is a formula and sum by the chain rule.

    ``circuit`` is the template. A gate angle ``c1 * p1 + c2 * p2 + ... +
    constant`` adds ``c_k`` times the gate's shift difference to the
    derivative for ``p_k``. The template is bound to ``parameters`` first, so
    the shifted circuits passed to ``evaluate`` carry numeric angles only.
    Numeric angles are held fixed. Unsupported gates with formulas are
    rejected before any probe is submitted.
    """
    count, active = _shift_terms(circuit)
    if len(parameters) != count:
        if count == 0:
            raise ValueError(
                f"parameter_shift got {len(parameters)} values, but the circuit "
                "has no parameters: its angles are already numbers. Pass the "
                "template, built without values (for example "
                "standard_qaoa_ansatz(...) without parameters=)."
            )
        raise ValueError(
            f"parameter_shift got {len(parameters)} values for a circuit with "
            f"{count} parameters."
        )
    gradient = np.zeros_like(parameters, dtype=float)
    if not active:
        return gradient
    # Binding maps each top-level template operation to one bound operation.
    bound = list(bind_parameters(circuit, parameters).icr.evolve)
    for gate_index, terms in active:
        if all(coefficient == 0 for _, coefficient in terms):
            continue
        plus, minus = Circuit(circuit.num_qubits), Circuit(circuit.num_qubits)
        for index, operation in enumerate(bound):
            positive, negative = deepcopy(operation), deepcopy(operation)
            if index == gate_index:
                # Rebuild the numeric rotation so cached decomposition bodies
                # (notably RZZ.order) cannot retain the original angle.
                positive = CircuitOperation(
                    operation.operation_type,
                    operation.gate_name,
                    operation.qubits,
                    [operation.params[0] + np.pi / 2],
                )
                negative = CircuitOperation(
                    operation.operation_type,
                    operation.gate_name,
                    operation.qubits,
                    [operation.params[0] - np.pi / 2],
                )
            plus.add_operation(positive)
            minus.add_operation(negative)
        difference = (evaluate(parameters, plus) - evaluate(parameters, minus)) / 2.0
        for parameter_index, coefficient in terms:
            gradient[parameter_index] += coefficient * difference
    return gradient
