"""Adjustable gate angles shared by QAOA and VQE.

An adjustable angle is a :class:`~qpiai_quantum.circuit.Parameter` formula
written straight into the gate, such as ``circuit.rx(0, 2 * theta + 0.5)``.
Numeric angles are fixed. :func:`bind_parameters` fills the formulas with
values, :func:`count_parameters` counts them, and :func:`parameterize` is the
deprecated index-based way to turn a numeric angle into a formula.
"""

import copy
import math
import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any, cast

import numpy as np

from ...circuit import Circuit
from ...icr.circuitoperation import CircuitOperation, OperationType
from ...icr.parameter import (
    Parameter,
    ParameterExpression,
    legacy_vector,
    ordered_parameters,
)


def _index(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _finite(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


class AngleAlreadySymbolicError(ValueError):
    """Raised by :func:`parameterize` for an angle that is already a formula."""


def parameterize(
    circuit: Circuit,
    parameter_index: int,
    *,
    operation_index: int | None = None,
    argument_index: int = 0,
    scale: float = 1.0,
    offset: float = 0.0,
) -> None:
    """Deprecated: turn one numeric gate angle into ``scale * θ[index] + offset``.

    Pass the formula as the gate angle instead. This::

        circuit.rx(0, 0.0)
        parameterize(circuit, 0, scale=2)

    becomes::

        theta = ParameterVector("θ", 1)
        circuit.rx(0, 2 * theta[0])

    By default the last operation added to ``circuit`` is changed; otherwise
    the one at zero-based ``operation_index``. ``argument_index`` selects an
    angle within a gate with several angles. The numeric angle is replaced by
    the formula, in the shared vector ``θ``. Reusing an index shares that
    value across gates. Deprecated since 0.9.0; removed in 0.11.0.

    Raises:
        ValueError: If the selection is invalid or the angle is already a
            formula.
    """
    warnings.warn(
        "parameterize() is deprecated since 0.9.0 and will be removed in 0.11.0; "
        "pass a Parameter formula as the gate angle instead, for example "
        "theta = ParameterVector('θ', n); circuit.rx(0, 2 * theta[0]).",
        DeprecationWarning,
        stacklevel=2,
    )
    parameter_index = _index(parameter_index, "parameter_index")
    argument_index = _index(argument_index, "argument_index")
    scale = _finite(scale, "scale")
    offset = _finite(offset, "offset")
    operations = list(circuit.icr.evolve)
    selected = (
        len(operations) - 1
        if operation_index is None
        else _index(operation_index, "operation_index")
    )
    if not 0 <= selected < len(operations):
        raise ValueError("operation_index must identify an existing gate")
    chain = [operations[selected]]
    while getattr(chain[-1], "base_operation", None) is not None:
        chain.append(chain[-1].base_operation)
    operation = chain[-1]
    if (
        operation.operation_type != OperationType.N_QUBIT_PARAMETRIC
        or not operation.params
    ):
        raise ValueError("Choose a gate with numeric angle arguments")
    if argument_index >= len(operation.params):
        raise ValueError("argument_index is outside the gate's angle arguments")
    if isinstance(operation.params[argument_index], ParameterExpression):
        raise AngleAlreadySymbolicError("This angle is already a parameter formula")
    operation._replace_angle(
        argument_index, scale * legacy_vector()[parameter_index] + offset
    )
    # Controlled wrappers repeat their base gate's angles.
    for wrapper in reversed(chain[:-1]):
        wrapper.params = list(wrapper.base_operation.params or [])


def circuit_parameters(circuit: Circuit) -> list[Parameter]:
    """Return ``circuit``'s parameters in the order of its value list.

    The order is the circuit's declared order if it has one (standard QAOA
    declares ``[γ[0], β[0], γ[1], β[1], ...]``). Otherwise parameters come in
    order of first appearance, and a :class:`~qpiai_quantum.circuit.ParameterVector`
    takes the slots ``name[0]`` up to its highest used element.

    Raises:
        ValueError: If two different parameters share a name.
    """
    return ordered_parameters(
        circuit.icr.evolve, getattr(circuit.icr, "parameter_order", None)
    )


def count_parameters(circuit: Circuit) -> int:
    """Count the values a circuit needs: one per parameter slot.

    Numeric angles are fixed and not counted. See :func:`circuit_parameters`
    for the order of the values.
    """
    return len(circuit_parameters(circuit))


def require_bound(circuit: Circuit, action: str, hint: str) -> None:
    """Raise if ``circuit`` still has parameters without values.

    ``action`` names what was refused (for example ``"export to QASM"``) and
    ``hint`` says how to supply the values.
    """
    count = count_parameters(circuit)
    if count:
        noun = "parameter" if count == 1 else "parameters"
        raise ValueError(
            f"Cannot {action}: the circuit has {count} unbound {noun}. {hint}"
        )


def _drop_template_metadata(metadata: dict) -> None:
    """Remove metadata that describes a template, not a bound circuit."""
    # Deprecated QAOA count, removed in 0.11.0 with the index-based marks.
    metadata.get("qaoa", {}).pop("parameter_count", None)
    # A suggested starting point only applies to the unbound template.
    vqe_metadata = metadata.get("vqe", {})
    vqe_metadata.pop("suggested_initial_point", None)
    if "vqe" in metadata and not vqe_metadata:
        del metadata["vqe"]


def assign_angles(
    operation: CircuitOperation,
    values: Mapping[Parameter, float | ParameterExpression],
) -> None:
    """Substitute ``values`` into every angle of ``operation``, in place.

    Controlled wrappers take their base gate's new angles, and built-in
    composites (such as RZZ) rebuild their cached body.
    """
    base = getattr(operation, "base_operation", None)
    if base is not None:
        assign_angles(base, values)
        operation.params = copy.copy(base.params)
        return
    angles = [
        value.subs(values) if isinstance(value, ParameterExpression) else value
        for value in operation.params or []
    ]
    order = getattr(operation, "order", None)
    if order is not None:
        if (
            angles != list(operation.params or [])
            and type(operation) is not CircuitOperation
        ):
            try:
                constructor = cast(Callable[..., CircuitOperation], type(operation))
                rebuilt = constructor(*operation.qubits, *angles)
            except (TypeError, ValueError):
                raise ValueError(
                    "Cannot rebuild this parameterized composite; bind its body gates instead"
                )
            operation.order = rebuilt.order
        else:
            for child in order:
                assign_angles(child, values)
    if operation.params is not None:
        operation.params = angles


def bind_parameters(
    circuit: Circuit,
    parameters: Iterable[float] | Mapping[Any, float] | None,
    *,
    inplace: bool = False,
) -> Circuit:
    """Fill a circuit's parameters with values.

    ``parameters`` is either a vector with exactly one finite value per slot,
    in the order of :func:`circuit_parameters`, or a mapping from parameters
    (or their names) to values. A mapping may leave some parameters out; they
    stay symbolic, so the result is a smaller template. Numeric angles,
    controls, composite bodies and registers are kept.

    By default the circuit is left unchanged and a new one is returned;
    ``None`` returns an independent copy. With ``inplace=True`` the angles are
    filled into ``circuit`` itself, which is returned, and nothing is copied.
    Use that only for a circuit no other code still needs as a template.

    Args:
        circuit: The template to bind.
        parameters: A value vector, a ``{parameter or name: value}`` mapping,
            or ``None``.
        inplace: Fill ``circuit`` itself instead of a copy.

    Returns:
        The bound circuit: a new one, or ``circuit`` when ``inplace`` is true.
    """
    order = circuit_parameters(circuit)
    values: dict[Parameter, float] | None = None
    if isinstance(parameters, Mapping):
        by_name = {parameter.name: parameter for parameter in order}
        values = {}
        for key, value in parameters.items():
            parameter = by_name.get(key) if isinstance(key, str) else key
            if not isinstance(parameter, Parameter) or parameter not in set(order):
                name = key if isinstance(key, str) else str(key)
                raise ValueError(f"The circuit has no parameter named {name!r}")
            values[parameter] = _finite(value, f"The value for {parameter.name!r}")
    elif parameters is not None:
        try:
            vector = np.asarray(list(parameters), dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Supply a one-dimensional vector of finite parameter values"
            )
        if (
            vector.ndim != 1
            or len(vector) != len(order)
            or not np.all(np.isfinite(vector))
        ):
            raise ValueError(
                f"Ansatz requires exactly {len(order)} finite parameter values. "
                "Numeric angles are fixed; write each adjustable angle with a Parameter."
            )
        values = {parameter: float(value) for parameter, value in zip(order, vector)}

    declared = getattr(circuit.icr, "parameter_order", None)
    remaining = (
        None
        if declared is None
        else [p for p in declared if values is None or p not in values]
    )

    def finish(result: Circuit) -> Circuit:
        result.icr.parameter_order = remaining or None
        if values is not None and result.icr.metadata and not count_parameters(result):
            _drop_template_metadata(result.icr.metadata)
        return result

    if inplace:
        if values is None:
            return circuit
        for operation in circuit.icr.evolve:
            assign_angles(operation, values)
        return finish(circuit)

    metadata = copy.deepcopy(circuit.icr.metadata or {})
    registers = copy.deepcopy([*circuit.icr.qregs, *circuit.icr.cregs])
    result = Circuit(*registers, name=circuit.name, metadata=metadata)
    for operation in circuit.icr.evolve:
        bound = copy.deepcopy(operation)
        if values is not None:
            assign_angles(bound, values)
        result.add_operation(bound)
    return finish(result)


def bind_for_measurement(
    circuit: Circuit, parameters: Iterable[float] | None
) -> Circuit:
    """Bind a solver's ansatz and give it one classical bit per qubit.

    The solvers measure qubit ``i`` into classical bit ``i``, whatever
    classical bits the ansatz itself declares.
    """
    bound = bind_parameters(circuit, parameters)
    if bound.num_clbits == bound.num_qubits:
        return bound
    result = Circuit(bound.num_qubits, name=bound.name, metadata=bound.icr.metadata)
    for operation in bound.icr.evolve:
        result.add_operation(operation)
    result.icr.parameter_order = bound.icr.parameter_order
    return result
