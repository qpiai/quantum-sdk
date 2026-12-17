import math
import warnings
from enum import Enum
from collections.abc import Callable
from typing import Any, Optional, cast
from .parameter import (
    AngleValue,
    ParameterExpression,
    ParameterVectorElement,
    legacy_vector,
)
from .validation import validate_index, validate_parameter


class OperationType(Enum):
    N_QUBIT_NON_PARAMETRIC = "n_qubit_non_parametric"
    N_QUBIT_PARAMETRIC = "n_qubit_parametric"
    MEASURE = "measure"
    BARRIER = "barrier"
    RESET = "reset"
    SWAP = "swap"
    OPERATION = "operation"


def _warn_angle_marks(field: str) -> None:
    warnings.warn(
        f"CircuitOperation.{field} is deprecated since 0.9.0 and will be removed "
        "in 0.11.0; pass a Parameter formula as the gate angle instead, for "
        "example theta = Parameter('theta'); circuit.rx(0, 2 * theta + 0.5).",
        DeprecationWarning,
        stacklevel=3,
    )


def _nonnegative_index(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("parameter_index must be a nonnegative integer")
    return value


def _finite_number(value: object, name: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


class _BindingsView(dict):
    """Index-based marks worked out from a gate's angle formulas.

    Changing an entry rewrites the gate angle, so the formula stays the only
    record of the mark.
    """

    def __init__(self, operation: "CircuitOperation") -> None:
        self._operation = operation
        marks: dict[int, tuple[int, float, float]] = {}
        for argument, value in enumerate(operation.params or []):
            if isinstance(value, ParameterExpression) and len(value.parameters) == 1:
                (parameter,) = value.parameters
                if isinstance(parameter, ParameterVectorElement):
                    marks[argument] = (
                        parameter.index,
                        value.coefficient(parameter),
                        value.constant,
                    )
        super().__init__(marks)

    def __setitem__(self, argument: int, binding: tuple[int, float, float]) -> None:
        if isinstance(argument, bool) or not isinstance(argument, int) or argument < 0:
            raise ValueError("argument_index must be a nonnegative integer")
        if not isinstance(binding, tuple | list) or len(binding) != 3:
            raise ValueError("Each angle binding needs an index, scale, and offset")
        index, scale, offset = binding
        index = _nonnegative_index(index)
        scale = _finite_number(scale, "scale")
        offset = _finite_number(offset, "offset")
        self._operation._replace_angle(
            argument, scale * legacy_vector()[index] + offset
        )
        super().__setitem__(argument, (index, scale, offset))

    def __delitem__(self, argument: int) -> None:
        super().__delitem__(argument)
        value = (self._operation.params or [])[argument]
        constant = value.constant if isinstance(value, ParameterExpression) else value
        self._operation._replace_angle(argument, constant)

    def pop(self, argument: int, *default: object) -> object:  # type: ignore[override]
        if argument in self:
            binding = self[argument]
            del self[argument]
            return binding
        if default:
            return default[0]
        raise KeyError(argument)

    def clear(self) -> None:
        for argument in list(self):
            del self[argument]

    def update(self, *args: Any, **kwargs: Any) -> None:
        for argument, binding in dict(*args, **kwargs).items():
            self[argument] = binding


class CircuitOperation:
    _registry: dict[str, type["CircuitOperation"]] = {}
    order: list["CircuitOperation"] | None
    base_operation: "CircuitOperation"
    control_qubits: list[int]

    def __init_subclass__(cls):
        """
        Register the subclass into the registry.
        """

        if cls.__name__ in CircuitOperation._registry:
            raise ValueError(f"Duplicate subclass name: {cls.__name__}")

        CircuitOperation._registry[cls.__name__] = cls

    @classmethod
    def get_gate(cls, name: str):
        """
        Get the subclass from the registry by name.
        """
        return CircuitOperation._registry.get(name, None)

    @classmethod
    def list_gates(cls):
        """
        List all the registered subclasses.
        """
        return list(CircuitOperation._registry.keys())

    def __init__(
        self,
        operation_type: OperationType,
        gate_name: str,
        qubits: list[int],
        params: list[float | ParameterExpression] | None = None,
        clbits: list[int] | None = None,
        parameter_index: int | None = None,
        parameter_scale: float = 1.0,
    ):
        self.operation_type = operation_type
        self.gate_name = gate_name
        self.qubits = [validate_index(q) for q in qubits]
        if len(set(self.qubits)) != len(self.qubits):
            raise ValueError("Duplicate qubits are not allowed")
        self.params = (
            None if params is None else [validate_parameter(p) for p in params]
        )
        self.clbits = None if clbits is None else [validate_index(c) for c in clbits]
        self._pending_parameter_scale = 1.0
        if parameter_scale != 1.0:
            self.parameter_scale = parameter_scale
        if parameter_index is not None:
            self.parameter_index = parameter_index

    def _replace_angle(
        self, argument: int, value: "float | ParameterExpression"
    ) -> None:
        """Set one angle and keep a cached gate body in step with it.

        A built-in composite (such as RZZ) is rebuilt through its constructor,
        so its body never keeps the old angle.

        Raises:
            ValueError: For a controlled wrapper or a custom composite parent,
                whose angles belong to the gates inside them.
        """
        if getattr(self, "base_operation", None) is not None:
            raise ValueError(
                "Annotate a controlled operation's base gate instead of its wrapper"
            )
        angles = list(self.params or [])
        if not 0 <= argument < len(angles):
            raise ValueError("A binding selects a nonexistent gate angle")
        angles[argument] = validate_parameter(value)
        if getattr(self, "order", None) is not None:
            if type(self) is CircuitOperation:
                raise ValueError(
                    "Bind angles inside a custom composite's body, not its cached parent"
                )
            try:
                constructor = cast(Callable[..., CircuitOperation], type(self))
                rebuilt = constructor(*self.qubits, *angles)
            except (TypeError, ValueError):
                raise ValueError(
                    "Cannot rebuild this parameterized composite; set its body gates instead"
                ) from None
            self.order = rebuilt.order
        self.params = angles

    @property
    def parameter_bindings(self) -> "_BindingsView":
        """Deprecated: index-based angle marks, ``argument -> (index, scale, offset)``.

        Each entry describes an angle written as ``scale * vector[index] +
        offset`` for one parameter vector element. Writing an entry sets the
        angle to that formula in the vector ``θ``. Read the formulas in
        ``params`` instead, or pass a :class:`~qpiai_quantum.circuit.Parameter`
        formula as the gate angle.
        """
        _warn_angle_marks("parameter_bindings")
        return _BindingsView(self)

    @parameter_bindings.setter
    def parameter_bindings(self, value: dict[int, tuple[int, float, float]]) -> None:
        _warn_angle_marks("parameter_bindings")
        view = _BindingsView(self)
        for argument in list(view):
            del view[argument]
        for argument, binding in dict(value).items():
            view[argument] = binding

    @property
    def parameter_index(self) -> int | None:
        """Deprecated: the parameter index of this gate's first angle.

        Pass a :class:`~qpiai_quantum.circuit.Parameter` formula as the gate
        angle instead.
        """
        _warn_angle_marks("parameter_index")
        binding = _BindingsView(self).get(0)
        return None if binding is None else binding[0]

    @parameter_index.setter
    def parameter_index(self, value: int | None) -> None:
        _warn_angle_marks("parameter_index")
        view = _BindingsView(self)
        if value is None:
            view.pop(0, None)
            return
        if len(self.params or []) > 1:
            raise ValueError(
                "Use parameterize(..., argument_index=...) for gates with several angles"
            )
        current = view.get(0)
        if current is None:
            scale = getattr(self, "_pending_parameter_scale", 1.0)
            view[0] = (value, scale, 0.0)
        else:
            view[0] = (value, current[1], current[2])

    @property
    def parameter_scale(self) -> float:
        """Deprecated: the scale applied to this gate's first adjustable angle.

        Pass a :class:`~qpiai_quantum.circuit.Parameter` formula such as
        ``2 * theta`` as the gate angle instead.
        """
        _warn_angle_marks("parameter_scale")
        binding = _BindingsView(self).get(0)
        if binding is None:
            return getattr(self, "_pending_parameter_scale", 1.0)
        return binding[1]

    @parameter_scale.setter
    def parameter_scale(self, value: float) -> None:
        _warn_angle_marks("parameter_scale")
        view = _BindingsView(self)
        binding = view.get(0)
        if binding is None:
            self._pending_parameter_scale = value
        else:
            view[0] = (binding[0], value, binding[2])

    def decompose(self) -> list["CircuitOperation"] | None:
        """Return an independent gate body, or None for an opaque operation.

        Composite bodies and shared named definitions use the same interface.
        Controlled wrappers remain structural: consumers must preserve their
        controls while visiting the base operation. Measurement/reset have no
        unitary decomposition.
        """
        import copy
        from .decomposition import gate_decomposition

        if self.operation_type in (OperationType.MEASURE, OperationType.RESET):
            return None
        if getattr(self, "base_operation", None) is not None:
            return None
        body = getattr(self, "order", None)
        if body is not None:
            return copy.deepcopy(body)
        # Only bound gates reach here: a formula has no matrix.
        return gate_decomposition(
            self.gate_name, self.qubits, cast(list[float] | None, self.params)
        )

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "operation_type": self.operation_type.value,
            "gate_name": self.gate_name,
            "qubits": self.qubits,
        }
        if self.params is not None:
            result["params"] = [
                value.to_json() if isinstance(value, ParameterExpression) else value
                for value in self.params
            ]
        if self.clbits is not None:
            result["clbits"] = self.clbits
        order = getattr(self, "order", None)
        if order is not None:
            result["order"] = [op.to_json() for op in order]
        base = getattr(self, "base_operation", None)
        if base is not None:
            result["base_operation"] = base.to_json()
            result["control_qubits"] = list(self.control_qubits)
        return result


# Single-qubit non-parametric gates
class HGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "H", [qubit])


class XGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "X", [qubit])


class IDGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "ID", [qubit])


class YGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "Y", [qubit])


class ZGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "Z", [qubit])


class SGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "S", [qubit])


class SDGGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "Sdg", [qubit])


class TGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "T", [qubit])


class TDGGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "Tdg", [qubit])


class SXGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "SX", [qubit])


class SXDGGate(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "SXdg", [qubit])


# Single-qubit parametric gates


class RXGate(CircuitOperation):
    def __init__(self, qubit: int, theta: AngleValue):
        super().__init__(OperationType.N_QUBIT_PARAMETRIC, "RX", [qubit], [theta])


class RYGate(CircuitOperation):
    def __init__(self, qubit: int, theta: AngleValue):
        super().__init__(OperationType.N_QUBIT_PARAMETRIC, "RY", [qubit], [theta])


class RZGate(CircuitOperation):
    def __init__(self, qubit: int, theta: AngleValue):
        super().__init__(OperationType.N_QUBIT_PARAMETRIC, "RZ", [qubit], [theta])


class PGate(CircuitOperation):
    def __init__(self, qubit: int, theta: AngleValue):
        super().__init__(OperationType.N_QUBIT_PARAMETRIC, "P", [qubit], [theta])


class UGate(CircuitOperation):
    def __init__(self, qubit: int, theta: AngleValue, phi: AngleValue, lam: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC, "U", [qubit], [theta, phi, lam]
        )


class U2Gate(CircuitOperation):
    def __init__(self, qubit: int, phi: AngleValue, lam: AngleValue):
        super().__init__(OperationType.N_QUBIT_PARAMETRIC, "U2", [qubit], [phi, lam])


# Two-qubit non-parametric gates
class CXGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "CX", [control_qubit, target_qubit]
        )


class CYGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "CY", [control_qubit, target_qubit]
        )


class CZGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "CZ", [control_qubit, target_qubit]
        )


class CHGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "CH", [control_qubit, target_qubit]
        )


class CSGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "CS", [control_qubit, target_qubit]
        )


class CSDGGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC,
            "CSdg",
            [control_qubit, target_qubit],
        )


class DCXGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "DCX", [qubit1, qubit2])


class ECRGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int):
        super().__init__(OperationType.N_QUBIT_NON_PARAMETRIC, "ECR", [qubit1, qubit2])


class SwapGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int):
        super().__init__(OperationType.SWAP, "SWAP", [qubit1, qubit2])


class ISwapGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "iSWAP", [qubit1, qubit2]
        )


class ISwapDGGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC, "iSWAPdg", [qubit1, qubit2]
        )


# Two-qubit parametric gates
class CPGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "CP",
            [control_qubit, target_qubit],
            [theta],
        )


class RXXGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "RXX",
            [qubit1, qubit2],
            [theta],
        )


class RYYGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "RYY",
            [qubit1, qubit2],
            [theta],
        )


class CRXGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "CRX",
            [control_qubit, target_qubit],
            [theta],
        )


class CRYGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "CRY",
            [control_qubit, target_qubit],
            [theta],
        )


class CRZGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "CRZ",
            [control_qubit, target_qubit],
            [theta],
        )


class CUGate(CircuitOperation):
    def __init__(
        self,
        control_qubit: int,
        target_qubit: int,
        theta: AngleValue,
        phi: AngleValue,
        lam: AngleValue,
        gamma: AngleValue,
    ):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC,
            "CU",
            [control_qubit, target_qubit],
            [theta, phi, lam, gamma],
        )


class RZZGate(CircuitOperation):
    def __init__(self, qubit1: int, qubit2: int, theta: AngleValue):
        super().__init__(
            OperationType.N_QUBIT_PARAMETRIC, "RZZ", [qubit1, qubit2], [theta]
        )
        self.order = [
            CXGate(qubit1, qubit2),
            RZGate(qubit2, theta),
            CXGate(qubit1, qubit2),
        ]

    def to_json(self) -> dict[str, Any]:
        result = super().to_json()
        order = self.order
        if order is not None:
            result["order"] = [op.to_json() for op in order]
        return result


# Three-qubit gates
class CCXGate(CircuitOperation):
    def __init__(self, control_qubit1: int, control_qubit2: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC,
            "CCX",
            [control_qubit1, control_qubit2, target_qubit],
        )


class RCCXGate(CircuitOperation):
    def __init__(self, control_qubit1: int, control_qubit2: int, target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC,
            "RCCX",
            [control_qubit1, control_qubit2, target_qubit],
        )


class CSwapGate(CircuitOperation):
    def __init__(self, control_qubit: int, target_qubit1: int, target_qubit2: int):
        super().__init__(
            OperationType.SWAP,
            "CSWAP",
            [control_qubit, target_qubit1, target_qubit2],
        )


class MCXGate(CircuitOperation):
    def __init__(self, control_qubits: list[int], target_qubit: int):
        super().__init__(
            OperationType.N_QUBIT_NON_PARAMETRIC,
            "MCX",
            control_qubits + [target_qubit],
        )


# Measurement and control operations
class MeasureOperation(CircuitOperation):
    def __init__(self, qubit: int, clbit: int):
        super().__init__(OperationType.MEASURE, "Measure", [qubit], None, [clbit])


class BarrierOperation(CircuitOperation):
    def __init__(self, *qubits: int | list[int]):
        qubit_list: list[int] = (
            qubits[0]
            if len(qubits) == 1 and isinstance(qubits[0], list)
            else [q for q in qubits if isinstance(q, int)]
        )
        super().__init__(OperationType.BARRIER, "Barrier", qubit_list)


# Generic operation container
class ResetOperation(CircuitOperation):
    def __init__(self, qubit: int):
        super().__init__(OperationType.RESET, "reset", [qubit])


class Operation(CircuitOperation):
    def __init__(
        self,
        name: str,
        qubits: list[int],
        params: list[float | ParameterExpression] | None = None,
        clbits: list[int] | None = None,
    ):
        super().__init__(OperationType.OPERATION, name, qubits, params, clbits)
