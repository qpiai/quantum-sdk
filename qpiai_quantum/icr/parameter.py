"""Symbolic gate angles: parameters and the linear formulas built from them.

A gate angle is either a number or a :class:`ParameterExpression`, a linear
formula ``c1 * p1 + c2 * p2 + ... + constant`` over :class:`Parameter`
objects. The formula is the only record of how the angle depends on the
parameters, so there is nothing to keep in step with it::

    theta = Parameter("θ")
    circuit.rx(0, 2 * theta + 0.5)

Formulas support ``+`` and ``-`` between formulas and numbers, and ``*`` and
``/`` by numbers. Anything else, such as ``math.sin(theta)``, raises
``TypeError``: a formula has no numeric value until it is bound.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Iterator, Mapping
from numbers import Real
from typing import Any, Union, overload

AngleValue = Union[float, "ParameterExpression"]


def _number(value: Any) -> float | None:
    """Return ``value`` as a float if it is a real number (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    return float(value)


def _finite(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return value


class ParameterExpression:
    """A linear formula over parameters, used as a gate angle.

    Build one with arithmetic on :class:`Parameter` objects rather than by
    calling the constructor. Formulas are immutable; every operation returns
    a new one.
    """

    __slots__ = ("_terms", "_constant")
    # Let NumPy scalars defer to this class, so np.float64(2) * theta works.
    __array_ufunc__ = None

    def __init__(self, terms: Mapping[Parameter, float], constant: float = 0.0) -> None:
        # A zero coefficient drops its parameter, so theta - theta is a number.
        self._terms: dict[Parameter, float] = {
            parameter: coefficient
            for parameter, coefficient in (
                (p, _finite(float(c), "A parameter coefficient"))
                for p, c in terms.items()
            )
            if coefficient != 0.0
        }
        self._constant = _finite(float(constant), "A formula constant")

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        """The parameters in this formula, in the order they were combined."""
        return tuple(self._terms)

    @property
    def constant(self) -> float:
        """The number added to the parameter terms."""
        return self._constant

    def coefficient(self, parameter: Parameter) -> float:
        """Return the multiplier of ``parameter`` (0.0 if it is absent)."""
        return self._terms.get(parameter, 0.0)

    def subs(
        self, values: Mapping[Parameter, float | ParameterExpression]
    ) -> AngleValue:
        """Replace parameters with numbers or other formulas.

        Parameters not in ``values`` stay symbolic. The result is a plain
        float once no parameter is left.
        """
        terms: dict[Parameter, float] = {}
        constant = self._constant
        for parameter, coefficient in self._terms.items():
            if parameter not in values:
                terms[parameter] = terms.get(parameter, 0.0) + coefficient
                continue
            value = values[parameter]
            number = _number(value)
            if number is not None:
                constant += coefficient * _finite(number, "A parameter value")
            elif isinstance(value, ParameterExpression):
                for inner, inner_coefficient in value._terms.items():
                    terms[inner] = terms.get(inner, 0.0) + (
                        coefficient * inner_coefficient
                    )
                constant += coefficient * value._constant
            else:
                raise TypeError(
                    f"Cannot assign {value!r} to parameter {parameter.name!r}: "
                    "use a number or a parameter formula"
                )
        if not any(terms.values()):
            return _finite(constant, "A bound angle")
        return ParameterExpression(terms, constant)

    def to_json(self) -> dict[str, Any]:
        """Return ``{"terms": {name: coefficient}, "constant": number}``."""
        return {
            "terms": {
                parameter.name: coefficient
                for parameter, coefficient in self._terms.items()
            },
            "constant": self._constant,
        }

    # Arithmetic -----------------------------------------------------------

    @staticmethod
    def _combine(
        left: ParameterExpression, right: ParameterExpression, sign: float
    ) -> ParameterExpression:
        terms = dict(left._terms)
        for parameter, coefficient in right._terms.items():
            terms[parameter] = terms.get(parameter, 0.0) + sign * coefficient
        return ParameterExpression(terms, left._constant + sign * right._constant)

    def _scaled(self, factor: float) -> ParameterExpression:
        return ParameterExpression(
            {p: factor * c for p, c in self._terms.items()}, factor * self._constant
        )

    def __add__(self, other: Any) -> ParameterExpression:
        if isinstance(other, ParameterExpression):
            return self._combine(self, other, 1.0)
        number = _number(other)
        if number is None:
            return NotImplemented
        return ParameterExpression(self._terms, self._constant + number)

    __radd__ = __add__

    def __sub__(self, other: Any) -> ParameterExpression:
        if isinstance(other, ParameterExpression):
            return self._combine(self, other, -1.0)
        number = _number(other)
        if number is None:
            return NotImplemented
        return ParameterExpression(self._terms, self._constant - number)

    def __rsub__(self, other: Any) -> ParameterExpression:
        number = _number(other)
        if number is None:
            return NotImplemented
        return self._scaled(-1.0) + number

    def __neg__(self) -> ParameterExpression:
        return self._scaled(-1.0)

    def __pos__(self) -> ParameterExpression:
        return self

    def __mul__(self, other: Any) -> ParameterExpression:
        if isinstance(other, ParameterExpression):
            raise TypeError(
                "Gate angles must be linear in their parameters: multiply a "
                "parameter by a number, not by another parameter"
            )
        number = _number(other)
        if number is None:
            return NotImplemented
        return self._scaled(number)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> ParameterExpression:
        if isinstance(other, ParameterExpression):
            raise TypeError(
                "Gate angles must be linear in their parameters: divide by a "
                "number, not by a parameter"
            )
        number = _number(other)
        if number is None:
            return NotImplemented
        if number == 0:
            raise ZeroDivisionError("division of a parameter formula by zero")
        return self._scaled(1.0 / number)

    def __float__(self) -> float:
        raise TypeError(
            f"{self} is a symbolic angle and has no numeric value until it is "
            "bound. Gate angles support +, - and * or / by numbers; bind the "
            "circuit's parameters before using functions such as math.sin."
        )

    # Comparison and display ---------------------------------------------

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ParameterExpression):
            return self._terms == other._terms and self._constant == other._constant
        return False

    def __hash__(self) -> int:
        if len(self._terms) == 1 and self._constant == 0.0:
            ((parameter, coefficient),) = self._terms.items()
            if coefficient == 1.0:
                return hash(parameter)
        return hash((frozenset(self._terms.items()), self._constant))

    def __copy__(self) -> ParameterExpression:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ParameterExpression:
        # Immutable, and parameters must keep their identity across copies.
        return self

    def __str__(self) -> str:
        parts: list[str] = []
        for parameter, coefficient in self._terms.items():
            magnitude = abs(coefficient)
            term = (
                parameter.name
                if magnitude == 1.0
                else f"{magnitude:g}*{parameter.name}"
            )
            if not parts:
                parts.append(f"-{term}" if coefficient < 0 else term)
            else:
                parts.append(f"{'-' if coefficient < 0 else '+'} {term}")
        if self._constant or not parts:
            if not parts:
                parts.append(f"{self._constant:g}")
            else:
                sign = "-" if self._constant < 0 else "+"
                parts.append(f"{sign} {abs(self._constant):g}")
        return " ".join(parts)

    def __repr__(self) -> str:
        return f"ParameterExpression({self})"


class Parameter(ParameterExpression):
    """A named symbolic value for one or more gate angles.

    Two parameters are the same only if they are the same object (or a copy
    of it); equal names do not make them equal. A circuit refuses two
    different parameters with the same name.

    Args:
        name: Display name, also used in JSON and to bind by name.
    """

    __slots__ = ("_name", "_uuid")

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("A parameter name must be a nonempty string")
        self._name = name
        self._uuid = uuid.uuid4()
        super().__init__({self: 1.0}, 0.0)

    @property
    def name(self) -> str:
        """The parameter's name."""
        return self._name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Parameter):
            return self._uuid == other._uuid
        return super().__eq__(other)

    def __hash__(self) -> int:
        return hash(("Parameter", self._uuid))

    def __getstate__(self) -> dict[str, Any]:
        return {"_name": self._name, "_uuid": self._uuid}

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        ParameterExpression.__init__(self, {self: 1.0}, 0.0)

    def __str__(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"Parameter({self._name!r})"


class ParameterVectorElement(Parameter):
    """One entry ``vector[index]`` of a :class:`ParameterVector`."""

    __slots__ = ("_vector", "_index")

    def __init__(self, vector: ParameterVector, index: int) -> None:
        self._vector = vector
        self._index = index
        super().__init__(f"{vector.name}[{index}]")

    @property
    def vector(self) -> ParameterVector:
        """The vector this element belongs to."""
        return self._vector

    @property
    def index(self) -> int:
        """The element's position in its vector."""
        return self._index

    def __getstate__(self) -> dict[str, Any]:
        return {
            **super().__getstate__(),
            "_vector": self._vector,
            "_index": self._index,
        }

    def __repr__(self) -> str:
        return f"ParameterVectorElement({self.name!r})"


class ParameterVector:
    """A numbered family of parameters ``name[0]``, ``name[1]``, ...

    In a circuit's value list a vector takes the slots ``name[0]`` up to the
    highest element the circuit uses, in index order.

    Args:
        name: Shared name; element ``i`` is called ``"name[i]"``.
        length: Number of elements.
    """

    def __init__(self, name: str, length: int) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("A parameter vector name must be a nonempty string")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("A parameter vector length must be a nonnegative integer")
        self._name = name
        self._length: int | None = length
        self._elements: list[ParameterVectorElement] = []
        self._grow(length)

    @classmethod
    def _open_ended(cls, name: str) -> ParameterVector:
        """Create a vector that grows when a higher index is requested."""
        vector = cls(name, 0)
        vector._length = None
        return vector

    def _grow(self, length: int) -> None:
        while len(self._elements) < length:
            self._elements.append(ParameterVectorElement(self, len(self._elements)))

    @property
    def name(self) -> str:
        """The vector's name."""
        return self._name

    @property
    def params(self) -> list[ParameterVectorElement]:
        """The elements, in index order."""
        return list(self._elements)

    def __len__(self) -> int:
        return len(self._elements)

    def __iter__(self) -> Iterator[ParameterVectorElement]:
        return iter(list(self._elements))

    @overload
    def __getitem__(self, key: int) -> ParameterVectorElement: ...

    @overload
    def __getitem__(self, key: slice) -> list[ParameterVectorElement]: ...

    def __getitem__(
        self, key: int | slice
    ) -> ParameterVectorElement | list[ParameterVectorElement]:
        if isinstance(key, slice):
            return self._elements[key]
        if isinstance(key, bool) or not isinstance(key, int):
            raise TypeError("A parameter vector index must be an integer")
        if self._length is None:
            if key < 0:
                raise IndexError("parameter vector index out of range")
            self._grow(key + 1)
        return self._elements[key]

    def __copy__(self) -> ParameterVector:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ParameterVector:
        return self

    def __repr__(self) -> str:
        return f"ParameterVector({self._name!r}, length={len(self)})"


def angle_parameters(value: Any) -> tuple[Parameter, ...]:
    """Return the parameters in one gate angle (empty for a number)."""
    if isinstance(value, ParameterExpression):
        return value.parameters
    return ()


def format_angle(value: Any) -> str:
    """Format a gate angle for display: a number, a formula, or its JSON form."""
    if isinstance(value, ParameterExpression):
        return str(value)
    if isinstance(value, Mapping) and "terms" in value:
        terms = {Parameter(str(name)): float(c) for name, c in value["terms"].items()}
        return str(ParameterExpression(terms, float(value.get("constant", 0.0))))
    return f"{float(value):.2f}"


def used_parameters(operations: Iterable[Any]) -> dict[Parameter, None]:
    """Return the parameters the gates use, in order of first appearance.

    Controlled base gates and composite bodies are included. The result is a
    dict used as an ordered set.
    """
    appearance: dict[Parameter, None] = {}

    def visit(operation: Any) -> None:
        for value in getattr(operation, "params", None) or []:
            for parameter in angle_parameters(value):
                appearance.setdefault(parameter, None)
        base = getattr(operation, "base_operation", None)
        if base is not None:
            visit(base)
        for child in getattr(operation, "order", None) or []:
            visit(child)

    for operation in operations:
        visit(operation)
    return appearance


def ordered_parameters(
    operations: Iterable[Any], declared: Iterable[Parameter] | None = None
) -> list[Parameter]:
    """Return the parameters of ``operations`` in value-list order.

    With ``declared``, that order is used and may include parameters no gate
    uses. Otherwise parameters come in order of first appearance, and a
    vector takes the slots ``name[0]`` up to its highest used element when
    its first element appears.

    Raises:
        ValueError: If two different parameters share a name, or a gate uses
            a parameter missing from ``declared``.
    """
    appearance = used_parameters(operations)

    if declared is not None:
        order = list(dict.fromkeys(declared))
        missing = [p.name for p in appearance if p not in set(order)]
        if missing:
            raise ValueError(
                "The circuit uses parameters missing from its declared order: "
                + ", ".join(missing)
            )
    else:
        highest: dict[ParameterVector, int] = {}
        for parameter in appearance:
            if isinstance(parameter, ParameterVectorElement):
                vector = parameter.vector
                highest[vector] = max(highest.get(vector, -1), parameter.index)
        order = []
        placed: set[ParameterVector] = set()
        for parameter in appearance:
            if isinstance(parameter, ParameterVectorElement):
                vector = parameter.vector
                if vector not in placed:
                    placed.add(vector)
                    order.extend(vector[: highest[vector] + 1])
            else:
                order.append(parameter)

    names: dict[str, Parameter] = {}
    for parameter in order:
        other = names.setdefault(parameter.name, parameter)
        if other != parameter:
            raise ValueError(
                f"Two different parameters are both named {parameter.name!r}; "
                "give each parameter in a circuit its own name"
            )
    return order


_LEGACY_VECTOR: ParameterVector | None = None


def legacy_vector() -> ParameterVector:
    """The open-ended vector ``θ`` behind index-based angle marks.

    ``parameterize(circuit, k)`` and the deprecated ``parameter_bindings``
    write the angle as a formula in ``θ[k]``.
    """
    global _LEGACY_VECTOR
    if _LEGACY_VECTOR is None:
        _LEGACY_VECTOR = ParameterVector._open_ended("θ")
    return _LEGACY_VECTOR
