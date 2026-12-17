"""Shared validation for circuit operations and numerical execution."""

import math
from numbers import Integral, Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parameter import ParameterExpression


def validate_index(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Qubit and classical bit indices must be nonnegative integers")
    return int(value)


def validate_parameter(
    value: "float | ParameterExpression",
) -> "float | ParameterExpression":
    """Return a gate angle as a float, or as a formula if it has parameters.

    A formula without parameters (such as ``theta - theta + 0.3``) is
    returned as its number.
    """
    from .parameter import ParameterExpression

    if isinstance(value, ParameterExpression):
        if value.parameters:
            return value
        return value.constant
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError("Gate parameters must be finite real numbers")
    return float(value)
