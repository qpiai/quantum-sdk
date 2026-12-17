"""Exact expectation values of Pauli-sum Hamiltonians."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

PauliTerm = tuple[list[tuple[int, str]], float]
"""One Hamiltonian term: ``([(qubit, "X" | "Y" | "Z" | "I"), ...], coefficient)``."""


def expectation_value(state: Any, hamiltonian: Any) -> float:
    """Return the exact expectation value of a Pauli-sum Hamiltonian.

    Computes ``<psi|H|psi>`` for a statevector, or ``Tr(rho H)`` for a density
    matrix. ``H`` is the sum of ``coefficient * P`` over its terms, where ``P``
    is a product of single-qubit Paulis and a term with no operators is a
    constant.

    Bit order: amplitude ``i`` belongs to the basis state whose bit ``q`` is
    qubit ``q``, so qubit 0 is the least significant bit. For example, in
    ``[0, 1, 0, 0]`` qubit 0 is 1 and qubit 1 is 0, so ``<Z0> = -1`` and
    ``<Z1> = +1``.

    Args:
        state: A statevector (flat or column-shaped list, NumPy array, or
            ``Statevector``), or a density matrix (square array or
            ``DensityMatrix``). It must be normalized.
        hamiltonian: A list of terms ``([(qubit, "X"), ...], coefficient)``,
            or an object with ``get_hamiltonian_terms()``.

    Returns:
        The expectation value.

    Raises:
        ValueError: If the state is not a normalized vector or density matrix
            of size ``2**n``, or a term is malformed or acts outside the state.

    Example:
        >>> expectation_value([0, 1, 0, 0], [([(0, "Z")], 1.0)])
        -1.0
    """
    columns, is_density = _state_columns(state)
    dimension = columns.shape[0]
    n_qubits = dimension.bit_length() - 1
    total = 0.0
    for operators, coefficient in _terms(hamiltonian, n_qubits):
        if not operators:
            total += coefficient
            continue
        transformed = columns
        for qubit, name in operators:
            transformed = _apply_pauli(transformed, n_qubits, qubit, name)
        if is_density:
            value = np.trace(transformed).real
        else:
            value = np.vdot(columns[:, 0], transformed[:, 0]).real
        total += coefficient * float(value)
    return float(total)


def _state_columns(state: Any) -> tuple[np.ndarray, bool]:
    """Return the state as columns (a vector is one column) and its kind."""
    data = (
        state if isinstance(state, np.ndarray | list) else getattr(state, "data", state)
    )
    array = np.asarray(data, dtype=complex)
    if array.ndim == 2 and array.shape[0] == array.shape[1] and array.shape[0] > 1:
        is_density = True
    elif array.ndim == 1 or (array.ndim == 2 and array.shape[1] == 1):
        array = array.reshape(-1, 1)
        is_density = False
    else:
        raise ValueError("State must be a statevector or a square density matrix.")
    dimension = array.shape[0]
    if dimension == 0 or dimension & (dimension - 1):
        raise ValueError("Statevector length must be a non-zero power of two")
    if is_density:
        norm = float(np.trace(array).real)
    else:
        norm = float(np.linalg.norm(array))
    if not math.isfinite(norm) or not math.isclose(
        norm, 1.0, rel_tol=1e-7, abs_tol=1e-9
    ):
        raise ValueError(
            "State must be normalized before computing an expectation value"
        )
    return array, is_density


def _terms(hamiltonian: Any, n_qubits: int) -> Iterable[PauliTerm]:
    """Validate Hamiltonian terms against the state's qubit count."""
    if hasattr(hamiltonian, "get_hamiltonian_terms"):
        hamiltonian = hamiltonian.get_hamiltonian_terms()
    for term in hamiltonian:
        try:
            operators, coefficient = term
            coefficient = complex(coefficient)
            checked = [(int(qubit), str(name).upper()) for qubit, name in operators]
        except (TypeError, ValueError):
            raise ValueError(
                'Hamiltonian terms must look like ([(qubit, "Z"), ...], coefficient)'
            )
        if coefficient.imag != 0 or not math.isfinite(coefficient.real):
            raise ValueError("Hamiltonian coefficients must be finite real numbers")
        for qubit, name in checked:
            if name not in {"I", "X", "Y", "Z"}:
                raise ValueError(f"Unknown Pauli operator: {name}")
            if not 0 <= qubit < n_qubits:
                raise ValueError(
                    f"Hamiltonian acts on qubit {qubit}, but the state has "
                    f"{n_qubits} qubits"
                )
        yield checked, coefficient.real


def _apply_pauli(
    columns: np.ndarray, n_qubits: int, qubit: int, name: str
) -> np.ndarray:
    """Apply one Pauli to every column, with qubit 0 as the lowest index bit."""
    if name == "I":
        return columns
    tensor = columns.reshape(2 ** (n_qubits - 1 - qubit), 2, 2**qubit, -1)
    result = np.empty_like(tensor)
    if name == "Z":
        result[:, 0] = tensor[:, 0]
        result[:, 1] = -tensor[:, 1]
    elif name == "X":
        result[:, 0] = tensor[:, 1]
        result[:, 1] = tensor[:, 0]
    else:
        result[:, 0] = -1j * tensor[:, 1]
        result[:, 1] = 1j * tensor[:, 0]
    return result.reshape(columns.shape)
