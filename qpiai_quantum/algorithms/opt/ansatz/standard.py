import math
from collections.abc import Iterable
from typing import Any
import numpy as np
from ....circuit import Circuit
from ....circuit.quantumregister import QuantumRegister
from ....icr.parameter import (
    ParameterExpression,
    ParameterVector,
    ParameterVectorElement,
    legacy_vector,
    used_parameters,
)
from ..qaoa_components import InitialState, Mixer, XMixer, XYMixer, append_component
from ..parameters import (
    AngleAlreadySymbolicError,
    assign_angles,
    count_parameters as count_parameters,
)


class SymbolicMixerError(ValueError):
    """Raised for a QAOA template whose mixer cannot take a symbolic beta."""


def standard_vqe_ansatz(
    n_qubits: int, layers: int = 2, entanglement: str = "linear"
) -> Circuit:
    """
    Create a standard VQE ansatz using hardware-efficient structure.

    This ansatz uses RY and RZ rotations with entangling layers,
    compatible with the QpiAI Quantum SDK's Circuit class.

    Args:
        n_qubits: Number of qubits
        layers: Number of ansatz layers
        entanglement: Entanglement pattern ('linear', 'circular', 'full')

    Returns:
        Parameterized quantum circuit compatible with SDK
    """
    qr = QuantumRegister(n_qubits, "q")
    circuit = Circuit(qr)
    theta = ParameterVector("θ", 2 * n_qubits * (1 + layers))
    param_count = 0

    # Initial layer
    for i in range(n_qubits):
        circuit.ry(i, theta[param_count])
        param_count += 1
        circuit.rz(i, theta[param_count])
        param_count += 1

    # Repeated layers
    for layer in range(layers):
        # Entangling layer
        if entanglement == "linear":
            for i in range(n_qubits - 1):
                circuit.cx(i, i + 1)
        elif entanglement == "circular":
            for i in range(n_qubits - 1):
                circuit.cx(i, i + 1)
            if n_qubits > 2:
                circuit.cx(n_qubits - 1, 0)
        elif entanglement == "full":
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    circuit.cx(i, j)

        # Rotation layer (except last layer - optional)
        if layer < layers - 1 or True:  # Always add rotations
            for i in range(n_qubits):
                circuit.ry(i, theta[param_count])
                param_count += 1
                circuit.rz(i, theta[param_count])
                param_count += 1

    return circuit


def standard_qaoa_ansatz(
    n_qubits: int,
    hamiltonian: Any,
    layers: int = 1,
    mixer: str | Mixer = "x",
    parameters: Iterable[float] | None = None,
    initial_state: InitialState | None = None,
) -> Circuit:
    """
    Create a standard QAOA ansatz using SDK's Circuit class.

    This implements the QAOA circuit with:
    - Initial superposition state (H on all qubits)
    - Alternating cost and mixer layers
    - Parameterized evolution angles (gamma, beta)

    Args:
        n_qubits: Number of qubits
        hamiltonian: Problem Hamiltonian (must have get_hamiltonian_terms method)
        layers: Number of QAOA layers (p parameter)
        mixer: ``x``, ``xy``, or a mixer factory ``(n_qubits, beta) ->
            Circuit``. XY uses an ordered chain edge sweep; supply
            XYMixer(edges=...) to choose a topology. A factory gets the real
            beta for a ready circuit and the parameter ``β[layer]`` for the
            template, so write its angles with ``+``, ``-`` and ``*`` or ``/``
            by numbers (for example ``2 * beta + 0.5``). A factory that needs
            other functions of beta (such as ``math.sin``) can only build
            ready circuits.
        parameters: QAOA values in interleaved order
            ``[gamma_0, beta_0, ..., gamma_(p-1), beta_(p-1)]``. When given,
            the result is a ready-to-run circuit built with those numbers.
            When omitted, the result is the template: its angles are formulas
            in the parameters ``γ[layer]`` and ``β[layer]``, in that
            interleaved order, so it must be bound before it is run or
            exported.
        initial_state: Unmeasured circuit or width-to-circuit factory.
            Defaults to a uniform superposition.

    Returns:
        The QAOA template, or the ready circuit when ``parameters`` is given.

    Raises:
        ValueError: For a template whose mixer cannot take a symbolic beta.

    Note:
        The template always has exactly ``2 * layers`` parameters. A gamma or
        beta is shared by every corresponding gate in that layer.
    """
    if not isinstance(n_qubits, int) or isinstance(n_qubits, bool) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer")
    if not isinstance(layers, int) or isinstance(layers, bool) or layers < 1:
        raise ValueError("layers must be a positive integer")
    if isinstance(mixer, str):
        if mixer not in {"x", "xy"}:
            raise ValueError("mixer must be x, xy, or a mixer factory")
        mixer_factory: Mixer
        if mixer == "x":
            mixer_factory = XMixer()
        else:
            mixer_factory = XYMixer()
    elif callable(mixer):
        mixer_factory = mixer
    else:
        raise TypeError("mixer must be x, xy, or a mixer factory")

    expected_parameter_count = 2 * layers
    angles: list[float | ParameterExpression]
    if parameters is None:
        gammas = ParameterVector("γ", layers)
        betas = ParameterVector("β", layers)
        angles = [
            angle for layer in range(layers) for angle in (gammas[layer], betas[layer])
        ]
    else:
        angles = [float(value) for value in parameters]
        if len(angles) != expected_parameter_count:
            raise ValueError(
                f"Standard QAOA with {layers} layer(s) requires "
                f"{expected_parameter_count} parameters, got {len(angles)}"
            )
        if not all(math.isfinite(value) for value in angles):
            raise ValueError("QAOA parameters must be finite")

    circuit = Circuit(
        n_qubits,
        metadata={
            "qaoa": {
                "parameter_order": [
                    name
                    for layer in range(layers)
                    for name in (f"gamma_{layer}", f"beta_{layer}")
                ],
            }
        },
    )
    if parameters is None:
        # Every gamma and beta keeps a slot, even one no gate uses (a constant
        # cost has no gamma gates).
        circuit.icr.parameter_order = list(angles)  # type: ignore[arg-type]
        # Deprecated, removed in 0.11.0: use count_parameters(circuit).
        circuit.icr.metadata["qaoa"]["parameter_count"] = expected_parameter_count

    if initial_state is None:
        for i in range(n_qubits):
            circuit.h(i)
    else:
        preparation = (
            initial_state(n_qubits) if callable(initial_state) else initial_state
        )
        if isinstance(preparation, Circuit) and count_parameters(preparation):
            raise ValueError("initial_state must be fixed, without parameters")
        append_component(circuit, preparation)
        if used_parameters(circuit.icr.evolve):
            raise ValueError("initial_state must be fixed, without parameters")

    # Get Hamiltonian terms
    if not hasattr(hamiltonian, "get_hamiltonian_terms"):
        raise ValueError("Hamiltonian must have get_hamiltonian_terms() method")

    terms = list(hamiltonian.get_hamiltonian_terms())
    _validate_qaoa_terms(terms, n_qubits=n_qubits)

    # QAOA layers
    for layer in range(layers):
        gamma = angles[2 * layer]
        beta = angles[2 * layer + 1]

        # Cost Hamiltonian layer: each term gets exp(-i * gamma * term).
        for ops, coeff in terms:
            if not ops:  # Constant term, skip
                continue
            _apply_cost_evolution(circuit, ops, coeff, gamma=gamma)

        # Mixer Hamiltonian layer. The factory gets the real beta, or the
        # parameter beta when building the template, so the angles it writes
        # are the only record of how they depend on beta.
        first = len(circuit.icr.evolve)
        try:
            component = mixer_factory(n_qubits, beta)  # type: ignore[arg-type]
        except AngleAlreadySymbolicError:
            # A mixer written for the deprecated parameterize() marks the angles
            # it writes; with a numeric beta its marks describe the template.
            component = mixer_factory(n_qubits, 0.0)
        except TypeError as error:
            if not isinstance(beta, ParameterExpression):
                raise
            raise SymbolicMixerError(
                "This mixer cannot be built with a symbolic beta, so standard QAOA "
                "has no template for it. Write its angles with +, - and * or / by "
                "numbers, or build a ready circuit with parameters=[...]."
            ) from error
        append_component(circuit, component)
        _resolve_legacy_mixer_marks(list(circuit.icr.evolve)[first:], beta)

    return circuit


def _resolve_legacy_mixer_marks(
    operations: list[Any], beta: float | ParameterExpression
) -> None:
    """Replace ``θ[0]`` marks written by deprecated ``parameterize`` with beta.

    Mixers written for the index-based API mark their angles with local index
    0. A ready circuit gets the real beta; a template gets the beta parameter.
    """
    legacy = legacy_vector()
    marks = [
        parameter
        for parameter in used_parameters(operations)
        if isinstance(parameter, ParameterVectorElement) and parameter.vector is legacy
    ]
    if any(parameter.index != 0 for parameter in marks):
        raise ValueError("mixer annotations must use local beta index 0")
    if marks:
        for operation in operations:
            assign_angles(operation, {legacy[0]: beta})


def _validate_qaoa_terms(
    terms: list[tuple[list[tuple[int, str]], float]], *, n_qubits: int
) -> None:
    """Validate the diagonal Ising Hamiltonian supported by standard QAOA."""
    for ops, coeff in terms:
        coefficient = float(coeff)
        if not math.isfinite(coefficient):
            raise ValueError("Hamiltonian coefficients must be finite")

        seen_qubits: set[int] = set()
        for qubit, operator in ops:
            if not isinstance(qubit, int) or isinstance(qubit, bool):
                raise ValueError("Hamiltonian qubit indices must be integers")
            if qubit < 0 or qubit >= n_qubits:
                raise ValueError(
                    f"Hamiltonian qubit index {qubit} is outside [0, {n_qubits})"
                )
            if qubit in seen_qubits:
                raise ValueError(
                    f"Hamiltonian term contains duplicate qubit index {qubit}"
                )
            seen_qubits.add(qubit)
            if operator not in {"I", "Z"}:
                raise ValueError(
                    "Standard QAOA requires a diagonal Ising Hamiltonian "
                    f"containing only I and Z operators, got {operator!r}"
                )


def _apply_cost_evolution(
    circuit: Circuit,
    ops: list[tuple[int, str]],
    coeff: float,
    gamma: float | ParameterExpression,
) -> None:
    """
    Apply cost evolution for a single Hamiltonian term.

    For a term like Z_i Z_j, this applies exp(-i * gamma * coeff * Z_i Z_j).

    Args:
        circuit: Circuit to modify
        ops: list of (qubit_index, pauli_op) tuples
        coeff: Coefficient of this term
        gamma: Shared cost angle for the current QAOA layer, a number or the
            layer's gamma parameter.
    """
    active_ops = [(qubit, operator) for qubit, operator in ops if operator != "I"]
    if not active_ops:
        return

    # Extract qubits and operators
    qubits = [qi for qi, _ in active_ops]
    operators = [op for _, op in active_ops]
    # RZ/RZZ(theta) implement exp(-i * theta * P / 2), while a QAOA
    # cost term is exp(-i * gamma * coeff * P).
    rotation_angle = 2.0 * float(coeff) * gamma

    # Handle different Pauli string types
    if all(op == "Z" for op in operators):
        # Pure Z terms: use RZZ or RZ gates
        if len(qubits) == 1:
            # Single Z term: RZ gate
            circuit.rz(qubits[0], rotation_angle)
        elif len(qubits) == 2:
            # ZZ term: RZZ gate
            circuit.rzz(qubits[0], qubits[1], rotation_angle)
        else:
            # Multi-qubit Z term: decompose into CNOTs and RZ
            # Z_i Z_j Z_k = CNOT(j,i) CNOT(k,i) RZ(i) CNOT(k,i) CNOT(j,i)
            for i in range(1, len(qubits)):
                circuit.cx(qubits[i], qubits[0])
            circuit.rz(qubits[0], rotation_angle)
            for i in range(len(qubits) - 1, 0, -1):
                circuit.cx(qubits[i], qubits[0])

    else:  # Defensive guard; _validate_qaoa_terms rejects this earlier.
        raise ValueError(f"Unsupported QAOA cost operators: {operators}")


def qaoa_ansatz_from_problem(problem: Any, layers: int = 1) -> Circuit:
    """
    Convenience function to create QAOA ansatz directly from a problem.

    Args:
        problem: Problem instance with n_qubits and get_hamiltonian_terms()
        layers: Number of QAOA layers

    Returns:
        QAOA circuit
    """
    if not hasattr(problem, "n_qubits"):
        raise ValueError("Problem must have n_qubits attribute")

    return standard_qaoa_ansatz(
        n_qubits=problem.n_qubits, hamiltonian=problem, layers=layers
    )
