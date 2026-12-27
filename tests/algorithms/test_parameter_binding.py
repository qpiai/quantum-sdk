"""Independent mathematical checks of the common QAOA/VQE binding contract."""

import copy
import math
import pickle
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qpiai_quantum.algorithms.opt import parameterize
from qpiai_quantum.algorithms.opt.parameters import (
    bind_parameters,
    circuit_parameters,
    count_parameters,
)
from qpiai_quantum.algorithms.opt.ansatz import (
    hardware_efficient_ansatz,
    standard_vqe_ansatz,
    two_local_ansatz,
)
from qpiai_quantum.algorithms.opt.solvers import QAOASolver, VQESolver
from qpiai_quantum.circuit import (
    Circuit,
    ClassicalRegister,
    Parameter,
    ParameterExpression,
    ParameterVector,
    QuantumRegister,
)
from qpiai_quantum.icr.circuitoperation import CircuitOperation, OperationType, RYGate
from qpiai_quantum.icr.operationmodifiers import CustomControlOperation
from qpiai_quantum.simulator.statevector import StatevectorSimulator


def bound(mode: str, template: Circuit, values: Any) -> Circuit:
    if mode == "vqe":
        solver = VQESolver(
            n_qubits=template.num_qubits, ansatz=lambda _: template, verbose=False
        )
        return solver._build_circuit(solver._get_ansatz(), values, measure=False)
    problem = SimpleNamespace(n_qubits=template.num_qubits)
    qaoa = QAOASolver(problem=problem, ansatz=lambda n, p: template, verbose=False)
    qaoa.num_qubits = template.num_qubits
    return qaoa._build_circuit(qaoa._get_ansatz(), values)


def state(circuit: Circuit) -> np.ndarray:
    return np.asarray(
        StatevectorSimulator().run(circuit, shots=16, seed=7).statevector
    ).reshape(-1)


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
@pytest.mark.parametrize("theta", [-0.41, 0.0, 0.73])
def test_fixed_and_shared_affine_angles_match_independent_state(
    mode: str, theta: float
) -> None:
    t = Parameter("t")
    template = Circuit(1)
    template.ry(0, 0.7)
    template.rz(0, t)
    template.rx(0, -2.0 * t + 0.1)
    before = copy.deepcopy([op.to_json() for op in template.icr.evolve])
    circuit = bound(mode, template, np.array([theta]))
    phi = -2 * theta + 0.1
    expected = np.array([np.cos(0.35), np.sin(0.35)], dtype=complex)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]) @ expected
    expected = (
        np.array(
            [
                [np.cos(phi / 2), -1j * np.sin(phi / 2)],
                [-1j * np.sin(phi / 2), np.cos(phi / 2)],
            ]
        )
        @ expected
    )
    np.testing.assert_allclose(state(circuit), expected, atol=1e-12)
    assert count_parameters(template) == 1
    assert before == [op.to_json() for op in template.icr.evolve]
    assert count_parameters(circuit) == 0
    # A second binding must still use the unchanged original template.
    second = bound(mode, template, [theta + 0.2])
    assert list(second.icr.evolve)[1].params == pytest.approx([theta + 0.2])


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_multi_angle_gate_keeps_fixed_argument_and_shares_others(mode: str) -> None:
    template = Circuit(1)
    t = Parameter("t")
    template.h(0)
    template.u(0, t, 0.4, 2 * t - 0.1)
    theta, phi, lam = 0.6, 0.4, 1.1
    unitary = np.array(
        [
            [np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)],
            [
                np.exp(1j * phi) * np.sin(theta / 2),
                np.exp(1j * (phi + lam)) * np.cos(theta / 2),
            ],
        ]
    )
    circuit = bound(mode, template, [theta])
    assert list(circuit.icr.evolve)[1].params == pytest.approx([theta, phi, lam])
    np.testing.assert_allclose(
        state(circuit), unitary @ (np.ones(2) / np.sqrt(2)), atol=1e-12
    )


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_rzz_cached_decomposition_uses_bound_angle(mode: str) -> None:
    template = Circuit(2)
    template.h(0)
    template.h(1)
    t = Parameter("t")
    template.rzz(0, 1, 2.0 * t)
    theta = 0.37
    expected = np.exp(-1j * theta * np.array([1, -1, -1, 1])) / 2
    np.testing.assert_allclose(
        state(bound(mode, template, [theta])), expected, atol=1e-12
    )
    # The template's cached body keeps the formula.
    assert list(template.icr.evolve)[-1].order[1].params == [2.0 * t]


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_controlled_base_gate_is_bound_without_losing_controls(mode: str) -> None:
    template = Circuit(2)
    template.h(0)
    template.add_operation(
        CustomControlOperation(0, operation=RYGate(1, Parameter("t")))
    )
    theta = 0.81
    expected = np.array([1, np.cos(theta / 2), 0, np.sin(theta / 2)]) / np.sqrt(2)
    circuit = bound(mode, template, [theta])
    np.testing.assert_allclose(state(circuit), expected, atol=1e-12)
    assert list(circuit.icr.evolve)[1].control_qubits == [0]


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_composite_body_annotations_are_counted_and_bound(mode: str) -> None:
    template = Circuit(1)
    body = CircuitOperation(OperationType.OPERATION, "body", [0])
    body.order = [RYGate(0, 0.7), RYGate(0, 2.0 * Parameter("t"))]
    template.add_operation(body)
    assert count_parameters(template) == 1
    expected = np.array([np.cos(0.65), np.sin(0.65)])
    np.testing.assert_allclose(
        state(bound(mode, template, [0.3])), expected, atol=1e-12
    )


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_all_numeric_angles_stay_fixed_and_empty_vector_is_valid(mode: str) -> None:
    template = Circuit(1)
    template.ry(0, 0.7)
    assert count_parameters(template) == 0
    np.testing.assert_allclose(
        state(bound(mode, template, [])), [np.cos(0.35), np.sin(0.35)], atol=1e-12
    )
    with pytest.raises(ValueError, match="Parameter"):
        bound(mode, template, [0.2])


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
@pytest.mark.parametrize(
    "values", [[], [0.1, 0.2], [[0.1]], [float("nan")], [float("inf")], 0.2, ["bad"]]
)
def test_invalid_vectors_fail_before_execution(mode: str, values: Any) -> None:
    template = Circuit(1)
    template.ry(0, Parameter("t"))
    with pytest.raises(ValueError):
        bound(mode, template, values)


@pytest.mark.filterwarnings("ignore:parameterize:DeprecationWarning")
@pytest.mark.parametrize(
    "options",
    [
        {"parameter_index": -1},
        {"parameter_index": True},
        {"parameter_index": 0.5},
        {"argument_index": -1},
        {"argument_index": 1},
        {"operation_index": 4},
        {"scale": float("nan")},
        {"offset": float("inf")},
    ],
)
def test_invalid_binding_declarations_are_rejected(options: dict[str, Any]) -> None:
    template = Circuit(1)
    template.ry(0, 0.0)
    arguments = {"parameter_index": 0, **options}
    with pytest.raises(ValueError):
        parameterize(template, **arguments)
    assert count_parameters(template) == 0


@pytest.mark.filterwarnings("ignore:parameterize:DeprecationWarning")
def test_duplicate_or_nonparametric_bindings_are_rejected() -> None:
    template = Circuit(1)
    with pytest.raises(ValueError):
        parameterize(template, 0)
    template.h(0)
    with pytest.raises(ValueError):
        parameterize(template, 0)
    template.ry(0, 0.0)
    parameterize(template, 0)
    with pytest.raises(ValueError, match="already"):
        parameterize(template, 1)


@pytest.mark.parametrize(
    "builder", [standard_vqe_ansatz, hardware_efficient_ansatz, two_local_ansatz]
)
def test_builtin_builders_declare_all_adjustable_angles(builder: Any) -> None:
    template = builder(2)
    rotations = [op for op in template.icr.evolve if op.params]
    assert count_parameters(template) == len(rotations) > 0
    values = np.linspace(0.1, 0.9, len(rotations))
    circuit = bind_parameters(template, values)
    assert [op.params[0] for op in circuit.icr.evolve if op.params] == pytest.approx(
        values
    )


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_fixed_circuit_evaluates_once_without_optimizer(mode: str) -> None:
    solver: VQESolver | QAOASolver = (
        VQESolver(n_qubits=1, verbose=False)
        if mode == "vqe"
        else QAOASolver(verbose=False)
    )
    calls: list[np.ndarray] = []

    def objective(values: np.ndarray) -> float:
        calls.append(values.copy())
        return -0.7

    point, energy, info = solver._optimize_parameters(objective, np.array([]), 0)
    assert point.size == 0
    assert energy == -0.7
    assert len(calls) == 1
    assert info["nit"] == 0


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_shared_scaled_logical_gradient_matches_analytic_derivative(mode: str) -> None:
    t = Parameter("t")
    template = Circuit(1)
    template.ry(0, 0.7)
    template.ry(0, t)
    template.ry(0, 2.0 * t)
    if mode == "vqe":
        solver: Any = VQESolver(n_qubits=1, gradient_step=1e-5, verbose=False)
    else:
        solver = QAOASolver(gradient_step=1e-5, verbose=False)

    def objective(values: np.ndarray) -> float:
        amplitudes = state(bind_parameters(template, values))
        return float(abs(amplitudes[0]) ** 2 - abs(amplitudes[1]) ** 2)

    theta = np.array([0.31])
    actual = solver._compute_gradient(theta, objective)
    np.testing.assert_allclose(actual, [-3 * np.sin(0.7 + 3 * theta[0])], atol=1e-8)


@pytest.mark.parametrize("step", [0, -1, float("inf"), float("nan"), True])
def test_vqe_rejects_invalid_gradient_step(step: float) -> None:
    with pytest.raises(ValueError, match="gradient_step"):
        VQESolver(n_qubits=1, gradient_step=step)


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
def test_controlled_four_angle_gate_keeps_all_arguments(mode: str) -> None:
    template = Circuit(2)
    template.h(0)
    template.h(1)
    a, b = ParameterVector("θ", 2)
    template.cu(0, 1, a, b, 0.3, -0.5 * a)
    theta, phi, lam, gamma = 0.6, -0.2, 0.3, -0.3
    u = np.exp(1j * gamma) * np.array(
        [
            [np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)],
            [
                np.exp(1j * phi) * np.sin(theta / 2),
                np.exp(1j * (phi + lam)) * np.cos(theta / 2),
            ],
        ]
    )
    expected = np.ones(4, dtype=complex) / 2
    expected[[1, 3]] = u @ expected[[1, 3]]
    np.testing.assert_allclose(
        state(bound(mode, template, [theta, phi])), expected, atol=1e-12
    )


def test_matter_and_chemistry_builders_keep_their_logical_angles() -> None:
    from qpiai_quantum.applications.matter import ChainLattice, heisenberg_hva_ansatz
    from qpiai_quantum.applications.chemistry.uccsd import uccsd_ansatz

    hva = heisenberg_hva_ansatz(ChainLattice(n_sites=3), layers=1)
    assert count_parameters(hva) == 6
    chemistry = uccsd_ansatz(n_qubits=4, n_electrons=2)
    assert count_parameters(chemistry) == 3
    values = np.array([0.1, 0.2, -0.3])
    numeric = bind_parameters(chemistry, values)
    # The suggested VQE start describes the template, not a bound circuit.
    assert "vqe" not in (numeric.icr.metadata or {})
    assert bind_parameters(chemistry, None).icr.metadata["vqe"] == {
        "suggested_initial_point": [0.0, 0.0, 0.0]
    }
    assignment = dict(zip(chemistry.parameters, values))
    for original, actual in zip(chemistry.icr.evolve, numeric.icr.evolve):
        angle = (original.params or [None])[0]
        if isinstance(angle, ParameterExpression):
            assert actual.gate_name == "RZ"
            assert actual.params == pytest.approx([angle.subs(assignment)])
        else:
            assert actual.to_json() == original.to_json()


def test_none_binding_returns_independent_template_and_preserves_metadata() -> None:
    template = Circuit(1, metadata={"example": {"value": 2}})
    template.ry(0, 0.7)
    template.rz(0, Parameter("t"))
    copied = bind_parameters(template, None)
    assert count_parameters(copied) == 1
    list(copied.icr.evolve)[0].params[0] = 0.1
    copied.icr.metadata["example"]["value"] = 3
    assert list(template.icr.evolve)[0].params == [0.7]
    assert template.icr.metadata["example"]["value"] == 2


def _uccsd_template() -> Circuit:
    from qpiai_quantum.applications.chemistry.uccsd import uccsd_ansatz

    return uccsd_ansatz(n_qubits=4, n_electrons=2)


def test_qasm_export_refuses_unbound_template_instead_of_placeholder_angles() -> None:
    from qpiai_quantum.iem.qasm import QASM2

    template = _uccsd_template()
    with pytest.raises(ValueError, match="3 unbound parameters.*to_qasm"):
        template.to_qasm()
    with pytest.raises(ValueError, match="3 unbound parameters"):
        QASM2.generate(template)


def test_qasm_export_with_parameters_matches_bind_then_export() -> None:
    template = _uccsd_template()
    values = [0.1, 0.2, -0.3]
    qasm = template.to_qasm(parameters=values)
    assert qasm == bind_parameters(template, values).to_qasm()
    rotations = [line for line in qasm.splitlines() if line.startswith("rz(")]
    # Each angle is its formula's value: theta[0] = 0.1 enters as -0.1 and 0.1.
    assert rotations[:2] == ["rz(-0.1) q[2];", "rz(0.1) q[2];"]
    assert "rz(0.0)" not in qasm
    # The template itself is unchanged and still refuses a bare export.
    assert count_parameters(template) == 3
    with pytest.raises(ValueError, match="exactly 3 finite parameter values"):
        template.to_qasm(parameters=[0.1])


def test_circuit_without_adjustable_angles_exports_and_runs_unchanged() -> None:
    circuit = Circuit(1)
    circuit.rz(0, 0.0)
    assert "rz(0.0) q[0];" in circuit.to_qasm()
    assert circuit.to_qasm(parameters=[]) == circuit.to_qasm()
    StatevectorSimulator().run(circuit, shots=1)


@pytest.mark.parametrize("device_name", ["QpiAI-QSV-Local", "QpiAI-QSV-Simulator"])
def test_running_unbound_template_fails_before_any_device_work(
    device_name: str,
) -> None:
    with pytest.raises(ValueError, match=r"3 unbound parameters.*run\(parameters"):
        _uccsd_template().run(device_name=device_name)
    with pytest.raises(ValueError, match="Cannot simulate the circuit"):
        StatevectorSimulator().run(_uccsd_template(), shots=1)


@pytest.mark.usefixtures("authenticated_sdk_user")
def test_run_with_parameters_matches_bound_circuit_locally() -> None:
    template = _uccsd_template()
    values = [0.1, 0.2, -0.3]
    result = template.run(device_name="QpiAI-QSV-Local", parameters=values)
    expected = StatevectorSimulator().run(bind_parameters(template, values), shots=1)
    np.testing.assert_allclose(
        np.asarray(result.statevector), np.asarray(expected.statevector), atol=1e-12
    )


def test_standard_qaoa_with_values_is_bound_and_template_keeps_its_marks() -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    problem = SimpleNamespace(
        n_qubits=2,
        get_hamiltonian_terms=lambda: [([(0, "Z"), (1, "Z")], 1.0), ([(0, "Z")], 0.5)],
    )
    template = standard_qaoa_ansatz(2, problem, layers=1)
    values = np.array([0.4, 0.7])
    ready = standard_qaoa_ansatz(2, problem, layers=1, parameters=values)
    assert count_parameters(template) == 2
    assert count_parameters(ready) == 0
    # The deprecated count describes the template only.
    assert template.icr.metadata["qaoa"]["parameter_count"] == 2
    assert "parameter_count" not in (ready.icr.metadata or {}).get("qaoa", {})
    # Same gates and angles as binding the template.
    expected = bind_parameters(template, values)
    assert "parameter_count" not in expected.icr.metadata.get("qaoa", {})
    assert [op.to_json() for op in ready.icr.evolve] == [
        op.to_json() for op in expected.icr.evolve
    ]
    np.testing.assert_allclose(state(ready), state(expected), atol=1e-12)
    with pytest.raises(ValueError, match="2 unbound parameters"):
        StatevectorSimulator().run(template, shots=1)


def test_binding_keeps_the_circuit_name() -> None:
    template = Circuit(1, name="my_ansatz")
    template.rz(0, Parameter("t"))
    assert bind_parameters(template, [0.3]).name == "my_ansatz"
    assert bind_parameters(template, None).name == "my_ansatz"


def _two_qubit_problem() -> SimpleNamespace:
    return SimpleNamespace(
        n_qubits=2,
        get_hamiltonian_terms=lambda: [([(0, "Z"), (1, "Z")], 1.0), ([(0, "Z")], 0.5)],
    )


@pytest.mark.parametrize("mixer", ["x", "xy"])
def test_standard_qaoa_with_values_equals_binding_the_template(mixer: str) -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    problem = _two_qubit_problem()
    values = [0.13, 0.27, -0.41, 0.52]
    ready = standard_qaoa_ansatz(2, problem, layers=2, mixer=mixer, parameters=values)
    expected = bind_parameters(
        standard_qaoa_ansatz(2, problem, layers=2, mixer=mixer), values
    )
    assert [op.to_json() for op in ready.icr.evolve] == [
        op.to_json() for op in expected.icr.evolve
    ]
    assert ready.icr.metadata == expected.icr.metadata


def test_custom_mixer_formula_is_the_only_record_of_its_angle() -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    def offset_mixer(n_qubits: int, beta: Any) -> Circuit:
        circuit = Circuit(n_qubits)
        for qubit in range(n_qubits):
            circuit.rx(qubit, 2.0 * beta + 0.5)
        return circuit

    problem = _two_qubit_problem()
    values = [0.4, 0.7]
    template = standard_qaoa_ansatz(2, problem, layers=1, mixer=offset_mixer)
    assert [str(p) for p in template.parameters] == ["γ[0]", "β[0]"]
    assert [
        str(op.params[0]) for op in template.icr.evolve if op.gate_name == "RX"
    ] == ["2*β[0] + 0.5", "2*β[0] + 0.5"]
    ready = standard_qaoa_ansatz(
        2, problem, layers=1, mixer=offset_mixer, parameters=values
    )
    # Building with values gives what binding the template gives.
    expected = bind_parameters(template, values)
    assert [op.to_json() for op in ready.icr.evolve] == [
        op.to_json() for op in expected.icr.evolve
    ]
    mixer_angles = [op.params[0] for op in ready.icr.evolve if op.gate_name == "RX"]
    assert mixer_angles == pytest.approx([1.9, 1.9])


@pytest.mark.filterwarnings("ignore:parameterize:DeprecationWarning")
def test_mixer_marked_with_parameterize_still_builds_both_ways() -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    def marked_mixer(n_qubits: int, beta: Any) -> Circuit:
        circuit = Circuit(n_qubits)
        for qubit in range(n_qubits):
            circuit.rx(qubit, 2.0 * beta)
            parameterize(circuit, 0, scale=2.0)  # local index 0 means beta
        return circuit

    problem = _two_qubit_problem()
    values = [0.4, 0.7]
    template = standard_qaoa_ansatz(2, problem, layers=1, mixer=marked_mixer)
    assert count_parameters(template) == 2
    ready = standard_qaoa_ansatz(
        2, problem, layers=1, mixer=marked_mixer, parameters=values
    )
    assert [op.to_json() for op in ready.icr.evolve] == [
        op.to_json() for op in bind_parameters(template, values).icr.evolve
    ]
    assert [
        op.params[0] for op in ready.icr.evolve if op.gate_name == "RX"
    ] == pytest.approx([1.4, 1.4])


def test_mixer_without_a_symbolic_form_builds_only_ready_circuits() -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    def sine_mixer(n_qubits: int, beta: Any) -> Circuit:
        circuit = Circuit(n_qubits)
        for qubit in range(n_qubits):
            circuit.rx(qubit, math.sin(beta))
        return circuit

    problem = _two_qubit_problem()
    with pytest.raises(ValueError, match="symbolic beta"):
        standard_qaoa_ansatz(2, problem, layers=1, mixer=sine_mixer)
    ready = standard_qaoa_ansatz(
        2, problem, layers=1, mixer=sine_mixer, parameters=[0.4, 0.7]
    )
    assert [
        op.params[0] for op in ready.icr.evolve if op.gate_name == "RX"
    ] == pytest.approx([math.sin(0.7)] * 2)
    # The solver still counts and builds it, one ready circuit per evaluation.
    solver = QAOASolver(problem=problem, layers=1, mixer=sine_mixer, verbose=False)
    assert solver._count_parameters() == 2
    assert solver._get_ansatz(allow_ready=True).num_qubits == 2
    with pytest.raises(ValueError, match="symbolic beta"):
        solver.build_circuit()


def test_algorithm_to_qasm_forwards_parameters() -> None:
    solver = QAOASolver(problem=_two_qubit_problem(), layers=1, verbose=False)
    solver.build_circuit()  # stores the template
    values = np.array([0.4, 0.7])
    with pytest.raises(ValueError, match="2 unbound parameters"):
        solver.to_qasm()
    assert solver.to_qasm(parameters=values) == solver.build_circuit(values).to_qasm()


def test_deprecated_angle_fields_write_formulas() -> None:
    with pytest.warns(DeprecationWarning, match="parameter_index"):
        constructed = RYGate(0, 0.0)
        constructed.parameter_index = 1
    assert str((constructed.params or [])[0]) == "θ[1]"
    with pytest.warns(DeprecationWarning, match="parameter_bindings"):
        assert constructed.parameter_bindings == {0: (1, 1.0, 0.0)}

    with pytest.warns(DeprecationWarning):
        from_arguments = CircuitOperation(
            OperationType.N_QUBIT_PARAMETRIC,
            "RY",
            [0],
            [0.0],
            parameter_index=0,
            parameter_scale=2.0,
        )
    assert str((from_arguments.params or [])[0]) == "2*θ[0]"
    serialized = from_arguments.to_json()
    assert "parameter_index" not in serialized
    assert "parameter_bindings" not in serialized
    assert serialized["params"] == [{"terms": {"θ[0]": 2.0}, "constant": 0.0}]

    # Either assignment order gives the same formula.
    for scale_first in (True, False):
        operation = RYGate(0, 0.0)
        with pytest.warns(DeprecationWarning):
            if scale_first:
                operation.parameter_scale = 3.0
                operation.parameter_index = 0
            else:
                operation.parameter_index = 0
                operation.parameter_scale = 3.0
            assert (operation.parameter_index, operation.parameter_scale) == (0, 3.0)
        assert str((operation.params or [])[0]) == "3*θ[0]"

    with pytest.warns(DeprecationWarning):
        operation.parameter_index = None
    assert operation.params == [0.0]

    with pytest.warns(DeprecationWarning):
        operation.parameter_bindings[0] = (2, -1.0, 0.25)
    assert str((operation.params or [])[0]) == "-θ[2] + 0.25"


def test_deprecated_angle_fields_keep_their_checks() -> None:
    template = Circuit(1)
    template.u(0, 0.1, 0.2, 0.3)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="several"):
        list(template.icr.evolve)[0].parameter_index = 0

    template = Circuit(1)
    template.ry(0, 0.0)
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="nonnegative"),
    ):
        list(template.icr.evolve)[0].parameter_index = -1
    assert count_parameters(template) == 0


def test_parameterize_warns_and_writes_the_formula() -> None:
    template = Circuit(1)
    template.rz(0, 0.0)
    with pytest.warns(DeprecationWarning, match="0.11.0"):
        parameterize(template, 2, scale=2.0, offset=0.5)
    assert str(list(template.icr.evolve)[0].params[0]) == "2*θ[2] + 0.5"
    # The vector takes slots θ[0] up to the highest one used.
    assert count_parameters(template) == 3


def test_formulas_are_linear_and_symbolic_until_bound() -> None:
    t, u = Parameter("t"), Parameter("u")
    formula = np.float64(2.0) * t - u / 4 + 1
    assert formula.parameters == (t, u)
    assert formula.coefficient(u) == -0.25 and formula.constant == 1.0
    assert str(formula) == "2*t - 0.25*u + 1"
    assert (t - t + 0.3) == ParameterExpression({}, 0.3)
    assert formula.subs({t: 0.5}) == -0.25 * u + 2.0
    assert formula.subs({t: 0.5, u: 4.0}) == pytest.approx(1.0)
    with pytest.raises(TypeError, match="symbolic angle"):
        math.sin(t)
    with pytest.raises(TypeError, match="linear"):
        t * u
    with pytest.raises(ValueError, match="nonempty"):
        Parameter("")

    # Copies and pickles keep a parameter's identity; equal names do not.
    assert copy.deepcopy(formula) is formula
    vector = ParameterVector("v", 2)
    restored = pickle.loads(pickle.dumps(vector[1]))
    assert restored == vector[1] and restored.index == 1
    assert Parameter("t") != t

    # A gate whose formula has no parameter left holds a plain number.
    circuit = Circuit(1)
    circuit.rx(0, t - t + 0.3)
    assert list(circuit.icr.evolve)[0].params == [0.3]


def test_parameter_order_and_names() -> None:
    a, b = Parameter("a"), Parameter("b")
    theta = ParameterVector("θ", 4)
    circuit = Circuit(2)
    circuit.rx(0, b)
    circuit.ry(1, theta[2])
    circuit.rz(0, a + theta[0])
    # First appearance; a vector takes θ[0]..θ[highest used] where it first appears.
    assert [p.name for p in circuit.parameters] == ["b", "θ[0]", "θ[1]", "θ[2]", "a"]
    assert circuit_parameters(circuit) == circuit.parameters

    clash = Circuit(1)
    clash.rx(0, Parameter("a"))
    clash.ry(0, a)
    with pytest.raises(ValueError, match="both named 'a'"):
        count_parameters(clash)


def test_partial_binding_by_name_or_parameter() -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    template = standard_qaoa_ansatz(2, _two_qubit_problem(), layers=2)
    gamma0 = template.parameters[0]
    partial = bind_parameters(template, {gamma0: 0.3, "β[1]": -0.2})
    assert [p.name for p in partial.parameters] == ["β[0]", "γ[1]"]
    full = bind_parameters(partial, [0.5, 0.1])
    expected = bind_parameters(template, [0.3, 0.5, 0.1, -0.2])
    assert [op.to_json() for op in full.icr.evolve] == [
        op.to_json() for op in expected.icr.evolve
    ]
    with pytest.raises(ValueError, match="no parameter named 'x'"):
        bind_parameters(template, {"x": 1.0})


def test_template_json_writes_formulas_and_value_order() -> None:
    a = Parameter("a")
    circuit = Circuit(1)
    circuit.rx(0, 2 * a + 0.5)
    circuit.ry(0, 0.25)
    data = circuit.to_json()
    assert data["parameters"] == ["a"]
    assert data["evolve"][0]["params"] == [{"terms": {"a": 2.0}, "constant": 0.5}]
    assert data["evolve"][1]["params"] == [0.25]
    bound_data = bind_parameters(circuit, [0.1]).to_json()
    assert "parameters" not in bound_data
    assert bound_data["evolve"][0]["params"] == pytest.approx([0.7])


def test_drawing_labels_show_the_formula() -> None:
    from qpiai_quantum.icr.parameter import format_angle

    a = Parameter("a")
    assert format_angle(2 * a - 0.5) == "2*a - 0.5"
    assert format_angle({"terms": {"a": 2.0}, "constant": -0.5}) == "2*a - 0.5"
    assert format_angle(0.123) == "0.12"
    circuit = Circuit(1)
    circuit.rx(0, 2 * a - 0.5)
    figure = circuit.draw()
    labels = [text.get_text() for text in figure.axes[0].texts]
    assert any("2*a - 0.5" in label for label in labels)


def test_inplace_binding_fills_the_same_circuit_like_a_copy() -> None:
    from qpiai_quantum.algorithms.opt.ansatz import standard_qaoa_ansatz

    values = [0.3, -0.2]
    template = standard_qaoa_ansatz(2, _two_qubit_problem(), layers=1)
    copied = bind_parameters(template, values)
    assert count_parameters(template) == 2  # the default leaves it a template

    operations = list(template.icr.evolve)
    filled = bind_parameters(template, values, inplace=True)
    assert filled is template
    assert all(a is b for a, b in zip(filled.icr.evolve, operations))
    assert count_parameters(filled) == 0
    assert [op.to_json() for op in filled.icr.evolve] == [
        op.to_json() for op in copied.icr.evolve
    ]
    assert filled.icr.metadata == copied.icr.metadata
    assert bind_parameters(filled, None, inplace=True) is filled


def test_binding_keeps_more_classical_bits_than_qubits() -> None:
    template = Circuit(1, 2)
    template.rx(0, Parameter("t"))
    template.measure(0, 0)
    template.x(0)
    template.measure(0, 1)
    circuit = bind_parameters(template, [math.pi])
    assert circuit.num_clbits == 2
    counts = StatevectorSimulator().run(circuit, shots=8, seed=7).counts
    assert counts == {"01": 8}
    assert "creg c[2];" in template.to_qasm(parameters=[math.pi])


def test_binding_keeps_fewer_classical_bits_than_qubits() -> None:
    template = Circuit(3, 1)
    template.rx(0, Parameter("t"))
    template.measure(0, 0)
    circuit = bind_parameters(template, [math.pi])
    assert circuit.num_clbits == 1
    counts = StatevectorSimulator().run(circuit, shots=8, seed=7).counts
    assert counts == {"1": 8}
    assert "creg c[1];" in template.to_qasm(parameters=[math.pi])


def test_binding_copies_named_registers() -> None:
    template = Circuit(
        QuantumRegister(1, name="data"),
        QuantumRegister(1, name="ancilla"),
        ClassicalRegister(1, name="syndrome"),
    )
    template.rx(0, Parameter("t"))
    for circuit in (bind_parameters(template, [0.3]), bind_parameters(template, None)):
        assert circuit.icr.qregs == template.icr.qregs
        assert circuit.icr.cregs == template.icr.cregs
        assert circuit.icr.qregs[0] is not template.icr.qregs[0]


@pytest.mark.parametrize("mode", ["qaoa", "vqe"])
@pytest.mark.parametrize("num_clbits", [0, 1, 4])
def test_solvers_measure_every_qubit_for_any_classical_width(
    mode: str, num_clbits: int
) -> None:
    registers: list[Any] = [QuantumRegister(2, name="q")]
    if num_clbits:
        registers.append(ClassicalRegister(num_clbits, name="c"))
    template = Circuit(*registers)
    template.rx(0, Parameter("t"))
    if mode == "vqe":
        vqe = VQESolver(n_qubits=2, ansatz=lambda _: template, verbose=False)
        circuit = vqe._build_circuit(vqe._get_ansatz(), np.array([math.pi]))
    else:
        circuit = bound(mode, template, [math.pi])
    counts = StatevectorSimulator().run(circuit, shots=8, seed=7).counts
    assert counts == {"01": 8}
