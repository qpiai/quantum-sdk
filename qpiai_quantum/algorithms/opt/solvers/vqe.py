from typing import Any, Optional, Union, Literal
from collections.abc import Callable
import numpy as np
import warnings
from dataclasses import dataclass
from ....circuit import Circuit
from ....jobmanager import JobManager
from ....jobmanager.job_result import JobResult
from ....results.base_result import BaseQuantumResult
from ...base import QuantumAlgorithm
from ..ansatz.hardware_efficient import hardware_efficient_ansatz, two_local_ansatz
from ..ansatz.standard import standard_vqe_ansatz
from ..parameters import bind_parameters, count_parameters
from ..differentiation import finite_difference
from ...utils.optimizers import (
    adam_optimize,
    gradient_descent_optimize,
    nelder_mead_optimize,
    l_bfgs_b_optimize,
    spsa_optimize,
    slsqp_optimize,
    genetic_algorithm_optimize,
    particle_swarm_optimize,
    cobyla_optimize,
    powell_optimize,
)


@dataclass
class VQEResult:
    """Result from VQE execution.

    ``optimal_energy`` is exact in statevector mode. In sampled mode, it is a
    fresh energy estimate at the optimized parameters, and
    ``energy_standard_error`` quantifies its finite-shot uncertainty. The noisy
    energy returned by the optimizer remains available in result metadata.
    """

    optimal_parameters: list[float]
    optimal_energy: float
    energy_history: list[float]
    param_history: list[list[float]]
    bitstring: str
    counts: dict[str, int]
    metadata: dict[str, Any]
    energy_standard_error: float | None = None

    def __getitem__(self, key: str) -> Any:
        """Enable dictionary-like access for backward compatibility."""
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(f"'{key}' not found in VQEResult")

    def __contains__(self, key: str) -> bool:
        """Support 'in' operator for backward compatibility."""
        return hasattr(self, key)


class VQESolver(QuantumAlgorithm):
    """
    Variational Quantum Eigensolver (VQE) implementation using QpiAI Quantum SDK.

    VQE is a hybrid quantum-classical algorithm that finds the ground state energy
    of a Hamiltonian by optimizing a parameterized quantum circuit (ansatz).

    This implementation follows the standard run() pattern used by other algorithms,
    ensuring consistency across the SDK.

    Args:
        n_qubits: Declared register width. The Hamiltonian must fit this register,
            and the ansatz must have exactly this many qubits.
        ansatz: ``standard`` (default), ``hardware_efficient``, ``two_local``,
            or a builder ``(n_qubits) -> Circuit``. Numeric angles are fixed.
            Mark adjustable arguments with ``qpiai_quantum.algorithms.opt.parameterize``.
            Reused indices share optimizer values; scaling, offsets, and separate
            arguments in multi-angle gates are supported. Old numeric placeholders
            must be explicitly marked when migrating custom builders.
        optimizer: Optimization method ('adam', 'gradient_descent', 'cobyla', 'spsa', etc.)
            Adam uses ``learning_rate=0.01`` unless ``run()`` is given
            ``learning_rate``. A ``UserWarning`` is issued when the optimizer
            stops without meeting its convergence criterion.
        max_iterations: Maximum number of optimization iterations (default: 100)
        initial_point: Initial parameters for optimization. If None, the
            ansatz circuit's ``metadata["vqe"]["suggested_initial_point"]`` is
            used when present (zeros, i.e. Hartree-Fock, for ``uccsd_ansatz``);
            otherwise uniform random angles in [0, 2π). The start actually
            used is reported in ``result.metadata["initial_point"]``.
        verbose: Enable printing of optimization progress and completion summaries (default: True)
        name: Name of this VQE instance
        gradient_step: Central-difference step in radians (default: 0.01).
            Supports shared, scaled, and multi-angle bindings. Smaller steps
            reduce approximation error but amplify finite-shot noise. Increase
            the step or shots for sampled objectives; decrease it for exact ones.

    Note:
        max_iterations is ONLY set here in __init__(). Use with_max_iterations()
        to change it.

    Example:
        >>> from qpiai_quantum.algorithms.opt.solvers import VQESolver
        >>> from qpiai_quantum.algorithms.opt.problems import MaxCutProblem
        >>>
        >>> # Define problem
        >>> problem = MaxCutProblem(graph)
        >>>
        >>> # Create solver with standard ansatz (default)
        >>> solver = VQESolver(
        ...     n_qubits=problem.n_qubits,
        ...     ansatz="standard",
        ...     optimizer="spsa",
        ...     max_iterations=5,
        ... )
        >>>
        >>> # Or use hardware_efficient ansatz
        >>> solver = VQESolver(
        ...     n_qubits=problem.n_qubits,
        ...     ansatz="hardware_efficient",
        ...     optimizer="cobyla",
        ...     max_iterations=10,
        ... )
        >>>
        >>> # Run optimization using standard run() method
        >>> result = solver.run(
        ...     hamiltonian=problem,
        ...     shots=10000,
        ...     experiment_name="Default Experiment",
        ...     method="statevector",
        ...     device_name="QpiAI-QSV-Simulator",
        ... )
        >>>
        >>> print(f"Ground state energy: {result.optimal_energy}")
    """

    def __init__(
        self,
        n_qubits: int,
        hamiltonian: Any = None,
        ansatz: str | Callable = "standard",
        optimizer: str = "adam",
        max_iterations: int = 100,
        initial_point: np.ndarray | list[float] | None = None,
        verbose: bool = True,
        name: str = "VQE",
        gradient_step: float = 0.01,
    ) -> None:
        """Initialize VQE solver with algorithm parameters."""
        if (
            isinstance(gradient_step, bool)
            or not isinstance(gradient_step, int | float)
            or (not np.isfinite(gradient_step))
            or (gradient_step <= 0)
        ):
            raise ValueError("gradient_step must be a positive finite number")
        self.gradient_step = float(gradient_step)
        super().__init__(num_qubits=n_qubits, name=name)
        self.ansatz = ansatz
        self.optimizer = optimizer.lower()
        self.max_iterations = max_iterations
        self.initial_point = initial_point
        self.hamiltonian = hamiltonian
        self.verbose = verbose
        self._executor: JobManager | None = None
        self.shots = 1024
        self.description = "Variational Quantum Eigensolver for finding ground state energies (verbose progress printing is enabled by default)"

    def build_circuit(self, parameters: np.ndarray | None = None) -> Circuit:
        """
        Public method: Build the VQE circuit with given parameters.

        Args:
            parameters: Circuit parameters (optional)

        Returns:
            Parameterized quantum circuit
        """
        ansatz = self._get_ansatz()
        self.circuit = self._build_circuit(ansatz, parameters)
        return self.circuit

    @property
    def num_parameters(self) -> int:
        """Return the number of logical variational parameters in the ansatz."""
        return self._parameter_count(self._get_ansatz())

    def _get_ansatz(self) -> Circuit:
        """
        Private method: Select and validate ansatz based on configuration.

        Returns:
            Validated ansatz circuit
        """
        if self.ansatz == "standard" or self.ansatz is None:
            ansatz = standard_vqe_ansatz(
                self.num_qubits, layers=2, entanglement="linear"
            )
        elif self.ansatz == "hardware_efficient":
            ansatz = hardware_efficient_ansatz(self.num_qubits, depth=2)
        elif self.ansatz == "two_local":
            ansatz = two_local_ansatz(self.num_qubits)
        elif callable(self.ansatz):
            ansatz = self.ansatz(self.num_qubits)
        else:
            raise ValueError(f"Unknown ansatz type: {self.ansatz}")
        if not isinstance(ansatz, Circuit):
            raise ValueError("Ansatz must be a Circuit object")
        if ansatz.num_qubits != self.num_qubits:
            raise ValueError(
                f"Ansatz has {ansatz.num_qubits} qubits, but the declared VQE register has {self.num_qubits}. Return an ansatz with the declared width or update n_qubits to match."
            )
        if not hasattr(ansatz, "icr") or not ansatz.icr:
            raise ValueError("Ansatz circuit must have ICR representation")
        if not hasattr(ansatz.icr, "evolve"):
            raise ValueError("Ansatz circuit must have valid ICR evolution operations")
        return ansatz

    def _build_circuit(
        self,
        ansatz: Circuit,
        parameters: np.ndarray | None = None,
        measure: bool = True,
    ) -> Circuit:
        """Copy the template and bind only explicitly marked angle arguments.

        Numeric angles without a binding stay fixed. The common QAOA/VQE binder
        validates vector length, sharing, scaling, and multi-angle gates.
        """
        circuit = bind_parameters(ansatz, parameters)
        if measure:
            circuit.measure_all()
        return circuit

    def _group_hamiltonian_terms(
        self, terms: list[tuple[list[tuple[int, str]], float]]
    ) -> list[tuple[dict[int, str], list[tuple[list[tuple[int, str]], float]]]]:
        """
        Group Hamiltonian terms into qubit-wise commuting sets.
        Each group is a tuple: (basis_dict, terms_in_group)
        where basis_dict maps qubit_idx -> 'X' | 'Y' | 'Z'.
        """
        groups: list[
            tuple[dict[int, str], list[tuple[list[tuple[int, str]], float]]]
        ] = []
        for ops, coeff in terms:
            if not ops:
                continue
            placed = False
            for group in groups:
                basis_dict, group_terms = group
                compatible = True
                for q, op in ops:
                    if op == "I":
                        continue
                    if q in basis_dict and basis_dict[q] != op:
                        compatible = False
                        break
                if compatible:
                    for q, op in ops:
                        if op != "I":
                            basis_dict[q] = op
                    group_terms.append((ops, coeff))
                    placed = True
                    break
            if not placed:
                basis_dict = {q: op for q, op in ops if op != "I"}
                groups.append((basis_dict, [(ops, coeff)]))
        return groups

    def _compute_statevector_expectation(
        self,
        statevector: list | np.ndarray,
        terms: list[tuple[list[tuple[int, str]], float]],
    ) -> float:
        """
        Compute expectation value exactly from a complex statevector.
        """
        state = np.asarray(statevector, dtype=complex).reshape(-1)
        dimension = state.size
        if dimension == 0 or dimension & dimension - 1:
            raise ValueError("Statevector length must be a non-zero power of two")
        norm = float(np.linalg.norm(state))
        if not np.isfinite(norm) or not np.isclose(norm, 1.0, rtol=1e-07, atol=1e-09):
            raise ValueError("Statevector must be normalized before energy evaluation")
        state /= norm
        n_qubits = dimension.bit_length() - 1
        expectation = 0.0
        for ops, coeff in terms:
            if not ops:
                expectation += coeff
                continue
            evolved_state = state.copy()
            for qubit_idx, op_name in ops:
                if op_name == "I":
                    continue
                shape = (2 ** (n_qubits - 1 - qubit_idx), 2, 2**qubit_idx)
                state_tensor = evolved_state.reshape(shape)
                if op_name == "Z":
                    state_tensor[:, 1, :] *= -1
                    evolved_state = state_tensor.reshape(-1)
                elif op_name == "X":
                    state_tensor = state_tensor[:, [1, 0], :]
                    evolved_state = state_tensor.reshape(-1)
                elif op_name == "Y":
                    new_tensor = np.empty_like(state_tensor)
                    new_tensor[:, 0, :] = -1j * state_tensor[:, 1, :]
                    new_tensor[:, 1, :] = 1j * state_tensor[:, 0, :]
                    evolved_state = new_tensor.reshape(-1)
                else:
                    raise ValueError(f"Unknown Pauli operator: {op_name}")
            term_val = np.vdot(state, evolved_state).real
            expectation += coeff * term_val
        return expectation

    def _compute_counts_expectation(
        self, counts: dict[str, int], terms: list[tuple[list[tuple[int, str]], float]]
    ) -> float:
        """
        Compute expectation value for a list of terms using computational basis counts.
        """
        expectation, _ = self._compute_counts_energy_statistics(counts, terms)
        return expectation

    def _compute_counts_energy_statistics(
        self, counts: dict[str, int], terms: list[tuple[list[tuple[int, str]], float]]
    ) -> tuple[float, float | None]:
        """Return a sampled energy mean and its standard error.

        All terms must already be expressed in the basis represented by ``counts``.
        Treating the sum of terms in a measurement group as one per-shot random
        variable preserves covariance between terms measured from the same shots.
        """
        if not counts:
            return (0.0, None)
        total_shots = sum(counts.values())
        if total_shots == 0:
            return (0.0, None)
        max_qubit_idx = 0
        for ops, _ in terms:
            for qi, _ in ops:
                max_qubit_idx = max(max_qubit_idx, qi)
        expected_n_qubits = max_qubit_idx + 1
        padded_counts: dict[str, int] = {}
        for bitstr, count in counts.items():
            if len(bitstr) < expected_n_qubits:
                bitstr = bitstr.zfill(expected_n_qubits)
            padded_counts[bitstr] = padded_counts.get(bitstr, 0) + count
        observed_energies: dict[str, float] = {}
        for bitstr in padded_counts:
            shot_energy = 0.0
            for ops, coeff in terms:
                if not ops:
                    shot_energy += coeff
                    continue
                eigenvalue = 1.0
                for qubit_idx, op_name in ops:
                    if op_name == "I":
                        continue
                    bit = int(bitstr[-(qubit_idx + 1)])
                    eigenvalue *= 1.0 if bit == 0 else -1.0
                shot_energy += coeff * eigenvalue
            observed_energies[bitstr] = shot_energy
        expectation = (
            sum(
                (
                    padded_counts[bitstr] * energy
                    for bitstr, energy in observed_energies.items()
                )
            )
            / total_shots
        )
        if total_shots < 2:
            return (expectation, None)
        sample_variance = sum(
            (
                padded_counts[bitstr] * (energy - expectation) ** 2
                for bitstr, energy in observed_energies.items()
            )
        ) / (total_shots - 1)
        standard_error = float(np.sqrt(max(sample_variance, 0.0) / total_shots))
        return (expectation, standard_error)

    def _compute_expectation(self, result: BaseQuantumResult) -> float:
        """
        Compute expectation value ⟨ψ|H|ψ⟩ from measurement results.
        """
        if not result or not result.counts:
            raise ValueError("Invalid execution result")
        counts = result.counts
        if self.hamiltonian is None:
            raise ValueError("Hamiltonian not set")
        if not hasattr(self.hamiltonian, "get_hamiltonian_terms"):
            raise ValueError("Hamiltonian must have get_hamiltonian_terms method")
        terms = self.hamiltonian.get_hamiltonian_terms()
        if terms:
            max_qubit_idx = max((qi for ops, _ in terms for qi, _ in ops), default=0)
            expected_n_qubits = max_qubit_idx + 1
        else:
            expected_n_qubits = 1
        padded_counts = {}
        for bitstr, count in counts.items():
            if len(bitstr) < expected_n_qubits:
                bitstr = bitstr.zfill(expected_n_qubits)
            padded_counts[bitstr] = count
        counts = padded_counts
        total_shots = sum(counts.values())
        if total_shots == 0:
            raise ValueError("No measurements recorded")
        expectation = 0.0
        for ops, coeff in terms:
            if not ops:
                expectation += coeff
                continue
            term_exp = 0.0
            for bitstr, count in counts.items():
                eigenvalue = 1.0
                for qubit_idx, op_name in ops:
                    bit = int(bitstr[-(qubit_idx + 1)])
                    if op_name == "Z":
                        eigenvalue *= 1.0 if bit == 0 else -1.0
                    elif op_name == "I":
                        pass
                    elif op_name in ["X", "Y"]:
                        raise NotImplementedError(
                            f"{op_name} operator requires basis rotation measurements"
                        )
                    else:
                        raise ValueError(f"Unknown Pauli operator: {op_name}")
                term_exp += eigenvalue * count
            expectation += coeff * term_exp / total_shots
        return expectation

    def _compute_gradient(
        self, params: np.ndarray, cost_function: Callable[[np.ndarray], float]
    ) -> np.ndarray:
        """Differentiate the complete bound circuit using central differences.

        A logical angle can feed several gates, have a scale other than one,
        or control one argument of a multi-angle gate. The single-gate +/- pi/2
        formula does not generally apply to that logical angle. Probe the full
        objective instead, using two executions per optimizer value. These are
        finite-difference approximations, not exact parameter-shift derivatives.
        """
        return finite_difference(
            np.asarray(params, dtype=float), cost_function, self.gradient_step
        )

    def _get_job_manager(self) -> JobManager:
        """Get or create quantum job manager."""
        if self._executor is None:
            self._executor = JobManager()
        return self._executor

    def _execute_circuit(
        self,
        circuit: Circuit,
        method: str | None = None,
        device_name: str | None = None,
        shots: int | None = None,
        **kwargs,
    ) -> BaseQuantumResult:
        """
        Execute a quantum circuit using the base class run() method.

        This method uses the run() execution from the base class,
        ensuring consistent behavior with other algorithms in the SDK.

        Args:
            circuit: Circuit to execute
            method: Simulation method ('statevector', 'density_matrix', 'tensor_network')
            device_name: Device name ('QpiAI-QSV-Simulator', 'QpiAI-QDM-Simulator', 'QpiAI-QTN-Simulator', etc)
            shots: Number of measurement shots
            **kwargs: Additional parameters passed to run()

        Returns:
            Execution result with measurement counts
        """
        actual_shots = shots if shots is not None else self.shots
        self.circuit = circuit
        actual_method = (
            method if method is not None else getattr(self, "method", "statevector")
        )
        actual_device_name = (
            device_name
            if device_name is not None
            else getattr(self, "device_name", "QpiAI-QSV-Simulator")
        )
        run_kwargs: dict[str, Any] = {
            "shots": actual_shots,
            "method": actual_method,
            "device_name": actual_device_name,
        }
        valid_run_params = ["experiment_name", "reverse_bits"]
        for param in valid_run_params:
            if param in kwargs:
                run_kwargs[param] = kwargs[param]
        run_kwargs.update(getattr(self, "_requested_outputs", {}))
        return super().run(**run_kwargs)

    def _print_optimization_info(self, n_params: int, optimizer_name: str):
        """
        Print detailed information about the optimization before it starts.

        Args:
            n_params: Number of parameters to optimize
            optimizer_name: Name of the optimizer being used
        """
        print("\n" + "=" * 70)
        print("VQE OPTIMIZATION STARTING")
        print("=" * 70)
        print(f"Optimizer:        {optimizer_name.upper()}")
        print(f"Parameters:       {n_params}")
        print(f"Max Iterations:   {self.max_iterations}")
        print(f"Shots per eval:   {self.shots}")
        GRADIENT_FREE_OPTIMIZERS = {
            "cobyla",
            "nelder_mead",
            "spsa",
            "slsqp",
            "differential_evolution",
            "genetic_algorithm",
            "particle_swarm",
        }
        if optimizer_name in GRADIENT_FREE_OPTIMIZERS:
            if optimizer_name == "cobyla":
                base_per_iteration = n_params + 2
                base_evaluations = self.max_iterations * base_per_iteration
                if self.max_iterations <= 5:
                    buffer = 10 + self.max_iterations * 2
                elif self.max_iterations <= 20:
                    buffer = 20 + self.max_iterations
                else:
                    buffer = 50
                expected_evals = base_evaluations + buffer
                print(
                    f"Expected Evals:   ~{expected_evals} (may stop early if converged)"
                )
                print(
                    f"  └─ {self.max_iterations} iterations × {base_per_iteration} evals/iter + {buffer} buffer"
                )
            elif optimizer_name == "spsa":
                expected_evals = 1 + self.max_iterations * 3
                print(
                    f"Expected Evals:   ~{expected_evals} (may stop early if converged)"
                )
                print(
                    f"  └─ 1 initial + {self.max_iterations} iterations × 3 evals/iter"
                )
            elif optimizer_name == "nelder_mead":
                expected_evals_min = self.max_iterations
                expected_evals_max = self.max_iterations * 3
                print(
                    f"Expected Evals:   {expected_evals_min}-{expected_evals_max} (variable)"
                )
            elif optimizer_name in [
                "differential_evolution",
                "genetic_algorithm",
                "particle_swarm",
            ]:
                if optimizer_name == "differential_evolution":
                    popsize = 15
                    expected_evals = popsize * n_params * self.max_iterations
                    print(f"Expected Evals:   ~{expected_evals}")
                    print(
                        f"  └─ Population-based: {popsize} × {n_params} × {self.max_iterations}"
                    )
                elif optimizer_name == "genetic_algorithm":
                    popsize = 50
                    expected_evals = popsize * self.max_iterations
                    print(f"Expected Evals:   ~{expected_evals}")
                    print(
                        f"  └─ Population: {popsize} × {self.max_iterations} generations"
                    )
                else:
                    n_particles = 30
                    expected_evals = n_particles * self.max_iterations
                    print(f"Expected Evals:   ~{expected_evals}")
                    print(
                        f"  └─ Swarm: {n_particles} particles × {self.max_iterations} iterations"
                    )
            else:
                expected_evals = self.max_iterations
                print(f"Expected Evals:   ~{expected_evals}")
        else:
            expected_evals = self.max_iterations * (2 * n_params + 1) + 1
            print(f"Expected Evals:   ~{expected_evals} (GRADIENT-BASED - EXPENSIVE!)")
            print(
                f"  └─ {self.max_iterations} iter × (2×{n_params} for gradient + 1 for energy) + 1 final"
            )
            print(
                "  ⚠️  Consider gradient-free optimizers (cobyla, spsa) for fewer evaluations"
            )
        print("\nNote: Optimizer may stop earlier if convergence criteria are met.")
        print("=" * 70 + "\n")

    def _optimize_parameters(
        self,
        objective: Callable[[np.ndarray], float],
        initial_point: np.ndarray,
        n_params: int,
        **kwargs,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        """
        Run optimization loop to minimize objective function.

        Supports optimizers from both gradient-free and gradient-based categories:

        Gradient-Free:
            - cobyla, nelder_mead, spsa, slsqp
            - differential_evolution, genetic_algorithm, particle_swarm

        Gradient-Based:
            - adam, gradient_descent, adagrad, l_bfgs_b, cg

        Args:
            objective: Cost function to minimize
            initial_point: Starting parameter values
            n_params: Number of parameters
            **kwargs: Additional optimizer parameters

        Returns:
            tuple of (optimal_params, optimal_value, optimization_info)
        """
        if n_params == 0:
            point = np.asarray(initial_point, dtype=float).copy()
            return (
                point,
                float(objective(point)),
                {
                    "success": True,
                    "nfev": 1,
                    "nit": 0,
                    "message": "Fixed circuit evaluated; no adjustable angles",
                },
            )
        GRADIENT_FREE_OPTIMIZERS = {
            "cobyla",
            "spsa",
            "genetic_algorithm",
            "particle_swarm",
            "slsqp",
            "nelder_mead",
            "powell",
        }
        GRADIENT_BASED_OPTIMIZERS = {"adam", "gradient_descent", "l_bfgs_b"}
        optimizer_name = self.optimizer.lower()
        if self.verbose:
            self._print_optimization_info(n_params, optimizer_name)
        if optimizer_name in GRADIENT_FREE_OPTIMIZERS:
            if optimizer_name == "cobyla":
                base_per_iteration = n_params + 2
                base_evaluations = self.max_iterations * base_per_iteration
                if self.max_iterations <= 5:
                    buffer = 10 + self.max_iterations * 2
                elif self.max_iterations <= 20:
                    buffer = 20 + self.max_iterations
                else:
                    buffer = 50
                maxfun = base_evaluations + buffer
                return cobyla_optimize(
                    objective=objective,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    maxfun=maxfun,
                    rhobeg=1.0,
                    rhoend=0.0001,
                    **kwargs,
                )
            elif optimizer_name == "nelder_mead":
                return nelder_mead_optimize(
                    objective=objective,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "powell":
                return powell_optimize(
                    objective=objective,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "slsqp":
                return slsqp_optimize(
                    objective=objective,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "spsa":
                return spsa_optimize(
                    objective=objective,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "genetic_algorithm":
                bounds = kwargs.get("bounds", [(0, 2 * np.pi)] * n_params)
                return genetic_algorithm_optimize(
                    objective=objective,
                    bounds=bounds,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "particle_swarm":
                bounds = kwargs.get("bounds", [(0, 2 * np.pi)] * n_params)
                return particle_swarm_optimize(
                    objective=objective,
                    bounds=bounds,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
        elif optimizer_name in GRADIENT_BASED_OPTIMIZERS:

            def gradient_wrapper(params: np.ndarray) -> np.ndarray:
                return self._compute_gradient(params, objective)

            if optimizer_name == "adam":
                # Adam moves each angle by about learning_rate per iteration.
                # 0.01 rad allows ~1 rad of travel in 100 iterations, enough to
                # reach typical UCCSD amplitudes from the Hartree-Fock start.
                kwargs.setdefault("learning_rate", 0.01)
                return adam_optimize(
                    objective=objective,
                    gradient=gradient_wrapper,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "gradient_descent":
                return gradient_descent_optimize(
                    objective=objective,
                    gradient=gradient_wrapper,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            elif optimizer_name == "l_bfgs_b":
                return l_bfgs_b_optimize(
                    objective=objective,
                    gradient=gradient_wrapper,
                    initial_point=initial_point,
                    maxiter=self.max_iterations,
                    **kwargs,
                )
            raise ValueError(
                f"Gradient-based optimizer '{optimizer_name}' is not fully implemented yet"
            )
        raise ValueError(
            f"Unknown optimizer: '{self.optimizer}'\n\nSupported gradient-free optimizers:\n  {', '.join(sorted(GRADIENT_FREE_OPTIMIZERS))}\n\nSupported gradient-based optimizers:\n  {', '.join(sorted(GRADIENT_BASED_OPTIMIZERS))}\n\nExample: VQESolver(n_qubits=2, optimizer='cobyla')"
        )

    @staticmethod
    def _default_initial_point(
        ansatz: Circuit, n_params: int
    ) -> tuple[np.ndarray, str]:
        """Pick starting angles when the caller gave no ``initial_point``.

        Uses ``metadata["vqe"]["suggested_initial_point"]`` from the ansatz
        circuit when present (for example zeros for ``uccsd_ansatz``, i.e. the
        Hartree-Fock state), and falls back to uniform random angles in
        [0, 2π) otherwise.

        Returns:
            The starting angles and their source, ``"ansatz"`` or ``"random"``.
            Not validated here; ``run()`` checks every source in one place.
        """
        metadata = ansatz.icr.metadata or {}
        suggested = metadata.get("vqe", {}).get("suggested_initial_point")
        if suggested is None:
            return np.random.uniform(0, 2 * np.pi, n_params), "random"
        return np.array(suggested, dtype=float), "ansatz"

    @staticmethod
    def _validate_initial_point(params: np.ndarray, n_params: int, source: str) -> None:
        """Require a 1-D vector of ``n_params`` finite values.

        Args:
            params: Starting angles about to be handed to the optimizer.
            n_params: Number of adjustable parameters in the ansatz.
            source: Where the angles came from: ``"user"``, ``"ansatz"`` or
                ``"random"``. Only used to word the error.

        Raises:
            ValueError: If the shape, length or values are invalid.
        """
        if (
            params.ndim == 1
            and len(params) == n_params
            and bool(np.all(np.isfinite(params)))
        ):
            return
        if source == "user":
            raise ValueError(
                f"initial_point must contain exactly {n_params} finite values. "
                "Numeric angles are fixed; mark adjustable arguments with parameterize()."
            )
        raise ValueError(
            f"The default starting point (source: {source}) is not {n_params} "
            "finite values. Pass initial_point explicitly."
        )

    @staticmethod
    def _parameter_count(circuit: Circuit) -> int:
        """Count explicitly declared optimizer values, including shared angles."""
        return count_parameters(circuit)

    def _count_parameters(self) -> int:
        """Count the number of logical parameters in the ansatz circuit."""
        return self.num_parameters

    def _get_n_qubits_from_hamiltonian(self, hamiltonian: Any) -> int:
        """Return the minimum register width required by Hamiltonian indices."""
        n_qubits = 0
        try:
            for term, _ in hamiltonian.get_hamiltonian_terms():
                for qubit_idx, _ in term:
                    n_qubits = max(n_qubits, qubit_idx + 1)
        except (AttributeError, TypeError) as exc:
            raise ValueError(
                "Invalid Hamiltonian structure. Provide a Hamiltonian with get_hamiltonian_terms() that returns qubit/operator terms."
            ) from exc
        return n_qubits

    @property
    def executor(self):
        """Get the job manager instance."""
        if self._executor is None:
            self._executor = JobManager()
        return self._executor

    def with_ansatz(self, ansatz):
        """Set ansatz and return self for method chaining."""
        self.ansatz = ansatz
        return self

    def with_optimizer(self, optimizer):
        """Set optimizer and return self for method chaining."""
        self.optimizer = optimizer.lower()
        return self

    def with_initial_point(self, point):
        """Set initial parameters and return self for method chaining."""
        self.initial_point = point
        return self

    def with_max_iterations(self, max_iter):
        """Set max iterations and return self for method chaining."""
        self.max_iterations = max_iter
        return self

    def with_backend_config(
        self, method: str = "statevector", device_name: str = "sim"
    ):
        """Set backend configuration and return self for method chaining."""
        self.method = method
        self.device_name = device_name
        return self

    def with_method(self, method: str):
        """Set simulation method and return self for method chaining."""
        self.method = method
        return self

    def with_device_name(self, device_name: str):
        """Set device name and return self for method chaining."""
        self.device_name = device_name
        return self

    def with_experiment_name(self, experiment_name: str):
        """Set experiment name and return self for method chaining."""
        self.experiment_name = experiment_name
        return self

    def with_reverse_bits(self, reverse_bits: bool):
        """Set reverse bits flag and return self for method chaining."""
        self.reverse_bits = reverse_bits
        return self

    def with_shots(self, shots):
        """Set number of shots and return self for method chaining."""
        self.shots = shots
        return self

    def with_verbose(self, verbose: bool):
        """Set verbose flag and return self for method chaining."""
        self.verbose = verbose
        return self

    def run(  # type: ignore[override]
        self,
        shots: int = 1024,
        experiment_name: str = "Default Experiment",
        need_statevector: bool | None = None,
        need_density_matrix: bool | None = None,
        device_name: str = "QpiAI-QSV-Local",
        reverse_bits: bool = False,
        estimator: Literal["auto", "sampled", "exact"] = "auto",
        **kwargs,
    ) -> VQEResult:
        """
        Execute VQE optimization by repeatedly evaluating a variational circuit
        on a backend determined by the high-level device_name.

        Args:
            hamiltonian: Problem Hamiltonian (required for VQE)
            shots: Number of measurement shots
            experiment_name: Name of the experiment (default: "Default Experiment")
            device_name: Target device name ('QpiAI-QSV-Simulator', 'QpiAI-QDM-Simulator', 'QpiAI-QTN-Simulator', 'QpiAI-Indus-1')
            reverse_bits: Reverse bit order in returned counts and bitstring.
                Energy evaluation always uses canonical qubit order.
            estimator: "sampled" uses counts; "exact" requires statevector support.
                "auto" preserves exact statevector simulation and otherwise samples.
            **kwargs: Additional parameters

        Returns:
            VQEResult: Optimization results including optimal energy and parameters
        """
        if "execution_kind" in kwargs or "result_transport" in kwargs:
            raise TypeError(
                "execution_kind and result_transport are not supported by this SDK"
            )
        requested_method = kwargs.pop("method", None)
        if estimator not in {"auto", "sampled", "exact"}:
            raise ValueError("estimator must be auto, sampled or exact")
        from qpiai_quantum.jobmanager.backend import get_device_info, RESULT_STATEVECTOR

        profile = get_device_info(device_name, kwargs.get("access_token"))
        exact = estimator == "exact" or (
            estimator == "auto"
            and (requested_method or profile.method) == "statevector"
            and (RESULT_STATEVECTOR in profile.supported_results)
            and (not profile.is_hardware)
        )
        if exact and (
            profile.is_hardware or RESULT_STATEVECTOR not in profile.supported_results
        ):
            raise ValueError(
                "Exact estimation requires a simulator with statevector support."
            )
        if requested_method not in {None, "qasm", profile.method}:
            raise ValueError(
                "method must match the device profile; select estimator='sampled' or 'exact' separately."
            )
        if need_statevector and RESULT_STATEVECTOR not in profile.supported_results:
            raise ValueError("Selected device cannot return a statevector.")
        if need_density_matrix and "density_matrix" not in profile.supported_results:
            raise ValueError("Selected device cannot return a density matrix.")
        if exact and need_statevector is False:
            raise ValueError(
                "Exact estimation requires need_statevector=True. Use estimator='sampled' for counts."
            )
        self._requested_outputs: dict[str, Any] = {
            "need_statevector": exact if need_statevector is None else need_statevector,
            "need_density_matrix": bool(need_density_matrix),
            **{key: kwargs.pop(key) for key in ("access_token",) if key in kwargs},
        }
        method = (
            requested_method
            if requested_method not in {None, "qasm"}
            else profile.method
        )
        if "hamiltonian" in kwargs:
            self.hamiltonian = kwargs["hamiltonian"]
        if self.hamiltonian is None:
            raise ValueError(
                "VQE requires a hamiltonian parameter (either in __init__ or run)"
            )
        self.shots = shots
        required_width = self._get_n_qubits_from_hamiltonian(self.hamiltonian)
        if required_width > self.num_qubits:
            raise ValueError(
                f"Hamiltonian requires {required_width} qubits, but the declared VQE register has {self.num_qubits}. Increase n_qubits and use a matching ansatz, or correct the Hamiltonian qubit indices."
            )
        ansatz = self._get_ansatz()
        if not isinstance(ansatz, Circuit):
            raise ValueError("Ansatz must return a Circuit object")
        if not hasattr(ansatz, "icr") or not ansatz.icr:
            raise ValueError("Ansatz circuit must have ICR representation")
        if not hasattr(ansatz.icr, "evolve"):
            raise ValueError("Ansatz circuit must have valid ICR evolution operations")
        n_params = self._parameter_count(ansatz)
        if self.initial_point is not None:
            params = np.array(self.initial_point, dtype=float)
            initial_point_source = "user"
        else:
            # Not stored on self: a later run with another ansatz must pick
            # its own default instead of reusing this one.
            params, initial_point_source = self._default_initial_point(ansatz, n_params)
        # Single check for every source, before the optimizer sees it.
        self._validate_initial_point(params, n_params, initial_point_source)
        start_point = params.copy()

        # Check if Hamiltonian has X/Y terms
        terms = self.hamiltonian.get_hamiltonian_terms()
        has_xy = any((any((op in ["X", "Y"] for _, op in ops)) for ops, _ in terms))
        identity_constant = sum((coeff for ops, coeff in terms if not ops))
        active_terms = [t for t in terms if t[0]]
        if has_xy and (not exact):
            grouped_terms = self._group_hamiltonian_terms(active_terms)
        else:
            grouped_terms = []

        def evaluate_sampled_energy(theta: np.ndarray) -> tuple[float, float | None]:
            """Evaluate fresh counts in canonical order, before display reversal."""
            if has_xy:
                total_energy = identity_constant
                total_variance = 0.0
                uncertainty_available = True
                for basis_dict, group_terms in grouped_terms:
                    circuit = self._build_circuit(ansatz, theta, measure=False)
                    for q, op in basis_dict.items():
                        if op == "X":
                            circuit.h(q)
                        elif op == "Y":
                            circuit.sdg(q)
                            circuit.h(q)
                    circuit.measure_all()
                    result = self._execute_circuit(
                        circuit,
                        method=method,
                        device_name=device_name,
                        shots=shots,
                        experiment_name=experiment_name,
                        reverse_bits=False,
                    )
                    counts = result.counts if result.counts else {}
                    if not counts:
                        raise RuntimeError(
                            "Sampled VQE execution returned no measurement counts."
                        )
                    group_energy, group_standard_error = (
                        self._compute_counts_energy_statistics(counts, group_terms)
                    )
                    total_energy += group_energy
                    if group_standard_error is None:
                        uncertainty_available = False
                    else:
                        total_variance += group_standard_error**2
                standard_error = (
                    float(np.sqrt(total_variance)) if uncertainty_available else None
                )
                return (total_energy, standard_error)
            circuit = self._build_circuit(ansatz, theta, measure=True)
            result = self._execute_circuit(
                circuit,
                method=method,
                device_name=device_name,
                shots=shots,
                experiment_name=experiment_name,
                reverse_bits=False,
            )
            counts = result.counts if result.counts else {}
            if not counts:
                raise RuntimeError(
                    "Sampled VQE execution returned no measurement counts."
                )
            return self._compute_counts_energy_statistics(counts, terms)

        def objective(theta: np.ndarray) -> float:
            """Compute energy for given parameters."""
            if exact:
                circuit = self._build_circuit(ansatz, theta, measure=False)
                result = self._execute_circuit(
                    circuit,
                    method=method,
                    device_name=device_name,
                    shots=shots,
                    experiment_name=experiment_name,
                    reverse_bits=False,
                )
                if not hasattr(result, "statevector") or result.statevector is None:
                    raise RuntimeError(
                        "Simulator did not return a statevector in statevector mode."
                    )
                return self._compute_statevector_expectation(result.statevector, terms)
            sampled_energy, _ = evaluate_sampled_energy(theta)
            return sampled_energy

        opt_result = self._optimize_parameters(
            objective=objective, initial_point=params, n_params=n_params, **kwargs
        )
        best_params, optimizer_energy, opt_info = opt_result
        actual_iterations = opt_info.get("nit", 0)
        actual_nfev = opt_info.get("nfev", 0)
        converged_early = (
            bool(opt_info.get("success", False))
            and actual_iterations is not None
            and (actual_iterations < self.max_iterations)
        )
        if not opt_info.get("success", False):
            if actual_iterations is not None:
                progress = f"{actual_iterations} iterations"
            else:
                progress = f"{actual_nfev} energy evaluations"
            settings = (
                "max_iterations or learning_rate"
                if str(self.optimizer).lower() in {"adam", "gradient_descent", "spsa"}
                else "max_iterations"
            )
            warnings.warn(
                f"VQE optimizer '{self.optimizer}' stopped after {progress} "
                "without converging; the energy may be far from the minimum. "
                f"Increase {settings}, or try another optimizer (for example "
                "'cobyla' for few parameters, 'spsa' for noisy sampled energies).",
                UserWarning,
                stacklevel=2,
            )

        if exact:
            optimal_energy = float(optimizer_energy)
            energy_standard_error = None
        else:
            optimal_energy, energy_standard_error = evaluate_sampled_energy(
                np.asarray(best_params, dtype=float)
            )
        if self.verbose:
            print("\n" + "=" * 70)
            print("VQE OPTIMIZATION COMPLETED")
            print("=" * 70)
            print(f"Actual Iterations:   {actual_iterations}")
            print(f"Max Iterations:      {self.max_iterations}")
            print(f"Circuit Evaluations: {actual_nfev}")
            print(f"Final Energy:        {optimal_energy:.6f}")
            if energy_standard_error is not None:
                print(f"Standard Error:      {energy_standard_error:.6f}")
            print(f"Success:             {opt_info.get('success', False)}")
            if converged_early:
                print(
                    f"\n Note: Optimizer converged early (stopped at iteration {actual_iterations})"
                )
            elif actual_iterations == self.max_iterations:
                print("\n Note: Optimizer reached max_iterations limit")
            print("=" * 70 + "\n")
        final_circuit = self._build_circuit(ansatz, best_params)
        final_result = self._execute_circuit(
            final_circuit,
            method=method,
            device_name=device_name,
            shots=shots,
            experiment_name=experiment_name,
            reverse_bits=reverse_bits,
        )
        final_counts = final_result.counts if final_result.counts else {}
        if final_counts:
            best_bitstring = max(final_counts.items(), key=lambda x: x[1])[0]
        else:
            best_bitstring = "0" * self.num_qubits
            warnings.warn(
                f"No measurement counts returned. Using default bitstring: {best_bitstring}",
                UserWarning,
                stacklevel=2,
            )
        return VQEResult(
            optimal_parameters=best_params.tolist(),
            optimal_energy=optimal_energy,
            energy_history=opt_info.get("history", []),
            param_history=[p.tolist() for p in opt_info.get("param_history", [])],
            bitstring=best_bitstring,
            counts=final_counts,
            metadata={
                "success": opt_info.get("success", False),
                "actual_iterations": actual_iterations,
                "max_iterations_limit": self.max_iterations,
                "circuit_evaluations": actual_nfev,
                "message": opt_info.get("message", ""),
                "method": method,
                "estimator": "exact" if exact else "sampled",
                "device_name": device_name,
                "experiment_name": experiment_name,
                "reverse_bits": reverse_bits,
                "shots": shots,
                "n_parameters": n_params,
                "initial_point": start_point.tolist(),
                "initial_point_source": initial_point_source,
                "optimizer": self.optimizer,
                "converged_early": converged_early,
                **({"optimizer_energy": float(optimizer_energy)} if not exact else {}),
            },
            energy_standard_error=energy_standard_error,
        )

    def to_dict(self, result: "VQEResult") -> dict[str, Any]:
        """
        Convert VQEResult to dictionary format for backward compatibility.

        Args:
            result: VQEResult object to convert

        Returns:
            Dictionary containing VQE results
        """
        return {
            "optimal_parameters": result.optimal_parameters,
            "optimal_energy": result.optimal_energy,
            "energy_standard_error": result.energy_standard_error,
            "energy_history": result.energy_history,
            "param_history": result.param_history,
            "bitstring": result.bitstring,
            "counts": result.counts,
            "metadata": result.metadata,
        }
