# Changelog

All notable changes to the `qpiai-quantum` package are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/). While the
version is below 1.0, a minor release (0.x → 0.y) may contain breaking changes;
they are always listed under **Breaking**.

## [Unreleased]

### Breaking

- **`result.statevector` is a flat complex NumPy array** of length `2**n`, for
  local and cloud runs alike. Cloud results were column-shaped lists
  (`[[a0], [a1], ...]`) and local results flat lists. Replace `sv[i][0]` with
  `sv[i]`, compare with `np.allclose` instead of `==`, and call `.tolist()`
  where a list is needed, such as before `json.dumps`. `to_json()` writes the
  statevector as a flat list.
- **`result.density_matrix` is a square complex NumPy array**, for local and
  cloud runs alike; it was a list of lists. Index it as `rho[i, j]` (or
  `rho[i][j]`), compare with `np.allclose`, and call `.tolist()` where a list
  is needed, such as before `json.dumps`. `to_json()` output is unchanged.

### Added

- `StatevectorSimulator.PARALLEL_MIN_QUBITS` (default 14) and
  `StatevectorSimulator.MAX_THREADS` (default `None`, no limit) control
  multi-threaded gate kernels.
- `Circuit.draw(filename=None, fold=16, ...)` draws the circuit with matplotlib
  and returns one figure; long circuits wrap onto further rows of it. In a
  notebook the figure is displayed once; in a script it can be saved or
  shown on demand.
- `qpiai_quantum.quantum_info.expectation_value(state, hamiltonian)` computes
  the exact energy of a Pauli-sum Hamiltonian for a statevector or density
  matrix, with qubit 0 as the least significant bit.
  `Statevector.expectation_value()` and `DensityMatrix.expectation_value()`
  do the same.

### Changed

- `VQESolver` runs Adam with `learning_rate=0.01` unless `run()` is given
  `learning_rate`. At 0.001, each angle could move only about 0.1 rad in the
  default 100 iterations.
- `Circuit.show()` is deprecated in favour of `Circuit.draw()`; it still
  displays the drawing and now returns the figure.
- Circuit drawings use a fixed scale, so gates have the same size whatever the
  number of qubits.
- `uccsd_ansatz` and the matter HVA builders create their rotations with
  `circuit.rz()`, so the gates are named `RZ` like other rotations.

### Fixed

- `VQESolver` starts a UCCSD ansatz at the Hartree-Fock state (all-zero
  amplitudes) instead of random angles. The chosen start is reported in
  `result.metadata["initial_point"]` and `["initial_point_source"]`, and an
  automatic start is no longer stored on the solver for later runs.
- Adam, gradient descent, Adagrad and SPSA report `success=False` when they
  stop at `maxiter` without meeting their convergence tolerance; previously
  `success` was always true.
- `VQESolver` warns when its optimizer stops without converging.
- The local simulator runs circuits below 14 qubits on a single thread; on a
  busy machine, small circuits no longer wait on every thread for each gate.
  Multi-threaded kernels are used from `PARALLEL_MIN_QUBITS` upwards, never
  with more threads than Numba's own count.
- The local simulator no longer reports deep pure circuits as mixed because of
  floating-point drift; a single branch is always pure.
- Gate boxes are sized from the rendered label, so parameter labels no longer
  run over the box edges.
- The classical register is drawn only when the circuit measures into it.

### Security

- tornado updated to 6.6.1 and filelock to 4.3.0.

## [0.8.0] - 2026-11-05

### Breaking

- **Python 3.11 or newer is required.** Python 3.10 is no longer supported.
- **Device selection uses `device_name=`.** The `Backend` enum and `backend=`
  arguments are removed. An explicit execution method must match the selected
  device.
- **VQE energy estimation is chosen with `estimator=`** (`"auto"`, `"sampled"`
  or `"exact"`). Device selection and energy estimation are separate choices.
- **Numeric angles in custom QAOA/VQE circuits are fixed unless marked with
  `parameterize()`.** Built-in ansatz builders mark their adjustable angles
  automatically:

  ```python
  from qpiai_quantum import Circuit
  from qpiai_quantum.algorithms.opt import parameterize

  circuit = Circuit(2)
  circuit.ry(0, 0.0)
  parameterize(circuit, parameter_index=0)
  ```

- **`custom_ansatz` is removed.** It was never implemented; pass a `Circuit` or
  use a supported ansatz builder.
- **Binary job results require a `qpiai_binary_artifacts` version 1
  manifest.** Legacy single-array binary results are no longer supported. JSON
  result handling is unchanged.

### Added

- Composable QAOA with initial-state and mixer components, warm starts, CVaR
  aggregation, seeded multi-start and execution budgets. Objective execution
  budgets do not include final sampling or provider retries.
- Explicit variational parameter binding shared by QAOA and VQE, including
  shared angles, scales, offsets and multi-angle gates.
- Device discovery and capability-based validation through `list_devices()`
  and `DeviceRegistry`.
- `login()` can resolve an existing or environment-provided API key.
- `GateMatrices.RY` and `RZ` work through either the class or an instance.

### Changed

- Shared decoding across job retrieval and execution, including nested counts,
  statevectors, density matrices, timing and metadata.
- Existing per-API device and timeout defaults are retained.

### Security

- Dependencies updated to patched releases.

## [0.7.5] - 2026-10-13

### Fixed

- VQE keeps the declared qubit count when a Hamiltonian acts on only part of
  the register, for built-in and custom ansatze and across repeated solver
  runs. For example, a three-qubit solver evaluating `Z0` keeps all three
  qubits.
- A constant Hamiltonian is supported without building a zero-qubit circuit;
  `2.5 I` evaluates to 2.5 on the declared register.
- A Hamiltonian that exceeds the declared register, or a custom ansatz with a
  mismatched width, is rejected with an actionable error.

## [0.7.4] - 2026-10-12

### Added

- Canonical quantum amplitude estimation (QAE) built on phase estimation.
- `device_name` parameter on algorithms, defaulting to `QpiAI-QSV-Local`.
- Centralized authentication and job credit estimation.
- QRNG device selection.

### Fixed

- QAE controlled-power ordering, and custom `is_good_state` predicates.
- Controlled Grover operator phase.
- VQE parameter binding, molecular energy evaluation, result flags and count
  ordering.
- Gate semantics now agree between simulation and QASM export.
- Cloud result artifacts are decoded and validated, including binary pointers.
- Local execution validation and rejection of missing simulator state.
- `relative_entropy_coherence` calculation.

### Security

- Dependencies (cryptography, pip, tornado) updated to patched releases.

## [0.7.1] - WITHDRAWN

Published from the wrong build and removed from PyPI. Use 0.7.4 or later.

## [0.3.0] and earlier

See the git history.
