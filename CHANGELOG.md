# Changelog

All notable changes to the `qpiai-quantum` package are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/). While the
version is below 1.0, a minor release (0.x → 0.y) may contain breaking changes;
they are always listed under **Breaking**.

## [Unreleased]

### Fixed

- `bind_parameters` keeps the circuit's registers, so
  `Circuit.run(parameters=...)` and `Circuit.to_qasm(parameters=...)` keep its
  classical-bit count. The bound copy always had one classical bit per qubit,
  so binding `Circuit(1, 2)` with a measurement into bit 1 raised
  `CircuitError`, and `Circuit(3, 1)` gave 3-bit counts. `inplace=True` was
  not affected.

## [0.9.0] - 2026-12-17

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
- **Circuits with unbound adjustable angles are refused** by `to_qasm()`,
  `QASM2.generate`, `Circuit.run()` on every device and
  `StatevectorSimulator.run()`, with a `ValueError` that gives the number of
  missing values. Templates such as `uccsd_ansatz` were exported or run with
  their placeholder angles (`rz(0.0)`). Pass `parameters=[...]` or call
  `bind_parameters(circuit, values)` first; circuits with only fixed angles
  are unaffected.
- **`standard_qaoa_ansatz(parameters=...)` and `QAOASolver.build_circuit(...)`
  with values return ready circuits**, so `count_parameters` on them is 0.
  Without values they return the template, with `2 * layers` parameters.
  `parameter_shift(values, circuit, ...)` takes the template and binds it
  before shifting; given a ready circuit, it raises and says to pass the
  template.
- **Adjustable angles are `Parameter` formulas written into the gate**, such
  as `circuit.rx(0, 2 * theta + 0.5)`, instead of a placeholder number plus a
  separate mark. The formula is the only record of the angle, so the two can
  no longer disagree. What changes for existing code:
  - A template's `operation.params` holds `ParameterExpression` objects for
    its adjustable angles, not placeholder zeros. Bound circuits still hold
    plain floats.
  - `to_json()` writes such an angle as
    `{"terms": {"θ[0]": 2.0}, "constant": 0.5}` and adds a top-level
    `"parameters"` list (the value order); it no longer writes
    `parameter_index`, `parameter_scale` or `parameter_bindings`. Bound
    circuits serialize as before.
  - A QAOA mixer factory is called with the parameter `β[layer]` when the
    template is built, and with the number otherwise. A factory that applies
    functions such as `math.sin` to beta can build only ready circuits: the
    template raises `ValueError`, and `QAOASolver` still runs it, with finite
    differences. Mixers marked with `parameterize()` keep working.
  - Standard QAOA templates declare their order `[γ[0], β[0], γ[1], ...]` on
    the circuit.
  - Two different parameters with the same name in one circuit raise
    `ValueError`.
- **`MolecularDriver("lih").run()` without PySCF raises `ImportError`**
  instead of returning a 4-qubit model. The precomputed LiH covers only 2
  electrons in 2 orbitals above the frozen Li 1s, while the same call with
  PySCF gives all 12 qubits, so results differed by machine. Pass
  `active_electrons=2, active_orbitals=2` to use the precomputed data; with
  PySCF that request gives the same 4-qubit model.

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
- Symbolic circuit parameters: `Parameter`, `ParameterVector` and
  `ParameterExpression` (exported from `qpiai_quantum` and
  `qpiai_quantum.circuit`). Gate methods accept linear formulas of them
  (`+`, `-`, and `*` or `/` by numbers). `Circuit.parameters` and
  `circuit_parameters(circuit)` list them in value order: first appearance,
  with a vector taking `name[0]` up to its highest used element. Drawings
  label such gates with the formula.
- `Circuit.to_qasm(parameters=...)` and `Circuit.run(parameters=...)` bind a
  template's adjustable angles before exporting or running it; the algorithm
  `to_qasm()` accepts `parameters` too. They, and `bind_parameters`, also take
  a `{parameter or name: value}` mapping, which may bind only some parameters
  and returns a smaller template. `bind_parameters` and `count_parameters`
  are exported from `qpiai_quantum.algorithms.opt`, and bound circuits keep
  the template's name.
- `bind_parameters(circuit, values, inplace=True)` fills the angles into
  `circuit` itself instead of a copy, for a circuit no other code still needs
  as a template. The default still copies.
- QAOA's `parameter_shift` gradient (and `gradient_method="auto"`) works with
  custom mixers whose template builds from RX, RY, RZ, RXX, RYY or RZZ gates,
  not only the built-in ones, and with formulas that use several parameters.
- **Active space in `MolecularDriver`.** `active_electrons` and
  `active_orbitals` keep only the orbitals near the Fermi level: the
  electrons not active fill the lowest orbitals as a frozen core, and higher
  orbitals beyond `active_orbitals` are dropped. Frozen electrons enter the
  Hamiltonian as the new `MolecularProperties.core_energy` and a fixed
  one-body potential. To freeze inner shells, pass
  `active_electrons = n_electrons - 2 * n_core_orbitals`. LiH in STO-3G goes
  from 12 qubits (UCCSD: 92 parameters, 15,108 gates) to 10 with Li 1s frozen,
  `active_electrons=2` (24, 3,154), or 4 with 2 electrons in 2 orbitals
  (3, 198).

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
- The built-in ansatz builders (hardware-efficient, two-local, standard VQE,
  standard QAOA, UCCSD, matter HVA) write their angles as `Parameter`
  formulas. Values, order and counts are unchanged.

### Deprecated

- **`parameterize()`** and the **`CircuitOperation.parameter_index`,
  `parameter_scale` and `parameter_bindings`** fields (constructor arguments
  and attributes); they
  will be removed together in 0.11.0. They show a `DeprecationWarning` and
  still work: they write the formula `scale * θ[index] + offset` into the
  gate, and reading a field works it out from the formula. Write the formula
  directly: `theta = ParameterVector("θ", n)`, then
  `circuit.rz(0, 2 * theta[0])` instead of `circuit.rz(0, 0.0)` followed by
  `parameterize(circuit, 0, scale=2)`.
- **`metadata["qaoa"]["parameter_count"]`** on standard QAOA templates; it
  will be removed in 0.11.0, together with the index-based marks. It is still
  set, but a metadata entry cannot warn when read. Use
  `count_parameters(template)` instead.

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
- QAOA's `parameter_shift` gradient reads every adjustable angle; it ignored
  angles marked with `parameterize()`, which would have given a zero gradient
  for them. A formula inside a controlled gate or a composite body is now
  refused instead of being skipped.
- **The precomputed LiH was missing 8 of its 16 two-electron integrals**
  (the `(00|01)` and `(01|11)` families), so its lowest energy was -7.8868
  Hartree, below the exact full-space value of -7.8824. With them restored it
  is -7.86225, matching PySCF for the same active space.
- **The precomputed LiH reported `nuclear_repulsion_energy = -6.80`**, the
  sum of nuclear repulsion and frozen core energy. It now reports the nuclear
  repulsion (0.995 Hartree) and puts -7.798 Hartree in `core_energy`; the
  Hamiltonian is unchanged.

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
