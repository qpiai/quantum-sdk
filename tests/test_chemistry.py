import os
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pytest
from qpiai_quantum.applications.chemistry import (
    FermionOperator,
    jordan_wigner,
    bravyi_kitaev,
    MolecularDriver,
    uccsd_ansatz,
)
from qpiai_quantum.applications.chemistry.drivers import (
    MolecularProperties,
    _fold_core,
    _spin_orbital_integrals,
)
from qpiai_quantum.algorithms.opt.solvers.vqe import VQESolver, VQEResult
from qpiai_quantum.algorithms.opt.parameters import bind_parameters
from qpiai_quantum.simulator.statevector import StatevectorSimulator


@pytest.mark.parametrize(
    "configuration",
    [
        {"geometry": "H 0 0 0; H 0 0 1.0"},
        {"geometry": "H2", "basis": "6-31g"},
        {"geometry": "H2", "charge": 1},
        {"geometry": "H2", "multiplicity": 3},
        {"geometry": "Li 0 0 0; H 0 0 2.0"},
    ],
)
def test_fallback_requires_exact_molecular_configuration(configuration):
    with patch.dict(sys.modules, {"pyscf": None}):
        with pytest.raises(ImportError, match="no exact precomputed"):
            MolecularDriver(**configuration).run()


@pytest.mark.parametrize(
    "geometry, arguments",
    [("H2", {}), ("LiH", {"active_electrons": 2, "active_orbitals": 2})],
)
def test_fallback_hamiltonian_is_hermitian(geometry, arguments):
    # The precomputed LiH covers only its 2-electron, 2-orbital active space.
    with patch.dict(sys.modules, {"pyscf": None}):
        properties = MolecularDriver(geometry=geometry, **arguments).run()
    terms = jordan_wigner(properties.get_fermionic_hamiltonian())
    matrix = _qubit_hamiltonian_matrix(terms, properties.n_orbitals)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12)


def _qubit_hamiltonian_matrix(
    terms: list[tuple[list[tuple[int, str]], float]], n_qubits: int
) -> np.ndarray:
    """Build a dense matrix from little-endian SDK Pauli terms."""
    paulis = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.diag([1, -1]).astype(complex),
    }
    matrix = np.zeros((2**n_qubits, 2**n_qubits), dtype=complex)
    for operators, coefficient in terms:
        operator_by_qubit = dict(operators)
        term_matrix = np.array([[1.0]], dtype=complex)
        for qubit in reversed(range(n_qubits)):
            term_matrix = np.kron(
                term_matrix, paulis[operator_by_qubit.get(qubit, "I")]
            )
        matrix += coefficient * term_matrix
    return matrix


class TestChemistryModule(unittest.TestCase):
    def test_fermion_operator_creation(self):
        op = FermionOperator({((0, 1), (0, 0)): 1.5})
        self.assertEqual(len(op.terms), 1)
        self.assertIn(((0, 1), (0, 0)), op.terms)
        self.assertEqual(op.terms[((0, 1), (0, 0))], 1.5)

    def test_fermion_operator_arithmetic(self):
        # H = 1.5 * a0^dagger + 0.5 * a1
        op1 = FermionOperator({((0, 1),): 1.5})
        op2 = FermionOperator({((1, 0),): 0.5})

        # Addition
        op_sum = op1 + op2
        self.assertIn(((0, 1),), op_sum.terms)
        self.assertIn(((1, 0),), op_sum.terms)
        self.assertAlmostEqual(op_sum.terms[((0, 1),)], 1.5)
        self.assertAlmostEqual(op_sum.terms[((1, 0),)], 0.5)

        # Multiplication: (1.5 * a0^dagger) * (0.5 * a1) = 0.75 * a0^dagger a1
        op_mul = op1 * op2
        self.assertIn(((0, 1), (1, 0)), op_mul.terms)
        self.assertAlmostEqual(op_mul.terms[((0, 1), (1, 0))], 0.75)

    def test_jordan_wigner_mapping(self):
        # Number operator n_0 = a0^dagger a0 -> 0.5 * (I - Z0)
        op = FermionOperator({((0, 1), (0, 0)): 1.0})
        pauli_terms = jordan_wigner(op)

        # We expect: 0.5 * I - 0.5 * Z0
        terms_dict = {tuple(p): val for p, val in pauli_terms}
        self.assertIn((), terms_dict)
        self.assertAlmostEqual(terms_dict[()], 0.5)
        self.assertIn(((0, "Z"),), terms_dict)
        self.assertAlmostEqual(terms_dict[((0, "Z"),)], -0.5)

    def test_bravyi_kitaev_mapping(self):
        # Test number operator n_0 under Bravyi-Kitaev (which is also 0.5 * I - 0.5 * Z0)
        op = FermionOperator({((0, 1), (0, 0)): 1.0})
        pauli_terms = bravyi_kitaev(op, n_qubits=2)

        terms_dict = {tuple(p): val for p, val in pauli_terms}
        self.assertIn((), terms_dict)
        self.assertAlmostEqual(terms_dict[()], 0.5)
        self.assertIn(((0, "Z"),), terms_dict)
        self.assertAlmostEqual(terms_dict[((0, "Z"),)], -0.5)

    def test_molecular_driver_fallback(self):
        # Force the notebook's exact H2 configuration through the offline fallback.
        driver = MolecularDriver(
            geometry="H 0.0 0.0 0.0; H 0.0 0.0 0.735",
            basis="sto-3g",
        )
        with patch.dict(sys.modules, {"pyscf": None}):
            properties = driver.run()

        self.assertEqual(properties.n_electrons, 2)
        self.assertEqual(properties.n_orbitals, 4)
        self.assertAlmostEqual(properties.nuclear_repulsion_energy, 0.71996899)
        self.assertAlmostEqual(properties.hf_energy, -1.11699900)
        self.assertEqual(properties.hf_state, [1, 1, 0, 0])

        # Test core Hamiltonian integrals shape
        self.assertEqual(properties.one_body_integrals.shape, (4, 4))
        self.assertEqual(properties.two_body_integrals.shape, (4, 4, 4, 4))

    def test_molecular_driver_rejects_unsupported_fallback(self):
        with patch.dict(sys.modules, {"pyscf": None}):
            with self.assertRaisesRegex(
                ImportError, "no exact precomputed chemistry dataset"
            ):
                MolecularDriver(
                    geometry="He 0 0 0",
                    basis="sto-3g",
                ).run()

    def test_molecular_driver_fallback_lih_needs_its_active_space(self):
        # The offline LiH data covers only 2 electrons in 2 orbitals above the
        # frozen Li 1s; the default request means all 6 orbitals.
        with patch.dict(sys.modules, {"pyscf": None}):
            with self.assertRaisesRegex(
                ImportError, "active_electrons=2 and active_orbitals=2"
            ):
                MolecularDriver(geometry="LiH").run()
            with self.assertRaisesRegex(ImportError, "5 orbitals with 1 frozen"):
                MolecularDriver(geometry="LiH", active_electrons=2).run()
            properties = MolecularDriver(
                geometry="Li 0 0 0; H 0 0 1.596",
                active_electrons=2,
                active_orbitals=2,
            ).run()
            single_orbital = MolecularDriver(
                geometry="LiH", active_electrons=2, active_orbitals=1
            ).run()

        self.assertEqual(properties.n_electrons, 2)
        self.assertEqual(properties.n_orbitals, 4)
        self.assertEqual(properties.hf_state, [1, 1, 0, 0])
        self.assertAlmostEqual(properties.nuclear_repulsion_energy, 0.99469, places=5)
        self.assertAlmostEqual(
            properties.nuclear_repulsion_energy + properties.core_energy,
            -6.80318181,
        )

        terms = jordan_wigner(properties.get_fermionic_hamiltonian())
        matrix = _qubit_hamiltonian_matrix(terms, properties.n_orbitals)
        self.assertAlmostEqual(matrix[3, 3].real, properties.hf_energy, places=7)
        two_electron_basis = [index for index in range(16) if index.bit_count() == 2]
        lowest = np.linalg.eigvalsh(
            matrix[np.ix_(two_electron_basis, two_electron_basis)]
        )[0]
        # PySCF CASCI for the same active space; the full-space FCI energy is
        # -7.88238699, so a lower value would be unphysical.
        self.assertAlmostEqual(lowest, -7.86225484, places=7)

        # One active orbital holding both electrons is the Hartree-Fock
        # determinant itself.
        self.assertEqual(single_orbital.n_orbitals, 2)
        terms = jordan_wigner(single_orbital.get_fermionic_hamiltonian())
        matrix = _qubit_hamiltonian_matrix(terms, single_orbital.n_orbitals)
        self.assertAlmostEqual(matrix[3, 3].real, properties.hf_energy, places=7)

    def test_molecular_driver_fallback_h2_active_space_arguments(self):
        with patch.dict(sys.modules, {"pyscf": None}):
            full = MolecularDriver(geometry="H2").run()
            same = MolecularDriver(
                geometry="H2", active_electrons=2, active_orbitals=2
            ).run()
            all_electrons = MolecularDriver(geometry="H2", active_electrons=2).run()

        for properties in (same, all_electrons):
            np.testing.assert_allclose(
                properties.one_body_integrals, full.one_body_integrals
            )
            np.testing.assert_allclose(
                properties.two_body_integrals, full.two_body_integrals
            )
            self.assertEqual(properties.core_energy, 0.0)

    def test_molecular_driver_rejects_impossible_active_spaces(self):
        cases = [
            ({"active_electrons": 1}, "odd number"),
            ({"active_electrons": 3}, "between 1 and the molecule's 2 electrons"),
            ({"active_orbitals": 3}, "between 1 and the 2 orbitals"),
            ({"active_electrons": 2, "active_orbitals": 0}, "between 1 and the 2"),
        ]
        with patch.dict(sys.modules, {"pyscf": None}):
            for arguments, message in cases:
                with self.subTest(arguments=arguments):
                    with self.assertRaisesRegex(ValueError, message):
                        MolecularDriver(geometry="H2", **arguments).run()
            with self.assertRaisesRegex(ValueError, "too few"):
                MolecularDriver(
                    geometry="LiH", active_electrons=4, active_orbitals=1
                ).run()

    def test_folded_core_reproduces_full_hamiltonian(self):
        # With the core spin-orbitals filled and dropped orbitals empty, the
        # full Hamiltonian and the folded active-space Hamiltonian must agree
        # on every active-space state, for any valid integrals.
        rng = np.random.default_rng(11)
        n = 4
        h1 = rng.normal(size=(n, n))
        h1 = (h1 + h1.T) / 2
        eri = rng.normal(size=(n, n, n, n))
        eri = (
            sum(
                eri.transpose(order)
                for order in [
                    (0, 1, 2, 3),
                    (1, 0, 2, 3),
                    (0, 1, 3, 2),
                    (1, 0, 3, 2),
                    (2, 3, 0, 1),
                    (3, 2, 0, 1),
                    (2, 3, 1, 0),
                    (3, 2, 1, 0),
                ]
            )
            / 8
        )

        def hamiltonian_matrix(
            h1_spatial: np.ndarray, eri_spatial: np.ndarray, constant: float
        ) -> np.ndarray:
            one_body, two_body = _spin_orbital_integrals(h1_spatial, eri_spatial)
            n_spin = one_body.shape[0]
            properties = MolecularProperties(
                n_electrons=0,
                n_orbitals=n_spin,
                nuclear_repulsion_energy=0.5,
                hf_energy=0.0,
                hf_state=[0] * n_spin,
                one_body_integrals=one_body,
                two_body_integrals=two_body,
                core_energy=constant,
            )
            terms = jordan_wigner(properties.get_fermionic_hamiltonian())
            return _qubit_hamiltonian_matrix(terms, n_spin)

        full = hamiltonian_matrix(h1, eri, 0.0)
        for core, active in [([0], [1, 2, 3]), ([0], [1, 2]), ([0, 1], [2])]:
            with self.subTest(core=core, active=active):
                core_energy, h1_active, eri_active = _fold_core(h1, eri, core, active)
                reduced = hamiltonian_matrix(h1_active, eri_active, core_energy)
                core_bits = sum(3 << (2 * orbital) for orbital in core)
                embed = [
                    core_bits
                    | sum(
                        ((index >> (2 * k + spin)) & 1) << (2 * orbital + spin)
                        for k, orbital in enumerate(active)
                        for spin in range(2)
                    )
                    for index in range(2 ** (2 * len(active)))
                ]
                np.testing.assert_allclose(
                    reduced, full[np.ix_(embed, embed)], atol=1e-10
                )

    @pytest.mark.skipif(
        __import__("importlib").util.find_spec("pyscf") is None,
        reason="PySCF is not installed",
    )
    def test_pyscf_active_space_matches_casci(self):
        from pyscf import gto, mcscf, scf

        cases = [
            ("Li 0 0 0; H 0 0 1.596", {"active_electrons": 2, "active_orbitals": 3}),
            # Li 1s frozen, every higher orbital kept.
            ("Li 0 0 0; H 0 0 1.596", {"active_electrons": 2}),
            ("Li 0 0 0; H 0 0 1.596", {"active_electrons": 2, "active_orbitals": 2}),
            # Na 1s frozen, 6 orbitals kept above it.
            ("Na 0 0 0; H 0 0 1.887", {"active_electrons": 10, "active_orbitals": 6}),
            (
                "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
                {"active_electrons": 4, "active_orbitals": 4},
            ),
        ]
        for geometry, arguments in cases:
            with self.subTest(geometry=geometry, arguments=arguments):
                properties = MolecularDriver(geometry=geometry, **arguments).run()
                mol = gto.M(atom=geometry, basis="sto-3g", verbose=0)
                mf = scf.RHF(mol).run()
                n_active = properties.n_orbitals // 2
                casci = mcscf.CASCI(mf, n_active, properties.n_electrons)
                h1_eff, core_constant = casci.get_h1eff()
                # Separate SCF runs may rotate degenerate orbitals, so compare
                # the rotation-invariant spectrum of the one-body matrix.
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(properties.one_body_integrals[::2, ::2]),
                    np.linalg.eigvalsh(h1_eff),
                    atol=1e-8,
                )
                self.assertAlmostEqual(
                    properties.nuclear_repulsion_energy + properties.core_energy,
                    core_constant,
                    places=8,
                )

                if properties.n_orbitals > 12:
                    continue
                terms = jordan_wigner(properties.get_fermionic_hamiltonian())
                matrix = _qubit_hamiltonian_matrix(terms, properties.n_orbitals)
                basis = [
                    index
                    for index in range(2**properties.n_orbitals)
                    if index.bit_count() == properties.n_electrons
                ]
                lowest = np.linalg.eigvalsh(matrix[np.ix_(basis, basis)])[0]
                self.assertAlmostEqual(lowest, casci.kernel()[0], places=7)

    def test_h2_hamiltonian_matches_same_basis_fci_reference(self):
        properties = MolecularDriver(geometry="H2", basis="sto-3g").run()
        terms = jordan_wigner(properties.get_fermionic_hamiltonian())
        matrix = _qubit_hamiltonian_matrix(terms, properties.n_orbitals)

        two_electron_basis = [
            index
            for index in range(2**properties.n_orbitals)
            if index.bit_count() == properties.n_electrons
        ]
        fci_energy = np.linalg.eigvalsh(
            matrix[np.ix_(two_electron_basis, two_electron_basis)]
        )[0]

        self.assertAlmostEqual(matrix[3, 3].real, properties.hf_energy, places=8)
        self.assertAlmostEqual(matrix[3, 12].real, 0.18093120, places=8)
        self.assertAlmostEqual(fci_energy, -1.137306039, places=8)

    def test_uccsd_ansatz_compilation(self):
        # Generate UCCSD ansatz for H2 (4 orbitals, 2 electrons)
        ansatz = uccsd_ansatz(n_qubits=4, n_electrons=2, mapping="jordan_wigner")
        self.assertEqual(ansatz.num_qubits, 4)

        # Check that it has parametric gates
        vqe = VQESolver(n_qubits=4, ansatz=lambda n: ansatz)
        n_params = vqe.num_parameters
        self.assertEqual(n_params, 3)

        # Zero amplitudes are the suggested VQE start: they leave the
        # Hartree-Fock state |0011> (qubits 0 and 1 occupied, qubit 0 = LSB).
        suggestion = ansatz.icr.metadata["vqe"]["suggested_initial_point"]
        self.assertEqual(suggestion, [0.0] * 3)
        start = bind_parameters(ansatz, suggestion)
        state = StatevectorSimulator().run(start, shots=1, seed=7).statevector
        self.assertAlmostEqual(abs(state[0b0011]), 1.0, places=9)

    @pytest.mark.skipif(
        os.environ.get("RUN_ALGO_CORRECTNESS") != "1" or not bool(os.getenv("API_KEY")),
        reason="Set RUN_ALGO_CORRECTNESS=1 and API_KEY to run authenticated local VQE integration.",
    )
    @pytest.mark.usefixtures("authenticated_sdk_user")
    def test_uccsd_statevector_optimization_respects_variational_bounds(self):
        """Verify variational bounds through the authenticated public VQE path."""
        properties = MolecularDriver(geometry="H2", basis="sto-3g").run()
        qubit_ham_terms = jordan_wigner(properties.get_fermionic_hamiltonian())

        class ChemistryHamiltonian:
            def get_hamiltonian_terms(
                self,
            ) -> list[tuple[list[tuple[int, str]], float]]:
                return qubit_ham_terms

        ansatz = uccsd_ansatz(n_qubits=4, n_electrons=2, mapping="jordan_wigner")
        vqe = VQESolver(
            n_qubits=4,
            ansatz=lambda n: ansatz,
            optimizer="cobyla",
            max_iterations=40,
            initial_point=np.zeros(3),
            verbose=False,
        )
        result = vqe.run(
            hamiltonian=ChemistryHamiltonian(),
            device_name="QpiAI-QSV-Local",
        )

        matrix = _qubit_hamiltonian_matrix(qubit_ham_terms, properties.n_orbitals)
        two_electron_basis = [
            index
            for index in range(2**properties.n_orbitals)
            if index.bit_count() == properties.n_electrons
        ]
        fci_energy = np.linalg.eigvalsh(
            matrix[np.ix_(two_electron_basis, two_electron_basis)]
        )[0]

        self.assertIsInstance(result, VQEResult)
        self.assertEqual(result.metadata["method"], "statevector")
        self.assertGreaterEqual(result.optimal_energy, fci_energy - 1e-10)
        self.assertLessEqual(result.optimal_energy, properties.hf_energy + 1e-10)


if __name__ == "__main__":
    unittest.main()
