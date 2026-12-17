from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from .mappers import FermionOperator

_BOHR_IN_ANGSTROM = 0.52917721092


@dataclass
class MolecularProperties:
    """
    Data structure containing computed physical properties of a molecule.

    When an active space or frozen core is used, ``n_electrons``,
    ``n_orbitals``, ``hf_state`` and the integrals describe the active space
    only, and ``core_energy`` holds the energy of the frozen core electrons.
    """

    n_electrons: int
    n_orbitals: int  # Number of spin-orbitals (qubits)
    nuclear_repulsion_energy: float
    hf_energy: float
    hf_state: list[int]
    one_body_integrals: (
        np.ndarray
    )  # Spin-orbital core integrals (n_orbitals x n_orbitals)
    two_body_integrals: np.ndarray  # Spin-orbital Coulomb integrals (n_orbitals x n_orbitals x n_orbitals x n_orbitals)
    core_energy: float = 0.0  # Energy of frozen core electrons; 0.0 when none

    def get_fermionic_hamiltonian(self) -> FermionOperator:
        """
        Construct the electronic Hamiltonian as a FermionOperator.

        H = E_nuc + E_core + sum_{pq} h_{pq} a_p^dagger a_q
            + 0.5 * sum_{pqrs} h_{pqrs} a_p^dagger a_q^dagger a_s a_r
        """
        h_ferm = FermionOperator({(): self.nuclear_repulsion_energy + self.core_energy})

        # One-body terms
        for p in range(self.n_orbitals):
            for q in range(self.n_orbitals):
                val = self.one_body_integrals[p, q]
                if abs(val) > 1e-12:
                    h_ferm += val * FermionOperator({((p, 1), (q, 0)): 1.0})

        # Two-body terms (physicist's notation: a_p^dagger a_q^dagger a_s a_r)
        for p in range(self.n_orbitals):
            for q in range(self.n_orbitals):
                for r in range(self.n_orbitals):
                    for s in range(self.n_orbitals):
                        val = self.two_body_integrals[p, q, r, s]
                        if abs(val) > 1e-12:
                            term = ((p, 1), (q, 1), (s, 0), (r, 0))
                            h_ferm += 0.5 * val * FermionOperator({term: 1.0})

        return h_ferm


def _spin_orbital_integrals(
    h1_spatial: np.ndarray, eri_spatial: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Expand spatial integrals into interleaved spin-orbital integrals.

    Spin-orbital ``2p`` is orbital ``p`` with spin up and ``2p + 1`` with spin
    down. ``eri_spatial`` uses chemist's notation ``(pq|rs)``; the result uses
    physicist's notation ``<pq|rs> = (pr|qs)``.
    """
    n = h1_spatial.shape[0]
    h1 = np.kron(h1_spatial, np.eye(2))
    physicist = eri_spatial.transpose(0, 2, 1, 3)
    h2 = np.zeros((n, 2, n, 2, n, 2, n, 2))
    for first_spin in range(2):
        for second_spin in range(2):
            h2[:, first_spin, :, second_spin, :, first_spin, :, second_spin] = physicist
    return h1, h2.reshape(2 * n, 2 * n, 2 * n, 2 * n)


def _fold_core(
    h1_spatial: np.ndarray,
    eri_spatial: np.ndarray,
    core: Sequence[int],
    active: Sequence[int],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fold doubly occupied core orbitals into an energy and active integrals.

    Returns ``(core_energy, h1_active, eri_active)``. ``eri_spatial`` uses
    chemist's notation. The core electrons act on the active ones as a fixed
    charge, which adds ``sum_i 2 (pq|ii) - (pi|iq)`` to each one-body term.
    """
    core_index = np.asarray(core, dtype=int)
    active_index = np.asarray(active, dtype=int)
    coulomb = np.einsum("pqii->pq", eri_spatial[:, :, core_index][:, :, :, core_index])
    exchange = np.einsum("piiq->pq", eri_spatial[:, core_index][:, :, core_index])
    core_potential = 2.0 * coulomb - exchange

    core_energy = float(
        np.sum(
            2.0 * h1_spatial[core_index, core_index]
            + core_potential[core_index, core_index]
        )
    )
    h1_active = (h1_spatial + core_potential)[np.ix_(active_index, active_index)]
    eri_active = eri_spatial[
        np.ix_(active_index, active_index, active_index, active_index)
    ]
    return core_energy, h1_active, eri_active


@dataclass(frozen=True)
class _OrbitalSelection:
    """Which spatial orbitals are frozen core and which are active."""

    core: tuple[int, ...]
    active: tuple[int, ...]
    n_active_electrons: int


def _select_orbitals(
    *,
    n_electrons: int,
    n_spatial_orbitals: int,
    n_unpaired: int,
    active_electrons: int | None,
    active_orbitals: int | None,
) -> _OrbitalSelection:
    """Turn the driver's active-space arguments into orbital lists.

    Orbitals are numbered by Hartree-Fock energy, lowest first. The core is
    the lowest doubly occupied orbitals; the active space follows it.
    """
    if active_electrons is None:
        n_core = 0
    else:
        if not 0 < active_electrons <= n_electrons:
            raise ValueError(
                f"active_electrons must be between 1 and the molecule's "
                f"{n_electrons} electrons; got {active_electrons}."
            )
        if (n_electrons - active_electrons) % 2:
            raise ValueError(
                f"active_electrons={active_electrons} would leave an odd number "
                f"of the molecule's {n_electrons} electrons in the core; frozen "
                "core orbitals hold two electrons each."
            )
        n_core = (n_electrons - active_electrons) // 2

    n_doubly_occupied = (n_electrons - n_unpaired) // 2
    if n_core > n_doubly_occupied:
        raise ValueError(
            f"The active space would freeze {n_core} core orbitals, but only "
            f"{n_doubly_occupied} are doubly occupied. Keep every partly "
            "filled orbital active."
        )

    n_left = n_spatial_orbitals - n_core
    if active_orbitals is None:
        n_active = n_left
    else:
        n_active = active_orbitals
        if not 0 < n_active <= n_left:
            raise ValueError(
                f"active_orbitals must be between 1 and the {n_left} orbitals "
                f"above the {n_core} frozen core orbitals; got {active_orbitals}."
            )

    n_active_electrons = n_electrons - 2 * n_core
    n_occupied = (n_electrons + n_unpaired) // 2
    if n_core + n_active < n_occupied:
        raise ValueError(
            f"active_orbitals={n_active} is too few for {n_active_electrons} "
            f"active electrons: at least {n_occupied - n_core} orbitals are "
            "needed to hold them."
        )

    return _OrbitalSelection(
        core=tuple(range(n_core)),
        active=tuple(range(n_core, n_core + n_active)),
        n_active_electrons=n_active_electrons,
    )


class _FallbackMolecule(TypedDict):
    """An offline molecular dataset over a subset of the molecule's orbitals.

    ``folded_core`` orbitals are already folded into ``core_energy`` and the
    integrals; ``orbitals`` are the orbitals the integrals cover, numbered as
    in the full molecule.
    """

    n_electrons: int
    n_spatial_orbitals: int
    nuclear_repulsion_energy: float
    core_energy: float
    hf_energy: float
    folded_core: tuple[int, ...]
    orbitals: tuple[int, ...]
    h1_spatial: list[list[float]]
    eri_terms: dict[tuple[int, int, int, int], float]


def _nuclear_repulsion(
    charges: Sequence[int], positions_angstrom: Sequence[Sequence[float]]
) -> float:
    """Return the nuclear repulsion energy in Hartree."""
    energy = 0.0
    for i in range(len(charges)):
        for j in range(i):
            distance = float(
                np.linalg.norm(
                    np.subtract(positions_angstrom[i], positions_angstrom[j])
                )
            )
            energy += charges[i] * charges[j] * _BOHR_IN_ANGSTROM / distance
    return energy


_LIH_NUCLEAR_REPULSION = _nuclear_repulsion([3, 1], [[0, 0, 0], [0, 0, 1.596]])

# Pre-computed fallback database of molecular properties for Windows / Offline
# usage (STO-3G, neutral singlets). Two-electron integrals are listed in
# chemist's notation with their symmetry-equivalent entries.
_FALLBACK_DATABASE: dict[str, _FallbackMolecule] = {
    "h2": {
        "n_electrons": 2,
        "n_spatial_orbitals": 2,
        "nuclear_repulsion_energy": 0.71996899,
        "core_energy": 0.0,
        "hf_energy": -1.11699900,
        "folded_core": (),
        "orbitals": (0, 1),
        "h1_spatial": [[-1.25633907, 0.0], [0.0, -0.47189601]],
        "eri_terms": {
            (0, 0, 0, 0): 0.67571015,
            (1, 1, 1, 1): 0.69857372,
            (0, 0, 1, 1): 0.66458173,
            (1, 1, 0, 0): 0.66458173,
            (0, 1, 1, 0): 0.18093120,
            (1, 0, 0, 1): 0.18093120,
            (0, 1, 0, 1): 0.18093120,
            (1, 0, 1, 0): 0.18093120,
        },
    },
    # LiH covers only an active space of two orbitals above the frozen Li 1s.
    "lih": {
        "n_electrons": 4,
        "n_spatial_orbitals": 6,
        "nuclear_repulsion_energy": _LIH_NUCLEAR_REPULSION,
        "core_energy": -6.80318181 - _LIH_NUCLEAR_REPULSION,
        "hf_energy": -7.86199269,
        "folded_core": (0,),
        "orbitals": (1, 2),
        "h1_spatial": [[-0.77319966, 0.04851187], [0.04851187, -0.35617274]],
        "eri_terms": {
            (0, 0, 0, 0): 0.48758844,
            (1, 1, 1, 1): 0.33792450,
            (0, 0, 1, 1): 0.22372441,
            (1, 1, 0, 0): 0.22372441,
            (0, 1, 1, 0): 0.01302394,
            (1, 0, 0, 1): 0.01302394,
            (0, 1, 0, 1): 0.01302394,
            (1, 0, 1, 0): 0.01302394,
            (0, 0, 0, 1): -0.04851186,
            (0, 0, 1, 0): -0.04851186,
            (0, 1, 0, 0): -0.04851186,
            (1, 0, 0, 0): -0.04851186,
            (0, 1, 1, 1): 0.00743140,
            (1, 0, 1, 1): 0.00743140,
            (1, 1, 0, 1): 0.00743140,
            (1, 1, 1, 0): 0.00743140,
        },
    },
}

_FALLBACK_BOND_LENGTHS: dict[str, float] = {
    "h2": 0.735,
    "lih": 1.596,
}


def _parse_diatomic_geometry(
    geometry: str,
) -> tuple[tuple[str, np.ndarray], tuple[str, np.ndarray]] | None:
    """Parse a two-atom Cartesian geometry used by the fallback database."""
    atom_specs = [part.strip() for part in geometry.replace("\n", ";").split(";")]
    if len(atom_specs) != 2 or any(not part for part in atom_specs):
        return None

    atoms: list[tuple[str, np.ndarray]] = []
    for atom_spec in atom_specs:
        fields = atom_spec.split()
        if len(fields) != 4:
            return None
        try:
            coordinates = np.asarray(
                [float(value) for value in fields[1:]], dtype=float
            )
        except ValueError:
            return None
        atoms.append((fields[0].lower(), coordinates))

    return atoms[0], atoms[1]


def _resolve_precomputed_molecule(
    geometry: str,
    basis: str,
    charge: int,
    multiplicity: int,
) -> str | None:
    """Return an exact fallback key for a supported molecular configuration."""
    if basis.lower() != "sto-3g" or charge != 0 or multiplicity != 1:
        return None

    shorthand = geometry.strip().lower()
    if shorthand in _FALLBACK_BOND_LENGTHS:
        return shorthand

    atoms = _parse_diatomic_geometry(geometry)
    if atoms is None:
        return None

    (first_symbol, first_position), (second_symbol, second_position) = atoms
    symbols = tuple(sorted((first_symbol, second_symbol)))
    bond_length = float(np.linalg.norm(second_position - first_position))

    if symbols == ("h", "h") and np.isclose(
        bond_length, _FALLBACK_BOND_LENGTHS["h2"], rtol=0.0, atol=1e-8
    ):
        return "h2"
    if symbols == ("h", "li") and np.isclose(
        bond_length, _FALLBACK_BOND_LENGTHS["lih"], rtol=0.0, atol=1e-8
    ):
        return "lih"
    return None


def _hf_state(n_active_electrons: int, n_active_orbitals: int) -> list[int]:
    """Occupy the lowest spin-orbitals of the active space."""
    n_spin = 2 * n_active_orbitals
    return [1] * n_active_electrons + [0] * (n_spin - n_active_electrons)


def _build_properties(
    *,
    nuclear_repulsion_energy: float,
    hf_energy: float,
    core_energy: float,
    h1_spatial: np.ndarray,
    eri_spatial: np.ndarray,
    n_active_electrons: int,
) -> MolecularProperties:
    """Package active-space spatial integrals as spin-orbital properties."""
    h1, h2 = _spin_orbital_integrals(h1_spatial, eri_spatial)
    n_active_orbitals = h1_spatial.shape[0]
    return MolecularProperties(
        n_electrons=n_active_electrons,
        n_orbitals=2 * n_active_orbitals,
        nuclear_repulsion_energy=nuclear_repulsion_energy,
        hf_energy=hf_energy,
        hf_state=_hf_state(n_active_electrons, n_active_orbitals),
        one_body_integrals=h1,
        two_body_integrals=h2,
        core_energy=core_energy,
    )


def _describe_selection(selection: _OrbitalSelection) -> str:
    return (
        f"{selection.n_active_electrons} electrons in {len(selection.active)} "
        f"orbitals with {len(selection.core)} frozen core orbitals"
    )


def _fallback_properties(
    key: str, selection_for: "_SelectionRequest"
) -> MolecularProperties:
    """Serve a request from the offline database, or explain why it cannot."""
    data = _FALLBACK_DATABASE[key]
    selection = selection_for(
        n_electrons=data["n_electrons"],
        n_spatial_orbitals=data["n_spatial_orbitals"],
        n_unpaired=0,
    )
    covered = set(data["folded_core"]) | set(data["orbitals"])
    if not (
        set(data["folded_core"]) <= set(selection.core)
        and set(selection.core) | set(selection.active) <= covered
    ):
        available = _OrbitalSelection(
            core=data["folded_core"],
            active=data["orbitals"],
            n_active_electrons=data["n_electrons"] - 2 * len(data["folded_core"]),
        )
        hint = ""
        if data["folded_core"]:
            hint = (
                f" Pass active_electrons={available.n_active_electrons} and "
                f"active_orbitals={len(available.active)} to use it."
            )
        raise ImportError(
            f"PySCF is unavailable, and the precomputed {key.upper()} dataset "
            f"covers only {_describe_selection(available)}; the request needs "
            f"{_describe_selection(selection)}.{hint} Install PySCF for other "
            "active spaces (Linux, macOS or WSL on Windows)."
        )

    position = {orbital: i for i, orbital in enumerate(data["orbitals"])}
    n = len(data["orbitals"])
    h1_spatial = np.asarray(data["h1_spatial"], dtype=float)
    eri_spatial = np.zeros((n, n, n, n))
    for indices, value in data["eri_terms"].items():
        eri_spatial[indices] = value

    extra_core = [position[o] for o in selection.core if o not in data["folded_core"]]
    active = [position[o] for o in selection.active]
    extra_energy, h1_active, eri_active = _fold_core(
        h1_spatial, eri_spatial, extra_core, active
    )
    return _build_properties(
        nuclear_repulsion_energy=data["nuclear_repulsion_energy"],
        hf_energy=data["hf_energy"],
        core_energy=data["core_energy"] + extra_energy,
        h1_spatial=h1_active,
        eri_spatial=eri_active,
        n_active_electrons=selection.n_active_electrons,
    )


class _SelectionRequest:
    """The driver's active-space arguments, applied to one molecule."""

    def __init__(
        self,
        active_electrons: int | None,
        active_orbitals: int | None,
    ) -> None:
        self.active_electrons = active_electrons
        self.active_orbitals = active_orbitals

    def __call__(
        self,
        *,
        n_electrons: int,
        n_spatial_orbitals: int,
        n_unpaired: int,
    ) -> _OrbitalSelection:
        return _select_orbitals(
            n_electrons=n_electrons,
            n_spatial_orbitals=n_spatial_orbitals,
            n_unpaired=n_unpaired,
            active_electrons=self.active_electrons,
            active_orbitals=self.active_orbitals,
        )


class MolecularDriver:
    """
    Molecular driver to perform Hartree-Fock calculations using PySCF,
    or fall back to a local pre-computed database on Windows / Offline.

    By default every orbital becomes two qubits. To shrink the problem, choose
    an active space with ``active_electrons`` and ``active_orbitals``:

    - The electrons not active fill the lowest orbitals, two per orbital, as a
      frozen core. They stay doubly occupied and enter the Hamiltonian as
      ``core_energy`` and a fixed potential.
    - ``active_orbitals`` orbitals above the core are kept; higher orbitals
      are dropped.

    Either may be given alone: without ``active_orbitals`` every orbital above
    the core is kept, without ``active_electrons`` no core is frozen.

    To freeze inner shells, subtract their electrons from the molecule's total:
    ``active_electrons = n_electrons - 2 * n_core_orbitals``. For LiH
    (4 electrons), freezing Li 1s means ``active_electrons=2``.

    Example:
        ```python
        MolecularDriver("Li 0 0 0; H 0 0 1.596", active_electrons=2)  # 10 qubits
        MolecularDriver("Li 0 0 0; H 0 0 1.596", active_electrons=2, active_orbitals=2)
        ```
        give 10 and 4 qubits instead of 12.
    """

    def __init__(
        self,
        geometry: str = "H 0 0 0; H 0 0 0.735",
        basis: str = "sto-3g",
        charge: int = 0,
        multiplicity: int = 1,
        active_electrons: int | None = None,
        active_orbitals: int | None = None,
    ):
        self.geometry = geometry
        self.basis = basis.lower()
        self.charge = charge
        self.multiplicity = multiplicity
        self.active_electrons = active_electrons
        self.active_orbitals = active_orbitals

    def run(self) -> MolecularProperties:
        """
        Run the Hartree-Fock calculation or load from pre-computed database.

        Returns:
            MolecularProperties containing molecular integrals and energy info.

        Raises:
            ValueError: If the active-space arguments do not fit the molecule.
            ImportError: If PySCF is unavailable and no precomputed dataset
                covers the request.
        """
        selection_for = _SelectionRequest(self.active_electrons, self.active_orbitals)

        # Resolve shorthand geometries
        geometry_map = {
            "h2": "H 0 0 0; H 0 0 0.735",
            "lih": "Li 0 0 0; H 0 0 1.596",
        }
        resolved_geom = geometry_map.get(self.geometry.lower().strip(), self.geometry)

        try:
            from pyscf import gto, scf, ao2mo
        except ImportError as exc:
            # Fall back only when the complete molecular configuration matches
            # a precomputed entry. Never silently substitute a different molecule.
            fallback_key = _resolve_precomputed_molecule(
                geometry=self.geometry,
                basis=self.basis,
                charge=self.charge,
                multiplicity=self.multiplicity,
            )
            if fallback_key is not None:
                return _fallback_properties(fallback_key, selection_for)
            raise ImportError(
                "PySCF is unavailable and no exact precomputed chemistry dataset "
                "matches the requested geometry, basis, charge, and multiplicity. "
                "Supported fallbacks are neutral singlet H2 at 0.735 Angstrom and "
                "LiH at 1.596 Angstrom in the STO-3G basis."
            ) from exc

        mol = gto.M(
            atom=resolved_geom,
            basis=self.basis,
            charge=self.charge,
            spin=self.multiplicity - 1,
            verbose=0,
        )
        selection = selection_for(
            n_electrons=mol.nelectron,
            n_spatial_orbitals=mol.nao,
            n_unpaired=mol.spin,
        )
        mf = scf.RHF(mol)
        mf.kernel()

        h1_spatial = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
        n_molecular_orbitals = mf.mo_coeff.shape[1]
        eri_spatial = ao2mo.restore(
            1, ao2mo.kernel(mol, mf.mo_coeff), n_molecular_orbitals
        )
        core_energy, h1_active, eri_active = _fold_core(
            h1_spatial, eri_spatial, selection.core, selection.active
        )
        return _build_properties(
            nuclear_repulsion_energy=float(mol.energy_nuc()),
            hf_energy=float(mf.e_tot),
            core_energy=core_energy,
            h1_spatial=h1_active,
            eri_spatial=eri_active,
            n_active_electrons=selection.n_active_electrons,
        )
