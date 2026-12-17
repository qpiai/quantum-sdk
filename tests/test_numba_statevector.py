import os
import subprocess
import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from qpiai_quantum.circuit import Circuit
from qpiai_quantum.simulator.statevector import StatevectorSimulator, NUMBA_AVAILABLE


_REPO_ROOT = str(Path(__file__).resolve().parents[1])


def _subprocess_env(**overrides: str | None) -> dict[str, str]:
    """Environment for a child Python that imports this checkout first.

    The repository root is prepended to any existing ``PYTHONPATH``. An
    override of ``None`` removes that variable.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (_REPO_ROOT, env.get("PYTHONPATH")) if path
    )
    for name, value in overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    return env


class TestNumbaStatevectorSimulator(unittest.TestCase):
    def test_numba_available_flag(self):
        """Verify that Numba is available in the test environment."""
        try:
            import numba  # noqa: F401

            has_numba = True
        except ImportError:
            has_numba = False

        if has_numba:
            import qpiai_quantum.simulator.statevector as sv_mod

            self.assertTrue(
                sv_mod.NUMBA_AVAILABLE,
                "Numba should be enabled when numba package is installed.",
            )

    def test_import_respects_numba_num_threads(self):
        """Importing the simulator works with NUMBA_NUM_THREADS and keeps it."""
        if not NUMBA_AVAILABLE:
            self.skipTest("numba is not installed")
        script = (
            "import numba\n"
            "from qpiai_quantum.circuit import Circuit\n"
            "from qpiai_quantum.simulator.statevector import StatevectorSimulator\n"
            "assert numba.get_num_threads() == 1, numba.get_num_threads()\n"
            "sim = StatevectorSimulator()\n"
            "sim.PARALLEL_MIN_QUBITS = 2\n"
            "qc = Circuit(3)\n"
            "qc.h(0)\n"
            "qc.cx(0, 1)\n"
            "result = sim.run(qc, shots=10)\n"
            "assert abs(abs(result.statevector[3]) ** 2 - 0.5) < 1e-9\n"
            "assert numba.get_num_threads() == 1\n"
        )
        env = _subprocess_env(NUMBA_NUM_THREADS="1")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_import_leaves_numba_thread_count_unchanged(self):
        """Importing the simulator does not change Numba's process thread count."""
        if not NUMBA_AVAILABLE:
            self.skipTest("numba is not installed")
        script = (
            "import numba\n"
            "before = numba.get_num_threads()\n"
            "import qpiai_quantum.simulator.statevector\n"
            "assert numba.get_num_threads() == before\n"
        )
        env = _subprocess_env(NUMBA_NUM_THREADS=None)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_serial_and_parallel_kernels_match(self):
        """Serial and multi-threaded kernels produce identical states."""
        if not NUMBA_AVAILABLE:
            self.skipTest("numba is not installed")
        rng = np.random.default_rng(7)
        n = 6
        base = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        base /= np.linalg.norm(base)
        u1 = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
        u2 = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
        for qubits, u in [([0], u1), ([5], u1), ([1, 4], u2), ([4, 1], u2)]:
            serial = StatevectorSimulator._apply_unitary(
                base.copy(), n, qubits, u, parallel=False
            )
            parallel = StatevectorSimulator._apply_unitary(
                base.copy(), n, qubits, u, parallel=True
            )
            reference = StatevectorSimulator._apply_unitary_numpy(
                base.copy(), n, qubits, u
            )
            np.testing.assert_allclose(serial, parallel, atol=1e-12)
            np.testing.assert_allclose(serial, reference, atol=1e-12)

    def test_parallel_kernels_follow_qubit_threshold(self):
        """Only circuits at or above PARALLEL_MIN_QUBITS use threaded kernels."""
        if not NUMBA_AVAILABLE:
            self.skipTest("numba is not installed")
        import numba
        import qpiai_quantum.simulator.statevector as sv_mod

        qc = Circuit(3)
        qc.h(0)
        qc.cx(0, 1)
        sim = StatevectorSimulator()
        thread_counts: list[int] = []

        def recording(kernel: Callable[..., None]) -> Callable[..., None]:
            def wrapper(*args: Any) -> None:
                thread_counts.append(numba.get_num_threads())
                return kernel(*args)

            return wrapper

        with (
            patch.object(
                sv_mod, "_apply_1q_parallel", recording(sv_mod._apply_1q_parallel)
            ),
            patch.object(
                sv_mod, "_apply_2q_parallel", recording(sv_mod._apply_2q_parallel)
            ),
        ):
            self.assertEqual(StatevectorSimulator.PARALLEL_MIN_QUBITS, 14)
            before = numba.get_num_threads()
            sim.run(qc, shots=10)
            self.assertEqual(thread_counts, [])

            sim.PARALLEL_MIN_QUBITS = 3
            sim.run(qc, shots=10)
            self.assertEqual(len(thread_counts), 2)
            # No cap by default: threaded runs use Numba's own count.
            self.assertIsNone(StatevectorSimulator.MAX_THREADS)
            self.assertEqual(thread_counts, [before, before])
            self.assertEqual(numba.get_num_threads(), before)

    def test_max_threads_limits_threaded_runs(self):
        """MAX_THREADS lowers the thread count of threaded runs, never raises it."""
        if not NUMBA_AVAILABLE:
            self.skipTest("numba is not installed")
        import numba
        import qpiai_quantum.simulator.statevector as sv_mod

        qc = Circuit(3)
        qc.h(0)
        sim = StatevectorSimulator()
        sim.PARALLEL_MIN_QUBITS = 3
        before = numba.get_num_threads()
        seen: list[int] = []
        original = sv_mod._apply_1q_parallel

        def recording(*args: Any) -> None:
            seen.append(numba.get_num_threads())
            original(*args)

        with patch.object(sv_mod, "_apply_1q_parallel", recording):
            for max_threads, expected in [
                (1, 1),
                (before + 5, before),
                (None, before),
            ]:
                seen.clear()
                sim.MAX_THREADS = max_threads
                sim.run(qc, shots=10)
                self.assertEqual(seen, [expected], f"MAX_THREADS={max_threads}")
                self.assertEqual(numba.get_num_threads(), before)

        for invalid in (0, -2, 1.5, True):
            sim.MAX_THREADS = invalid  # type: ignore[assignment]
            with self.assertRaises(ValueError):
                sim.run(qc, shots=10)

    def test_bell_state_numba(self):
        """Test Bell state creation using Numba-accelerated StatevectorSimulator."""
        qc = Circuit(2)
        qc.h(0)
        qc.cx(0, 1)

        sim = StatevectorSimulator()
        res = sim.run(qc, shots=1000)

        # Expected statevector: 1/sqrt(2) (|00> + |11>)
        expected_sv = np.array(
            [1.0 / np.sqrt(2), 0.0, 0.0, 1.0 / np.sqrt(2)], dtype=complex
        )
        np.testing.assert_array_almost_equal(res.statevector, expected_sv)

    def test_dynamic_ram_check(self):
        """Test that simulating an excessively large qubit count raises MemoryError."""
        sim = StatevectorSimulator()
        qc = Circuit(60)
        with self.assertRaises(MemoryError) as ctx:
            sim.run(qc)
        self.assertIn("Insufficient available RAM", str(ctx.exception))

    def test_numba_vs_numpy_equivalence(self):
        """Compare Numba multi-core simulation against NumPy fallback baseline across random circuits."""
        for n_qubits in [2, 4, 6, 8]:
            qc = Circuit(n_qubits)
            for i in range(n_qubits):
                qc.h(i)
                qc.rz(i, 0.45 * (i + 1))
            for i in range(n_qubits - 1):
                qc.cx(i, i + 1)
                qc.rx(i + 1, 0.2 * (i + 1))

            sim = StatevectorSimulator()

            # Execute via Numba path (default)
            res_numba = sim.run(qc, shots=100)

            # Temporarily force NumPy path
            import qpiai_quantum.simulator.statevector as sv_mod

            original_flag = sv_mod.NUMBA_AVAILABLE
            try:
                sv_mod.NUMBA_AVAILABLE = False
                res_numpy = sim.run(qc, shots=100)
            finally:
                sv_mod.NUMBA_AVAILABLE = original_flag

            np.testing.assert_array_almost_equal(
                res_numba.statevector,
                res_numpy.statevector,
                decimal=12,
                err_msg=f"Numba statevector mismatch at n_qubits={n_qubits}",
            )


if __name__ == "__main__":
    unittest.main()
