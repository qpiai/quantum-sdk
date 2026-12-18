from qpiai_quantum.circuit import RandomCircuitGenerator


def test_generate_returns_a_fresh_circuit_each_call():
    generator = RandomCircuitGenerator(
        num_qubits=1,
        depth=1,
        allow_parametric=False,
        single_qubit_gates=["h"],
        add_measurements=False,
    )

    first = generator.generate()
    second = generator.generate()

    assert first is not second
    assert first.size() == 1
    assert second.size() == 1
