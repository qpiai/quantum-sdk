import time
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Optional, Union

from ..icr.circuitoperation import CircuitOperation, OperationType
from ..icr.icr import IntermediateCircuitRepresentation
from ..icr.parameter import AngleValue, Parameter
from .classicalregister import ClassicalRegister
from .exceptions import CircuitError
from .quantumregister import QuantumRegister
from .register import Register
from ..simulator import StatevectorSimulator

if TYPE_CHECKING:
    from ..jobmanager.job_result import JobResult
    from ..results.base_result import BaseQuantumResult
    from matplotlib.figure import Figure


def _map_device_name_to_method(device_name: str) -> str:
    """
    Map a high-level device name to its execution method.

    Returns:
        Execution method associated with the device, such as "statevector",
        "density_matrix", "tensor_network", or "qpu".
    """
    from ..jobmanager.backend import get_device_method

    return get_device_method(device_name)


class Circuit:
    def __init__(self, *regs: int | Register, name=None, metadata=None):
        """
        A controller for the Intermediate Circuit Representation (ICR). This class is used to interact with the ICR at a high level and create quantum circuits. It is not recommended to directly interact with the ICR, but rather use this class.

        Args:
            *regs (int | Register): The number of qubits or the registers to be added to the circuit. If the argument
                              is any integer, there should either only be one or only two, or a sequence of
                              registers can be passed as arguments.

            name (str): The name of the circuit.

            metadata (dict): The metadata of the circuit.
        """

        if name is None:
            import uuid

            name = f"Circuit_{int(time.time())}_{uuid.uuid4().hex[:8]}"

        self.name = name
        self.icr: IntermediateCircuitRepresentation

        if len(regs) == 1 and isinstance(regs[0], int):
            num_qubits = regs[0]
            qregs = QuantumRegister(num_qubits, name="q")
            cregs = ClassicalRegister(num_qubits, name="c")
            self.icr = IntermediateCircuitRepresentation(
                qregs, cregs, name=name, metadata=metadata
            )

        elif len(regs) == 2 and all(isinstance(reg, int) for reg in regs):
            num_qubits: int = regs[0]  # type: ignore
            num_clbits: int = regs[1]  # type: ignore
            qregs = QuantumRegister(num_qubits, name="q")
            cregs = ClassicalRegister(num_clbits, name="c")
            self.icr = IntermediateCircuitRepresentation(
                qregs, cregs, name=name, metadata=metadata
            )

        elif all(isinstance(reg, Register) for reg in regs):
            self.icr = IntermediateCircuitRepresentation(
                *regs, name=name, metadata=metadata
            )

        else:
            raise CircuitError("Invalid arguments for Circuit initialization.")

        if self.icr is None:
            raise CircuitError(
                "Failed to initialize the Intermediate Circuit Representation, cannot create a circuit."
            )

        self.standard_gate_set = CircuitOperation.list_gates()

        self._create_gate_methods()

    def _create_gate_methods(self):
        """
        Dynamically create methods for each gate label at the time of circuit initialization. This is done to maintain a clean code base. It is not recommended to use these methods directly.
        """

        gate_classes = self.standard_gate_set

        for gate_label in gate_classes:
            gate_class = CircuitOperation.get_gate(gate_label)
            if gate_class is None:
                continue
            label = gate_class.__name__
            if "Gate" in gate_class.__name__:
                label = gate_class.__name__.replace("Gate", "")
            elif "Operation" in gate_class.__name__:
                label = gate_class.__name__.replace("Operation", "")
            setattr(self, label.upper(), self._create_gate_method(gate_class))
            # setattr(self, label.lower(), self._create_gate_method(gate_class))

    def _create_gate_method(self, gate_class):
        """
        Given a gate class which is a CircuitOperation, this function creates a method on the circuit object which allows the user to create and add frequently used custom gates to the circuit easily.

        Args:
            gate_class (CircuitOperation): The class of the gate to be added to the circuit.
        """
        if gate_class.__name__ == "BarrierOperation":

            def barrier_method(*qubits):
                self.add_operation(gate_class(*qubits))

            return barrier_method

        def gate_method(*args, **kwargs):
            gate = gate_class(*args, **kwargs)
            self.add_operation(gate)

        return gate_method

    def add_operation(self, operation: CircuitOperation):
        """
        Adds a generic operation to the circuit.

        Args:
            operation (CircuitOperation): The operation to be added to the circuit.
        """

        if not isinstance(operation, CircuitOperation):
            raise CircuitError(
                "Invalid operation type, expected a CircuitOperation object."
            )

        from ..icr.validation import validate_parameter

        def validate(item: CircuitOperation) -> None:
            self._validate_unique_qubits(*item.qubits)
            for qubit in item.qubits:
                self._validate_qubit(qubit)
            for clbit in item.clbits or []:
                self._validate_clbit(clbit)
            for parameter in item.params or []:
                validate_parameter(parameter)
            base = getattr(item, "base_operation", None)
            if base is not None:
                validate(base)
            for sub in getattr(item, "order", None) or []:
                validate(sub)

        validate(operation)
        self.icr._add_operation(operation)

    def compose(self, other: "Circuit", qubits: list[int] | None = None):
        """
        Appends the operations of another circuit onto this circuit.

        Args:
            other (Circuit): The circuit whose operations should be appended.
            qubits (list[int], optional): A mapping from the 'other' circuit's qubits to this circuit's qubits.
                                          Indices correspond to `other`'s qubits, values correspond to `self`'s qubits.
        """
        import copy

        if qubits is not None and len(qubits) != other.num_qubits:
            raise CircuitError(
                f"Length of qubits mapping ({len(qubits)}) must match the number of qubits "
                f"in the other circuit ({other.num_qubits})."
            )

        for op in other.icr.evolve:
            new_op = copy.deepcopy(op)
            if qubits is not None:
                for q in qubits:
                    self._validate_qubit(q)
                self._validate_unique_qubits(*qubits)

                def remap(operation: CircuitOperation) -> None:
                    operation.qubits = [qubits[q] for q in operation.qubits]
                    if getattr(operation, "base_operation", None) is not None:
                        operation.control_qubits = [
                            qubits[q] for q in operation.control_qubits
                        ]
                        remap(operation.base_operation)
                    for sub in getattr(operation, "order", None) or []:
                        remap(sub)

                remap(new_op)
            self.add_operation(new_op)

    def inverse(self) -> "Circuit":
        """
        Returns a new circuit with the operations inverted in reverse order.

        Returns:
            Circuit: The inverted circuit.
        """
        import copy
        from ..icr.circuitoperation import SDGGate, SGate, TDGGate, TGate, OperationType

        inv_circuit = Circuit(self.num_qubits, self.num_clbits)

        def invert_op(op: CircuitOperation) -> CircuitOperation:
            if getattr(op, "base_operation", None) is not None:
                from ..icr.operationmodifiers import CustomControlOperation

                return CustomControlOperation(
                    *op.control_qubits, operation=invert_op(op.base_operation)
                )
            if op.operation_type in (OperationType.MEASURE, OperationType.RESET):
                raise CircuitError(
                    "Measurement and reset operations have no unitary inverse"
                )
            body = op.decompose()
            if body is not None:
                result = copy.deepcopy(op)
                result.operation_type = OperationType.OPERATION
                result.order = [invert_op(sub) for sub in reversed(body)]
                return result
            name = op.__class__.__name__
            if name == "CircuitOperation":
                aliases = {
                    "u1": "PGate",
                    "u3": "UGate",
                    "cu1": "CPGate",
                    "cu3": "CUGate",
                }
                name = aliases.get(op.gate_name.lower(), name)
                if op.gate_name.lower() == "cu3":
                    op = copy.deepcopy(op)
                    op.params = [*(op.params or []), 0.0]
                    op.gate_name = "cu"

            # Self-inverse gates
            if name in [
                "HGate",
                "XGate",
                "YGate",
                "ZGate",
                "IDGate",
                "CXGate",
                "CYGate",
                "CZGate",
                "CHGate",
                "ECRGate",
                "SwapGate",
                "CCXGate",
                "CSwapGate",
            ]:
                return copy.deepcopy(op)

            # S / T / SX gates
            elif name == "SGate":
                return SDGGate(*op.qubits)
            elif name == "SDGGate":
                return SGate(*op.qubits)
            elif name == "TGate":
                return TDGGate(*op.qubits)
            elif name == "TDGGate":
                return TGate(*op.qubits)
            elif name == "SXDGGate":
                from ..icr.circuitoperation import SXGate

                return SXGate(*op.qubits)
            elif name == "SXGate":
                from ..icr.circuitoperation import SXDGGate

                return SXDGGate(*op.qubits)
            elif name == "ISwapGate":
                from ..icr.circuitoperation import ISwapDGGate

                return ISwapDGGate(*op.qubits)
            elif name == "ISwapDGGate":
                from ..icr.circuitoperation import ISwapGate

                return ISwapGate(*op.qubits)

            # CS and CSDG inverse
            elif name == "CSGate":
                from ..icr.circuitoperation import CSDGGate

                return CSDGGate(*op.qubits)
            elif name == "CSDGGate":
                from ..icr.circuitoperation import CSGate

                return CSGate(*op.qubits)

            # U gate inverse: U(θ, φ, λ)⁻¹ = U(-θ, -λ, -φ)
            elif name == "UGate":
                inv_op = copy.deepcopy(op)
                if inv_op.params is not None:
                    theta, phi, lam = inv_op.params
                    inv_op.params = [-theta, -lam, -phi]
                return inv_op

            # U2 gate inverse: U2(φ, λ)⁻¹ = U2(-λ - π, -φ + π)
            elif name == "U2Gate":
                import math

                inv_op = copy.deepcopy(op)
                if inv_op.params is not None:
                    phi, lam = inv_op.params
                    inv_op.params = [-lam - math.pi, -phi + math.pi]
                return inv_op

            # CU gate inverse: CU(θ, φ, λ, γ)⁻¹ = CU(-θ, -λ, -φ, -γ)
            elif name == "CUGate":
                inv_op = copy.deepcopy(op)
                if inv_op.params is not None:
                    theta, phi, lam, gamma = inv_op.params
                    inv_op.params = [-theta, -lam, -phi, -gamma]
                return inv_op

            # Parametric gates (negate theta)
            elif name in [
                "RXGate",
                "RYGate",
                "RZGate",
                "PGate",
                "CPGate",
                "RZZGate",
                "RXXGate",
                "RYYGate",
                "CRXGate",
                "CRYGate",
                "CRZGate",
            ]:
                inv_op = copy.deepcopy(op)
                if inv_op.params is not None:
                    inv_op.params = [-p for p in inv_op.params]
                order = getattr(inv_op, "order", None)
                if order is not None:
                    setattr(
                        inv_op,
                        "order",
                        [invert_op(sub_op) for sub_op in reversed(order)],
                    )
                return inv_op

            # Barriers and Measurements
            elif name in ["BarrierOperation", "MeasureOperation"]:
                return copy.deepcopy(op)

            # Multi-controlled X (self inverse)
            elif name == "MCXGate":
                return copy.deepcopy(op)

            else:
                raise CircuitError(f"Inverse of {name} is not currently supported.")

        for op in reversed(list(self.icr.evolve)):
            inv_circuit.add_operation(invert_op(op))

        return inv_circuit

    @property
    def parameters(self) -> list[Parameter]:
        """The circuit's parameters, in the order of its value list.

        ``bind_parameters(circuit, values)``, ``run(parameters=values)`` and
        ``to_qasm(parameters=values)`` read a value vector in this order.
        Numeric angles are fixed and not listed.
        """
        from ..algorithms.opt.parameters import circuit_parameters

        return circuit_parameters(self)

    def to_json(self) -> dict:
        """
        Returns the JSON representation of the circuit.

        An angle that is a parameter formula is written as
        ``{"terms": {name: coefficient}, "constant": number}``, and a circuit
        with parameters gets a ``"parameters"`` list of names in value order.

        Returns:
            dict: The JSON representation of the circuit.
        """
        return self.icr.to_json()

    def __str__(self):
        return str(self.icr)

    def _validate_qubit(self, qubit: int):
        from ..icr.validation import validate_index

        validate_index(qubit)
        if not (0 <= qubit < self.icr.num_qubits):
            raise CircuitError(
                f"Qubit index {qubit} out of range. Valid range: 0-{self.icr.num_qubits - 1}"
            )

    def _validate_clbit(self, clbit: int):
        from ..icr.validation import validate_index

        validate_index(clbit)
        if not (0 <= clbit < self.icr.num_clbits):
            raise CircuitError(
                f"Classical bit index {clbit} out of range. Valid range: 0-{self.icr.num_clbits - 1}"
            )

    def _validate_unique_qubits(self, *qubits: int):
        if len(qubits) != len(set(qubits)):
            raise CircuitError("Duplicate qubits are not allowed in the input.")

    def to_circuit_operation(self, name=None):
        """
        Convert the circuit to a Circuit Operation.
        """

        if name is None:
            name = self.name

        gates: list[CircuitOperation] = list(self.icr.evolve)

        # validate circuit can be converted to a single circuit operation

        for gate in gates:
            if gate.operation_type in (OperationType.MEASURE, OperationType.RESET):
                raise CircuitError("Circuit contains measurement or reset operations.")

        qubits = []
        params = []

        for gate in gates:
            qubits.extend(gate.qubits)
            if gate.params:
                params.extend(gate.params)

        qubit_map = {}
        qubits = list(set(qubits))

        for qubit in qubits:
            qubit_map[f"qubit{qubit}"] = qubit

        param_map = {}
        params = list(set(params))
        for index in range(len(params)):
            param_map[f"param{index}"] = params[index]

        # circ_operation_type = OperationType.N_QUBIT_PARAMETRIC if isParam else OperationType.N_QUBIT_NON_PARAMETRIC
        circ_operation_type = OperationType.OPERATION
        circ_operation = CircuitOperation(
            circ_operation_type, name, qubits=qubits, params=params
        )
        circ_operation.order = []  # type: ignore

        for gate in gates:
            circ_operation.order.append(gate)  # type: ignore

        return circ_operation

    # Single-qubit non-parametric gates
    def h(self, qubit: int):
        """
        Apply a Hadamard (H) gate to the specified qubit.

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.H(qubit)  # type: ignore

    def x(self, qubit: int):
        """
        Apply a Pauli-X gate to the specified qubit.

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.X(qubit)  # type: ignore

    def id(self, qubit: int):
        """
        Apply an Identity gate to the specified qubit.

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.ID(qubit)  # type: ignore

    def y(self, qubit: int):
        """
        Apply a Pauli-Y gate to the specified qubit.

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.Y(qubit)  # type: ignore

    def z(self, qubit: int):
        """
        Apply a Pauli-Z gate to the specified qubit.

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.Z(qubit)  # type: ignore

    def s(self, qubit: int):
        """
        Apply an S gate to the specified qubit (√Z or phase(π/2)).

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.S(qubit)  # type: ignore

    def sdg(self, qubit: int):
        """
        Apply an S-dagger gate to the specified qubit (conjugate transpose of S).

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.SDG(qubit)  # type: ignore

    def t(self, qubit: int):
        """
        Apply a T gate to the specified qubit (√S or phase(π/4)).

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.T(qubit)  # type: ignore

    def tdg(self, qubit: int):
        """
        Apply a T-dagger gate to the specified qubit (conjugate transpose of T).

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.TDG(qubit)  # type: ignore

    def sx(self, qubit: int):
        """
        Apply an SX gate to the specified qubit (√X).

        Args:
            qubit (int): Target qubit index
        """
        self._validate_qubit(qubit)
        self.SX(qubit)  # type: ignore

    # Single-qubit parametric gates
    def rx(self, qubit: int, theta: AngleValue):
        """
        Apply a rotation around X-axis to the specified qubit.

        Args:
            qubit (int): Target qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_qubit(qubit)
        self.RX(qubit, theta)  # type: ignore

    def ry(self, qubit: int, theta: AngleValue):
        """
        Apply a rotation around Y-axis to the specified qubit.

        Args:
            qubit (int): Target qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_qubit(qubit)
        self.RY(qubit, theta)  # type: ignore

    def rz(self, qubit: int, theta: AngleValue):
        """
        Apply a rotation around Z-axis to the specified qubit.

        Args:
            qubit (int): Target qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_qubit(qubit)
        self.RZ(qubit, theta)  # type: ignore

    def p(self, qubit: int, theta: AngleValue):
        """
        Apply a phase rotation to the specified qubit.

        Args:
            qubit (int): Target qubit index
            theta (float): Phase angle in radians
        """
        self._validate_qubit(qubit)
        self.P(qubit, theta)  # type: ignore

    # Two-qubit gates
    def cx(self, control_qubit: int, target_qubit: int):
        """
        Apply a controlled-X (CNOT) gate with the specified control and target qubits.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CX(control_qubit, target_qubit)  # type: ignore

    def cy(self, control_qubit: int, target_qubit: int):
        """
        Apply a controlled-Y gate with the specified control and target qubits.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CY(control_qubit, target_qubit)  # type: ignore

    def cz(self, control_qubit: int, target_qubit: int):
        """
        Apply a controlled-Z gate with the specified control and target qubits.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CZ(control_qubit, target_qubit)  # type: ignore

    def swap(self, qubit1: int, qubit2: int):
        """
        Apply a SWAP gate between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.SWAP(qubit1, qubit2)  # type: ignore

    def iswap(self, qubit1: int, qubit2: int):
        """
        Apply a iSWAP gate between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.ISWAP(qubit1, qubit2)  # type: ignore

    def iswapdg(self, qubit1: int, qubit2: int):
        """
        Apply a iSWAP-dagger gate between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.ISWAPDG(qubit1, qubit2)  # type: ignore

    def cp(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        """
        Apply a controlled phase rotation with the specified control and target qubits.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
            theta (float): Phase angle in radians
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CP(control_qubit, target_qubit, theta)  # type: ignore

    def rzz(self, qubit1: int, qubit2: int, theta: AngleValue):
        """
        Apply an RZZ gate (two-qubit rotation around ZZ) between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.RZZ(qubit1, qubit2, theta)  # type: ignore

    def rxx(self, qubit1: int, qubit2: int, theta: AngleValue):
        """
        Apply an RXX gate (two-qubit rotation around XX) between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.RXX(qubit1, qubit2, theta)  # type: ignore

    def ryy(self, qubit1: int, qubit2: int, theta: AngleValue):
        """
        Apply an RYY gate (two-qubit rotation around YY) between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.RYY(qubit1, qubit2, theta)  # type: ignore

    def crx(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        """
        Apply a controlled RX gate.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CRX(control_qubit, target_qubit, theta)  # type: ignore

    def cry(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        """
        Apply a controlled RY gate.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CRY(control_qubit, target_qubit, theta)  # type: ignore

    def crz(self, control_qubit: int, target_qubit: int, theta: AngleValue):
        """
        Apply a controlled RZ gate.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
            theta (float): Rotation angle in radians
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CRZ(control_qubit, target_qubit, theta)  # type: ignore

    def cu(
        self,
        control_qubit: int,
        target_qubit: int,
        theta: AngleValue,
        phi: AngleValue,
        lam: AngleValue,
        gamma: AngleValue,
    ) -> None:
        """
        Apply a controlled U gate with four parameters.

        CU(θ, φ, λ, γ) = diag(1, e^{iγ}) · controlled-U(θ, φ, λ)
        where the global phase is γ and the control acts on the first
        qubit.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
            theta (float): Polar angle in radians
            phi (float): Azimuthal angle in radians
            lam (float): Phase angle in radians
            gamma (float): Global phase in radians
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CU(control_qubit, target_qubit, theta, phi, lam, gamma)  # type: ignore

    def ch(self, control_qubit: int, target_qubit: int):
        """
        Apply a controlled H gate.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CH(control_qubit, target_qubit)  # type: ignore

    def cs(self, control_qubit: int, target_qubit: int):
        """
        Apply a controlled S gate.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CS(control_qubit, target_qubit)  # type: ignore

    def csdg(self, control_qubit: int, target_qubit: int) -> None:
        """
        Apply a controlled S† (inverse S) gate.

        Args:
            control_qubit (int): Control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit, target_qubit)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit)
        self.CSDG(control_qubit, target_qubit)  # type: ignore

    def ecr(self, qubit1: int, qubit2: int):
        """
        Apply an ECR (echoed cross-resonance) gate between the specified qubits.

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.ECR(qubit1, qubit2)  # type: ignore

    def dcx(self, qubit1: int, qubit2: int) -> None:
        """
        Apply a double CNOT (DCX) gate between the specified qubits.

        The DCX gate is defined as CX(qubit1, qubit2) followed by CX(qubit2, qubit1).

        Args:
            qubit1 (int): First qubit index
            qubit2 (int): Second qubit index
        """
        self._validate_unique_qubits(qubit1, qubit2)
        self._validate_qubit(qubit1)
        self._validate_qubit(qubit2)
        self.DCX(qubit1, qubit2)  # type: ignore

    def u(self, qubit: int, theta: AngleValue, phi: AngleValue, lam: AngleValue):
        """
        Apply a single-qubit unitary gate specified by three Euler angles.

        The U gate has the matrix form::

            [[cos(θ/2), -e^{iλ}sin(θ/2)],
             [e^{iφ}sin(θ/2),  e^{i(φ+λ)}cos(θ/2)]]

        Args:
            qubit (int): Qubit index
            theta (float): Polar angle in radians
            phi (float): Azimuthal angle in radians
            lam (float): Phase angle in radians
        """
        self._validate_qubit(qubit)
        self.U(qubit, theta, phi, lam)  # type: ignore

    def u2(self, qubit: int, phi: AngleValue, lam: AngleValue) -> None:
        """
        Apply a U2(φ, λ) gate to the specified qubit.

        U2(φ, λ) = U(π/2, φ, λ) which is a single-qubit gate with two
        free angles. Equivalent to Qiskit's U2Gate.

        Args:
            qubit (int): Qubit index
            phi (float): Azimuthal angle in radians
            lam (float): Phase angle in radians
        """
        self._validate_qubit(qubit)
        self.U2(qubit, phi, lam)  # type: ignore

    def sxdg(self, qubit: int):
        """
        Apply the inverse Sqrt(X) (SX†) gate.

        Args:
            qubit (int): Qubit index
        """
        self._validate_qubit(qubit)
        self.SXDG(qubit)  # type: ignore

    def ccx(self, control_qubit1: int, control_qubit2: int, target_qubit: int):
        """
        Apply a Toffoli (CCX) gate with the specified control and target qubits.

        Args:
            control_qubit1 (int): First control qubit index
            control_qubit2 (int): Second control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit1, control_qubit2, target_qubit)
        self._validate_qubit(control_qubit1)
        self._validate_qubit(control_qubit2)
        self._validate_qubit(target_qubit)
        self.CCX(control_qubit1, control_qubit2, target_qubit)  # type: ignore

    def cswap(self, control_qubit: int, target_qubit1: int, target_qubit2: int):
        """
        Apply a controlled SWAP (Fredkin) gate with the specified control and target qubits.

        Args:
            control_qubit (int): Control qubit index
            target_qubit1 (int): First target qubit index (to be swapped)
            target_qubit2 (int): Second target qubit index (to be swapped)
        """
        self._validate_unique_qubits(control_qubit, target_qubit1, target_qubit2)
        self._validate_qubit(control_qubit)
        self._validate_qubit(target_qubit1)
        self._validate_qubit(target_qubit2)
        self.CSWAP(control_qubit, target_qubit1, target_qubit2)  # type: ignore

    def rccx(self, control_qubit1: int, control_qubit2: int, target_qubit: int) -> None:
        """
        Apply a relative-phase Toffoli (RCCX) gate.

        The RCCX gate implements the same truth table as CCX but uses a
        relative-phase decomposition that requires fewer CX gates.

        Args:
            control_qubit1 (int): First control qubit index
            control_qubit2 (int): Second control qubit index
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(control_qubit1, control_qubit2, target_qubit)
        self._validate_qubit(control_qubit1)
        self._validate_qubit(control_qubit2)
        self._validate_qubit(target_qubit)
        self.RCCX(control_qubit1, control_qubit2, target_qubit)  # type: ignore

    def mcx(self, control_qubits: list[int], target_qubit: int):
        """
        Apply a multi-controlled X (MCX) gate.

        Args:
            control_qubits (list[int]): list of control qubit indices
            target_qubit (int): Target qubit index
        """
        self._validate_unique_qubits(*(control_qubits + [target_qubit]))
        for ctrl in control_qubits:
            self._validate_qubit(ctrl)
        self._validate_qubit(target_qubit)
        self.MCX(control_qubits, target_qubit)  # type: ignore

    def reset(self, qubit: int) -> None:
        """Reset a qubit to zero, discarding its previous quantum state."""
        from ..icr.circuitoperation import ResetOperation

        self._validate_qubit(qubit)
        self.add_operation(ResetOperation(qubit))

    def barrier(self, *qubits: int):
        self._validate_unique_qubits(*qubits)
        for qubit in qubits:
            self._validate_qubit(qubit)
        self.BARRIER(*qubits)  # type: ignore

    def measure(self, qubit: int | list[int], clbit: int | list[int]):
        if isinstance(qubit, list) and isinstance(clbit, list):
            if len(qubit) != len(clbit):
                raise CircuitError(
                    f"Qubit and clbit lists must have the same length. "
                    f"Got {len(qubit)} qubits and {len(clbit)} classical bits."
                )
            for q, c in zip(qubit, clbit):
                self._validate_qubit(q)
                self._validate_clbit(c)
                self.MEASURE(q, c)  # type: ignore
        elif isinstance(qubit, list) or isinstance(clbit, list):
            raise CircuitError(
                "Both qubit and clbit must be either integers or lists. "
                f"Got qubit type: {type(qubit).__name__}, clbit type: {type(clbit).__name__}"
            )
        else:
            self._validate_qubit(qubit)
            self._validate_clbit(clbit)
            self.MEASURE(qubit, clbit)  # type: ignore

    def measure_all(self):
        for qubit in range(self.icr.num_qubits):
            self.measure(qubit, qubit)

    def remove_operation(self, upto: int = 1):
        self.icr._remove_operation(upto)

    def to_qasm(
        self,
        parameters: Iterable[float] | Mapping[Any, float] | None = None,
    ) -> str:
        """Return the circuit as OpenQASM 2 text.

        OpenQASM 2 has no free parameters. A template with parameters (such
        as ``uccsd_ansatz``) must receive their values here, in the order of
        :attr:`parameters` or as a ``{parameter: value}`` mapping, or be
        bound first with :func:`qpiai_quantum.algorithms.opt.bind_parameters`.
        Exporting it unbound raises ``ValueError``.

        Args:
            parameters: A value for every parameter: a vector of exactly
                ``len(circuit.parameters)`` finite numbers, or a mapping.

        Returns:
            The OpenQASM 2 program.
        """
        from qpiai_quantum.iem.qasm.v2.exporter import QASM2

        circuit = self
        if parameters is not None:
            from ..algorithms.opt.parameters import bind_parameters

            circuit = bind_parameters(self, parameters)
        return QASM2.generate(circuit)

    def draw(
        self,
        filename: str | None = None,
        fold: int = 16,
        theme: str = "light",
        dpi: int = 200,
        use_mathtext: bool = True,
    ) -> "Figure":
        """Draw the circuit with matplotlib and return the figure.

        In a notebook, a returned figure is displayed once; in a script it is
        only created, so it can be saved or shown on demand.

        Args:
            filename: If given, also save the drawing to this path. The format
                follows the file extension (for example ``.png``, ``.svg``,
                ``.pdf``).
            fold: Layout units per row. Longer circuits wrap onto further rows
                of the same figure; ``-1`` draws a single row.
            theme: "light" or "dark".
            dpi: Resolution used when saving to ``filename``.
            use_mathtext: Render labels with Matplotlib's Mathtext engine.

        Returns:
            The matplotlib figure.
        """
        from qpiai_quantum.visualization.matplotlib_visualizer.visualizer import (
            MatplotlibVisualizer,
        )

        figure = MatplotlibVisualizer.draw_icr(
            self.icr, theme=theme, use_mathtext=use_mathtext, fold=fold
        )
        if filename is not None:
            figure.savefig(filename, dpi=dpi, bbox_inches="tight")
        return figure

    def show(
        self, theme: str = "light", dpi: int = 200, use_mathtext: bool = True
    ) -> "Figure":
        """Display the circuit drawing and return the figure.

        .. deprecated:: Use :meth:`draw`, which returns the figure without
           displaying it, so it also works in scripts.
        """
        import warnings

        from qpiai_quantum.visualization.matplotlib_visualizer.visualizer import (
            MatplotlibVisualizer,
        )

        warnings.warn(
            "Circuit.show() is deprecated; use Circuit.draw(), which returns the "
            "figure (displayed automatically as a notebook cell's last line).",
            DeprecationWarning,
            stacklevel=2,
        )
        return MatplotlibVisualizer.plot_icr(
            self.icr, theme=theme, dpi=dpi, use_mathtext=use_mathtext
        )

    def run(
        self,
        shots: int = 1024,
        experiment_name: str = "Default Experiment",
        need_statevector: bool | None = None,
        need_density_matrix: bool | None = None,
        device_name: str = "QpiAI-QSV-Simulator",
        reverse_bits: bool = False,
        parameters: Iterable[float] | Mapping[Any, float] | None = None,
        **kwargs,
    ) -> Union["JobResult", "BaseQuantumResult"]:
        """Execute the circuit with backend-aware result defaults.

        Devices are loaded from the QpiAI backend. Omitted result flags request
        the device's configured default results (for example a density matrix on
        QDM backends, and both statevector and density matrix on QTN). Explicit
        boolean values take precedence, and requesting a result the device cannot
        return raises ``ValueError``.

        A template with parameters (such as ``uccsd_ansatz``) runs only with
        values for them: pass ``parameters`` (a vector in the order of
        :attr:`parameters`, or a ``{parameter: value}`` mapping) or bind them
        first with :func:`qpiai_quantum.algorithms.opt.bind_parameters`. An
        unbound template raises ``ValueError`` on every device.
        """
        if "execution_kind" in kwargs or "result_transport" in kwargs:
            raise TypeError(
                "execution_kind and result_transport are not supported by this SDK"
            )
        from ..algorithms.opt.parameters import bind_parameters, require_bound
        from ..jobmanager import ExecutionEngine
        from ..jobmanager.backend import resolve_execution_request

        if "backend" in kwargs:
            raise TypeError("backend is no longer supported. Pass device_name instead.")
        circuit = self if parameters is None else bind_parameters(self, parameters)
        require_bound(
            circuit,
            "run the circuit",
            "Pass the values as run(parameters=[...]), or bind them first with "
            "qpiai_quantum.algorithms.opt.bind_parameters(circuit, values).",
        )
        request = resolve_execution_request(
            device_name,
            method=kwargs.pop("method", None),
            need_statevector=need_statevector,
            need_density_matrix=need_density_matrix,
            access_token=kwargs.get("access_token"),
        )
        device = request.device
        need_statevector = request.need_statevector
        need_density_matrix = request.need_density_matrix
        if device_name == "QpiAI-QSV-Local":
            from ..authentication.user import get_user

            user = get_user()
            if user is None or not user.name or (not user.email):
                raise ValueError(
                    "Authentication required. Call QpiAIQuantumAuth.login(api_key) first."
                )
            simulator = StatevectorSimulator()
            result = simulator.run(circuit, shots=shots, name=experiment_name)
            if reverse_bits and result.counts:
                result.counts = {
                    bitstring[::-1]: count for bitstring, count in result.counts.items()
                }
            return result
        circuit_name = kwargs.pop("circuit_name", None)
        overwrite = kwargs.pop("overwrite", True)
        timeout = kwargs.pop("timeout", 500)
        method = device.method
        if circuit_name is None:
            import uuid

            circuit_name = f"{self.name}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        device_name = kwargs.pop("device_name", device_name)
        job_result = ExecutionEngine.execute_circuit(
            circuit=circuit,
            shots=shots,
            need_density_matrix=need_density_matrix,
            need_statevector=need_statevector,
            experiment_name=experiment_name,
            circuit_name=circuit_name,
            overwrite=overwrite,
            timeout=timeout,
            method=method,
            device_name=device_name,
            **kwargs,
        )
        if reverse_bits and job_result.counts:
            job_result.counts = {
                bitstring[::-1]: count for bitstring, count in job_result.counts.items()
            }
        return job_result

    @staticmethod
    def get_job_status(job_id: str) -> dict[str, Any] | None:
        from ..jobmanager import JobManager

        job_manager = JobManager()
        return job_manager.get_job_status(job_id)

    @staticmethod
    def check_job_status(job_id: str) -> dict[str, Any] | None:
        return Circuit.get_job_status(job_id)

    @staticmethod
    def get_job_results(job_id: str) -> "JobResult":
        from ..jobmanager import JobManager

        job_manager = JobManager()
        return job_manager.get_job_results(job_id)

    @staticmethod
    def cancel_job(job_id: str) -> dict[str, Any]:
        from ..jobmanager import JobManager

        job_manager = JobManager()
        return job_manager.cancel_job(job_id)

    @staticmethod
    def delete_job(job_id: str) -> dict[str, Any]:
        from ..jobmanager import JobManager

        job_manager = JobManager()
        return job_manager.delete_job(job_id)

    @staticmethod
    def get_current_job() -> dict[str, Any] | None:
        from ..jobmanager import JobManager

        job_manager = JobManager()
        return job_manager.get_current_job()

    @staticmethod
    def get_job_history(
        period: str | None = None,
        status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        from ..jobmanager import JobManager

        job_manager = JobManager()
        return job_manager.get_job_history(period, status, page, page_size)

    @staticmethod
    def list_jobs(
        period: str | None = None,
        status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        return Circuit.get_job_history(period, status, page, page_size)

    def depth(self) -> int:
        if not self.icr.evolve:
            return 0

        qubit_depths = [0] * self.icr.num_qubits
        for operation in self.icr.evolve:
            if operation.operation_type == OperationType.BARRIER:
                continue
            if operation.operation_type == OperationType.MEASURE:
                continue

            involved_qubits = operation.qubits if operation.qubits else []

            if not involved_qubits:
                continue

            max_depth = max(qubit_depths[q] for q in involved_qubits)
            for q in involved_qubits:
                qubit_depths[q] = max_depth + 1

        return max(qubit_depths) if qubit_depths else 0

    def size(self) -> int:
        return len(self.icr.evolve)

    @property
    def num_qubits(self) -> int:
        return self.icr.num_qubits

    @property
    def num_clbits(self) -> int:
        return self.icr.num_clbits

    def list_gates(self) -> dict:
        # NOTE: Clifford gates set
        clifford_gate_names = {
            "H",
            "X",
            "Y",
            "Z",
            "S",
            "SDG",
            "SX",
            "CX",
            "CY",
            "CZ",
            "SWAP",
            "ISWAP",
            "ID",
        }

        stats: dict[str, Any] = {
            "total_operations": 0,
            "total_gates": 0,
            "single_qubit_gates": 0,
            "two_qubit_gates": 0,
            "multi_qubit_gates": 0,
            "clifford_gates": 0,
            "non_clifford_gates": 0,
            "parametric_gates": 0,
            "measurements": 0,
            "barriers": 0,
            "gate_counts": {},
        }

        for operation in self.icr.evolve:
            stats["total_operations"] += 1
            gate_name = operation.__class__.__name__
            if "Gate" in gate_name:
                gate_name = gate_name.replace("Gate", "")
            elif "Operation" in gate_name:
                gate_name = gate_name.replace("Operation", "")

            if operation.operation_type == OperationType.MEASURE:
                stats["measurements"] += 1
                stats["gate_counts"]["MEASURE"] = (
                    stats["gate_counts"].get("MEASURE", 0) + 1
                )
            elif operation.operation_type == OperationType.BARRIER:
                stats["barriers"] += 1
                stats["gate_counts"]["BARRIER"] = (
                    stats["gate_counts"].get("BARRIER", 0) + 1
                )
            else:
                stats["total_gates"] += 1
                stats["gate_counts"][gate_name.upper()] = (
                    stats["gate_counts"].get(gate_name.upper(), 0) + 1
                )
                num_qubits = len(operation.qubits) if operation.qubits else 0
                if num_qubits == 1:
                    stats["single_qubit_gates"] += 1
                elif num_qubits == 2:
                    stats["two_qubit_gates"] += 1
                elif num_qubits >= 3:
                    stats["multi_qubit_gates"] += 1
                if gate_name.upper() in clifford_gate_names:
                    stats["clifford_gates"] += 1
                else:
                    stats["non_clifford_gates"] += 1
                if operation.params and len(operation.params) > 0:
                    stats["parametric_gates"] += 1

        return stats
