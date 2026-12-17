from qpiai_quantum.icr.icr import IntermediateCircuitRepresentation as ICR
from qpiai_quantum.circuit.circuit import Circuit
from .plotter import Plotter
from qpiai_quantum.icr.circuitoperation import OperationType
from typing import Any
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from qpiai_quantum.icr.parameter import format_angle

DEFAULT_FOLD = 16
"""Layout units per row before a circuit drawing wraps."""


class MatplotlibVisualizer:
    """
    Creates a matplotlib visualization of the circuit or ICR
    """

    @staticmethod
    def _target_gate_label(gate_name: str) -> str:
        controlled_gate_labels = {
            "CX": "X",
            "CY": "Y",
            "CZ": "Z",
            "CP": "P",
            "CCX": "X",
            "MCX": "X",
            "id": "I",
            "ID": "I",
        }
        return controlled_gate_labels.get(gate_name, gate_name)

    @staticmethod
    def plot_icr(
        icr: Circuit | ICR,
        theme: str = "light",
        dpi: int = 200,
        use_mathtext: bool = True,
        fold: int = DEFAULT_FOLD,
    ) -> Figure:
        """Draw the circuit, display it, and return the figure.

        In IPython the figure is shown as a PNG rendered at ``dpi``; elsewhere
        ``plt.show()`` is called. Arguments are those of :meth:`draw_icr`.
        """
        fig = MatplotlibVisualizer.draw_icr(
            icr, theme=theme, use_mathtext=use_mathtext, fold=fold
        )
        try:
            import io
            from IPython.display import display, Image
            from PIL import Image as PILImage

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            buf.seek(0)
            actual_width = PILImage.open(buf).width
            # Display at the figure's natural size; the extra pixels add sharpness.
            display(Image(data=buf.getvalue(), width=int(actual_width * 100 / dpi)))
        except ImportError:
            plt.show()
        plt.close(fig)
        return fig

    @staticmethod
    def draw_icr(
        icr: Circuit | ICR,
        theme: str = "light",
        use_mathtext: bool = True,
        fold: int = DEFAULT_FOLD,
    ) -> Figure:
        """Draw the circuit or ICR on one matplotlib figure and return it.

        Args:
            icr: The circuit or ICR to draw.
            theme: "light" or "dark".
            use_mathtext: Render labels with Matplotlib's Mathtext engine.
            fold: Layout units per row; longer circuits wrap onto further rows
                of the same figure. ``-1`` draws a single row.

        Returns:
            The figure. It is removed from pyplot's figure list under inline
            notebook backends so that returning it displays it once.
        """
        if (
            isinstance(fold, bool)
            or not isinstance(fold, int)
            or (fold <= 0 and fold != -1)
        ):
            raise ValueError("fold must be a positive integer or -1")

        if not isinstance(icr, Circuit) and not isinstance(icr, ICR):
            raise TypeError(
                f"Cannot visualize object of type {type(icr)}, expected a Circuit or ICR object."
            )

        if isinstance(icr, Circuit):
            icr = icr.icr

        # Track the layer index for each qubit to form strict vertical columns
        layer_per_qubit = [0] * (icr.num_qubits + icr.num_clbits)
        layers: list[Any] = []

        for op in icr.evolve:
            op_dict = op.to_json()
            qubits = op_dict.get("qubits") or []

            if op_dict["operation_type"] == OperationType.MEASURE.value:
                affected = list(range(qubits[0], icr.num_qubits)) if qubits else []
            elif op_dict["operation_type"] == OperationType.BARRIER.value:
                affected = qubits
            elif op_dict["operation_type"] in (
                OperationType.N_QUBIT_NON_PARAMETRIC.value,
                OperationType.N_QUBIT_PARAMETRIC.value,
                OperationType.OPERATION.value,
                OperationType.SWAP.value,
            ):
                affected = list(range(min(qubits), max(qubits) + 1)) if qubits else []
            else:
                affected = []

            if affected:
                layer_idx = max(layer_per_qubit[q] for q in affected)
            else:
                layer_idx = max(layer_per_qubit) if layer_per_qubit else 0

            while len(layers) <= layer_idx:
                layers.append([])

            layers[layer_idx].append(op_dict)

            for q in affected:
                layer_per_qubit[q] = layer_idx + 1

        operations_with_positions = []
        columns: list[tuple[float, float]] = []  # (left edge, width) per layer
        current_x = 0.5

        for layer in layers:
            max_step = 0.0

            for op in layer:
                step = Plotter.STANDARD_COLUMN_WIDTH
                if op["operation_type"] == OperationType.N_QUBIT_NON_PARAMETRIC.value:
                    gate_label = MatplotlibVisualizer._target_gate_label(
                        op["gate_name"]
                    )
                    if (
                        len(op.get("qubits", [])) == 1
                        and gate_label.upper()
                        in Plotter.SQUARE_SAFE_SINGLE_QUBIT_LABELS
                    ):
                        step = Plotter.COMPACT_COLUMN_WIDTH
                    else:
                        calc_step = Plotter.operation_column_width_for_label(
                            gate_label, use_mathtext=use_mathtext
                        )
                        step = max(step, calc_step)
                elif op["operation_type"] == OperationType.N_QUBIT_PARAMETRIC.value:
                    gate_label = MatplotlibVisualizer._target_gate_label(
                        op["gate_name"]
                    )
                    params = op.get("params")
                    if params:
                        calc_step = Plotter.operation_column_width_for_label(
                            gate_label,
                            use_mathtext=use_mathtext,
                            parameter=format_angle(params[0]),
                        )
                        step = max(step, calc_step)
                    else:
                        calc_step = Plotter.operation_column_width_for_label(
                            gate_label, use_mathtext=use_mathtext
                        )
                        step = max(step, calc_step)
                elif op["operation_type"] == OperationType.OPERATION.value:
                    calc_step = Plotter.operation_column_width_for_label(
                        op["gate_name"], use_mathtext=use_mathtext
                    )
                    step = max(step, calc_step)

                max_step = max(max_step, step)

            x_pos = current_x + max_step / 2
            columns.append((current_x, max_step))
            for op in layer:
                operations_with_positions.append((op, x_pos))

            current_x += max_step

        has_measurements = any(
            op["operation_type"] == OperationType.MEASURE.value
            for op, _ in operations_with_positions
        )

        # Wrap whole columns: a row ends before the column that would cross
        # fold, so no gate is split or pushed under the qubit labels.
        row_starts = [columns[0][0] if columns else 0.5]
        row_end = row_starts[0]
        for left, width in columns:
            if (
                fold != -1
                and left + width - row_starts[-1] > fold
                and left > row_starts[-1]
            ):
                row_starts.append(left)
            row_end = max(row_end, left + width)
        row_bounds = row_starts[1:] + [row_end]
        num_rows = len(row_starts)
        rows: list[Any] = [[] for _ in range(num_rows)]
        for op, x_pos in operations_with_positions:
            row_index = sum(1 for start in row_starts[1:] if x_pos >= start)
            rows[row_index].append((op, x_pos))
        row_width = max(end - start for start, end in zip(row_starts, row_bounds))
        break_point = row_width

        fig, row_axes = plt.subplots(num_rows, 1, squeeze=False)
        axes = list(row_axes[:, 0])
        current_width = row_width
        for ax, row, row_start in zip(axes, rows, row_starts):
            plotter = Plotter(
                current_width,
                icr.num_qubits,
                break_point,
                num_rows,
                use_mathtext=use_mathtext,
                ax=ax,
            )
            plotter.set_theme(theme)

            plotter.draw_qubit_wires(0, current_width + 1, icr.num_qubits)
            if has_measurements:
                plotter.draw_clbit_wires(0, current_width + 1, icr.num_qubits + 1)

            for op, x_pos in row:
                MatplotlibVisualizer._draw_operation(
                    plotter, op, x_pos - row_start + 0.5, icr.num_qubits
                )

        Plotter.fit_figure(fig, axes)
        if "inline" in matplotlib.get_backend():
            plt.close(fig)
        return fig

    @staticmethod
    def _draw_operation(
        plotter: Plotter, op: dict[str, Any], x: float, num_qubits: int
    ) -> None:
        """Draw one serialized operation at horizontal position x."""
        operation_type = op["operation_type"]
        if operation_type == OperationType.N_QUBIT_NON_PARAMETRIC.value:
            gate_name = MatplotlibVisualizer._target_gate_label(op["gate_name"])
            plotter.draw_n_qubit_gate(x, op["qubits"], gate_name)
        elif operation_type == OperationType.N_QUBIT_PARAMETRIC.value:
            gate_name = MatplotlibVisualizer._target_gate_label(op["gate_name"])
            plotter.draw_n_qubit_gate(x, op["qubits"], gate_name, op["params"])
        elif operation_type == OperationType.SWAP.value:
            qubits = op["qubits"]
            if len(qubits) == 2:
                plotter.draw_swap(x, qubits[0], qubits[1])
            elif len(qubits) == 3:
                plotter.draw_controlled_swap(x, qubits[0], qubits[1], qubits[2])
            else:
                plotter.draw_multi_qubit_gate(x, qubits, op["gate_name"])
        elif operation_type == OperationType.MEASURE.value:
            clbit = op["clbits"][0] if op.get("clbits") else 0
            plotter.draw_measure(x, op["qubits"][0], num_qubits, clbit)
        elif operation_type == OperationType.BARRIER.value:
            for q in op["qubits"]:
                plotter.draw_barrier(x, q)
        elif operation_type == OperationType.OPERATION.value:
            plotter.draw_multi_qubit_gate(x, op["qubits"], op["gate_name"])
