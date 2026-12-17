import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.patches import Rectangle, Circle, Arc
import numpy as np
from typing import Any, Optional, cast
import re
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.figure import Figure
from matplotlib.cbook import is_math_text
from matplotlib.font_manager import FontProperties
from qpiai_quantum.icr.parameter import format_angle


class Plotter:
    """
    An abstraction to which directly plots operations on a matplotlib graph to generate
    circuit visualizations.
    """

    SQUARE_SAFE_SINGLE_QUBIT_LABELS = {
        "H",
        "I",
        "S",
        "SDG",
        "SX",
        "T",
        "TDG",
        "X",
        "Y",
        "Z",
    }
    COMPACT_COLUMN_WIDTH = 0.8
    STANDARD_COLUMN_WIDTH = 1.1
    CUSTOM_OPERATION_PADDING = 0.2

    INCHES_PER_UNIT = 0.65
    """Drawing scale: one layout unit is this many inches for every circuit.

    Gate labels are set in points, so boxes measured in layout units only
    fit their labels if the scale between the two is fixed.
    """
    GATE_FONT_SIZE = 13
    LABEL_PADDING = 0.25
    MIN_OPERATION_WIDTH = 0.65
    _MEASURING_RENDERER = RendererAgg(1, 1, 72)  # 72 dpi: one pixel per point

    @staticmethod
    def _text_width_units(text: str, fontsize: float) -> float:
        """Return the rendered width of text in layout units."""
        width, _, _ = Plotter._MEASURING_RENDERER.get_text_width_height_descent(
            text, FontProperties(size=fontsize), ismath=is_math_text(text)
        )
        return width / 72 / Plotter.INCHES_PER_UNIT

    @staticmethod
    def operation_width_for_label(
        label: str, use_mathtext: bool = True, parameter: str | None = None
    ) -> float:
        """Return the box width that fits the label as it will be drawn.

        Args:
            label: Gate or operation label.
            use_mathtext: Whether labels are rendered with Mathtext.
            parameter: Formatted parameter shown as a subscript, if any.
        """
        text = (
            Plotter.format_label(label, use_mathtext)
            if parameter is None
            else Plotter.format_parametric_label(label, parameter, use_mathtext)
        )
        measured = Plotter._text_width_units(text, Plotter.GATE_FONT_SIZE)
        return max(Plotter.MIN_OPERATION_WIDTH, measured + Plotter.LABEL_PADDING)

    @staticmethod
    def operation_column_width_for_label(
        label: str, use_mathtext: bool = True, parameter: str | None = None
    ) -> float:
        """Return the horizontal span a labelled box occupies in the layout."""
        return (
            Plotter.operation_width_for_label(label, use_mathtext, parameter)
            + Plotter.CUSTOM_OPERATION_PADDING
        )

    def __init__(
        self,
        max_depth,
        num_qubits,
        break_point,
        num_broken_circuit,
        scale=1,
        use_mathtext: bool = True,
        ax: Axes | None = None,
    ):
        """Prepare a drawing surface.

        Args:
            ax: Axes to draw on. A new figure is created when omitted.
        """
        self.theme = "light"
        self.max_depth = max_depth
        self.num_qubits = num_qubits
        self.scale = scale
        self.break_point = break_point
        self.num_broken_circuit = num_broken_circuit
        self.min_gate_width = 0.8  # Minimum width for each gate
        self.single_gate_height = 0.6
        self.square_gate_size = self.single_gate_height
        self.square_safe_single_qubit_labels = self.SQUARE_SAFE_SINGLE_QUBIT_LABELS
        self.use_mathtext = use_mathtext
        self.gate_linewidth = 1.2
        self.control_linewidth = 1.2
        self.connector_linewidth = 1.2
        self.gate_font_size = self.GATE_FONT_SIZE
        self.gate_text_stroke_width = 0.05

        self.lightStyleOptions = {
            "bg_color": "#ffffff",
            "font_size": 10,
            "font_family": "Times New Roman",
            "qubit_wires": {
                "primary": "#ababab",
                "label": "#1a1a1a",
            },
            "cbit_wires": {
                "primary": "#ababab",
                "label": "#1a1a1a",
            },
            "one_qubit_gate_color": {
                "primary": "#CB2E92",
                "label": "#CB2E92",
            },
            "two_qubit_gate_color": {
                "primary": "#245EAF",
                "line": "#245EAF",
                "label": "#245EAF",
            },
            "three_qubit_gate_color": {
                "primary": "#0B192C",
                "line": "#0B192C",
                "label": "#0B192C",
            },
            "measurement_color": {
                "primary": "#1a1a1a",
                "line": "#1a1a1a",
                "label": "#1a1a1a",
            },
            "barrier_color": "#e0c4b0",  # Slightly darker color
        }

        self.darkStyleOptions = {
            "bg_color": "#ffffff",
            "font_size": 10,
            "font_family": "Times New Roman",
            "qubit_wires": {
                "primary": "#ababab",
                "label": "#ababab",
            },
            "cbit_wires": {
                "primary": "#ababab",
                "label": "#ababab",
            },
            "one_qubit_gate_color": {
                "primary": "#FF6500",
                "label": "#FF6500",
            },
            "two_qubit_gate_color": {
                "primary": "#245EAF",
                "line": "#245EAF",
                "label": "#245EAF",
            },
            "three_qubit_gate_color": {
                "primary": "#0B192C",
                "line": "#0B192C",
                "label": "#0B192C",
            },
            "measurement_color": {
                "primary": "#1a1a1a",
                "line": "#1a1a1a",
                "label": "#1a1a1a",
            },
            "barrier_color": "#e0c4b0",  # Slightly darker color
        }

        self.styleOptions = (
            self.lightStyleOptions if self.theme == "light" else self.darkStyleOptions
        )

        # self.special_maps = {
        #     "iSWAP":
        # }

        self.fig_width = self.break_point + 1 * self.scale
        self.fig_height = self.num_qubits * self.scale

        self._initialize_figure(ax)

    def _gate_text_options(self, color: str) -> dict:
        """Return shared text options for symbols drawn inside gates."""
        return {
            "fontsize": self.gate_font_size,
            "fontweight": "normal",
            "path_effects": [
                path_effects.Stroke(
                    linewidth=self.gate_text_stroke_width,
                    foreground=color,
                ),
                path_effects.Normal(),
            ],
        }

    def _initialize_figure(self, ax: Axes | None = None):
        """Initialize the figure and axes, or style the given axes."""
        self.fig: Figure
        self.ax: Any
        if ax is None:
            self.fig, self.ax = plt.subplots(figsize=(self.fig_width, self.fig_height))
        else:
            self.ax = ax
            self.fig = cast(Figure, ax.figure)

        self.ax.set_facecolor(self.styleOptions["bg_color"])
        self.ax.spines["top"].set_visible(False)
        self.ax.spines["left"].set_visible(False)
        self.ax.spines["bottom"].set_visible(False)
        self.ax.spines["right"].set_visible(False)
        self.ax.axes.get_xaxis().set_visible(False)
        self.ax.axes.get_yaxis().set_visible(False)
        self.ax.set_aspect("equal", adjustable="box")

    def set_theme(self, theme: str):
        self.theme = theme
        self.styleOptions = (
            self.lightStyleOptions if self.theme == "light" else self.darkStyleOptions
        )

    @staticmethod
    def _mathtext_expression(label: str) -> str:
        normalized = label.strip()

        if normalized.startswith("$") and normalized.endswith("$"):
            return normalized[1:-1]

        replacements = {
            "Sdg": r"\mathrm{S}^{\dagger}",
            "Tdg": r"\mathrm{T}^{\dagger}",
            "SX": r"\sqrt{\mathrm{X}}",
        }
        if normalized in replacements:
            return replacements[normalized]

        register_match = re.fullmatch(r"([qc])(\d+)", normalized)
        if register_match:
            register, index = register_match.groups()
            return rf"\mathrm{{{register}}}_{{{index}}}"

        if any(token in normalized for token in ("\\", "_", "^")):
            normalized = normalized.replace(r"\theta", "θ")
            normalized = normalized.replace(r"\phi", "φ")
            normalized = normalized.replace(r"\lambda", "λ")
            normalized = normalized.replace(r"\gamma", "γ")
            normalized = normalized.replace(r"\alpha", "α")
            normalized = normalized.replace(r"\beta", "β")
            normalized = normalized.replace(r"\pi", "π")
            return normalized

        safe_label = normalized.replace("{", r"\{").replace("}", r"\}")
        safe_label = safe_label.replace(" ", r"\ ")
        return rf"\mathrm{{{safe_label}}}"

    @staticmethod
    def _plain_unicode_label(label: str) -> str | None:
        """Return an upright plain-text label for simple Greek Mathtext labels."""
        normalized = label.strip()
        greek_replacements = {
            r"\alpha": "α",
            r"\beta": "β",
            r"\gamma": "γ",
            r"\theta": "θ",
            r"\phi": "φ",
            r"\lambda": "λ",
            r"\pi": "π",
        }
        for command, glyph in greek_replacements.items():
            if normalized == command:
                return glyph

            subscript_match = re.fullmatch(
                rf"{re.escape(command)}_\{{?([0-9+\-=()]+)\}}?",
                normalized,
            )
            if subscript_match:
                return rf"{glyph}$_{{{subscript_match.group(1)}}}$"

        return None

    @staticmethod
    def format_label(label: str, use_mathtext: bool = True) -> str:
        """Return the text drawn for a gate or wire label."""
        if not use_mathtext or not label:
            return label
        plain_label = Plotter._plain_unicode_label(label)
        if plain_label is not None:
            return plain_label
        return f"${Plotter._mathtext_expression(label)}$"

    @staticmethod
    def format_parametric_label(
        label: str, parameter: str, use_mathtext: bool = True
    ) -> str:
        """Return the text drawn for a gate label with a parameter subscript."""
        if not use_mathtext:
            return f"${label}_{{{parameter}}}$"
        return f"${Plotter._mathtext_expression(label)}_{{{parameter}}}$"

    def _format_label(self, label: str) -> str:
        return self.format_label(label, self.use_mathtext)

    def _format_parametric_label(self, label: str, parameter: str) -> str:
        return self.format_parametric_label(label, parameter, self.use_mathtext)

    def operation_width(self, label: str, parameter: str | None = None) -> float:
        """Return the box width that fits the label as this plotter draws it."""
        return self.operation_width_for_label(label, self.use_mathtext, parameter)

    @staticmethod
    def fit_figure(fig: Figure, axes: list[Axes], row_gap: float = 0.3) -> None:
        """Give stacked rows common limits and one layout unit INCHES_PER_UNIT inches.

        Args:
            fig: Figure holding the rows.
            axes: Row axes, top to bottom.
            row_gap: Space between rows as a fraction of a row's height.
        """
        for ax in axes:
            ax.autoscale_view()
        x_min = min(ax.get_xlim()[0] for ax in axes)
        x_max = max(ax.get_xlim()[1] for ax in axes)
        y_min = min(ax.get_ylim()[0] for ax in axes)
        y_max = max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
        rows = len(axes)
        row_height = (y_max - y_min) * Plotter.INCHES_PER_UNIT
        fig.set_size_inches(
            (x_max - x_min) * Plotter.INCHES_PER_UNIT,
            row_height * (rows + (rows - 1) * row_gap),
        )
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=row_gap)

    def operation_column_width(self, label: str) -> float:
        """Return the horizontal span a custom operation occupies in the layout."""
        return self.operation_column_width_for_label(
            label, use_mathtext=self.use_mathtext
        )

    def draw_qubit_wires(self, x_start, x_end, num_qubits):
        """Draw quantum circuit wires."""
        for y in range(num_qubits):
            self.ax.plot(
                [x_start, (x_end)],
                [-y, -y],
                color=self.styleOptions["qubit_wires"]["primary"],
                lw=1.5,
                zorder=1,
            )
            self.ax.text(
                x_start - 0.5,
                -y,
                self._format_label(f"q{y}"),
                ha="right",
                va="center",
                color=self.styleOptions["qubit_wires"]["label"],
                zorder=1,
            )

    def draw_clbit_wires(self, x_start, x_end, y_pos):
        """Draw classical register as a single double line with number of bits as superscript."""
        y_bottom = -y_pos + 1  # Position at the bottom

        # Draw single set of parallel lines for all classical bits
        self.ax.plot(
            [x_start, x_end],
            [y_bottom, y_bottom],
            color=self.styleOptions["cbit_wires"]["primary"],
            lw=1.5,
            zorder=1,
        )
        self.ax.plot(
            [x_start, x_end],
            [y_bottom + 0.1, y_bottom + 0.1],
            color=self.styleOptions["cbit_wires"]["primary"],
            lw=1.5,
            zorder=1,
        )

        # Add classical register label with number of bits as superscript
        num_clbits = y_pos - 1  # Calculate number of classical bits
        clbit_label = f"c$^{num_clbits}$"
        if self.use_mathtext:
            clbit_label = rf"$\mathrm{{c}}^{{{num_clbits}}}$"
        self.ax.text(
            x_start - 0.5,
            y_bottom + 0.1,
            clbit_label,
            ha="right",
            va="center",
            color=self.styleOptions["cbit_wires"]["label"],
            zorder=1,
        )

    def draw_one_qubit_non_parametric(self, x, y, label):
        """Draw single qubit gate box with label."""
        if label.upper() in self.square_safe_single_qubit_labels:
            x_start = x - self.square_gate_size / 2
            width = self.square_gate_size
            height = self.square_gate_size
        else:
            width = self.operation_width(label)
            width = max(self.min_gate_width, width)
            x_start = x - width / 2
            height = self.single_gate_height

        rect = Rectangle(
            (x_start, -y - height / 2),
            width,
            height,
            fc="white",
            ec=self.styleOptions["one_qubit_gate_color"]["primary"],
            linewidth=self.gate_linewidth,
            zorder=2,
        )
        self.ax.add_patch(rect)
        self.ax.text(
            x,
            -y,
            self._format_label(label),
            ha="center",
            va="center",
            color=self.styleOptions["one_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["one_qubit_gate_color"]["label"]
            ),
        )

    def draw_one_qubit_parametric(self, x, y, label, parameter):
        """Draw parametric single qubit gate."""
        width = self.operation_width(label, parameter)
        width = max(self.min_gate_width, width)
        x_start = x - width / 2
        height = self.single_gate_height

        rect = Rectangle(
            (x_start, -y - height / 2),
            width,
            height,
            fc="white",
            ec=self.styleOptions["one_qubit_gate_color"]["primary"],
            linewidth=self.gate_linewidth,
            zorder=2,
        )
        self.ax.add_patch(rect)
        self.ax.text(
            x,
            -y,
            self._format_parametric_label(label, parameter),
            ha="center",
            va="center",
            color=self.styleOptions["one_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["one_qubit_gate_color"]["label"]
            ),
        )

    def draw_two_qubit_non_parametric(self, x, control_y, target_y, label):
        """Draw two qubit gate with control and target."""
        # Draw vertical line
        self.ax.plot(
            [x, x],
            [-control_y, -target_y],
            color=self.styleOptions["two_qubit_gate_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )

        # Draw control point
        self.ax.add_patch(
            Circle(
                (x, -control_y),
                0.08,  # Smaller size
                fc=self.styleOptions["two_qubit_gate_color"]["primary"],  # Darker color
                ec=self.styleOptions["two_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )
        # Draw target
        self.ax.add_patch(
            Circle(
                (x, -target_y),
                0.25,  # Bigger size
                fc="white",
                ec=self.styleOptions["two_qubit_gate_color"]["primary"],
                linewidth=self.gate_linewidth,
                zorder=2,
            )
        )
        self.ax.text(
            x,
            -target_y,
            self._format_label(label),
            ha="center",
            va="center",
            color=self.styleOptions["two_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["two_qubit_gate_color"]["label"]
            ),
        )

    def draw_two_qubit_parametric(self, x, control_y, target_y, label, parameter):
        """Draw parametric two qubit gate."""
        # Draw vertical line
        self.ax.plot(
            [x, x],
            [-control_y, -target_y],
            color=self.styleOptions["two_qubit_gate_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )
        # Draw control point
        self.ax.add_patch(
            Circle(
                (x, -control_y),
                0.08,  # Smaller size
                fc=self.styleOptions["two_qubit_gate_color"]["primary"],  # Darker color
                ec=self.styleOptions["two_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )

        # Draw target as a wider rectangle
        width = self.operation_width(label, parameter)
        width = max(0.9, width)

        rect = Rectangle(
            (x - width / 2, -target_y - 0.35),
            width,
            0.7,  # Wider rectangle
            fc="white",
            ec=self.styleOptions["two_qubit_gate_color"]["primary"],
            linewidth=self.gate_linewidth,
            zorder=2,
        )
        self.ax.add_patch(rect)
        self.ax.text(
            x,
            -target_y,
            self._format_parametric_label(label, parameter),
            ha="center",
            va="center",
            color=self.styleOptions["two_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["two_qubit_gate_color"]["label"]
            ),
        )

    def draw_three_qubit_non_parametric(
        self, x, control1_y, control2_y, target_y, label
    ):
        """Draw three qubit gate with two controls and target."""
        # Draw vertical lines
        self.ax.plot(
            [x, x],
            [
                -min(control1_y, control2_y, target_y),
                -max(control1_y, control2_y, target_y),
            ],
            color=self.styleOptions["three_qubit_gate_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )
        # Draw control points
        self.ax.add_patch(
            Circle(
                (x, -control1_y),
                0.08,  # Smaller size
                fc=self.styleOptions["three_qubit_gate_color"][
                    "primary"
                ],  # Darker color
                ec=self.styleOptions["three_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )
        self.ax.add_patch(
            Circle(
                (x, -control2_y),
                0.08,  # Smaller size
                fc=self.styleOptions["three_qubit_gate_color"][
                    "primary"
                ],  # Darker color
                ec=self.styleOptions["three_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )
        # Draw target
        self.ax.add_patch(
            Circle(
                (x, -target_y),
                0.25,  # Bigger size
                fc="white",
                ec=self.styleOptions["three_qubit_gate_color"]["primary"],
                linewidth=self.gate_linewidth,
                zorder=2,
            )
        )
        self.ax.text(
            x,
            -target_y,
            self._format_label(label),
            ha="center",
            va="center",
            color=self.styleOptions["three_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["three_qubit_gate_color"]["label"]
            ),
        )

    def draw_n_qubit_gate(
        self,
        x: float,
        qubits: list[int],
        label: str,
        params: list[float] | None = None,
    ):
        """Draw a gate that operates on n qubits with optional parameters."""
        if len(qubits) == 1:
            # Single qubit gate
            if params:
                self.draw_one_qubit_parametric(
                    x, qubits[0], label, format_angle(params[0])
                )
            else:
                self.draw_one_qubit_non_parametric(x, qubits[0], label)
        elif len(qubits) == 2:
            # Two qubit gate
            if params:
                self.draw_two_qubit_parametric(
                    x, qubits[0], qubits[1], label, format_angle(params[0])
                )
            else:
                self.draw_two_qubit_non_parametric(x, qubits[0], qubits[1], label)
        elif len(qubits) == 3:
            # Three qubit gate
            self.draw_three_qubit_non_parametric(
                x, qubits[0], qubits[1], qubits[2], label
            )
        else:
            # Multi-qubit gate - draw as a box covering all qubits
            min_y = min(qubits)
            max_y = max(qubits)
            self.draw_operation(x, min_y, max_y + 1, label)

    def draw_measure(self, x, qubit_y, clbit_y, target, basis="z"):
        """Draw measurement operation."""
        # Draw measurement box
        rect = Rectangle(
            (x - 0.45, -qubit_y - 0.3),
            0.9,
            0.6,  # Increased width
            fc="white",
            ec=self.styleOptions["measurement_color"]["primary"],
            linewidth=self.gate_linewidth,
            zorder=2,
        )
        self.ax.add_patch(rect)
        # Draw meter arc
        arc = Arc(
            (x, -qubit_y - 0.1),
            0.5,
            0.5,
            theta1=0,
            theta2=180,
            color=self.styleOptions["measurement_color"]["primary"],
            linewidth=self.connector_linewidth,
            zorder=2,
        )
        self.ax.add_patch(arc)
        # Draw line inside the semi-circle at an angle
        angle = np.deg2rad(45)  # 45 degrees
        line_length = 0.3  # Slightly shorter than the radius
        x_end = x + line_length * np.cos(angle)
        y_end = -qubit_y + line_length * np.sin(angle)
        self.ax.plot(
            [x, x_end],
            [-qubit_y - 0.1, y_end],
            color=self.styleOptions["measurement_color"]["primary"],
            linewidth=self.connector_linewidth,
            zorder=2,
        )
        # Draw vertical line to classical bit
        self.ax.plot(
            [x, x],
            [-qubit_y, -clbit_y],
            "--",
            color=self.styleOptions["measurement_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )
        # Draw basis of measurement in the left corner
        self.ax.text(
            x - 0.30,
            -qubit_y + 0.15,
            self._format_label(basis),
            ha="center",
            va="center",
            color=self.styleOptions["measurement_color"]["primary"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["measurement_color"]["primary"]
            ),
        )
        # Draw target value beside the dropdown on the clbit wire
        self.ax.text(
            x + 0.2,
            -clbit_y + 0.3,
            self._format_label(f"c{target}"),
            ha="left",
            va="center",
            color=self.styleOptions["measurement_color"]["primary"],
            zorder=3,
        )

    def draw_barrier(self, x, y):
        """Draw barrier line for a single qubit."""
        self.ax.plot(
            [x, x],
            [-y - 0.5, -y + 0.5],  # Extend from wire to +0.5 and -0.5
            color=self.styleOptions["barrier_color"],
            linewidth=4,  # Thicker line
            zorder=2,
        )

    def draw_reset(self, x, y):
        """Draw reset operation."""
        self.draw_one_qubit_non_parametric(x, y, r"$\vert 0 \rangle$")

    def draw_swap(self, x, y1, y2):
        """Draw swap operation."""
        # Draw vertical line
        self.ax.plot(
            [x, x],
            [-y1, -y2],
            color=self.styleOptions["two_qubit_gate_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )
        # Draw control point
        self.ax.add_patch(
            Circle(
                (x, -y1),
                0.08,  # Smaller size
                fc=self.styleOptions["two_qubit_gate_color"]["primary"],  # Darker color
                ec=self.styleOptions["two_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )
        # Draw target point
        self.ax.add_patch(
            Circle(
                (x, -y2),
                0.08,  # Smaller size
                fc=self.styleOptions["two_qubit_gate_color"]["primary"],  # Darker color
                ec=self.styleOptions["two_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )

    def draw_controlled_swap(self, x, control_y, swap_y1, swap_y2):
        """Draw a controlled swap (Fredkin) gate."""
        # Draw vertical line connecting all qubits
        self.ax.plot(
            [x, x],
            [-min(control_y, swap_y1, swap_y2), -max(control_y, swap_y1, swap_y2)],
            color=self.styleOptions["three_qubit_gate_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )
        # Draw control point
        self.ax.add_patch(
            Circle(
                (x, -control_y),
                0.08,  # Smaller size
                fc=self.styleOptions["three_qubit_gate_color"]["primary"],
                ec=self.styleOptions["three_qubit_gate_color"]["primary"],
                linewidth=self.control_linewidth,
                zorder=2,
            )
        )
        # Draw X symbols for swap
        self._draw_x_symbol(x, -swap_y1, 0.2)
        self._draw_x_symbol(x, -swap_y2, 0.2)

    def draw_operation(self, x, y_start, y_end, label):
        """Draw custom operation box."""
        height = y_end - y_start
        width = self.operation_width(label)
        rect = Rectangle(
            (x - width / 2, -y_end),
            width,
            height,  # Increased width
            fc="white",
            ec=self.styleOptions["one_qubit_gate_color"]["primary"],
            linewidth=self.gate_linewidth,
            zorder=2,
        )
        self.ax.add_patch(rect)
        self.ax.text(
            x,
            -(y_start + y_end) / 2,
            self._format_label(label),
            ha="center",
            va="center",
            color=self.styleOptions["one_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["one_qubit_gate_color"]["label"]
            ),
        )

    def _draw_x_symbol(self, x, y, size):
        """Helper method to draw X symbol for swap gates."""
        self.ax.plot(
            [x - size / 2, x + size / 2],
            [y - size / 2, y + size / 2],
            color=self.styleOptions["two_qubit_gate_color"]["primary"],
            linewidth=self.connector_linewidth,
            zorder=2,
        )
        self.ax.plot(
            [x - size / 2, x + size / 2],
            [y + size / 2, y - size / 2],
            color=self.styleOptions["two_qubit_gate_color"]["primary"],
            linewidth=self.connector_linewidth,
            zorder=2,
        )

    def draw_multi_qubit_gate(self, x, qubits, label):
        """Draw a box around multiple qubits for a multi-qubit gate."""
        min_y = min(qubits)
        max_y = max(qubits)

        # Draw vertical line connecting all qubits
        self.ax.plot(
            [x, x],
            [-min_y, -max_y],
            color=self.styleOptions["three_qubit_gate_color"]["line"],
            linewidth=self.connector_linewidth,
            zorder=1,
        )

        # Create a box spanning all qubits using the same width the scheduler uses.
        width = self.operation_width(label)
        height = max_y - min_y + 0.6  # Add padding
        rect = Rectangle(
            (x - width / 2, -max_y - 0.3),
            width,
            height,
            fc="white",
            ec=self.styleOptions["three_qubit_gate_color"]["primary"],
            linewidth=self.gate_linewidth,
            zorder=2,
        )
        self.ax.add_patch(rect)

        # Add label in the center
        self.ax.text(
            x,
            -(min_y + max_y) / 2,
            self._format_label(label),
            ha="center",
            va="center",
            color=self.styleOptions["three_qubit_gate_color"]["label"],
            zorder=3,
            **self._gate_text_options(
                self.styleOptions["three_qubit_gate_color"]["label"]
            ),
        )
