"""Decode JSON-safe quantum result artifacts into typed numeric values."""

import math
import re
from numbers import Integral, Real
from typing import Any, SupportsFloat, SupportsIndex, cast

import numpy as np

from .exceptions import InvalidResponseError
from .result_contract import (
    ContractValidationError,
    DensityMatrixData,
    decode_density_matrix_contract,
    decode_statevector_contract,
)


def decode_statevector(statevector: object) -> np.ndarray | None:
    """Decode a statevector into a flat complex NumPy array.

    Accepts the JSON contract's flat or column-shaped amplitude lists, and
    arrays already decoded from binary artifacts.
    """
    try:
        if isinstance(statevector, np.ndarray):
            vector = np.asarray(statevector).reshape(-1)
            if not np.iscomplexobj(vector) or not np.all(np.isfinite(vector)):
                raise ContractValidationError(
                    "Statevector contains an invalid complex amplitude"
                )
            decoded: np.ndarray = np.array(vector, dtype=complex)
            return decoded
        column = decode_statevector_contract(statevector)
        if column is None:
            return None
        flat: np.ndarray = np.array(
            [amplitude for (amplitude,) in column], dtype=complex
        )
        return flat
    except ContractValidationError as exc:
        raise InvalidResponseError(str(exc)) from exc


def decode_density_matrix(density_matrix: object) -> np.ndarray | None:
    """Decode a density matrix into a square complex NumPy array.

    Accepts the JSON contract's nested lists, and arrays already decoded from
    binary artifacts.
    """
    try:
        if isinstance(density_matrix, np.ndarray):
            if (
                density_matrix.ndim != 2
                or density_matrix.shape[0] != density_matrix.shape[1]
            ):
                raise ContractValidationError("Density matrix must be square")
            if not np.all(np.isfinite(density_matrix)):
                raise ContractValidationError(
                    "Density matrix contains a non-finite complex amplitude"
                )
            matrix: np.ndarray = np.array(density_matrix, dtype=complex)
            return matrix
        rows: DensityMatrixData | None = decode_density_matrix_contract(density_matrix)
        if not rows:
            return None
        decoded: np.ndarray = np.array(rows, dtype=complex)
        return decoded
    except ContractValidationError as exc:
        raise InvalidResponseError(str(exc)) from exc


def decode_counts(response: object) -> dict[str, int] | None:
    """Extract counts from current and legacy circuit result envelopes."""
    if not isinstance(response, dict):
        return None
    for field in ("counts", "histogram"):
        counts = response.get(field)
        if counts is not None:
            return normalize_counts(counts)
    for key in ("data", "results"):
        value = response.get(key)
        if isinstance(value, list):
            value = value[0] if value else None
        counts = decode_counts(value)
        if counts is not None:
            return counts
    return None


def normalize_counts(counts: object) -> dict[str, int]:
    """Validate nonnegative integer counts, including decimal string values."""
    try:
        if not isinstance(counts, dict):
            raise ValueError
        normalized: dict[str, int] = {}
        for outcome, value in counts.items():
            if not isinstance(outcome, str) or isinstance(value, bool):
                raise ValueError
            if isinstance(value, Integral):
                count = int(value)
            elif isinstance(value, Real) and math.isfinite(value):
                count = int(math.trunc(value))
                if value != count:
                    raise ValueError
            elif isinstance(value, str) and re.fullmatch("\\+?\\d+", value.strip()):
                count = int(value)
            else:
                raise ValueError
            if count < 0:
                raise ValueError
            normalized[outcome] = count
        return normalized
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidResponseError(
            "The backend returned invalid measurement counts. Retry the job or contact support if this persists."
        ) from exc


def decode_execution_time_seconds(value: object) -> float | None:
    """Read a finite duration in seconds, including scientific notation strings."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        match = re.fullmatch(
            "\\s*([+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?)\\s*(?:s|secs?|seconds?)?\\s*",
            value,
            re.IGNORECASE,
        )
        if match is None:
            return None
        value = match.group(1)
    try:
        seconds = float(cast(str | SupportsFloat | SupportsIndex, value))
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def parse_circuit_response(response: dict[str, Any]) -> dict[str, Any]:
    """Decode circuit results by their envelope, independently of device names."""
    data = response
    layers = [response]
    for _ in range(8):
        nested = data.get("data", data.get("results"))
        if isinstance(nested, list):
            nested = nested[0] if nested else None
        if not isinstance(nested, dict):
            break
        data = nested
        layers.append(data)

    def field(name: str) -> Any:
        for layer in reversed(layers):
            if layer.get(name) is not None:
                return layer[name]
        return None

    metadata: dict[str, Any] = {}
    for layer in layers:
        if isinstance(layer.get("metadata"), dict):
            metadata.update(layer["metadata"])
    return {
        "counts": decode_counts(response),
        "statevector": decode_statevector(field("statevector")),
        "density_matrix": decode_density_matrix(field("density_matrix")),
        "probabilities": field("probabilities"),
        "execution_time": field("execution_time"),
        "message": field("message"),
        "metadata": metadata,
        **{
            name: field(name)
            for name in (
                "name",
                "method",
                "job_id",
                "circuit_info",
                "num_qubits",
                "depth",
                "cpu_usage",
                "memory_usage",
                "gpu_memory_usage",
            )
        },
    }
