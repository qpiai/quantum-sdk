"""Fail once the package version reaches a deprecated feature's removal release."""

import tomllib
from pathlib import Path

import pytest

# Deprecated feature -> the release that removes it.
SCHEDULED_REMOVALS: dict[str, str] = {
    # Index-based angle marks: removed together, with the shared θ vector.
    "parameterize() (qpiai_quantum/algorithms/opt/parameters.py), "
    "CircuitOperation.parameter_index / parameter_scale / parameter_bindings "
    "(qpiai_quantum/icr/circuitoperation.py) and legacy_vector() "
    "(qpiai_quantum/icr/parameter.py)": "0.11.0",
}


def _release(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".")[:3])


def _project_version() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


@pytest.mark.parametrize("feature, removal", SCHEDULED_REMOVALS.items())
def test_deprecated_feature_is_removed_on_schedule(feature: str, removal: str) -> None:
    version = _project_version()
    assert _release(version) < _release(removal), (
        f"Version {version} has reached {removal}: remove {feature}, its tests, "
        "and its entry here."
    )
