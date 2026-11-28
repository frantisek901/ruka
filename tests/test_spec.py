"""Tests for hand specification parsing, with an emphasis on error messages.

The specification is edited by hand and by an LLM, so a wrong value has to
produce a message that names the key, not a stack trace.
"""

from __future__ import annotations

import textwrap

import pytest

from ruka.geometry.spec import SCHEMA, SpecError, loads

MINIMAL = f"""
schema: {SCHEMA}
name: test
units: mm
domain: {{x: [0, 100], y: [0, 50], resolution: 1.0}}
anatomy:
  wrist: {{center: [0, 0], half: [10, 20], radius: 5, height: 15}}
  palm:
    outline: [[0, 0], [50, 0], [50, 40], [0, 40]]
    height: 12
    dome: {{amplitude: 5}}
  fingers:
    - {{name: index, root: [50, 0], tip: [90, 0], radius: 5, height: 14}}
"""


def test_minimal_spec_loads():
    spec = loads(MINIMAL)
    assert spec.name == "test"
    assert spec.domain.nx == 101 and spec.domain.ny == 51
    assert spec.finger_names == ["index"]
    assert spec.palm.wrist_fall == pytest.approx(4.0), "default se musí použít"
    assert spec.webbing == ()
    assert spec.orientation.tilt_deg == 0.0


def test_wrong_schema_is_named():
    with pytest.raises(SpecError, match="schema"):
        loads(MINIMAL.replace(SCHEMA, "ruka/hand@0"))


def test_units_must_be_mm():
    with pytest.raises(SpecError, match="mm"):
        loads(MINIMAL.replace("units: mm", "units: cm"))


def test_missing_required_key_names_the_place():
    broken = MINIMAL.replace("    height: 12\n", "")
    with pytest.raises(SpecError, match="anatomy.palm.*height"):
        loads(broken)


def test_non_numeric_value_is_reported_with_its_key():
    broken = MINIMAL.replace("height: 12", "height: vysoká")
    with pytest.raises(SpecError, match="anatomy.palm.height"):
        loads(broken)


def test_resolution_too_coarse():
    with pytest.raises(SpecError, match="resolution"):
        loads(MINIMAL.replace("resolution: 1.0", "resolution: 20"))


def test_degenerate_domain():
    with pytest.raises(SpecError, match="meze"):
        loads(MINIMAL.replace("x: [0, 100]", "x: [100, 0]"))


def test_finger_shorter_than_its_diameter():
    broken = MINIMAL.replace("tip: [90, 0]", "tip: [55, 0]")
    with pytest.raises(SpecError, match="kratší"):
        loads(broken)


def test_tip_radius_must_taper():
    broken = MINIMAL.replace(
        "root: [50, 0], tip: [90, 0], radius: 5, height: 14",
        "root: [50, 0], tip: [90, 0], radius: 5, tip_radius: 6, height: 14",
    )
    with pytest.raises(SpecError, match="tip_radius"):
        loads(broken)


def test_duplicate_finger_name():
    one = "    - {name: index, root: [50, 0], tip: [90, 0], radius: 5, height: 14}\n"
    with pytest.raises(SpecError, match="dvakrát"):
        loads(MINIMAL + one)


def test_invalid_yaml_gives_spec_error_not_traceback():
    with pytest.raises(SpecError, match="YAML"):
        loads("schema: [unbalanced")


def test_webbing_parsing():
    spec = loads(
        textwrap.dedent(MINIMAL)
        + "  webbing:\n"
        + "    - {a: [50, 0], b: [60, 10], radius: 4, height: 9, sag: 1}\n"
    )
    assert len(spec.webbing) == 1
    assert spec.webbing[0].sag == pytest.approx(1.0)
