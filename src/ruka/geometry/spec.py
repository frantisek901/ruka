"""Hand specification: parsing, validation and error messages for ``hands/*.yaml``.

The YAML file is the single source of truth for a hand model.  Editing it by
hand, by a script, or by an LLM all produce the same result, and the diff in git
is readable.  Everything here is in millimetres and degrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA = "ruka/hand@1"


class SpecError(ValueError):
    """Raised for anything wrong in a hand specification.

    The message always names the offending key path, so a person editing the
    YAML can see where to look without reading a traceback.
    """


# --------------------------------------------------------------------------
# helpers


class _Missing:
    """Sentinel distinguishing "key absent" from "key set to None"."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


def _get(mapping: dict, key: str, where: str, default: Any = _MISSING) -> Any:
    if key not in mapping:
        if default is _MISSING:
            raise SpecError(f"{where}: chybí povinný klíč '{key}'")
        return default
    return mapping[key]


def _num(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{where}: čekám číslo, dostal jsem {value!r}")
    return float(value)


def _num_pair(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SpecError(f"{where}: čekám dvojici [x, y], dostal jsem {value!r}")
    return (_num(value[0], f"{where}[0]"), _num(value[1], f"{where}[1]"))


def _num_pair_list(value: Any, where: str) -> list[tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise SpecError(f"{where}: čekám seznam alespoň tří bodů [x, y]")
    return [_num_pair(v, f"{where}[{i}]") for i, v in enumerate(value)]


def _sect(mapping: dict, key: str, where: str) -> dict:
    value = _get(mapping, key, where)
    if not isinstance(value, dict):
        raise SpecError(f"{where}.{key}: čekám mapu klíčů, dostal jsem {value!r}")
    return value


# --------------------------------------------------------------------------
# dataclasses


@dataclass(frozen=True)
class Domain:
    x: tuple[float, float]
    y: tuple[float, float]
    resolution: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def nx(self) -> int:
        return int(round((self.x[1] - self.x[0]) / self.resolution)) + 1

    @property
    def ny(self) -> int:
        return int(round((self.y[1] - self.y[0]) / self.resolution)) + 1


@dataclass(frozen=True)
class Orientation:
    """How the hand is held relative to the table.

    The geometry stays axis-aligned on the grid; the tilt rotates the gravity
    vector instead.  That keeps the plan view readable and the grid rectangular.
    """

    tilt_deg: float = 0.0   # rotation about the y axis; positive tips the
    roll_deg: float = 0.0   # fingertips down
    yaw_deg: float = 0.0    # rotation in the table plane


@dataclass(frozen=True)
class Dome:
    amplitude: float
    shape: float = 2.4
    center: tuple[float, float] | None = None


@dataclass(frozen=True)
class Groove:
    """A tendon ridge or depression running along the hand.

    ``axis`` is the direction the groove runs in; ``at`` is where it sits
    perpendicular to that direction.  ``depth`` is positive for a ridge and
    negative for a depression.
    """

    axis: str
    at: float
    depth: float
    width: float


@dataclass(frozen=True)
class Wrist:
    center: tuple[float, float]
    half: tuple[float, float]
    radius: float
    height: float
    bump: float = 0.0


@dataclass(frozen=True)
class Palm:
    outline: list[tuple[float, float]]
    height: float
    dome: Dome
    grooves: tuple[Groove, ...] = ()
    wrist_fall: float = 4.0


@dataclass(frozen=True)
class Knuckle:
    at: tuple[float, float]
    radius: float
    bump: float


@dataclass(frozen=True)
class Web:
    """Webbing between two adjacent fingers.

    A round cone spanning the gap at root height, with a sag in the middle: the
    web is a saddle, well above the table, that a drop has to climb over or flow
    along.
    """

    a: tuple[float, float]
    b: tuple[float, float]
    radius: float
    height: float
    sag: float = 0.0


@dataclass(frozen=True)
class Finger:
    name: str
    root: tuple[float, float]
    tip: tuple[float, float]
    radius: float
    tip_radius: float
    height: float
    curve: float = 0.0
    nail_from: float | None = None


@dataclass(frozen=True)
class HandSpec:
    name: str
    domain: Domain
    orientation: Orientation
    units: str
    wrist: Wrist
    palm: Palm
    knuckles: tuple[Knuckle, ...]
    fingers: tuple[Finger, ...]
    webbing: tuple[Web, ...] = ()
    hairs: Any | None = None
    source: Path | None = None

    @property
    def finger_names(self) -> list[str]:
        return [f.name for f in self.fingers]


# --------------------------------------------------------------------------
# parsing


def _parse_domain(raw: dict) -> Domain:
    where = "domain"
    d = _sect(raw, "domain", "")
    x = _num_pair(_get(d, "x", where), f"{where}.x")
    y = _num_pair(_get(d, "y", where), f"{where}.y")
    res = _num(_get(d, "resolution", where), f"{where}.resolution")
    if x[0] >= x[1] or y[0] >= y[1]:
        raise SpecError(f"{where}: meze musí být rostoucí, mám x={x}, y={y}")
    if res <= 0:
        raise SpecError(f"{where}.resolution: musí být kladné, mám {res}")
    span = max(x[1] - x[0], y[1] - y[0])
    if res > span / 8:
        raise SpecError(
            f"{where}.resolution: {res} mm je pro rozsah {span:g} mm příliš hrubé; "
            "použij alespoň 8 buněk na největší rozměr"
        )
    return Domain(x=x, y=y, resolution=res)


def _parse_orientation(raw: dict) -> Orientation:
    d = raw.get("orientation") or {}
    if not isinstance(d, dict):
        raise SpecError("orientation: čekám mapu klíčů")
    return Orientation(
        tilt_deg=_num(d.get("tilt_deg", 0.0), "orientation.tilt_deg"),
        roll_deg=_num(d.get("roll_deg", 0.0), "orientation.roll_deg"),
        yaw_deg=_num(d.get("yaw_deg", 0.0), "orientation.yaw_deg"),
    )


def _parse_groove(raw: dict, where: str) -> Groove:
    axis = str(_get(raw, "axis", where))
    if axis not in {"x", "y"}:
        raise SpecError(f"{where}.axis: čekám 'x' nebo 'y', dostal jsem {axis!r}")
    width = _num(_get(raw, "width", where), f"{where}.width")
    if width <= 0:
        raise SpecError(f"{where}.width: musí být kladné, mám {width}")
    return Groove(
        axis=axis,
        at=_num(_get(raw, "at", where), f"{where}.at"),
        depth=_num(_get(raw, "depth", where), f"{where}.depth"),
        width=width,
    )


def _parse_anatomy(raw: dict) -> tuple[Wrist, Palm, tuple[Knuckle, ...], tuple[Finger, ...]]:
    a = _sect(raw, "anatomy", "")

    w = _sect(a, "wrist", "anatomy")
    wrist = Wrist(
        center=_num_pair(_get(w, "center", "anatomy.wrist"), "anatomy.wrist.center"),
        half=_num_pair(_get(w, "half", "anatomy.wrist"), "anatomy.wrist.half"),
        radius=_num(_get(w, "radius", "anatomy.wrist"), "anatomy.wrist.radius"),
        height=_num(_get(w, "height", "anatomy.wrist"), "anatomy.wrist.height"),
        bump=_num(w.get("bump", 0.0), "anatomy.wrist.bump"),
    )
    if wrist.half[0] <= wrist.radius or wrist.half[1] <= wrist.radius:
        raise SpecError(
            "anatomy.wrist: poloměr zaoblení musí být menší než obě poloviny šířky"
        )

    p = _sect(a, "palm", "anatomy")
    dome_raw = p.get("dome") or {}
    if not isinstance(dome_raw, dict):
        raise SpecError("anatomy.palm.dome: čekám mapu s 'amplitude' a 'shape'")
    dc = dome_raw.get("center")
    dome = Dome(
        amplitude=_num(dome_raw.get("amplitude", 8.0), "anatomy.palm.dome.amplitude"),
        shape=_num(dome_raw.get("shape", 2.4), "anatomy.palm.dome.shape"),
        center=_num_pair(dc, "anatomy.palm.dome.center") if dc is not None else None,
    )
    if dome.shape <= 1.0:
        raise SpecError("anatomy.palm.dome.shape: musí být větší než 1")
    grooves_raw = p.get("grooves") or []
    if not isinstance(grooves_raw, list):
        raise SpecError("anatomy.palm.grooves: čekám seznam")
    grooves = tuple(
        _parse_groove(g, f"anatomy.palm.grooves[{i}]") for i, g in enumerate(grooves_raw)
    )
    palm = Palm(
        outline=_num_pair_list(_get(p, "outline", "anatomy.palm"), "anatomy.palm.outline"),
        height=_num(_get(p, "height", "anatomy.palm"), "anatomy.palm.height"),
        dome=dome,
        grooves=grooves,
        wrist_fall=_num(p.get("wrist_fall", 4.0), "anatomy.palm.wrist_fall"),
    )

    knuckles_raw = a.get("knuckles") or []
    if not isinstance(knuckles_raw, list):
        raise SpecError("anatomy.knuckles: čekám seznam")
    knuckles = []
    for i, k in enumerate(knuckles_raw):
        where = f"anatomy.knuckles[{i}]"
        if not isinstance(k, dict):
            raise SpecError(f"{where}: čekám mapu s 'at', 'radius' a 'bump'")
        knuckles.append(
            Knuckle(
                at=_num_pair(_get(k, "at", where), f"{where}.at"),
                radius=_num(_get(k, "radius", where), f"{where}.radius"),
                bump=_num(_get(k, "bump", where), f"{where}.bump"),
            )
        )

    fingers_raw = _get(a, "fingers", "anatomy")
    if not isinstance(fingers_raw, list) or not fingers_raw:
        raise SpecError("anatomy.fingers: čekám neprázdný seznam prstů")
    fingers = []
    seen: set[str] = set()
    for i, f in enumerate(fingers_raw):
        where = f"anatomy.fingers[{i}]"
        if not isinstance(f, dict):
            raise SpecError(f"{where}: čekám mapu s klíči prstu")
        name = str(_get(f, "name", where))
        if name in seen:
            raise SpecError(f"{where}.name: prst '{name}' je definován dvakrát")
        seen.add(name)
        root = _num_pair(_get(f, "root", where), f"{where}.root")
        tip = _num_pair(_get(f, "tip", where), f"{where}.tip")
        radius = _num(_get(f, "radius", where), f"{where}.radius")
        if radius <= 0:
            raise SpecError(f"{where}.radius: musí být kladné, mám {radius}")
        if (root[0] - tip[0]) ** 2 + (root[1] - tip[1]) ** 2 < (2 * radius) ** 2:
            raise SpecError(
                f"{where}: prst '{name}' je kratší než jeho průměr; "
                "posuň špičku dál od kořene"
            )
        tip_radius = _num(f.get("tip_radius", radius * 0.85), f"{where}.tip_radius")
        if tip_radius >= radius:
            raise SpecError(
                f"{where}.tip_radius: má být menší než radius (prst se zužuje), "
                f"mám {tip_radius} >= {radius}"
            )
        nail = f.get("nail_from")
        if nail is not None:
            nail = _num(nail, f"{where}.nail_from")
            if not 0.0 < nail < 1.0:
                raise SpecError(
                    f"{where}.nail_from: čekám zlomek mezi 0 a 1, mám {nail}"
                )
        fingers.append(
            Finger(
                name=name,
                root=root,
                tip=tip,
                radius=radius,
                tip_radius=tip_radius,
                height=_num(_get(f, "height", where), f"{where}.height"),
                curve=_num(f.get("curve", 0.0), f"{where}.curve"),
                nail_from=nail,
            )
        )
    return wrist, palm, tuple(knuckles), tuple(fingers)


def _parse_webbing(a: dict) -> tuple[Web, ...]:
    raw = a.get("webbing") or []
    if not isinstance(raw, list):
        raise SpecError("anatomy.webbing: čekám seznam")
    out = []
    for i, w in enumerate(raw):
        where = f"anatomy.webbing[{i}]"
        if not isinstance(w, dict):
            raise SpecError(f"{where}: čekám mapu s 'a', 'b', 'radius' a 'height'")
        radius = _num(_get(w, "radius", where), f"{where}.radius")
        if radius <= 0:
            raise SpecError(f"{where}.radius: musí být kladné, mám {radius}")
        out.append(
            Web(
                a=_num_pair(_get(w, "a", where), f"{where}.a"),
                b=_num_pair(_get(w, "b", where), f"{where}.b"),
                radius=radius,
                height=_num(_get(w, "height", where), f"{where}.height"),
                sag=_num(w.get("sag", 0.0), f"{where}.sag"),
            )
        )
    return tuple(out)


def loads(text: str, source: Path | None = None) -> HandSpec:
    """Parse a hand specification from a YAML string."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecError(f"YAML nejde načíst: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpecError("soubor musí být YAML mapa, ne seznam ani skalár")

    schema = raw.get("schema")
    if schema != SCHEMA:
        raise SpecError(
            f"schema: čekám '{SCHEMA}', dostal jsem {schema!r}. "
            "Pokud máš starší soubor, přejmenuj klíč nebo změň hodnotu."
        )

    units = raw.get("units", "mm")
    if units != "mm":
        raise SpecError(
            f"units: jediná podporovaná jednotka jsou milimetry ('mm'), dostal jsem {units!r}"
        )

    wrist, palm, knuckles, fingers = _parse_anatomy(raw)
    return HandSpec(
        name=str(raw.get("name", "unnamed")),
        domain=_parse_domain(raw),
        orientation=_parse_orientation(raw),
        units=units,
        wrist=wrist,
        palm=palm,
        knuckles=knuckles,
        fingers=fingers,
        webbing=_parse_webbing(_sect(raw, "anatomy", "")),
        hairs=raw.get("hairs"),
        source=source,
    )


def load(path: str | Path) -> HandSpec:
    """Load a hand specification from a file."""
    path = Path(path)
    if not path.exists():
        raise SpecError(f"soubor {path} neexistuje")
    return loads(path.read_text(encoding="utf-8"), source=path)
