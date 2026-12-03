"""Physical units of stack layers: canonical spellings, display hints and conversions.

A layer's ``unit`` string in ``stack.json`` is the contract. Readers that predate this
module ignore the optional ``quantity``, ``valid_range`` and ``display`` fields; a layer
with none of them means reflectance or dB exactly as before. Pure library: numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "UnitInfo",
    "convert",
    "describe",
    "display_hint",
    "label",
    "layer_fields",
    "normalize",
]


@dataclass(frozen=True)
class UnitInfo:
    """What the harness knows about one canonical unit.

    ``colormap`` is a render default ("sequential" or "diverging"); ``valid_range`` is
    the physically plausible span, recorded in stack metadata for readers; nothing
    enforces it and data is never clipped.
    """

    unit: str
    quantity: str
    colormap: str = "sequential"
    valid_range: tuple[float, float] | None = None


_ALIASES: dict[str, str] = {
    "k": "K",
    "kelvin": "K",
    "degc": "degC",
    "c": "degC",
    "celsius": "degC",
    "deg c": "degC",
    "°c": "degC",
    "mol/m2": "mol/m2",
    "mol m-2": "mol/m2",
    "mol m^-2": "mol/m2",
    "mol/m^2": "mol/m2",
    "mol m**-2": "mol/m2",
    "m3/m3": "m3/m3",
    "m3 m-3": "m3/m3",
    "m^3/m^3": "m3/m3",
    "cm3/cm3": "m3/m3",
    "cm3 cm-3": "m3/m3",
    "ppb": "ppb",
    "1e-9": "ppb",
    "mw": "MW",
    "megawatt": "MW",
    "db": "dB",
    "m": "m",
    "reflectance": "reflectance",
    "1": "1",
    "count": "count",
    "dates": "dates",
}

_INFO: dict[str, UnitInfo] = {
    "K": UnitInfo("K", "temperature", valid_range=(150.0, 400.0)),
    "degC": UnitInfo("degC", "temperature", valid_range=(-120.0, 130.0)),
    "mol/m2": UnitInfo("mol/m2", "column_density", valid_range=(-0.01, 1.0)),
    "ppb": UnitInfo("ppb", "mixing_ratio", valid_range=(0.0, 5000.0)),
    "m3/m3": UnitInfo("m3/m3", "volumetric_fraction", valid_range=(0.0, 1.0)),
    "MW": UnitInfo("MW", "radiative_power", valid_range=(0.0, 1.0e5)),
    "count": UnitInfo("count", "count"),
    "dB": UnitInfo("dB", "backscatter", colormap="sequential"),
    "reflectance": UnitInfo("reflectance", "reflectance", valid_range=(0.0, 1.0)),
}

_K0 = 273.15


def normalize(unit: str | None) -> str:
    """Return the canonical spelling of ``unit``; unknown units pass through stripped."""
    text = (unit or "").strip()
    return _ALIASES.get(text.casefold(), text)


def describe(unit: str | None) -> UnitInfo | None:
    """Return the ``UnitInfo`` for a unit (any accepted spelling), or None if unknown."""
    return _INFO.get(normalize(unit))


def display_hint(unit: str | None) -> dict[str, Any] | None:
    """Return the ``display`` field for a layer of this unit, or None when no hint helps."""
    info = describe(unit)
    if info is None or info.colormap == "sequential":
        return None
    return {"colormap": info.colormap}


def layer_fields(unit: str | None) -> dict[str, Any]:
    """Return the optional ``LayerMeta`` fields (quantity, valid_range, display) for a unit."""
    info = describe(unit)
    if info is None or info.unit in ("reflectance", "dB"):
        return {}
    out: dict[str, Any] = {"quantity": info.quantity}
    if info.valid_range is not None:
        out["valid_range"] = list(info.valid_range)
    hint = display_hint(info.unit)
    if hint:
        out["display"] = hint
    return out


def label(unit: str | None) -> str:
    """Return ``" [unit]"`` for a legend or summary, or an empty string without a unit."""
    text = normalize(unit)
    return f" [{text}]" if text and text not in ("1", "reflectance") else ""


def convert(values: Any, source: str, target: str) -> Any:
    """Convert an array or scalar between K and degC; identical units return it unchanged.

    Raises:
        ValueError: The pair is not a supported conversion.
    """
    src, dst = normalize(source), normalize(target)
    if src == dst:
        return values
    if (src, dst) == ("K", "degC"):
        return values - _K0
    if (src, dst) == ("degC", "K"):
        return values + _K0
    raise ValueError(f"cannot convert {source!r} to {target!r}: only K and degC are supported")
