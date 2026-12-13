"""Units and quantity kinds: convert to SI, round, format and parse German number text."""

import re
from fractions import Fraction
from math import ceil, floor, pi

from trajanos.core.errors import InvalidInput

# Unit -> (dimension, factor to the SI unit of that dimension)
UNITS = {
    "m": ("length", Fraction(1)),
    "cm": ("length", Fraction(1, 100)),
    "mm": ("length", Fraction(1, 1000)),
    "m2": ("area", Fraction(1)),
    "m3": ("volume", Fraction(1)),
    "rad": ("angle", 1.0),
    "deg": ("angle", pi / 180),
    "1": ("ratio", Fraction(1)),
}

# Quantity kind -> SI unit. Values of different kinds are never mixed, even with the same unit
KINDS = {
    "length": "m", "wall_thickness": "m", "clear_height": "m", "level": "m",
    "building_height": "m", "boundary_distance": "m",
    "floor_area": "m2", "living_area": "m2", "usable_area": "m2", "storey_area": "m2",
    "gross_floor_area": "m2", "footprint_area": "m2", "plot_area": "m2", "sealed_area": "m2",
    "gross_volume": "m3", "angle": "rad", "grz": "1", "gfz": "1", "count": "1",
}

ROUNDING_MODES = ("half_up", "half_even", "down", "up")  # down / up: toward / away from zero
NUMBER_DE = re.compile(r"-?(?:[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]+)(?:,[0-9]+)?")  # -1.234,5 or 11,49


def si_factor(unit, value):
    """Factor from the unit to SI: a Fraction for exact values, a float for everything else."""
    if unit not in UNITS:
        raise InvalidInput(f"Unknown unit {unit!r}, expected one of {', '.join(UNITS)}")
    factor = UNITS[unit][1]
    return factor if isinstance(value, Fraction) else float(factor)


def to_si(value, unit):
    """Value in the SI unit of its dimension; exact input stays a Fraction."""
    return value * si_factor(unit, value)


def from_si(value, unit):
    """Value converted from SI to the given unit."""
    return value / si_factor(unit, value)


def round_value(value, decimals, mode="half_up"):
    """Exact value rounded to a number of decimals, returned as a Fraction."""
    # A float counts as the decimal it prints as (2.345, not the binary 2.34499...)
    exact = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    scale = 10**decimals
    scaled = abs(exact) * scale

    # Magnitude rounded, sign put back -> every mode is symmetric around zero
    if mode == "half_up":
        digits = floor(scaled + Fraction(1, 2))
    elif mode == "half_even":
        digits = round(scaled)
    elif mode == "down":
        digits = floor(scaled)
    elif mode == "up":
        digits = ceil(scaled)
    else:
        modes = ", ".join(ROUNDING_MODES)
        raise InvalidInput(f"Unknown rounding mode {mode!r}, expected one of {modes}")
    return Fraction(-digits if exact < 0 else digits, scale)


def format_de(value, decimals):
    """German text of a number: comma as decimal mark, fixed decimals."""
    rounded = round_value(value, decimals)
    whole, part = divmod(int(abs(rounded) * 10**decimals), 10**decimals)
    sign = "-" if rounded < 0 else ""  # A value rounded to zero is Fraction(0) -> never "-0,00"
    if decimals == 0:
        return f"{sign}{whole}"
    return f"{sign}{whole},{part:0{decimals}d}"


def parse_number_de(text):
    """Fraction from German number text; raises InvalidInput on anything else."""
    text = text.strip()
    if not NUMBER_DE.fullmatch(text):
        raise InvalidInput(f"Not a German number: {text!r}")
    return Fraction(text.replace(".", "").replace(",", "."))


def check_kind(attr, kind):
    """Raise InvalidInput unless the attr has the given kind and the unit of that kind."""
    if kind not in KINDS:
        raise InvalidInput(f"Unknown kind {kind!r}")
    if attr["kind"] != kind:
        raise InvalidInput(f"Value of kind {attr['kind']!r} bound where {kind!r} is required")
    if attr["unit"] != KINDS[kind]:
        raise InvalidInput(f"Unit {attr['unit']!r} for kind {kind!r}, expected {KINDS[kind]!r}")


def to_nhn(level_m, project_zero_nhn_m):
    """Height above NHN from a level relative to the project zero (finished floor, +-0,00)."""
    # TODO UNIT-08 (M5): Height datums
    # How: level_m + project_zero_nhn_m; the project stores the datum (for example DHHN2016)
    # How: and where the zero was taken from; without a confirmed zero this raises
    # Test: TU-UNIT-08
    raise NotImplementedError
