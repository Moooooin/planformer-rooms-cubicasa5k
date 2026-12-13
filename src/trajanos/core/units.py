"""Units and quantity kinds: convert to SI, round, format and parse German number text."""

from fractions import Fraction
from math import pi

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

ROUNDING_MODES = ("half_up", "half_even", "down", "up")


def to_si(value, unit):
    """Value in the SI unit of its dimension; exact input stays a Fraction."""
    # TODO UNIT-01 (M0): Conversions
    # How: factor = UNITS[unit][1]; Fraction * Fraction stays exact, floats stay float64 arrays
    # How: an unknown unit raises InvalidInput; from_si divides by the same factor
    # Test: TU-UNIT-01
    raise NotImplementedError


def from_si(value, unit):
    """Value converted from SI to the given unit."""
    raise NotImplementedError


def round_value(value, decimals, mode="half_up"):
    """Exact value rounded to a number of decimals, returned as a Fraction."""
    # TODO UNIT-02 (M0): Rounding as the rules require it
    # How: scaled = value * 10^decimals; half_up = floor(scaled + 1/2) for positive values and
    # How: the mirrored rule for negative ones, all in Fractions (no float, no Decimal context)
    # How: rounding happens only at the stage a calc or rule declares, never implicitly
    # Test: TU-UNIT-02
    raise NotImplementedError


def format_de(value, decimals):
    """German text of a number: comma as decimal mark, fixed decimals."""
    # TODO UNIT-03 (M0): German number text
    # How: round_value first, then integer and fraction digits joined by ","
    # How: parse_number_de is the inverse: strip spaces and thousands dots, "," -> "."
    # Test: TU-UNIT-03
    raise NotImplementedError


def parse_number_de(text):
    """Fraction from German number text; raises InvalidInput on anything else."""
    raise NotImplementedError


def check_kind(attr, kind):
    """Raise InvalidInput unless the attr has the given kind and the unit of that kind."""
    # TODO UNIT-04 (M0): Kind check at every binding
    # How: attr["kind"] == kind and attr["unit"] == KINDS[kind]; the message names both kinds
    # Test: TU-UNIT-04
    raise NotImplementedError


def to_nhn(level_m, project_zero_nhn_m):
    """Height above NHN from a level relative to the project zero (finished floor, +-0,00)."""
    # TODO UNIT-08 (M5): Height datums
    # How: level_m + project_zero_nhn_m; the project stores the datum (for example DHHN2016)
    # How: and where the zero was taken from; without a confirmed zero this raises
    # Test: TU-UNIT-08
    raise NotImplementedError
