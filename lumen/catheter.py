"""Shared straight catheter model parameters for the rod solver and navigation."""
from dataclasses import dataclass

import numpy as np


# Model parameter, compared with the phenox KIF-0039B insertion forces
# (0.14 to 0.36 N, manufacturer data). Not a measured coefficient.
BORE_FRICTION = .1


def validate_bore_friction(value):
    if (not isinstance(value, (float, int, np.floating, np.integer)) or isinstance(value, bool)
            or not 0 <= value <= float(np.finfo(np.float32).max)):
        raise ValueError("bore_friction must be finite, non-negative and fit in float32")


@dataclass(frozen=True)
class Catheter:
    """Straight catheter. Dimensions (mm) and solver stiffnesses are model parameters."""
    inner_radius_mm: float = .5
    outer_radius_mm: float = .65
    stretch_stiffness: float = 2.e4
    bend_stiffness: float = 150.
    bore_friction: float = BORE_FRICTION

    def __post_init__(self):
        validate_bore_friction(self.bore_friction)
        values = (self.inner_radius_mm, self.outer_radius_mm, self.stretch_stiffness, self.bend_stiffness)
        if not all(np.isfinite(x) and x > 0 for x in values) or self.inner_radius_mm >= self.outer_radius_mm:
            raise ValueError("catheter needs positive finite stiffnesses and 0 < inner radius < outer radius")


STRAIGHT = Catheter()
