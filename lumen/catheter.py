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
    """Straight catheter. Radii in mm, stiffnesses in solver units. Defaults are model parameters."""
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


# Manufacturer dimensions, in mm. Use the distal section throughout the simulated rod.
# Chaperon GC595ST (Terumo Neuro MM1333): no measured EI found, so use the
# 0.035 wire's joint stiffness as a model parameter. For the Excelsior SL-10
# (Stryker Japan 21000BZY00720000), transfer the interior joint from Takashima
# et al. (doi:10.1299/jbse.17-00181, Table 2): 0.425 N mm/rad * 2.5 mm gives
# EI 1.0625 N mm^2, or 159.375 at 2 mm spacing with 1/300 N per solver unit.
# Both keep the model stretch stiffness and bore friction above.
CATHETERS = {
    "straight": STRAIGHT,
    "chaperon-5f": Catheter(inner_radius_mm=1.50 / 2, outer_radius_mm=1.68 / 2,
                            bend_stiffness=900.),
    "sl-10": Catheter(inner_radius_mm=.42 / 2, outer_radius_mm=.56 / 2,
                      bend_stiffness=159.375),
}
