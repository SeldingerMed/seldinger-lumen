"""Shared straight catheter model parameters for the rod solver and navigation."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Catheter:
    """Straight catheter. Dimensions (mm) and solver stiffnesses are model parameters."""
    inner_radius_mm: float = .5
    outer_radius_mm: float = .65
    stretch_stiffness: float = 2.e4
    bend_stiffness: float = 150.

    def __post_init__(self):
        values = (self.inner_radius_mm, self.outer_radius_mm, self.stretch_stiffness, self.bend_stiffness)
        if not all(np.isfinite(x) and x > 0 for x in values) or self.inner_radius_mm >= self.outer_radius_mm:
            raise ValueError("catheter needs positive finite stiffnesses and 0 < inner radius < outer radius")


STRAIGHT = Catheter()
