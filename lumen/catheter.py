"""Shared straight catheter model parameters for the rod solver and navigation."""
from dataclasses import dataclass

import numpy as np

from lumen.wire_data import CATHETER_SPECS, DEVICE_FORCE_N, PRESET_0035_K, SEGMENT_MM, SL10_EI_NMM2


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


# Use the manufacturer's distal dimensions throughout the simulated rod.
# Both presets keep the model stretch stiffness and bore friction above.
def _preset(name, bend):
    spec = CATHETER_SPECS[name]
    return Catheter(inner_radius_mm=spec.id_mm / 2, outer_radius_mm=spec.od_mm / 2,
                    bend_stiffness=bend)


CATHETERS = {
    "straight": STRAIGHT,
    # No measured EI found for the guide. Match the 0.035 wire as a model parameter.
    "chaperon-5f": _preset("chaperon-5f", PRESET_0035_K),
    "sl-10": _preset("sl-10", SL10_EI_NMM2 / (SEGMENT_MM * DEVICE_FORCE_N)),
}
