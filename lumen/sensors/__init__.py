"""Layer 1 — sensor / observation models (doc §3.6, §4).

Renders the Layer-0 scene to the *native* clinical modality so calibration and the
device-as-sensor loop close on the real signal (projective X-ray), not RGB. The
sensor is the third modality swap point (anatomy + instrument + sensor, doc §3.9):
FluoroSensor (endovascular X-ray) plus a luminal-RGB sibling (LuminalCamera, L1.4)
that proves the swap — same scene, different observation model.
"""

from lumen.sensors.carm import CArm
from lumen.sensors.dsa_stress import (DSA_STRESS_PRESETS, PRESET_ORDER, REFERENCE_DISTRIBUTIONS,
                                      DSAStressParams, calibrate_stress_to_stats,
                                      distribution_distance, effective_frame_index,
                                      measure_dsa_stats, resolve_stress)
from lumen.sensors.device_as_sensor import (device_on_wall, device_wall_and_friction,
                                            device_with_friction, estimate_friction,
                                            estimate_wall_and_friction, estimate_wall_stiffness,
                                            friction_identifiability, friction_sensitivity,
                                            identifiability, joint_identifiability, sensitivity,
                                            wall_yield)
from lumen.sensors.fluoro import FluoroSensor
from lumen.sensors.luminal import LuminalCamera
from lumen.sensors.perception import detect_device_tip, device_centroid
from lumen.sensors.preview import write_avi, write_png
from lumen.sensors.realism import RealismParams, degrade
from lumen.sensors.registration import apply_se3, register
from lumen.sensors.tip_eval import (decode_png_gray, detect_wire_tip_dark, evaluate_external_pairs,
                                    evaluate_tip_detector, tip_stress_sweep)

__all__ = ["FluoroSensor", "CArm",
           "register", "apply_se3",                      # L1.1 registration
           "estimate_wall_stiffness", "sensitivity", "identifiability",
           "device_on_wall", "wall_yield",               # L1.2 device-as-sensor (wall)
           "device_with_friction", "estimate_friction", "friction_sensitivity",
           "friction_identifiability",                   # L1.2 friction arm (M2)
           "device_wall_and_friction", "estimate_wall_and_friction",
           "joint_identifiability",                      # L1.2 joint wall+friction (M2)
           "detect_device_tip", "device_centroid",       # L1.3 perception front-end
           "RealismParams", "degrade", "LuminalCamera",  # L1.4 realism seam + 2nd modality
           "DSAStressParams", "DSA_STRESS_PRESETS", "PRESET_ORDER",
           "REFERENCE_DISTRIBUTIONS", "resolve_stress", "effective_frame_index",
           "measure_dsa_stats", "distribution_distance", "calibrate_stress_to_stats",
           "decode_png_gray", "detect_wire_tip_dark", "evaluate_tip_detector",
           "tip_stress_sweep", "evaluate_external_pairs",
           "write_png", "write_avi"]                      # preview exporters
