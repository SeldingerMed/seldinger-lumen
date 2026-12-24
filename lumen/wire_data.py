"""Lumen's guidewires and catheters next to published measurements.

The rod solver works in its own force unit, and its bending stiffness is a per-joint torque per
radian, so a wire's flexural rigidity is ``EI = k * segment`` in solver units. One factor turns
solver forces into newtons. It is fitted once, to a single measurement: the distal flexural
rigidity of a 0.035 inch Glidewire (6 N*mm^2, Qiu et al. 2023, three-point bending), the wire
Lumen's 0.035 inch preset stands for. Both rods use that scale. The sheets distinguish
manufacturer dimensions, model inputs and predictions.

The factor refers to the device, not to an anatomy or a phantom. In slow (quasi-static) motion
the wall pushes back exactly as hard as the wire's bending pushes on it, so contact forces carry
the same factor. Lumen's native wall load stays in solver units (``lumen.safety``); a
device-referenced force is reported beside it, never instead of it.

The beam rows use the solver's own stiffness and the standard beam results: Euler buckling
of a fixed-free column, ``P = pi^2 EI / (4 a^2)``, and a centre-loaded beam on two supports,
``F = 48 EI d / L^3``. ``tests/test_wire_data.py`` checks that the simulated wire buckles where
the formula says. The insertion row comes from a paired run on a shipped scan.
"""

from __future__ import annotations

import math
from typing import NamedTuple

SEGMENT_MM = 2.0                    # the simulated wire's joint spacing (tree_nav.WIRE_SEG_MM)
SIMULATED_MM = 30.0                 # the full simulated distal length (16 nodes); the hand drives
                                    # its far end. Short routes simulate fewer nodes.
GRAM_FORCE_N = 9.80665e-3

# The hand: tree_nav's grip slips at this axial strain of the wire next to it, and the rod's
# joints resist stretch with this stiffness (solver force per mm); both are model parameters.
GRIP_STRAIN = 0.02
STRETCH_STIFFNESS = 1.0e4

# N per solver force unit: Glidewire distal EI over the 0.035 inch preset's EI in solver units.
GLIDEWIRE_DISTAL_EI_NMM2 = 6.0
PRESET_0035_K = 900.0
DEVICE_FORCE_N = GLIDEWIRE_DISTAL_EI_NMM2 / (PRESET_0035_K * SEGMENT_MM)

SOURCES = {
    "qiu2023": (
        "Qiu MY, Suskin CB, Becerra-Garcia JJ, Roberts SH, et al. Quantification of the flexural "
        "rigidity of endovascular surgical devices using three-point bending tests. Research "
        "Square preprint (2023), doi:10.21203/rs.3.rs-3736325/v1, CC BY 4.0. Table 1."
    ),
    "phenox": (
        "phenox GmbH. pORTAL 14 steerable hydrophilic guidewire, brochure KIF-0039B (2020), "
        "manufacturer data on file. Values read off its charts."
    ),
    "lin2020": (
        "Lin C, Kaper HJ, Li W, Splinter R, Sharma PK. Role of endothelial glycocalyx in sliding "
        "friction at the catheter-blood vessel interface. Sci Rep 10, 11855 (2020), "
        "doi:10.1038/s41598-020-68870-x, CC BY 4.0."
    ),
}

# (wire, value, source). chart-read values are estimates to about half a gridline.
PUBLISHED = {
    "distal_ei_nmm2": {
        "0.035": [("Glidewire", 6.0, "qiu2023"), ("Stiff Glidewire", 10.0, "qiu2023"),
                  ("Glide Advantage", 4.0, "qiu2023"), ("Stiff Amplatz", 6.0, "qiu2023"),
                  ("Extra Stiff Amplatz", 7.0, "qiu2023"), ("Standard Roadrunner", 3.0, "qiu2023"),
                  ("Stiff Roadrunner", 4.0, "qiu2023"), ("Bentson", 2.0, "qiu2023"),
                  ("J-wire", 15.0, "qiu2023")],
    },
    "tip_buckle_10mm_n": {
        # peak force to buckle the distal 10 mm (tip pressed 0.6 mm onto a balance); the chart
        # prints no unit, newtons being the only reading that fits the makers' ~1 gf tips
        "micro": [("pORTAL 14", 0.013, "phenox"), ("Transend EX", 0.014, "phenox"),
                  ("Traxcess 14", 0.0065, "phenox"), ("Synchro2", 0.010, "phenox")],
    },
    "three_point_10mm_1mm_n": {
        # two eyelets 10 mm apart, centre pin, force to bend 1 mm; 20-40 mm from the tip
        "micro": [("pORTAL 14, Transend EX, Traxcess 14, Synchro2 (range)", (0.04, 0.07),
                   "phenox")],
    },
    "torque_out_deg_at_360_in": {
        # ICA to MCA inside an SL-10 microcatheter at 37 C, motor at the hub
        "micro": [("pORTAL 14", 300, "phenox"), ("Transend EX", 280, "phenox"),
                  ("Traxcess 14", 190, "phenox"), ("Synchro2", 200, "phenox")],
    },
    "wall_friction": {
        # a 2 mm catheter without a hydrophilic coat, reciprocating on porcine aorta in PBS with
        # the endothelial glycocalyx intact (0.35 to 0.6 once the glycocalyx is removed)
        wire: [("catheter on porcine aorta, glycocalyx intact", (0.02, 0.04), "lin2020")]
        for wire in ("micro", "0.035")
    },
    "insertion_force_n": {
        # average force to advance the wire in an SL-10 from the ICA into the ACA
        "micro": [("pORTAL 14", 0.14, "phenox"), ("Transend EX", 0.16, "phenox"),
                  ("Traxcess 14", 0.21, "phenox"), ("Synchro2", 0.36, "phenox")],
    },
}

# What the simulated wire leaves out; each line is a stated modelling limit, not a result.
ASSUMPTIONS = (
    "Only the distal 30 mm of the wire is simulated; the hand drives its proximal end, so the "
    "shaft behind it is perfectly stiff and transmits push and twist without loss.",
    "The microwire's bending stiffness keeps its tip value for 10 mm and ramps to 2.5 times it "
    "at 30 mm (tree_nav.WIRE_GRADE); the 0.035 inch wire is uniform along the simulated 30 mm.",
    "In TreeNavEnv wall friction is isotropic Coulomb, 0.03 (tree_nav.WALL_FRICTION); the "
    "single-tube environments are frictionless. It acts on the wall's "
    "contact force, which starts 0.3 mm before the wire touches the wall, so in vessels under "
    "about 1 mm across the wire feels wall load and friction without touching.",
    "Only paired TreeNavEnv uses bore friction by default. The insertion row measures the "
    "axial drag in a short catheter, not total force at the hand.",
    "Motion is quasi-static: the wire settles each step, so it has no realistic inertia or whip.",
)


def flexural_rigidity_nmm2(bend_stiffness: float) -> float:
    """A wire's EI in N*mm^2 from the rod solver's per-joint bending stiffness."""
    return float(bend_stiffness) * SEGMENT_MM * DEVICE_FORCE_N


def tip_buckling_load_n(ei_nmm2: float, free_mm: float = 10.0) -> float:
    """Euler load of a fixed-free column: the force that makes a free tip prolapse."""
    return math.pi ** 2 * ei_nmm2 / (4.0 * free_mm ** 2)


def three_point_force_n(ei_nmm2: float, span_mm: float = 10.0, deflection_mm: float = 1.0) -> float:
    """Centre force that bends a beam on two supports by ``deflection_mm`` (small deflection)."""
    return 48.0 * ei_nmm2 * deflection_mm / span_mm ** 3


def hand_push_limit_n() -> float:
    """The largest push the hand delivers before its grip slips, in device-referenced N."""
    return GRIP_STRAIN * SEGMENT_MM * STRETCH_STIFFNESS * DEVICE_FORCE_N


def device_force_n(solver_force: float) -> float:
    """A solver force (e.g. a wall load) as a device-referenced force in newtons."""
    return float(solver_force) * DEVICE_FORCE_N


def _published(quantity: str, wire: str) -> list[dict]:
    return [{"wire": name, "value": list(v) if isinstance(v, tuple) else v, "source": src}
            for name, v, src in PUBLISHED.get(quantity, {}).get(wire, [])]


def _within(value: float, published: list[dict]) -> bool | None:
    if not published:
        return None
    lo = min(min(p["value"]) if isinstance(p["value"], list) else p["value"] for p in published)
    hi = max(max(p["value"]) if isinstance(p["value"], list) else p["value"] for p in published)
    tol = 1e-9 * max(abs(lo), abs(hi))
    return lo - tol <= value <= hi + tol


_CATHETER_SOURCES = {
    "chaperon": "Terumo Neuro, Chaperon MM1333 WW 05/23, Single GC595ST (manufacturer data).",
    "stryker": "Stryker Japan, Excelsior SL-10, 21000BZY00720000 (manufacturer data).",
    "takashima": "Takashima et al. (2017), doi:10.1299/jbse.17-00181, section 2.2 and Table 2.",
}

# Manufacturer OD and ID in mm. Use their metric columns, not rounded inch conversions.
class CatheterSpec(NamedTuple):
    name: str
    od_mm: float
    id_mm: float
    source: str


CATHETER_SPECS = {
    "chaperon-5f": CatheterSpec("Chaperon 5F STR", 1.68, 1.50, "chaperon"),
    "sl-10": CatheterSpec("Excelsior SL-10", .56, .42, "stryker"),
}
# Takashima et al. Table 2: joint stiffness (N mm/rad) times interior spacing (mm).
SL10_EI_NMM2 = .425 * 2.5


# Qiu (2023), Table 1, intermediate guide distal EI, N cm^2 converted to N mm^2.
# Transfer only the relative spread, not these absolute EIs, to other catheters.
GUIDE_EI_NMM2 = {"071 Rist": 27., "079 Rist": 35., "071 Benchmark": 28.,
                 "AXS Catalyst 5": 24., "6F SOFIA": 8.}
# Zhao et al. (2026), doi:10.1299/jamdsm.2026jamdsm0014. Coated wire on PTFE:
# approximate heparinized minimum and low-speed saline value, not insertion forces.
BORE_PROXY = (.003, .1)


def parameter_ranges(wire: str, *, paired: bool = False) -> dict[str, tuple[float, float]]:
    """Published anchors for episode draws. Scales multiply the configured bend profile."""
    from statistics import median

    quantity = "tip_buckle_10mm_n" if wire == "micro" else "distal_ei_nmm2"
    rows = {row["quantity"]: row for row in wire_sheet(wire)["rows"]}
    ref = rows[quantity]["lumen"]
    scales = [entry["value"] / ref for entry in rows[quantity]["published"]]
    lo, hi = rows["wall_friction"]["published"][0]["value"]
    ranges = {"wall_friction": (lo, hi), "wire_scale": (min(scales), max(scales))}
    if paired:
        ei = GUIDE_EI_NMM2.values()
        ranges["bore_friction"] = BORE_PROXY
        ranges["catheter_scale"] = (min(ei) / median(ei), max(ei) / median(ei))
    return ranges


def draw_ranges(option, wire: str, *, paired: bool) -> dict[str, tuple[float, float]]:
    """Validate an explicit subset in canonical order, independent of JSON key order."""
    from numbers import Real

    bounds = parameter_ranges(wire, paired=paired)
    if option is True:
        return bounds
    if not isinstance(option, dict) or not option or option.keys() - bounds.keys():
        raise ValueError(f"draw_physics needs True, False or ranges for {list(bounds)}")
    limits = {}
    for name, (lo, hi) in bounds.items():
        if name not in option:
            continue
        pair = option[name]
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(isinstance(x, Real) and not isinstance(x, bool) for x in pair)
                and lo <= pair[0] <= pair[1] <= hi):
            raise ValueError(f"draw_physics {name}: expected [low, high] within [{lo}, {hi}]")
        limits[name] = (float(pair[0]), float(pair[1]))
    return limits


def sample_parameters(ranges, seed):
    """Draw in canonical order from validated ranges and return the next episode seed."""
    import numpy as np

    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("physics seed must be a non-negative integer")
    rng = np.random.default_rng(int(seed))
    values = {k: rng.uniform(*interval) for k, interval in ranges.items()}
    return values, int(rng.integers(2**53))


def catheter_sheet(catheter: str) -> dict:
    """The straight-rest distal section used by paired TreeNavEnv, not a full shaft."""
    from lumen.catheter import CATHETERS

    if catheter not in CATHETERS:
        raise ValueError(f"unknown catheter {catheter!r}; choose from {sorted(CATHETERS)}")
    p = CATHETERS[catheter]
    rows = []
    sources = {}

    # Specifications and derived inputs are not independent range checks.
    def row(key, label, value, unit, reference=None, basis="model parameter", note=""):
        published = []
        if reference:
            name, number, src = reference
            sources[src] = _CATHETER_SOURCES[src]
            published.append({"catheter": name, "value": number, "source": src})
        rows.append({"quantity": key, "label": label, "lumen": value, "unit": unit,
                     "basis": basis, "published": published,
                     "within_published_range": None, "note": note})

    spec = CATHETER_SPECS.get(catheter)
    for side, radius in (("outer", p.outer_radius_mm), ("inner", p.inner_radius_mm)):
        reference = None
        if spec:
            reference = (spec.name, spec.od_mm if side == "outer" else spec.id_mm, spec.source)
        row(f"{side}_diameter_mm", f"Distal {side} diameter", 2 * radius, "mm",
            reference, "manufacturer data" if spec else "model parameter")
    sl = catheter == "sl-10"
    row("distal_ei_nmm2", "Flexural rigidity EI, uniform along simulated length",
        flexural_rigidity_nmm2(p.bend_stiffness), "N*mm^2",
        ("SL-10 equivalent EI (derived)", SL10_EI_NMM2, "takashima") if sl else None,
        "derived model parameter" if sl else "model parameter",
        "Takashima: 0.425 N mm/rad times 2.5 mm interior spacing, not a direct EI reading."
        if sl else "")
    row("bore_friction", "Friction coefficient against the wire", p.bore_friction, "")
    return {
        "catheter": catheter, "bend_stiffness_solver": p.bend_stiffness,
        "segment_mm": SEGMENT_MM, "device_force_n_per_solver_unit": DEVICE_FORCE_N,
        "rows": rows, "sources": sources,
        "assumptions": ["Straight at rest. The distal dimensions and stiffness apply at every "
                        "simulated joint. The wire must be narrower than the bore."],
    }


def wire_sheet(wire: str) -> dict:
    """The data sheet for one of ``tree_nav.WIRES``: Lumen's value next to published ones."""
    from lumen.envs.tree_nav import WALL_FRICTION, WIRE_GRADE, WIRES

    if wire not in WIRES:
        raise ValueError(f"unknown wire {wire!r}; Lumen's wires are {sorted(WIRES)}")
    radius_mm, k = WIRES[wire]
    ei = flexural_rigidity_nmm2(k)
    buckle = tip_buckling_load_n(ei)
    grade = WIRE_GRADE.get(wire)
    # the published bend is measured 20-40 mm from the tip; the simulated wire's stiffest
    # bending joint is its last, one segment short of the hand
    stiff_mm = SIMULATED_MM - SEGMENT_MM
    stiff_f = 1.0 if not grade else 1.0 + (grade[0] - 1.0) * min(
        max((stiff_mm - grade[1]) / (grade[2] - grade[1]), 0.0), 1.0)
    bend = three_point_force_n(ei * stiff_f)
    rows = []

    def row(quantity, label, value, unit, basis, published, note=""):
        rows.append({"quantity": quantity, "label": label, "lumen": value, "unit": unit,
                     "basis": basis, "published": published,
                     "within_published_range": _within(value, published), "note": note})

    calibrated = wire == "0.035"
    row("distal_ei_nmm2", "Distal flexural rigidity EI", ei, "N*mm^2",
        "calibration point" if calibrated else "prediction", _published("distal_ei_nmm2", wire),
        "the force unit is fitted to the Glidewire's distal EI" if calibrated else "")
    row("tip_buckle_10mm_n", "Tip buckling load, distal 10 mm", buckle, "N", "prediction",
        _published("tip_buckle_10mm_n", wire), f"{buckle / GRAM_FORCE_N:.2f} gf")
    row("three_point_10mm_1mm_n", "Three-point bend, 10 mm span, 1 mm", bend, "N",
        "model parameter" if grade else "prediction",
        _published("three_point_10mm_1mm_n", wire),
        (f"at the stiffest simulated joint, {stiff_mm:g} mm from the tip ({stiff_f:.2f} times the "
         f"tip); the grade reaches {grade[0]:g} times, the bottom of the published range, at "
         f"{grade[2]:g} mm, where the hand holds the wire")
        if grade else "")
    if wire == "micro":
        row("torque_out_deg_at_360_in", "Tip rotation after one hub turn", 360.0, "deg",
            "model limit", _published("torque_out_deg_at_360_in", wire),
            "the hand turns the simulated wire 30 mm from its tip, so twist arrives without the "
            "lag a full-length wire shows")
        # Rounded CPU reading. test_paired_advance_matches_the_sheet reruns the stroke.
        row("insertion_force_n", "Force to advance through a microcatheter", .016, "N",
            "simulation", _published("insertion_force_n", wire),
            "mean bore drag on head-neck-cta, left internal carotid toward right anterior cerebral "
            "artery, first 1 mm push in 50 ms (straight profile, coefficient 0.1, model parameter); "
            "phenox reports mean insertion forces in an SL-10 (manufacturer data, KIF-0039B p. 10)")
    row("wall_friction", "Wall friction coefficient", WALL_FRICTION, "", "model parameter",
        _published("wall_friction", wire),
        "the middle of the measured range; the measurement is a catheter without a hydrophilic "
        "coat, so a coated wire is if anything slipperier")
    row("hand_push_limit_n", "Largest push before the hand's grip slips", hand_push_limit_n(),
        "N", "model parameter", _published("insertion_force_n", wire),
        "compared with the force real operators need to advance the wire")
    return {
        "wire": wire,
        "diameter_mm": 2.0 * radius_mm,
        "diameter_in": round(2.0 * radius_mm / 25.4, 4),
        "bend_stiffness_solver": k,
        "bend_grade": None if grade is None else {"factor": grade[0], "soft_mm": grade[1],
                                                  "full_mm": grade[2]},
        "segment_mm": SEGMENT_MM,
        "device_force_n_per_solver_unit": DEVICE_FORCE_N,
        "rows": rows,
        "assumptions": list(ASSUMPTIONS),
        "sources": dict(SOURCES),
    }


def format_sheet(sheet: dict) -> str:
    """A plain-text rendering of a wire or catheter sheet for the terminal."""
    kind = "catheter" if "catheter" in sheet else "wire"
    if kind == "catheter":
        lines = [f"Lumen catheter {sheet['catheter']!r}: bending stiffness "
                 f"{sheet['bend_stiffness_solver']:g} solver units per {sheet['segment_mm']:g} mm joint"]
    else:
        lines = [f"Lumen wire {sheet['wire']!r}: {sheet['diameter_mm']:.2f} mm "
                 f"({sheet['diameter_in']:.3f} in), bending stiffness {sheet['bend_stiffness_solver']:g} "
                 f"solver units per {sheet['segment_mm']:g} mm joint"
                 + ("" if not sheet.get("bend_grade") else
                    f" at the tip, rising {sheet['bend_grade']['factor']:g}x from "
                    f"{sheet['bend_grade']['soft_mm']:g} to {sheet['bend_grade']['full_mm']:g} mm back")]
    for r in sheet["rows"]:
        pub = "; ".join(
            f"{p[kind]} {p['value'][0]:g}-{p['value'][1]:g}" if isinstance(p["value"], list)
            else f"{p[kind]} {p['value']:g}" for p in r["published"]) or ("none found" if kind == "catheter" else "none")
        verdict = {True: "in range", False: "OUT of range", None: ""}[r["within_published_range"]]
        precision = 6 if kind == "catheter" else 4
        value = f"{r['lumen']:.{precision}g} {r['unit']}".rstrip()
        lines.append(f"  {r['label']}: Lumen {value} ({r['basis']}"
                     f"{', ' + verdict if verdict else ''})")
        lines.append(f"      published: {pub}")
        if kind == "catheter":
            lines.extend(f"      {sheet['sources'][p['source']]}" for p in r["published"])
        if r["note"]:
            lines.append(f"      {r['note']}")
    lines.append("  Modelling limits:")
    lines += [f"    - {a}" for a in sheet["assumptions"]]
    return "\n".join(lines)
