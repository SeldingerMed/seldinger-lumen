"""One-factor sensitivity on the named routes of the shipped scans."""
import math

from lumen import cases
from lumen.experiments.paired_routes import Operator
from lumen.viewer.record import FollowPolicy
from lumen.wire_data import parameter_ranges


def summarize(steps):
    """Track peaks before display rounding, including failed attempts."""
    if not all(math.isfinite(s[k]) for s in steps for k in ("wall_force_n", "max_pen")):
        raise ValueError("expected finite wall metrics")
    peak = max(s["wall_force_n"] for s in steps)
    overlap = max(s["max_pen"] for s in steps)
    diverged = any(s.get("diverged", False) for s in steps)
    conflict = any(s.get("bore_conflict", False) for s in steps)
    reached = steps[-1]["success"] and not (diverged or conflict)
    return dict(steps=len(steps), peak_n=peak, overlap_mm=overlap, diverged=diverged,
                bore_conflict=conflict, reached=reached, safe_reached=reached and overlap <= .3)


def attempt(case, target, paired, parameter=None, level=None, *, wire=None):
    """Use a matched baseline to resolve the auto wire before scaling its stiffness."""
    options = dict(device="cpu", max_steps=400, catheter="straight" if paired else None)
    if parameter is not None:
        if level not in ("low", "mid", "high"):
            raise ValueError("expected low, mid or high")
        if parameter == "wire_scale" and wire is None:
            wire = cases.make_env(case, target, **options).wire
        low, high = parameter_ranges(wire or "micro", paired=paired)[parameter]
        value = {"low": low, "mid": (low + high) / 2, "high": high}[level]
        options.update(draw_physics={parameter: (value, value)}, physics_seed=0)
    env = cases.make_env(case, target, **options)
    if wire is not None and wire != env.wire:
        raise ValueError("wire changed between arms")
    operator = Operator(env, "alternate") if paired else FollowPolicy()
    best, last, stalled = -math.inf, 0, False
    steps = []
    info = {}
    for _ in range(env.max_steps):
        _, _, term, trunc, info = env.step(operator(info))
        steps.append(info)
        if term or trunc:
            break
        if paired:
            # The same stop rules as the two-hand access script, but score the
            # wire endpoint on every route, not catheter parking in a branch.
            if info["unsafe"]:
                break
            progress = info["wire"]["tip_mm"] + info["catheter"]["tip_mm"]
            if progress > best + .3:
                best, last = progress, len(steps)
            if len(steps) - last >= 10:
                stalled = True
                break
    return dict(case=case, target=target, paired=paired, parameter=parameter, level=level,
                draw=env.physics, wire=env.wire, start=env.start_node, length_mm=env.L,
                end=env.target_node, stalled=stalled, **summarize(steps))
