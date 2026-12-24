"""Record a run for replay: the wire's node positions at every step, in the anatomy's frame.

``lumen view ANATOMY --run`` drives the wire to a target with :class:`FollowPolicy`, a simple
scripted operator. Single-wire files use ``lumen-replay/0``; runs with the catheter use
``lumen-replay/1`` and carry both sets of positions and wall forces. Any other
policy (an RL agent, say) can be recorded the same way with :func:`record`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeGuard

import numpy as np

REPLAY_VERSION = "lumen-replay/0"
PAIRED_REPLAY_VERSION = "lumen-replay/1"
ENV_DEFAULTS = {"max_insertion": 2.0}


class FollowPolicy:
    """How a person probes a branch point: push; when the tip leaves the route or stops gaining,
    pull back until it is on the route a few millimetres short of the branch point it stuck at
    (or of where it stuck, away from a branch), turn the shaped tip a little (about 30
    degrees), and push again. Successive tries sweep the tip round the full circle from the
    same approach, so a branch that opens only at one roll is found.

    It reads the env's ``tip_mm`` (the tip's place along the route, tracked inside the vessels)
    and ``branch_mm`` (the roadmap's branch points along the route) when present; otherwise it
    falls back to the distance to the target."""

    def __init__(self, stall_steps: int = 6, max_back: int = 15, turn_steps: int = 2,
                 back_mm: float = 3.0, approach_mm: float = 5.0):
        self.stall_steps, self.max_back, self.turn_steps = stall_steps, max_back, turn_steps
        self.back_mm, self.approach_mm = float(back_mm), float(approach_mm)
        self.reset()

    def reset(self):
        self.phase, self.count, self.best, self.since = "push", 0, np.inf, 0
        self.back_to = None

    def _pullback_target(self, info) -> float:
        """Where to pull back to: ``approach_mm`` short of the branch point the tip is stuck at
        (the nearest on the roadmap, ``branch_mm``), and at least ``approach_mm`` behind the
        tip; else ``back_mm`` short of where it stuck."""
        tip = float(info["tip_mm"])
        near = [b for b in info.get("branch_mm", ())
                if b - 2.0 * self.approach_mm <= tip <= b + self.approach_mm]
        if near:
            b = min(near, key=lambda b: abs(b - tip))
            return min(b - self.approach_mm, tip - self.approach_mm)
        return tip - self.back_mm

    def __call__(self, info: dict) -> np.ndarray:
        if info:
            self._update(info)
        return {"push": np.array([1.0, 0.0]), "back": np.array([-1.0, 0.0]),
                "turn": np.array([0.0, 1.0])}[self.phase].astype(np.float32)

    def _update(self, info):
        tracked = "tip_mm" in info
        if self.phase == "push":
            # progress of this push, from where it began (not the furthest point ever reached,
            # which a push after a pull-back must first re-cover)
            d = -float(info["tip_mm"]) if tracked else float(info.get("dist", np.inf))
            if d < self.best - 0.3:
                self.best, self.since = d, 0
            else:
                self.since += 1
            if info.get("off_route") or self.since >= self.stall_steps:
                self.phase, self.count = "back", 0
                self.back_to = self._pullback_target(info) if tracked else None
        elif self.phase == "back":
            self.count += 1
            if self.back_to is not None:
                short = float(info.get("tip_mm", self.back_to)) <= self.back_to
            else:
                short = self.count >= 3
            if (not info.get("off_route") and short) or self.count >= self.max_back:
                self.phase, self.count = "turn", 0
                self.best, self.since = np.inf, 0
        else:
            self.count += 1
            if self.count >= self.turn_steps:
                self.phase, self.since, self.best = "push", 0, np.inf


class PairedAdvance:
    """Repeat the neck CTA example: four wire pushes, then four catheter pushes."""

    def reset(self):
        self.step = 0

    def __call__(self, info):
        push_wire = self.step % 8 < 4
        self.step += 1
        return [.5, 0., 0., 0.] if push_wire else [0., 0., .5, 0.]


def record(env, policy=None, steps: int = 400, *, anatomy: str = "", target: str = "",
           stop_after=None, seed=None) -> dict:
    """Record a policy. Optional stop_after(action, info) sees even the terminal step.

    Return true from the callback to stop early without changing the environment's
    wire endpoint verdict. The callback sees raw metrics before display rounding.
    """
    pair = getattr(env, "_pair", None)
    if pair is not None and policy is None:
        raise ValueError("paired recording needs a policy with four controls")
    policy = policy or FollowPolicy()
    if hasattr(policy, "reset"):
        policy.reset()
    if seed is None:
        env.reset()
    else:
        env.reset(seed=seed)
    drawn = getattr(env, "physics", None) is not None
    device_sha = getattr(env, "device_sha256", None)
    exact = drawn or device_sha is not None
    try:                                     # the env's own distance, as every step reports it
        start = {"dist": abs(float(env._features()["s"]) - float(env.target_s))}
    except AttributeError:
        start = {}                           # a stand-in env: _frame falls back to the route length
    track = _WireTrack(env)
    first = _frame(env, 0, np.zeros(4 if pair is not None else 2), start, track)
    if first is None:
        raise RuntimeError("a device starting position is not finite; nothing to record")
    frames = [first]
    info: dict = {}
    outcome = {"reached": False, "steps": 0, "left_mm": frames[0]["left_mm"]}
    for k in range(1, steps + 1):
        action = np.asarray(policy(info), np.float32)
        if exact and pair is None:
            action = action.ravel()  # canonical shape accepted by the single-wire parser
        _, _, term, trunc, info = env.step(action)
        stop = stop_after is not None and stop_after(action, info)
        frame = _frame(env, k, action, info, track)
        if info.get("diverged") or frame is None:
            # The solver blew up: its positions may be NaN. End the replay on the last good frame.
            outcome = {**outcome, "diverged": True}
            if exact and pair is None:
                outcome["failed_step"] = {"action": action.tolist()}
            if pair is not None:
                outcome["failed_step"] = {"advance_force_n": info["wire"]["advance_force_n"],
                                          "action": action.tolist(), "dt_s": info["dt_s"],
                                          "wall_n": round(float(info["wall_force_n"]), 5),
                                          "overlap_mm": float(info["max_pen"])}
            break
        frames.append(frame)
        outcome = {"reached": bool(info.get("success")), "steps": k,
                   "left_mm": round(float(info.get("dist", 0.0)), 2)}
        if term or trunc or stop:
            break
    pens = [f["overlap_mm"] for f in frames]
    outcome["max_overlap_mm"] = round(max(pens), 3)
    outcome["peak_wall_force_n"] = max(f.get("wall_n", f["wire"]["wall_n"]) for f in frames)
    bends = [f["wire"]["bend_r_mm"] for f in frames if f["wire"]["bend_r_mm"] is not None]
    outcome["tightest_bend_mm"] = min(bends) if bends else None
    from lumen.viewer.scene import fingerprint

    timing = {"dt_s": 5e-3 * getattr(env, "substeps", 4)}
    if pair is not None:
        if "failed_step" in outcome:
            failed = outcome["failed_step"]
            outcome["max_overlap_mm"] = max(outcome["max_overlap_mm"], failed["overlap_mm"])
            outcome["peak_wall_force_n"] = max(outcome["peak_wall_force_n"], failed["wall_n"])
        # Variable-duration actions: keep each duration and use the mean for
        # players with a fixed frame interval. A pre-solve stop takes no time.
        durations = [f["dt_s"] for f in frames if f["dt_s"] > 0]
        if "failed_step" in outcome and outcome["failed_step"]["dt_s"] > 0:
            durations.append(outcome["failed_step"]["dt_s"])
        timing["catheter_radius_mm"] = float(pair.profile.outer_radius_mm)
        timing["bore_friction"] = float(pair.profile.bore_friction)
        if durations:
            timing["dt_s"] = sum(durations) / len(durations)
    return {"version": PAIRED_REPLAY_VERSION if pair is not None else REPLAY_VERSION,
            "anatomy": Path(anatomy).name if anatomy else "",
            "anatomy_id": fingerprint(env.asset), "target": target,
            "target_node": getattr(env, "target_node", None),
            **timing,
            **({"device_sha256": device_sha, "wall_friction": float(env.wall_friction),
                "bend_stiffness": float(env.bend_stiffness)} if device_sha is not None else {}),
            **({"physics": env.physics, "physics_seed": env.physics_seed,
                "physics_ranges": {k: list(v) for k, v in env._ranges.items()}} if drawn else {}),
            "device_radius_mm": float(getattr(env, "device_radius_mm", 0.2)),
            "wire": str(getattr(env, "wire", "micro")),
            "route": np.round(np.asarray(env.route_frame.points, float), 2).tolist(),
            "frames": frames, "outcome": outcome}


def tightest_bend_mm(nodes) -> float | None:
    """Radius of the wire's sharpest bend: at each joint, the circle through the two half
    segments either side of it (segment length over the turn angle). None when it is straight."""
    pts = np.asarray(nodes, float)
    seg = np.diff(pts, axis=0)
    length = np.linalg.norm(seg, axis=1)
    if len(seg) < 2 or not (length > 1e-9).all():
        return None
    t = seg / length[:, None]
    angle = np.arccos(np.clip(np.sum(t[1:] * t[:-1], axis=1), -1.0, 1.0))
    bent = angle > 1e-3
    if not bent.any():
        return None
    radius = 0.5 * (length[1:] + length[:-1])[bent] / angle[bent]
    return round(float(radius.min()), 2)


class _WireTrack:
    """The hand's turn and the tip's roll through a run, the roll unwrapped from step to step
    so that a tip that turns more than half a revolution is counted, not folded back."""

    def __init__(self, env):
        roll = getattr(env, "_tip_roll", None)
        self.roll0 = self.last = float(roll()) if callable(roll) else 0.0
        self.tip = 0.0

    def tip_deg(self, roll) -> float:
        if roll is not None and np.isfinite(roll):
            step = (float(roll) - self.last + np.pi) % (2.0 * np.pi) - np.pi
            self.tip += step
            self.last = float(roll)
        return float(np.degrees(self.tip))


def _frame(env, k: int, action, info: dict, track: _WireTrack | None = None) -> dict | None:
    pos = np.asarray(env.sim.body_positions(), float)
    if not np.isfinite(pos).all():
        return None
    track = track or _WireTrack(env)
    wire = {
        # the step's peak wall force, device-referenced (lumen.wire_data): solver wall load
        # times the factor fitted to a real wire's stiffness, not an injury threshold
        "wall_n": round(float(info.get("wall_force_n", 0.0)), 5),
        "bend_r_mm": tightest_bend_mm(pos),
        "hub_deg": round(float(np.degrees(info.get("hub_turn", 0.0))), 1),
        "tip_deg": round(track.tip_deg(info.get("tip_roll")), 1),
    }
    extra = {}
    if getattr(env, "_pair", None) is not None:
        cath = np.asarray(env.sim.catheter_positions(), float)
        if not np.isfinite(cath).all():
            return None
        # The environment's top-level load is the peak across the wall, not
        # the load of the wire alone. Preserve it separately from the two rods.
        catheter = {"nodes": np.round(cath, 2).tolist()}
        extra = {"catheter": catheter, "dt_s": info["dt_s"] if k else 0.,
                 "wall_n": wire["wall_n"], "unsafe": bool(info.get("unsafe"))}
        for name, device in (("wire", wire), ("catheter", catheter)):
            device["wall_n"] = round(float(info[name]["wall_force_n"]), 5) if k else 0.
            device["overlap_mm"] = round(float(info[name]["max_pen"]), 3) if k else 0.
        wire["advance_force_n"] = info["wire"]["advance_force_n"] if k else 0.
        controls = np.asarray(action, float).tolist()
    elif getattr(env, "physics", None) is not None or getattr(env, "device_sha256", None) is not None:
        controls = np.asarray(action, float).tolist()  # rerun the actual float32 controls
    else:
        controls = [round(float(a), 3) for a in np.asarray(action).ravel()[:2]]
    return {"step": k, "nodes": np.round(pos, 2).tolist(),
            "action": controls, **extra,
            "left_mm": round(float(info.get("dist", env.L)), 2),
            "overlap_mm": round(float(info.get("max_pen", 0.0)), 3),
            "off_route": bool(info.get("off_route", False)),
            "wire": wire}


def save(replay: dict, path: str | Path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(replay, separators=(",", ":"), allow_nan=False))
    return p


def _number(value) -> TypeGuard[int | float]:
    return type(value) in (float, int) and abs(value) <= float(np.finfo(float).max)


def _check_nodes(path, nodes, name):
    if (not isinstance(nodes, list) or len(nodes) < 2 or
            not all(isinstance(p, list) and len(p) == 3 and all(_number(x) for x in p) for p in nodes)):
        raise ValueError(f"{path}: frame has no usable {name} positions")


def _check_paired_step(path, step, force):
    if not _number(force):
        raise ValueError(f"{path}: invalid advance_force_n")
    if not _number(step.get("dt_s")) or step["dt_s"] < 0:
        raise ValueError(f"{path}: invalid elapsed dt_s")
    action = step.get("action")
    if (not isinstance(action, list) or len(action) != 4
            or not all(_number(a) and abs(a) <= 1 for a in action)):
        raise ValueError(f"{path}: paired frame needs four controls in [-1, 1]")


def _check_draw(data):
    from lumen.wire_data import draw_ranges, sample_parameters

    paired = data.get("version") == PAIRED_REPLAY_VERSION
    if (data.get("version") not in (REPLAY_VERSION, PAIRED_REPLAY_VERSION)
            or not isinstance(data.get("wire"), str) or not isinstance(data.get("physics_ranges"), dict)):
        raise ValueError("invalid physics ranges or wire")
    ranges = draw_ranges(data["physics_ranges"], data["wire"], paired=paired)
    expected, _ = sample_parameters(ranges, data.get("physics_seed"))
    draw = data.get("physics")
    if (draw != expected or not all(_number(x) for x in draw.values())
            or ("bore_friction" in draw and draw["bore_friction"] != data.get("bore_friction"))):
        raise ValueError("physics draw does not match the recorded seed and ranges")

    _check_controls(data, paired)


def _check_controls(data, paired):
    outcome = data.get("outcome")
    if not isinstance(outcome, dict) or not all(isinstance(data.get(key), str) for key in ("anatomy", "target")):
        raise ValueError("missing physics replay outcome, anatomy or target")
    if "failed_step" in outcome or outcome.get("diverged"):
        failed = outcome.get("failed_step")
        if not isinstance(failed, dict) or outcome.get("diverged") is not True:
            raise ValueError("inconsistent failed_step in physics replay")
        if paired:
            _check_paired_step("physics replay", failed, failed.get("advance_force_n"))
        else:
            _check_wire_action(failed.get("action"))
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames or not all(isinstance(f, dict) for f in frames):
        raise ValueError("invalid physics replay frames")
    for frame in frames:
        if paired:
            if not isinstance(frame.get("wire"), dict):
                raise ValueError("missing wire in physics replay")
            _check_paired_step("physics replay", frame, frame["wire"].get("advance_force_n"))
        else:
            _check_wire_action(frame.get("action"))


def _check_wire_action(action):
    if not (isinstance(action, list) and len(action) in (1, 2) and all(_number(x) for x in action)):
        raise ValueError("expected one or two finite wire controls")


def verify_draw(env, replay: dict) -> bool:
    """Re-run saved controls in an equivalently configured environment, including failed steps."""
    _check_draw(replay)
    if "device_sha256" in replay or getattr(env, "physics", None) is None:
        raise ValueError("drawn replay mismatch: physics")
    return _verify_controls(env, replay, replay["physics_seed"])


def verify_device(env, replay: dict) -> bool:
    """Replay exact controls with a matching calibrated environment."""
    if getattr(env, "device_sha256", None) is None:
        raise ValueError("expected an environment with a device file")
    _check_device(replay, env.device_sha256)
    return _verify_controls(env, replay, None)


def _check_device(data, sha):
    from lumen.calibrated_device import check_binding

    check_binding(data, sha)
    if (data.get("version") not in (REPLAY_VERSION, PAIRED_REPLAY_VERSION)
            or data.get("wire") != "micro" or data.keys() & {"physics", "physics_seed", "physics_ranges"}):
        raise ValueError("invalid device file replay configuration")
    _check_controls(data, data["version"] == PAIRED_REPLAY_VERSION)


def _verify_controls(env, replay, seed):
    if (getattr(env, "_pair", None) is not None) != (replay["version"] == PAIRED_REPLAY_VERSION):
        raise ValueError("replay mismatch: device configuration")
    if env.wire != replay["wire"]:
        raise ValueError("replay mismatch: physics or wire")
    actions = [frame["action"] for frame in replay["frames"][1:]]
    if "failed_step" in replay["outcome"]:
        actions.append(replay["outcome"]["failed_step"]["action"])
    commands = iter(actions)
    actual = record(env, lambda _: next(commands), len(actions), anatomy=replay["anatomy"],
                    target=replay["target"], seed=seed)
    # Only the recorder's output is reproducible. The caller owns extra reports such as access.
    expected = {key: replay.get(key) for key in actual if key in replay}
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError("replay mismatch")
    return True


def load(path: str | Path, *, device_file=None) -> dict:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("version") not in (REPLAY_VERSION, PAIRED_REPLAY_VERSION):
        raise ValueError(f"{path} is not a Lumen replay ({REPLAY_VERSION} or {PAIRED_REPLAY_VERSION})")
    if data.keys() & {"device_sha256", "wall_friction", "bend_stiffness"} or device_file is not None:
        from lumen.calibrated_device import load_device
        from lumen.envs.tree_nav import WALL_FRICTION, WIRES

        params, sha = load_device(device_file) if device_file is not None else ({}, None)
        if sha is None:
            raise ValueError("missing device file for calibrated replay")
        _check_device(data, sha)
        expected = {"wall_friction": params.get("wall_friction", WALL_FRICTION),
                    "bend_stiffness": WIRES["micro"][1] * params.get("wire_scale", 1.)}
        for key, value in expected.items():
            if not _number(data.get(key)) or data[key] != value:
                raise ValueError(f"recorded {key} does not match the device file")
        if data["version"] == PAIRED_REPLAY_VERSION:
            from lumen.catheter import BORE_FRICTION

            bore = data.get("bore_friction")
            if not _number(bore) or bore != params.get("bore_friction", BORE_FRICTION):
                raise ValueError("recorded bore friction does not match the device file")
    elif data.keys() & {"physics", "physics_seed", "physics_ranges"}:
        _check_draw(data)
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{path}: the replay has no frames")
    # Older paired recordings have four controls and drag, but only wire positions.
    both = data["version"] == PAIRED_REPLAY_VERSION
    paired = "bore_friction" in data
    if both:
        if not paired:
            raise ValueError(f"{path}: paired replay requires bore_friction")
        radius, outer = data.get("device_radius_mm"), data.get("catheter_radius_mm")
        if not (_number(radius) and _number(outer) and 0 < radius < outer):
            raise ValueError(f"{path}: invalid wire or catheter radius")
    elif "catheter_radius_mm" in data:
        raise ValueError(f"{path}: catheter geometry needs version {PAIRED_REPLAY_VERSION}")
    if paired:
        from lumen.catheter import validate_bore_friction
        validate_bore_friction(data["bore_friction"])
        outcome = data.get("outcome")
        if not isinstance(outcome, dict):
            raise ValueError(f"{path}: missing paired outcome")
        if outcome.get("diverged") or "failed_step" in outcome:
            failed = outcome.get("failed_step")
            if not isinstance(failed, dict) or outcome.get("diverged") is not True:
                raise ValueError(f"{path}: inconsistent failed_step")
            _check_paired_step(path, failed, failed.get("advance_force_n"))
    for f in frames:
        if not isinstance(f, dict):
            raise ValueError(f"{path}: a frame is not an object")
        _check_nodes(path, f.get("nodes"), "wire")
        if both:
            cath = f.get("catheter")
            if not isinstance(cath, dict):
                raise ValueError(f"{path}: missing catheter")
            _check_nodes(path, cath.get("nodes"), "catheter")
            for device in (f, cath, f.get("wire")):
                if not isinstance(device, dict) or not _number(device.get("wall_n")) or device["wall_n"] < 0:
                    raise ValueError(f"{path}: invalid wall_n")
                if not _number(device.get("overlap_mm")) or device["overlap_mm"] < 0:
                    raise ValueError(f"{path}: invalid overlap_mm")
        elif "catheter" in f:
            raise ValueError(f"{path}: catheter geometry needs version {PAIRED_REPLAY_VERSION}")
        wire = f.get("wire")
        if paired or (isinstance(wire, dict) and "advance_force_n" in wire):
            force = wire.get("advance_force_n") if isinstance(wire, dict) else None
            if not paired:
                raise ValueError(f"{path}: paired replay requires bore_friction")
            _check_paired_step(path, f, force)
        for key in ("left_mm", "overlap_mm"):
            v = f.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"{path}: frame {f.get('step')} has no {key}")
    dt = data.get("dt_s")
    if dt is not None and (isinstance(dt, bool) or not isinstance(dt, (int, float))
                           or not np.isfinite(dt) or dt <= 0):
        raise ValueError(f"{path}: dt_s must be a positive number of seconds")
    return data
