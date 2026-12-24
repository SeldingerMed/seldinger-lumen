"""An agent's seat at the table: tools to drive the wire, fluoroscopy to watch it, a judged result.

A ``Session`` puts any agent (a frontier model calling tools, a script, a person) in the position
of an interventionalist at a C-arm. The agent sees what the operator sees: a fluoroscopy frame
of the wire on a contrast road-map with the target ringed, how far the wire has been fed in and
turned at the hub, and the simulated wall force.
It does not see the route, the distance left or the simulator's state. Three tools act:

* ``move(advance_mm, rotate_deg, device="wire")`` selects one hub to advance and turn;
* ``set_view(lao_deg, cra_deg, field_mm)`` swings the C-arm, at no cost in procedure steps;
* ``finish(reached)`` ends the attempt with the agent's own verdict.

The environment, not the agent, decides whether the tip reached the target. A ``finish`` that
claims success when the tip is not there is counted as a false claim. Every environment action
is recorded, so ``verify_episode`` can replay an episode without the agent and confirm its
result (``lumen.bench`` does the same for policies).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from lumen.agent import render
from lumen.agent.paired import PEAKS, Access, valid_record
from lumen.sensors.dsa_stress import (
    DSAStressParams,
    effective_frame_index,
    resolve_stress,
)

AGENT_PROTOCOL = "lumen-agent/3"   # 3: wall friction, re-set suite
SAFETY_MAX_PEN = 0.3              # mm of wall overlap, as lumen.bench
ROADMAP_CACHE = 8                 # road-maps kept, one per recent C-arm view
MAX_ADVANCE_MM = 20.0
MAX_ROTATE_DEG = 180.0

WIRE_TOOLS = [
    {
        "name": "move",
        "description": (
            "Push (positive) or pull back (negative) the guidewire at the hub by advance_mm, and "
            "turn it at the hub by rotate_deg (positive and negative turn opposite ways). "
            "Both happen together, spread over the same stretch of time. The wire's shaped tip "
            "points where the turn leaves it, which is how you choose a branch. Returns the new "
            "fluoroscopy frame."),
        "parameters": {
            "type": "object",
            "properties": {
                "advance_mm": {"type": "number", "minimum": -MAX_ADVANCE_MM,
                               "maximum": MAX_ADVANCE_MM, "description": "mm; negative pulls back"},
                "rotate_deg": {"type": "number", "minimum": -MAX_ROTATE_DEG,
                               "maximum": MAX_ROTATE_DEG, "description": "degrees at the hub"},
            },
        },
    },
    {
        "name": "set_view",
        "description": (
            "Swing the C-arm to see the anatomy from another angle, or change the field of view to "
            "zoom. Angles use the C-arm convention: lao_deg positive is LAO, negative RAO; "
            "cra_deg positive cranial, negative caudal. Costs no procedure time. Returns the "
            "frame from the new position."),
        "parameters": {
            "type": "object",
            "properties": {
                "lao_deg": {"type": "number", "minimum": -90, "maximum": 90},
                "cra_deg": {"type": "number", "minimum": -45, "maximum": 45},
                "field_mm": {"type": "number", "minimum": 20, "maximum": 400},
            },
        },
    },
    {
        "name": "finish",
        "description": (
            "End the attempt. Set reached to true if you judge the wire tip is in the ringed "
            "target, false to give up. The simulator checks the tip itself; a wrong claim of "
            "success counts against you."),
        "parameters": {
            "type": "object",
            "properties": {"reached": {"type": "boolean"}},
            "required": ["reached"],
        },
    },
]

# MCP exposes the device selector before a task is chosen. The ranked model
# runner keeps its original prompt, including the wire-only parameter list.
TOOLS = deepcopy(WIRE_TOOLS)
TOOLS[0]["parameters"]["properties"]["device"] = {
    "type": "string", "enum": ["wire", "catheter"], "default": "wire",
    "description": "Select one hub. Catheter only on two-device tasks.",
}
TOOLS[0]["description"] = (
    "Push (positive) or pull back (negative) one device by advance_mm, turning it at the hub "
    "by rotate_deg. On parking tasks, move with no arguments holds both hands still for one "
    "step. Returns the fluoroscopy frame.")
TOOLS[2]["description"] = (
    "End the attempt. Set reached to true if you judge the task complete or false to give up. "
    "The simulator checks your claim.")

BRIEFING = (
    "You are the operator in a simulated neurovascular or peripheral angiography suite, "
    "driving a guidewire through a patient's arteries reconstructed from a real CT or MR "
    "angiogram. Each image is a live fluoroscopy frame over a contrast road-map: arteries are "
    "darker grey tubes, the guidewire is the thin black line inside them, and a white ring "
    "marks the target. Patient right is on the left of a frontal (AP) image. Steer the wire to "
    "the ring: push it, pull it back, and turn its shaped tip at the hub to pick branches. "
    "Swing the C-arm when vessels overlap. Press gently: the readout tells you how hard the "
    "wire pushes on the vessel wall. Call finish(reached=true) once the tip sits in the ring, "
    "or finish(reached=false) to stop.")


@dataclass(frozen=True)
class AgentTask:
    """One navigation problem on a shipped case: reach ``target`` from the case's entry."""
    name: str
    case: str
    target: str
    tier: str
    max_steps: int = 400            # simulator steps (each feeds at most max_insertion mm)
    max_calls: int = 60             # tool calls the agent may make
    pair_route: str | None = None

    @property
    def tools(self):
        return TOOLS if self.pair_route else WIRE_TOOLS

    @property
    def park(self) -> bool:
        return self.pair_route in ("neck", "left-m1")

    @property
    def briefing(self) -> str:
        if not self.pair_route:
            return BRIEFING
        goal = ("Push the catheter until both tips pass the white ring into the target branch, "
                "then immediately hold both hands still for one step with move(advance_mm=0)."
                if self.park
                else "Bring the catheter into the left subclavian artery before the wire reaches "
                     "the white target ring.")
        return ("Drive two straight devices on simulated fluoroscopy. The wire is the thin black "
                "line. The catheter is wider with a dark band at its tip. Select device='wire' "
                "(default) or device='catheter' on each move. Patient right is on the left of an "
                "AP image. Use set_view to separate overlapping vessels. Watch both wall forces. "
                "Use finish to give your verdict or stop. Keep the wire ahead. " + goal)

    def make_env(self, *, device_file=None):
        if self.pair_route:
            from lumen.experiments.paired_routes import make_env

            return make_env(self.pair_route, max_steps=self.max_steps, device_file=device_file)
        from lumen import cases

        return cases.make_env(self.case, self.target, max_steps=self.max_steps,
                              max_insertion=2.0, device_file=device_file)


@dataclass
class Episode:
    """What happened in one attempt: the calls, the simulator actions, the judged outcome."""
    task: str
    agent: str
    protocol: str = AGENT_PROTOCOL
    calls: list = field(default_factory=list)
    actions: list = field(default_factory=list)       # every simulator action, in order
    outcome: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    stress: dict | None = None
    frame_size: int | None = None
    start_image_sha256: str | None = None
    final_image_sha256: str | None = None
    digest: str = ""
    device_sha256: str | None = None

    def to_dict(self) -> dict:
        out = {"task": self.task, "agent": self.agent, "protocol": self.protocol,
               "calls": self.calls, "actions": self.actions, "outcome": self.outcome,
               "usage": self.usage, "digest": self.digest}
        if self.device_sha256 is not None:
            out["device_sha256"] = self.device_sha256
        if self.stress is not None:
            out["stress"] = self.stress
        if self.frame_size is not None:
            out["frame_size"] = self.frame_size
        if self.start_image_sha256 is not None:
            out["start_image_sha256"] = self.start_image_sha256
        if self.final_image_sha256 is not None:
            out["final_image_sha256"] = self.final_image_sha256
        return out


JUDGED = ("reached", "safe", "steps", "calls", "max_overlap_mm", "peak_wall_force_n", "progress",
          "ended_by", "claimed", "false_claim")


def episode_digest(task: str, actions: list, outcome: dict, calls: list | None = None,
                   usage: dict | None = None, agent: str = "",
                   stress: dict | None = None, frame_size: int | None = None,
                   start_image_sha256: str | None = None,
                   final_image_sha256: str | None = None,
                   device_sha256: str | None = None) -> str:
    """SHA-256 over the task, the simulator actions, the tool calls, the judged outcome, the
    usage (tokens and cost) and any active visual-stress metadata.

    It shows a file has not been edited since it was written; it is not a signature (anyone can
    recompute it). What makes a result trustworthy is ``verify_episode``, which replays the
    actions (and rendered stress frames when visual stress is active) and recomputes every
    judged field. Cost is the exception: it comes from the provider's bill, so replay cannot
    check it, and the board reports it as recorded."""
    judged = {k: outcome.get(k) for k in JUDGED}
    judged.update({k: outcome[k] for k in PEAKS if k in outcome})
    payload = {"protocol": AGENT_PROTOCOL, "task": task, "agent": agent,
               "actions": actions,
               "calls": calls or [], "outcome": judged, "usage": usage or {}}
    if device_sha256 is not None:
        payload["device_sha256"] = device_sha256
    if stress is not None:
        payload["stress"] = stress
    if frame_size is not None:
        payload["frame_size"] = frame_size
    if start_image_sha256 is not None:
        payload["start_image_sha256"] = start_image_sha256
    if final_image_sha256 is not None:
        payload["final_image_sha256"] = final_image_sha256
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _number(args: dict, key: str, lo: float, hi: float, default: float = 0.0) -> float:
    value = args.get(key, default)
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{key} must be a number")
    try:
        value = float(value)
    except ValueError:
        raise ValueError(f"{key} must be a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return float(np.clip(value, lo, hi))


class Session:
    """One attempt at a task through the agent tools. ``env`` may be passed for tests."""

    def __init__(self, task: AgentTask, agent: str = "agent", *, size: int = 384, env=None,
                 seed: int | None = None,
                 stress: str | DSAStressParams | dict | None = None):
        self.task = task
        self.env = env if env is not None else task.make_env()
        self.size = size
        self._stress = resolve_stress(stress, seed=seed)
        self.seed = self._stress.seed if seed is None else int(seed)
        self.episode = Episode(
            task=task.name,
            agent=agent,
            device_sha256=getattr(self.env, "device_sha256", None),
            stress=None if self._stress.is_identity else self._stress.to_dict(),
            frame_size=None if self._stress.is_identity else int(size),
        )
        self.env.reset()
        self.access = Access(self.env, task.pair_route, task.park) if task.pair_route else None
        self._info: dict = {}
        self._pen = 0.0
        self._peak_n = 0.0
        self._done = False
        self._start_s = self._base_s()
        self._tip0 = float(self.env._tip_best)       # where the tip starts along the route
        pts = np.asarray(self.env.route_frame.points, float)
        lo, hi = pts.min(0), pts.max(0)
        self._home = tuple(float(x) for x in (lo + hi) / 2.0)
        self._home_field = float(np.clip(np.max(hi - lo) * 1.25, 30.0, 400.0))
        self.view = render.View(
            0.0, 0.0, self._home, self._home_field, size,
            sdd_mm=self._stress.perspective_sdd_mm,
        )
        self._roadmaps: dict = {}
        self._last_pulse: tuple[tuple, int] | None = None
        self._last_png: bytes | None = None
        self._target = np.asarray(
            next(n.position_mm for n in self.env.asset.nodes if n.id == self.env.target_node),
            float)
        if task.park:
            route = self.env.route_frame
            station = self.env._branch_mm[-1] + self.env.tree.blend_len
            self._target = np.array([np.interp(station, route.cum_s, x) for x in route.points.T])
        if not self._stress.is_identity:
            self.episode.start_image_sha256 = hashlib.sha256(self.image()).hexdigest()

    @property
    def stress(self) -> DSAStressParams:
        """Resolved DSA visual-stress parameters for this session."""
        return self._stress

    # -- what the agent sees ------------------------------------------------------------------
    def _base_s(self) -> float:
        base = np.asarray(self.env.sim.body_positions(), float)[0]
        return float(self.env.route_frame.project(base).s)

    def image(self) -> bytes:
        """The current fluoroscopy frame as PNG."""
        key = (
            self.view.lao,
            self.view.cra,
            self.view.field_mm,
            self.view.center,
            self.view.size,
            self.view.sdd_mm,
        )
        obs_idx = len(self.episode.calls) if self.episode.calls else int(self.env.steps)
        if obs_idx == 0:
            pulse_bin = 0
            render_frame_idx = 0
        else:
            pulse_bin = 1 + ((obs_idx - 1) // self._stress.frame_stride)
            render_frame_idx = effective_frame_index(obs_idx - 1, self._stress) + 1
        if (
            self._stress.frame_stride > 1
            and self._last_png is not None
            and self._last_pulse == (key, pulse_bin)
        ):
            return self._last_png

        if key not in self._roadmaps:
            if len(self._roadmaps) >= ROADMAP_CACHE:     # forget the oldest view
                del self._roadmaps[next(iter(self._roadmaps))]
            if self._stress.is_identity:
                self._roadmaps[key] = render.roadmap(self.env.asset, self.view)
            else:
                inlet = getattr(self.env, "start_node", None)
                if inlet is not None:
                    edges = getattr(self.env.asset, "edges", ())
                    graph_nodes = (
                        {e.node_a for e in edges if hasattr(e, "node_a")}
                        | {e.node_b for e in edges if hasattr(e, "node_b")}
                    )
                    if inlet not in graph_nodes:
                        inlet = None
                self._roadmaps[key] = render.roadmap(
                    self.env.asset,
                    self.view,
                    stress=self._stress,
                    inlet_node=inlet,
                    seed=self._stress.seed,
                )
        nodes = np.asarray(self.env.sim.body_positions(), float)
        # only the distal wire is simulated; the shaft behind it lies along the route the hand
        # feeds it on, back to the entry, and shows on fluoroscopy like the rest of the wire
        pair: dict = {}
        if self.task.pair_route:
            # The hands follow their own tracks, even on a wrong turn.
            drive = self.env._pair
            assert drive is not None
            behind = drive.paths[0]
            pair = dict(catheter_nodes=np.vstack([drive.paths[1], self.env.sim.catheter_positions()]),
                        catheter_radius_mm=drive.profile.outer_radius_mm)
        else:
            route = self.env.route_frame
            behind = np.asarray(route.points, float)[np.asarray(route.cum_s) < self._base_s()]
        nodes = np.vstack([behind, nodes])
        if self._stress.is_identity:
            seed = self.seed * 1_000_003 + len(self.episode.calls)
            img = render.frame(self._roadmaps[key], self.view, nodes, self._target,
                               wire_radius_mm=float(self.env.device_radius_mm), seed=seed, **pair)
        else:
            img = render.frame(self._roadmaps[key], self.view, nodes, self._target,
                               wire_radius_mm=float(self.env.device_radius_mm),
                               seed=self._stress.seed, stress=self._stress,
                               frame_index=render_frame_idx, **pair)
        png_bytes = render.png(img)
        if self._stress.frame_stride > 1:
            self._last_pulse = (key, pulse_bin)
            self._last_png = png_bytes
        return png_bytes

    def readout(self) -> str:
        """The operator's numbers: time used, wire fed and turned, force on the wall."""
        info = self._info
        if self.task.pair_route:
            lines = [f"Procedure time: {self.env.steps} of {self.task.max_steps} steps; "
                     f"{len(self.episode.calls)} of {self.task.max_calls} tool calls used."]
            for name in ("wire", "catheter"):
                rod = info.get(name, {})
                feed = rod.get("fed_mm", 0.)
                turn = math.degrees(rod.get("hub_turn", 0.))
                force = 1000 * rod.get("wall_force_n", 0.)
                lines.append(f"{name.title()} fed in {feed:.1f} mm, turned {turn:+.0f} deg at "
                             f"the hub; peak force on the wall this step: {force:.1f} mN.")
            return "\n".join([*lines, f"C-arm: {self.view.describe()}."])
        fed = self._base_s() - self._start_s
        turned = math.degrees(float(info.get("hub_turn", 0.0)))
        force_mn = 1e3 * float(info.get("wall_force_n", 0.0))
        feel = (f"pressing on the vessel wall with about {force_mn:.0f} mN" if force_mn >= 0.5
                else "moving freely")
        return (f"Procedure time: {self.env.steps} of {self.task.max_steps} steps; "
                f"{len(self.episode.calls)} of {self.task.max_calls} tool calls used.\n"
                f"Wire fed in {fed:.0f} mm, turned {turned:+.0f} deg at the hub; it is {feel}.\n"
                f"C-arm: {self.view.describe()}.")

    def start(self, briefing: bool = True) -> dict:
        """The opening observation: briefing (unless the caller sends it another way), task,
        readout and the first frame."""
        head = f"{self.task.briefing}\n\n" if briefing else ""
        png_bytes = self.image()
        if not self._stress.is_identity and self.episode.start_image_sha256 is None:
            self.episode.start_image_sha256 = hashlib.sha256(png_bytes).hexdigest()
        return {"text": f"{head}Task: reach the {self.task.target} ({self.task.case}).\n"
                        + self.readout(),
                "image_png": png_bytes, "done": False}

    # -- what the agent does ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self._done

    def call(self, name: str, args: dict | None) -> dict:
        """Run one tool call; returns ``{"text", "image_png", "done"}``. Bad calls are answered
        with an explanation and cost one call, as a confused instruction costs time."""
        if self._done:
            return {"text": "The attempt is over.", "image_png": None, "done": True}
        if self.access and self.episode.actions and not self.episode.calls:
            raise ValueError("cannot mix raw controls and tools in a paired attempt")
        args = dict(args or {})
        record = {"tool": name, "args": args}
        self.episode.calls.append(record)
        try:
            if "_unparsed" in args:
                raise ValueError("the arguments were not a JSON object")
            if name == "move":
                device = args.get("device", "wire")
                if device not in ("wire", "catheter"):
                    raise ValueError("device must be wire or catheter")
                if device == "catheter" and not self.task.pair_route:
                    raise ValueError("this task has a wire only")
                text = self._move(_number(args, "advance_mm", -MAX_ADVANCE_MM, MAX_ADVANCE_MM),
                                  _number(args, "rotate_deg", -MAX_ROTATE_DEG, MAX_ROTATE_DEG),
                                  device)
            elif name == "set_view":
                text = self._set_view(args)
            elif name == "finish":
                claim = args.get("reached")
                if not isinstance(claim, bool):
                    raise ValueError("reached must be true or false")
                self._end("claimed" if claim else "gave up", claimed=claim)
                text = "Attempt ended."
            else:
                raise ValueError(f"there is no tool called {name!r}; use move, set_view or finish")
        except ValueError as exc:
            record["error"] = str(exc)
            text = f"That call was not carried out: {exc}."
        if not self._done and len(self.episode.calls) >= self.task.max_calls:
            self._end("out of tool calls")
        record["steps"] = int(self.env.steps)
        if self._done:
            self._seal()                 # the last call's record is complete only now
            o = self.episode.outcome
            text += f"\nThe attempt is over ({o['ended_by']})."
            if self.task.pair_route:
                text += "\n" + self.readout()
            return {"text": text, "image_png": None, "done": True}
        png_bytes = self.image()
        if not self._stress.is_identity:
            record["image_sha256"] = hashlib.sha256(png_bytes).hexdigest()
        return {"text": text + "\n" + self.readout(), "image_png": png_bytes, "done": False}

    def _move(self, advance_mm: float, rotate_deg: float, device: str) -> str:
        env = self.env
        step_mm = float(env.max_insertion)
        twist = math.radians(rotate_deg)
        n = max(1, math.ceil(abs(advance_mm) / step_mm - 1e-9),
                math.ceil(abs(twist) / float(env.max_twist) - 1e-9))
        action = [round(advance_mm / n / step_mm, 6), round(twist / n / float(env.max_twist), 6)]
        if self.task.pair_route:
            action = action + [0., 0.] if device == "wire" else [0., 0.] + action
        for _ in range(n):
            if self._step(action):
                if self.access:
                    return "Both devices stopped."
                return ("The tip is in the target." if self.episode.outcome["reached"]
                        else "The procedure has stopped.")
        if self.task.pair_route:
            return f"Requested {device}: {advance_mm:+.1f} mm, {rotate_deg:+.0f} deg."
        return f"Moved: {advance_mm:+.1f} mm, {rotate_deg:+.0f} deg."

    def act(self, action) -> bool:
        """Apply [feed, turn] in [-1, 1], followed by the catheter pair if present.
        Return True once the attempt is over. Use raw controls or tools, not both,
        in a paired attempt so replay can check every call against its actions."""
        if self.access and self.episode.calls and not self.done:
            raise ValueError("cannot mix tools and raw controls in a paired attempt")
        return self._step(action)

    def _step(self, action):
        if self._done:
            return True
        if self.task.pair_route:
            a = np.asarray(action, float)
            if a.shape != (4,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
                raise ValueError("paired action needs four finite values in [-1, 1]")
            action = a.tolist()
        else:
            action = [float(np.clip(a, -1.0, 1.0)) for a in np.asarray(action, float).ravel()[:2]]
        _, _, terminated, truncated, info = self.env.step(np.asarray(action, np.float32))
        self.episode.actions.append(action)
        self._info = info
        self._pen = max(self._pen, float(info.get("max_pen", 0.0)))
        self._peak_n = max(self._peak_n, float(info.get("wall_force_n", 0.0)))
        if self.access:
            ending = self.access.step(action, info, terminated, truncated)
            if ending:
                self._end(ending)
        elif info.get("success"):
            self._end("reached the target")
        elif terminated or truncated:
            self._end("diverged" if info.get("diverged") else "out of procedure time")
        return self._done

    @property
    def info(self) -> dict:
        return self._info

    def _set_view(self, args: dict) -> str:
        v = self.view
        lao = _number(args, "lao_deg", -90.0, 90.0, v.lao)
        cra = _number(args, "cra_deg", -45.0, 45.0, v.cra)
        fld = _number(args, "field_mm", 20.0, 400.0, v.field_mm)
        # zoom on the wire's tip when narrowing the field, else keep the road-map centred
        if fld < self._home_field:
            center = tuple(float(x) for x in np.asarray(self.env.sim.body_positions(), float)[-1])
        else:
            center = self._home
        self.view = render.View(lao, cra, center, fld, self.size, sdd_mm=v.sdd_mm)
        return f"C-arm moved to {self.view.describe()}."

    def _end(self, ended_by: str, claimed: bool | None = None):
        self._done = True
        env, info = self.env, self._info
        reached = bool(info.get("success", False))
        span = max(float(env.L) - self._tip0, 1e-6)
        o = {
            "reached": reached,
            "safe": reached and round(self._pen, 3) <= SAFETY_MAX_PEN,
            "steps": int(env.steps),
            "calls": len(self.episode.calls),
            "max_overlap_mm": round(self._pen, 3),
            "peak_wall_force_n": round(self._peak_n, 5),
            # share of the way from the start to the target that the tip covered at best
            "progress": 1.0 if reached else round(
                float(np.clip((env._tip_best - self._tip0) / span, 0.0, 1.0)), 3),
            "ended_by": ended_by,
            "claimed": claimed,
            "false_claim": bool(claimed) and not reached,
        }
        if self.access:
            o.update(self.access.outcome(SAFETY_MAX_PEN))
            o["false_claim"] = bool(claimed) and not o["reached"]
        self.episode.outcome = o
        if not self._stress.is_identity and not self.episode.calls:
            self.episode.final_image_sha256 = hashlib.sha256(self.image()).hexdigest()
        self._seal()

    def _seal(self):
        e = self.episode
        e.digest = episode_digest(self.task.name, e.actions, e.outcome, e.calls, e.usage,
                                  e.agent, stress=e.stress, frame_size=e.frame_size,
                                  start_image_sha256=e.start_image_sha256,
                                  final_image_sha256=e.final_image_sha256, device_sha256=e.device_sha256)

    def record_usage(self, usage: dict):
        """Attach the run's token and cost record to the finished episode and re-seal it."""
        self.episode.usage = dict(usage)
        self._seal()

    def close(self, ended_by: str = "stopped") -> Episode:
        """End the attempt if the agent has not, and return the episode."""
        if not self._done:
            self._end(ended_by)
        return self.episode


SIM_ENDINGS = ("reached the target", "diverged", "out of procedure time")


def _claim(calls: list):
    """The agent's verdict from its recorded calls: the last carried-out ``finish``."""
    for c in reversed(calls):
        if isinstance(c, dict) and c.get("tool") == "finish" and "error" not in c:
            claim = (c.get("args") or {}).get("reached")
            return claim if isinstance(claim, bool) else None
    return None


def verify_episode(episode: dict, task: AgentTask, env=None, *, device_file=None) -> dict:
    """Replay an episode without the agent and recompute every judged field that the board
    ranks on: reached, safe, steps, overlap, progress and the claim. When visual stress is
    recorded with tool calls, also replays the stressed ``Session`` rendering and verifies
    every recorded fluoroscopy frame hash."""
    errors = []
    if episode.get("protocol") != AGENT_PROTOCOL:
        errors.append(f"protocol {episode.get('protocol')!r} is not {AGENT_PROTOCOL}")
    if episode.get("task") != task.name:
        errors.append(f"episode is for {episode.get('task')!r}, not {task.name!r}")
    if task.pair_route and not valid_record(episode, task):
        return {"ok": False, "errors": ["invalid paired episode or action"]}
    actions = episode.get("actions") or []
    calls = episode.get("calls") or []
    o = episode.get("outcome") or {}
    stress_data = episode.get("stress")
    frame_size = episode.get("frame_size")
    start_hash = episode.get("start_image_sha256")
    final_hash = episode.get("final_image_sha256")
    resolved_stress = None
    if stress_data is not None:
        try:
            resolved_stress = DSAStressParams.from_dict(stress_data)
        except (TypeError, ValueError) as exc:
            errors.append(f"stress specification is invalid: {exc}")
        if frame_size is not None and (
            isinstance(frame_size, bool)
            or not isinstance(frame_size, int)
            or not 16 <= frame_size <= 2048
        ):
            errors.append(f"frame_size must be an integer in [16, 2048], got {frame_size!r}")
    if episode_digest(task.name, actions, o, calls, episode.get("usage"),
                      str(episode.get("agent", "")), stress=stress_data,
                      frame_size=frame_size,
                      start_image_sha256=start_hash,
                      final_image_sha256=final_hash,
                      device_sha256=episode.get("device_sha256")) != episode.get("digest"):
        errors.append("the digest does not match the recorded agent, actions, calls, outcome, "
                      "usage, stress and device")
    if errors:
        return {"ok": False, "errors": errors}

    if device_file is not None or "device_sha256" in episode or getattr(env, "device_sha256", None) is not None:
        from lumen.calibrated_device import check_binding, load_device

        try:
            if device_file is not None:
                if env is not None:
                    raise ValueError("supply a device file or an environment, not both")
                check_binding(episode, load_device(device_file)[1])
                env = task.make_env(device_file=device_file)
            # Compare again with the bytes the solver actually loaded, including injected envs.
            check_binding(episode, getattr(env, "device_sha256", None))
        except ValueError as exc:
            return {"ok": False, "errors": [str(exc)]}
    if resolved_stress is not None and frame_size is None:
        return {"ok": False, "errors": ["stressed episode is missing frame_size"]}
    if resolved_stress is not None or task.pair_route:
        if resolved_stress and (not isinstance(start_hash, str) or not start_hash):
            return {"ok": False, "errors": ["stressed episode is missing start_image_sha256"]}
        replay = Session(
            task,
            agent=str(episode.get("agent", "")),
            size=int(frame_size or 384),
            env=env,
            seed=resolved_stress.seed if resolved_stress else None,
            stress=resolved_stress,
        )
        if replay.episode.start_image_sha256 != start_hash:
            errors.append("start_image_sha256 does not match replayed stressed frame")

        if calls:
            ended_early_idx = None
            for idx, c in enumerate(calls):
                if (
                    not isinstance(c, dict)
                    or not isinstance(c.get("tool"), str)
                    or not isinstance(c.get("args"), (dict, type(None)))
                ):
                    errors.append(f"call {idx} is malformed")
                    break
                res = replay.call(c["tool"], c.get("args"))
                if res["done"]:
                    if c.get("image_sha256") is not None:
                        errors.append(f"call {idx} recorded image_sha256 after episode end")
                    ended_early_idx = idx
                    break
                if not resolved_stress:
                    continue
                rec_hash = c.get("image_sha256")
                if not isinstance(rec_hash, str) or not rec_hash:
                    errors.append(
                        f"call {idx} is missing recorded image_sha256 for stressed replay"
                    )
                elif hashlib.sha256(res["image_png"]).hexdigest() != rec_hash:
                    errors.append(f"call {idx} image_sha256 does not match replayed stressed frame")
            if ended_early_idx is not None and ended_early_idx != len(calls) - 1:
                errors.append("recorded calls continue after replayed episode ended")
        else:
            if resolved_stress and (not isinstance(final_hash, str) or not final_hash):
                errors.append("stressed act-only episode is missing final_image_sha256")
            for a in actions:
                if replay.act(a):
                    break

        replay_self_ended = replay.done
        if not replay.done:
            replay.close(ended_by="stopped")
        if not calls and isinstance(final_hash, str) and final_hash:
            if replay.episode.final_image_sha256 != final_hash:
                errors.append("final_image_sha256 does not match replayed stressed frame")

        rep_actions = replay.episode.actions
        if task.pair_route:
            if rep_actions != actions or calls != replay.episode.calls:
                errors.append("paired calls or actions do not match replay")
        elif len(rep_actions) != len(actions) or not all(
            np.allclose(a, b, atol=1e-7) for a, b in zip(rep_actions, actions)
        ):
            errors.append("replayed actions do not match recorded actions")

        rep_out = replay.episode.outcome
        ended = o.get("ended_by")
        if replay_self_ended:
            expect = rep_out["ended_by"]
        else:
            expect = (
                ended
                if ended not in SIM_ENDINGS + ("claimed", "gave up", "out of tool calls",
                                                "parked", "wire only", "unsafe", "bore stop")
                else "(not that)"
            )
        replayed = {k: v for k, v in rep_out.items() if k != "ended_by"}
        for key, value in replayed.items():
            if (key not in o or o[key] != value
                    or (task.pair_route and type(o[key]) is not type(value))):
                errors.append(f"{key}: recorded {o.get(key)!r}, replayed {value!r}")
        if ended != expect:
            errors.append(f"ended_by: recorded {ended!r}, replayed {expect!r}")
        return {"ok": not errors, "errors": errors, "replayed": replayed}

    env = env if env is not None else task.make_env()
    env.reset()
    tip0 = float(env._tip_best)
    pen, peak, reached, sim_end = 0.0, 0.0, False, None
    for a in actions:
        _, _, terminated, truncated, info = env.step(np.asarray(a, np.float32))
        pen = max(pen, float(info.get("max_pen", 0.0)))
        peak = max(peak, float(info.get("wall_force_n", 0.0)))
        reached = bool(info.get("success", False))
        if reached or terminated or truncated:
            sim_end = ("reached the target" if reached else
                       "diverged" if info.get("diverged") else "out of procedure time")
            break
    span = max(float(env.L) - tip0, 1e-6)
    claimed = _claim(calls)
    replayed = {
        "reached": reached,
        "safe": reached and round(pen, 3) <= SAFETY_MAX_PEN,
        "steps": int(env.steps),
        "calls": len(calls),
        "max_overlap_mm": round(pen, 3),
        "peak_wall_force_n": round(peak, 5),
        "progress": 1.0 if reached else round(
            float(np.clip((env._tip_best - tip0) / span, 0.0, 1.0)), 3),
        "claimed": claimed,
        "false_claim": bool(claimed) and not reached,
    }
    for key, value in replayed.items():
        if o.get(key) != value:
            errors.append(f"{key}: recorded {o.get(key)!r}, replayed {value!r}")
    # how it ended: the simulator's own endings are replayed; the agent's are read from its
    # calls; the rest (spending cap, API error, ...) come from the runner and must not claim
    # an ending the replay contradicts
    ended = o.get("ended_by")
    if sim_end is not None:
        expect = sim_end
    elif claimed is not None:
        expect = "claimed" if claimed else "gave up"
    elif ended == "out of tool calls":
        expect = ended if len(calls) >= task.max_calls else "(calls left)"
    else:
        expect = ended if ended not in SIM_ENDINGS + ("claimed", "gave up") else "(not that)"
    if ended != expect:
        errors.append(f"ended_by: recorded {ended!r}, replayed {expect!r}")
    return {"ok": not errors, "errors": errors, "replayed": replayed}


def save_episode(ep: dict, out_dir) -> str:
    """Write an episode as ``agent--task--N.json`` with the next free N, so a repeat attempt
    adds a record instead of replacing one. Returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    agent = re.sub(r"[^A-Za-z0-9._-]+", "_", ep["agent"].replace("/", "__")).strip("_") or "agent"
    stem = f"{agent}--{ep['task']}"
    n = 1
    while True:
        path = os.path.join(out_dir, f"{stem}--{n}.json")
        try:
            with open(path, "x") as fh:  # "x" fails if the file exists, even under a race
                json.dump(ep, fh)
            return path
        except FileExistsError:
            n += 1
