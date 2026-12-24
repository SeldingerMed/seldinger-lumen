"""Scripted wire and catheter access on the CPU, outside the ranked suite."""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen.viewer import record

# All lengths, stroke schedules, stopping windows and budgets are model parameters.
# j2 ends e17, the first right MCA edge after the ICA/ACA split on this scan.
ROUTES = {
    "neck": ("head-neck-cta", "brachiocephalic trunk", "chaperon-5f", "alternate"),
    "aorta": ("aorta-cta", "brachiocephalic trunk", "chaperon-5f", "alternate"),
    "m1": ("head-cta-aneurysm", "j2", "sl-10", "alternate"),
    "left-m1": ("head-cta-aneurysm", "j8", "sl-10", "follow"),
    "arch": ("arch", "subclavian_out", "straight", "close"),
}


@dataclass(frozen=True)
class Technique:
    nodes: int
    stroke: float
    pushes_per_hand: int | None  # None: switch hands on measured lead


TECHNIQUES = {
    "alternate": Technique(16, 1., 1),
    "follow": Technique(16, 1., 1),
    "close": Technique(12, .5, None),
    "probe": Technique(10, 1., 2),
}


def lead_mm(sim):
    """Wire beyond the catheter opening, along the exit axis (not route distance)."""
    end = sim.catheter_positions()
    axis = end[-1] - end[-2]
    return float((sim.body_positions()[-1] - end[-1]) @ axis / np.linalg.norm(axis))


class Operator:
    """Push one hand at a time. Stroke lengths and lead are model controls."""

    def __init__(self, env, technique):
        self.env = env
        self.technique = TECHNIQUES[technique]
        self.follow = technique == "follow"
        self.reset()

    def reset(self):
        self.step = 0
        self.hold = False

    def __call__(self, info):
        if self.hold:
            return [0.] * 4
        # Once the wire has crossed the last branch, let the catheter
        # catch up in short strokes without advancing the wire further.
        if (self.follow and self.step and self.env._branch_mm
                and self.env._tip_s > self.env._branch_mm[-1] + self.env.tree.blend_len
                and lead_mm(self.env.sim) > 3.):
            return [0., 0., .5, 0.]
        count = self.technique.pushes_per_hand
        stroke = self.technique.stroke
        if count is None:
            wire = not self.step or lead_mm(self.env.sim) < 3.
        else:
            wire = (self.step // count) % 2 == 0
        self.step += 1
        return [stroke, 0., 0., 0.] if wire else [0., 0., stroke, 0.]


def start_access(env, route, technique):
    """Check fit and the starting branch before either hand moves."""
    minimum, station = env.narrowest_lumen()
    outer = env._pair.profile.outer_radius_mm
    if not (np.isfinite(minimum) and minimum >= outer):
        raise ValueError(f"lumen radius {minimum:g} mm at {station:g} mm cannot fit "
                         f"catheter radius {outer:g} mm")

    catheter = ROUTES[route][2]
    report = dict(route=route, technique=technique, catheter=catheter, start=env.start_node,
                  minimum_radius_mm=minimum, minimum_at_mm=station, length_mm=env.L,
                  status="budget", peak_advance_n=0.)
    if route == "left-m1":
        wire, cath = env.sim.body_positions()[-1], env.sim.catheter_positions()[-1]
        report.update(start_wire_mm=env._route_s(wire), start_catheter_mm=env._pair.tip,
                      branch_mm=env._branch_mm[-1], blend_mm=env.tree.blend_len,
                      start_wire_edge=env.tree.project(wire).edge_id,
                      start_catheter_edge=env.tree.project(cath).edge_id)
        if not (report["start_wire_edge"] == report["start_catheter_edge"] == "e20"
                and report["start_wire_mm"] is not None
                and report["start_catheter_mm"] < report["start_wire_mm"] < report["branch_mm"]):
            raise ValueError("left M1 needs both tips in the left ICA at reset; use follow")
    return report


def observe_access(env, action, info, report):
    """Update the running peaks and test both tips against the final branch."""
    final = env.tree.edges[env.route[-1]]
    for name in ("wire", "catheter"):
        rod = info[name]
        for label, key in (("overlap_mm", "max_pen"), ("wall_n", "wall_force_n")):
            metric = name + "_" + label
            report[metric] = max(report.get(metric, 0.), rod[key])
    for key in ("bore_offset_mm", "trial_offset_mm"):
        report[key] = max(report.get(key, 0.), info["wire"][key])
    report["clearance_mm"] = env.sim.solver.bore_clearance
    if action[0] > 0:
        report["peak_advance_n"] = max(report["peak_advance_n"], info["wire"]["advance_force_n"])
    if info.get("diverged"):
        return False
    entered = not info["off_route"] and lead_mm(env.sim) > 0
    for name, tip in (("wire", env.sim.body_positions()[-1]),
                      ("catheter", env.sim.catheter_positions()[-1])):
        rod = info[name]
        live = env.tree.project(tip)
        report[name + "_edge"] = live.edge_id
        report[name + "_mm"] = rod["tip_mm"]
        # A tracked place may be stale, or two branches may share a mouth.
        depth = live.s if final.node_b == env.target_node else final.frame.length - live.s
        entered = (entered and live.edge_id == final.id and depth > env.tree.blend_len
                   and rod["tip_mm"] > env._branch_mm[-1] + env.tree.blend_len)
    return entered


def _run(env, route, technique):
    report = start_access(env, route, technique)
    anatomy, target, catheter, _ = ROUTES[route]
    operator = Operator(env, technique)
    park = catheter == "chaperon-5f" or route == "left-m1"
    best, last = -np.inf, 0

    def observe(action, info):
        nonlocal best, last
        entered = observe_access(env, action, info, report)
        if info.get("diverged"):
            return True
        if info.get("bore_conflict"):
            report["status"] = "bore stop"
        elif info["unsafe"]:
            report["status"] = "unsafe"
        elif operator.hold:
            report["status"] = "parked" if entered else "lost branch"
        elif info["success"]:
            # Wire success terminates TreeNavEnv. No post-terminal hold is legal.
            report["status"] = "reached" if entered and not park else "wire only"
        elif park and entered and action[2] > 0:
            operator.hold = True
            return False
        else:
            progress = report["wire_mm"] + report["catheter_mm"]
            if progress > best + .3:
                best, last = progress, env.steps
            if env.steps - last < 10:
                return False
            report["status"] = "stalled"
        return True

    replay = record.record(env, operator, env.max_steps, anatomy=anatomy, target=target,
                           stop_after=observe)
    if replay["outcome"].get("diverged"):
        report["status"] = "diverged"
    else:
        report["shared_mm"] = env._pair._span(env.sim)
        report["lead_mm"] = lead_mm(env.sim)
    replay["access"] = report
    return replay


def uses_microwire(route):
    return ROUTES[route][2] != "chaperon-5f"


def make_env(route, technique=None, *, max_steps=None, device_file=None):
    """Build a fixed route. No auto-parking of a virtual guide on either CTA."""
    from lumen import cases
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer.scene import resolve

    anatomy, target, catheter, default = ROUTES[route]
    technique = technique or default
    micro = uses_microwire(route)
    options = dict(device="cpu", tip_deg=0., terminate_on_unsafe=True, catheter=catheter,
                   wire="micro" if micro else "0.035", device_radius_mm=.178 if micro else None,
                   wire_nodes=TECHNIQUES[technique].nodes, max_steps=2000 if route == "aorta" else 400)
    if device_file is not None:
        options["device_file"] = device_file
    if max_steps is not None:
        options["max_steps"] = max_steps
    if route == "arch":
        env = TreeNavEnv(resolve(anatomy).asset, target_node=target, guide_radius_mm=4.5, **options)
    else:
        start = "j9" if route == "left-m1" else "inlet"
        env = cases.make_env(anatomy, target, start_node=start, guide_radius_mm=None, **options)
    return env


def attempt(route, technique=None):
    technique = technique or ROUTES[route][3]
    return _run(make_env(route, technique), route, technique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("--technique", choices=TECHNIQUES)
    parser.add_argument("--out", type=Path, required=True, help="new replay JSON file")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir():
        parser.error("--out must be a new file in an existing directory")
    try:
        replay = attempt(args.route, args.technique)
        data = json.dumps(replay, allow_nan=False, separators=(",", ":"))
        with args.out.open("x") as stream:
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            except OSError:
                # Compare before close: exFAT can change inode numbers on close.
                identity = os.fstat(stream.fileno())
                if os.path.samestat(identity, args.out.lstat()):
                    try:
                        if os.name == "nt":
                            stream.close()  # Windows disallows unlinking an open file.
                    finally:
                        args.out.unlink()
                raise
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({**replay["access"], **replay["outcome"]}, allow_nan=False))


if __name__ == "__main__":
    main()
