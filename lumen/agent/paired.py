"""Two-device judging. The route operator and agent use the same live branch test."""

from lumen.experiments.paired_routes import ROUTES, observe_access, start_access

PEAKS = ("wire_overlap_mm", "catheter_overlap_mm", "wire_wall_n", "catheter_wall_n",
         "peak_advance_n")


def valid_record(episode, task):
    actions, calls = episode.get("actions"), episode.get("calls")
    if not isinstance(actions, list) or not isinstance(calls, list):
        return False
    if len(actions) > task.max_steps or len(calls) > task.max_calls:
        return False
    return (isinstance(episode.get("outcome"), dict)
            and all(isinstance(a, list) and len(a) == 4
                    and all(type(x) in (int, float) and -1 <= x <= 1 for x in a)
                    for a in actions))


class Access:
    def __init__(self, env, route, park):
        self.env = env
        self.park = park
        self.technique = ROUTES[route][3]
        self.report = start_access(env, route, self.technique)
        self.pending = False
        self.reached = False
        self.progress = 0.
        self.start = (env._tip_s, env._pair.tip)
        branch = env._branch_mm[-1] + env.tree.blend_len
        self.goals = (branch if park else env.L, branch)

    def step(self, action, info, terminated, truncated):
        entered = observe_access(self.env, action, info, self.report)
        if info.get("diverged"):
            return "diverged"
        if info.get("bore_conflict"):
            return "bore stop"
        if info["unsafe"]:
            return "unsafe"
        # Best simultaneous progress of the trailing device toward its own goal.
        fractions = [(info[name]["tip_mm"] - start) / max(goal - start, 1e-6)
                     for name, start, goal in zip(("wire", "catheter"), self.start, self.goals)]
        if not info["off_route"]:
            self.progress = max(self.progress, min(1., *fractions))
        if info["success"]:
            self.reached = bool(entered and not self.park)
            return "reached the target" if self.reached else "wire only"
        if self.pending and not any(action) and entered and not terminated:
            self.reached = True
            return "parked"
        if terminated or truncated:
            return "out of procedure time"
        # A move or turn instead of the release frame cannot certify a park.
        self.pending = self.park and entered and action[2] > 0 and not any(action[:2])
        return None

    def outcome(self, limit):
        peaks = {key: float(self.report.get(key, 0.)) for key in PEAKS}
        overlap = max(peaks["wire_overlap_mm"], peaks["catheter_overlap_mm"])
        return dict(peaks, reached=self.reached, safe=self.reached and overlap <= limit,
                    max_overlap_mm=overlap, progress=1. if self.reached else round(float(self.progress), 3))
