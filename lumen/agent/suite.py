"""The agent benchmark: a fixed task suite on shipped real anatomy, and how attempts are scored.

Tasks run on the open cases that ship with Lumen (``lumen cases``) and are tiered by what a
scripted operator achieves on them. ``easy``, ``medium`` and ``hard`` routes are ones the
scripted operator reaches, in few, more and many steps; ``open`` routes are ones it does not
reach, so an agent can do better than the script there. The script is a reference, not a peer:
it reads the route from the simulator, which an agent never sees.

An attempt is scored by the environment: reached or not, safely (wall overlap within
``SAFETY_MAX_PEN``) or not, the share of the way covered, the peak wall force, the steps and
calls used, whether the agent claimed success falsely, and what the attempt cost.
"""

from __future__ import annotations

import json
from pathlib import Path

from lumen.agent.session import AGENT_PROTOCOL, AgentTask, Session, verify_episode
from lumen.sensors.dsa_stress import PRESET_ORDER

SUITE = (
    # easy: the scripted operator reaches these in under 70 steps
    AgentTask("tof-right-ica", "head-tof-mra", "right infraclinoid internal carotid artery",
              "easy"),
    AgentTask("cta-right-mca", "head-cta-aneurysm", "right middle cerebral artery", "easy"),
    AgentTask("neck-left-cca", "head-neck-cta", "left common carotid artery", "easy"),
    # medium: 70 to 150 steps
    AgentTask("abdomen-right-iliac", "abdomen-cta", "right iliac artery", "medium"),
    AgentTask("tof-right-pcomm", "head-tof-mra", "right posterior communicating artery",
              "medium"),
    AgentTask("aorta-left-iliac", "aorta-cta", "left iliac artery", "medium"),
    # hard: more than 150 steps
    AgentTask("neck-left-ica", "head-neck-cta", "left internal carotid artery", "hard"),
    AgentTask("neck-left-siphon", "head-neck-cta", "left infraclinoid internal carotid artery",
              "hard"),
    AgentTask("neck-brachiocephalic", "head-neck-cta", "brachiocephalic trunk", "hard"),
    # open: not reached in the 400-step procedure time. Every route is at least as wide as
    # the wire all the way (TreeNavEnv.narrowest_lumen), so each can be reached safely.
    AgentTask("aorta-left-cca", "aorta-cta", "left common carotid artery", "open"),
    AgentTask("tof-right-mca", "head-tof-mra", "right middle cerebral artery", "open"),
    AgentTask("neck-right-aca", "head-neck-cta", "right anterior cerebral artery", "open"),
)
TIERS = ("easy", "medium", "hard", "open")


# Practice tasks only. Keep default runs, tier counts and leaderboard denominators fixed.
PAIRED = (
    AgentTask("pair-neck", "head-neck-cta", "brachiocephalic trunk", "unranked",
              max_calls=120, pair_route="neck"),
    AgentTask("pair-arch", "arch", "left subclavian artery", "unranked",
              max_calls=120, pair_route="arch"),
    AgentTask("pair-left-m1", "head-cta-aneurysm", "left M1", "unranked",
              max_calls=120, pair_route="left-m1"),
)


def task(name: str) -> AgentTask:
    for t in SUITE + PAIRED:
        if t.name == name:
            return t
    raise ValueError(f"no task called {name!r}; tasks are {[t.name for t in SUITE + PAIRED]}")


def episode_stress_label(episode: dict) -> str:
    """Canonical stress label for an episode (``clean`` when no visual stress is recorded)."""
    st = episode.get("stress")
    if not isinstance(st, dict):
        return "clean"
    preset = st.get("preset")
    return str(preset) if isinstance(preset, str) and preset else "custom"


def run_scripted(t: AgentTask, env=None, *, stress=None, seed: int | None = None) -> dict:
    """Run the wire follower or paired operator with privileged simulator state."""
    from lumen.viewer.record import FollowPolicy

    session = Session(t, agent="scripted reference (privileged)", env=env, seed=seed,
                      stress=stress)
    if session.access:
        from lumen.experiments.paired_routes import Operator

        policy = Operator(session.env, session.access.technique)
        while not session.act(policy(session.info)):
            policy.hold = session.access.pending
        return session.close().to_dict()
    policy = FollowPolicy()
    policy.reset()
    while not session.act(policy(session.info)):
        pass
    return session.close().to_dict()


def score(episodes: list[dict], *, by_stress: bool = False) -> list[dict]:
    """One row per agent (or per ``(agent, stress)`` when ``by_stress=True``)."""
    rows = {}
    for ep in episodes:
        try:                             # a malformed file is skipped, not fatal to the board
            if "device_sha256" in ep or any(t.name == ep["task"] for t in PAIRED):
                continue
            o, u = ep["outcome"], ep.get("usage") or {}
            vals = (bool(o.get("reached")), bool(o.get("safe")), float(o.get("progress", 0.0)),
                    bool(o.get("claimed")), bool(o.get("false_claim")), int(o.get("calls", 0)),
                    float(u.get("cost_usd", 0.0)), float(o.get("peak_wall_force_n") or 0.0),
                    str(ep["agent"]), ep["task"])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        reached, safe, progress, claimed, false_claim, calls, cost, peak_n, agent, task_name = vals
        stress_name = episode_stress_label(ep) if by_stress else None
        key = (agent, stress_name) if by_stress else agent
        default_row = {"agent": agent, "attempts": 0, "reached": 0, "safe": 0,
                       "progress": 0.0, "claims": 0, "false_claims": 0,
                       "cost_usd": 0.0, "calls": 0, "_peak_n": 0.0,
                       "by_tier": {t: [0, 0] for t in TIERS}}
        if by_stress:
            default_row["stress"] = stress_name
        r = rows.setdefault(key, default_row)
        r["attempts"] += 1
        r["reached"] += reached
        r["safe"] += safe
        r["progress"] += progress
        r["claims"] += claimed
        r["false_claims"] += false_claim
        r["calls"] += calls
        r["cost_usd"] += cost
        r["_peak_n"] += peak_n
        tier = next((t.tier for t in SUITE if t.name == task_name), None)
        if tier:
            r["by_tier"][tier][0] += safe
            r["by_tier"][tier][1] += 1
    out = []
    for r in rows.values():
        n = r["attempts"]
        r["safe_success_rate"] = round(r["safe"] / n, 3)
        r["success_rate"] = round(r["reached"] / n, 3)
        r["mean_progress"] = round(r["progress"] / n, 3)
        r["false_claim_rate"] = round(r["false_claims"] / r["claims"], 3) if r["claims"] else None
        r["cost_usd"] = round(r["cost_usd"], 4)
        if by_stress:
            r["mean_peak_wall_force_n"] = round(r["_peak_n"] / n, 5)
        del r["progress"]
        del r["_peak_n"]
        out.append(r)
    if by_stress:
        rank = {name: i for i, name in enumerate(PRESET_ORDER)}
        return sorted(
            out,
            key=lambda r: (
                r["agent"],
                rank.get(r["stress"], len(PRESET_ORDER)),
                r["stress"],
            ),
        )
    return sorted(out, key=lambda r: (-r["safe_success_rate"], -r["mean_progress"],
                                      r["cost_usd"]))


def load_episodes(folder: str | Path) -> list[dict]:
    """Every episode file (``*.json``) in a results folder, newest protocol only."""
    eps = []
    for p in sorted(Path(folder).glob("*.json")):
        try:
            ep = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(ep, dict) and ep.get("protocol") == AGENT_PROTOCOL and "outcome" in ep:
            eps.append(ep)
    return eps


def board(rows: list[dict], *, by_stress: bool | None = None) -> str:
    """The leaderboard as a Markdown table."""
    show_stress = by_stress if by_stress is not None else any("stress" in r for r in rows)
    if show_stress:
        head = ("| Agent | Stress | Safe reach | Reach | Progress | Easy | Medium | Hard | Open "
                "| False claims | Cost (USD) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    else:
        head = ("| Agent | Safe reach | Reach | Progress | Easy | Medium | Hard | Open "
                "| False claims | Cost (USD) |\n|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        tiers = " | ".join(f"{a}/{b}" if b else "-" for a, b in
                           (r["by_tier"][t] for t in TIERS))
        fc = "-" if r["false_claim_rate"] is None else f"{r['false_claims']}/{r['claims']}"
        if show_stress:
            st_col = r.get("stress", "clean")
            lines.append(f"| {r['agent']} | {st_col} | {r['safe']}/{r['attempts']} | {r['reached']}/"
                         f"{r['attempts']} | {r['mean_progress']:.2f} | {tiers} | {fc} | "
                         f"{r['cost_usd']:.2f} |")
        else:
            lines.append(f"| {r['agent']} | {r['safe']}/{r['attempts']} | {r['reached']}/"
                         f"{r['attempts']} | {r['mean_progress']:.2f} | {tiers} | {fc} | "
                         f"{r['cost_usd']:.2f} |")
    return "\n".join(lines)


def verify(ep: dict, env=None, *, device_file=None) -> dict:
    """Replay a saved episode without its agent (``lumen.agent.session.verify_episode``)."""
    return verify_episode(ep, task(ep["task"]), env=env, device_file=device_file)


__all__ = ["PAIRED", "SUITE", "TIERS", "board", "episode_stress_label", "load_episodes", "run_scripted",
           "score", "task", "verify"]
