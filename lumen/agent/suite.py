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


def task(name: str) -> AgentTask:
    for t in SUITE:
        if t.name == name:
            return t
    raise ValueError(f"no task called {name!r}; tasks are {[t.name for t in SUITE]}")


def run_scripted(t: AgentTask, env=None) -> dict:
    """The scripted reference operator (``lumen.viewer.record.FollowPolicy``) on one task. It
    reads the route from the simulator, so it is privileged; its score is a reference line."""
    from lumen.viewer.record import FollowPolicy

    session = Session(t, agent="scripted reference (privileged)", env=env)
    policy = FollowPolicy()
    policy.reset()
    while not session.act(policy(session.info)):
        pass
    return session.close().to_dict()


def score(episodes: list[dict]) -> list[dict]:
    """One row per agent: reach and safety rates, progress, false claims, cost."""
    rows = {}
    for ep in episodes:
        try:                             # a malformed file is skipped, not fatal to the board
            o, u = ep["outcome"], ep.get("usage") or {}
            vals = (bool(o.get("reached")), bool(o.get("safe")), float(o.get("progress", 0.0)),
                    bool(o.get("claimed")), bool(o.get("false_claim")), int(o.get("calls", 0)),
                    float(u.get("cost_usd", 0.0)), str(ep["agent"]), ep["task"])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        reached, safe, progress, claimed, false_claim, calls, cost, agent, task_name = vals
        r = rows.setdefault(agent, {"agent": agent, "attempts": 0, "reached": 0, "safe": 0,
                                    "progress": 0.0, "claims": 0, "false_claims": 0,
                                    "cost_usd": 0.0, "calls": 0,
                                    "by_tier": {t: [0, 0] for t in TIERS}})
        r["attempts"] += 1
        r["reached"] += reached
        r["safe"] += safe
        r["progress"] += progress
        r["claims"] += claimed
        r["false_claims"] += false_claim
        r["calls"] += calls
        r["cost_usd"] += cost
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
        del r["progress"]
        out.append(r)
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


def board(rows: list[dict]) -> str:
    """The leaderboard as a Markdown table."""
    head = ("| Agent | Safe reach | Reach | Progress | Easy | Medium | Hard | Open "
            "| False claims | Cost (USD) |\n|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        tiers = " | ".join(f"{a}/{b}" if b else "-" for a, b in
                           (r["by_tier"][t] for t in TIERS))
        fc = "-" if r["false_claim_rate"] is None else f"{r['false_claims']}/{r['claims']}"
        lines.append(f"| {r['agent']} | {r['safe']}/{r['attempts']} | {r['reached']}/"
                     f"{r['attempts']} | {r['mean_progress']:.2f} | {tiers} | {fc} | "
                     f"{r['cost_usd']:.2f} |")
    return "\n".join(lines)


def verify(ep: dict, env=None) -> dict:
    """Replay a saved episode without its agent (``lumen.agent.session.verify_episode``)."""
    return verify_episode(ep, task(ep["task"]), env=env)


__all__ = ["SUITE", "TIERS", "board", "load_episodes", "run_scripted", "score", "task",
           "verify"]
