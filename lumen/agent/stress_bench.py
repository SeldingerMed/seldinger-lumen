"""Closed-loop visual-stress navigation benchmark and fluoroscopy-only baseline agent.

Runs any tool-using navigation agent across Lumen's DSA visual-stress presets
(``clean``, ``mild``, ``moderate``, ``severe``, or isolated axes) while keeping the
exact simulator physics, wall-force safety accounting, and replay verification intact.

Includes ``FluoroTipAgent``, a deterministic pure-NumPy closed-loop baseline that
acts strictly on rendered PNG fluoroscopy frames and operator text readouts (never
simulator internals), enabling reproducible zero-cost visual-stress sweeps in CI.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Sequence

import numpy as np

from lumen.agent.session import AgentTask, Session
from lumen.agent.suite import board, episode_stress_label, score
from lumen.sensors.dsa_stress import PRESET_ORDER
from lumen.sensors.tip_eval import decode_png_gray, detect_wire_tip_dark

_FORCE_RE = re.compile(r"about\s+([0-9]+(?:\.[0-9]+)?)\s+mN")


def _detect_target_ring(gray: np.ndarray) -> tuple[float, float] | None:
    """Locate the electronic white target ring center in an 8-bit fluoroscopy frame."""
    bright = gray >= 238
    ys, xs = np.nonzero(bright)
    if ys.size < 6:
        return None
    return (float(np.median(xs)), float(np.median(ys)))


def _parse_wall_force_mn(readout_text: str) -> float:
    match = _FORCE_RE.search(readout_text or "")
    if not match:
        return 0.0
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


class FluoroTipAgent:
    """Zero-cost deterministic closed-loop fluoroscopy baseline (no simulator access).

    Reads only the rendered PNG fluoroscopy frames and text wall-force readout from
    ``Session``, detects the bright target ring and dark guidewire tip, advances when
    the tip approaches the ring, backs off and rotates when wall force spikes or tip
    progress stalls, and calls ``finish(reached=True)`` when the detected tip sits
    inside ``claim_radius_px`` of the ring center.
    """

    def __init__(
        self,
        *,
        name: str = "fluoro-tip (baseline)",
        claim_radius_px: float = 8.0,
        high_force_mn: float = 80.0,
        max_stalls: int = 8,
    ):
        self.name = name
        self.claim_radius_px = float(claim_radius_px)
        self.high_force_mn = float(high_force_mn)
        self.max_stalls = int(max_stalls)

    def run_episode(self, session: Session) -> dict:
        """Drive ``session`` strictly through ``start()`` and ``call()`` until done."""
        obs = session.start(briefing=False)
        target_uv: tuple[float, float] | None = None
        entry_uv: tuple[float, float] | None = None
        prev_dist: float | None = None
        prev_tip: tuple[float, float] | None = None
        prev_png: bytes | None = None
        stall_count = 0
        turns = 0

        while not session.done:
            png_bytes = obs.get("image_png")
            text = obs.get("text") or ""
            force_mn = _parse_wall_force_mn(text)
            if png_bytes is None:
                obs = session.call("finish", {"reached": False})
                break

            # Under pulsed fluoroscopy (frame_stride > 1), a held frame repeats the exact
            # prior PNG bytes: do not mistake a held display for a mechanical stall unless
            # hand wall force rises.
            if prev_png is not None and png_bytes == prev_png:
                if force_mn >= self.high_force_mn:
                    stall_count += 1
                    rot = 75.0 if (turns % 2 == 0) else -75.0
                    obs = session.call("move", {"advance_mm": -4.0, "rotate_deg": rot})
                else:
                    obs = session.call("move", {"advance_mm": 4.0, "rotate_deg": 0.0})
                turns += 1
                continue
            prev_png = png_bytes

            gray = decode_png_gray(png_bytes)
            if target_uv is None:
                target_uv = _detect_target_ring(gray)
            tip_c, tip_r, present = detect_wire_tip_dark(gray, reference_uv=entry_uv)
            if entry_uv is None and present:
                entry_uv = (tip_c, tip_r)

            if present and target_uv is not None:
                dist_px = math.hypot(tip_c - target_uv[0], tip_r - target_uv[1])
                if turns > 0 and dist_px <= self.claim_radius_px:
                    obs = session.call("finish", {"reached": True})
                    break

                if force_mn >= self.high_force_mn:
                    stall_count += 1
                    rot = 75.0 if (turns % 2 == 0) else -75.0
                    obs = session.call("move", {"advance_mm": -4.0, "rotate_deg": rot})
                elif prev_dist is not None and dist_px >= prev_dist - 0.5:
                    stall_count += 1
                    if stall_count >= self.max_stalls:
                        obs = session.call("finish", {"reached": False})
                        break
                    rot = 60.0 if (stall_count % 2 == 1) else -60.0
                    obs = session.call("move", {"advance_mm": -3.0, "rotate_deg": rot})
                else:
                    stall_count = 0
                    rot = 0.0
                    if prev_tip is not None:
                        move_c = tip_c - prev_tip[0]
                        move_r = tip_r - prev_tip[1]
                        goal_c = target_uv[0] - tip_c
                        goal_r = target_uv[1] - tip_r
                        move_norm = math.hypot(move_c, move_r)
                        goal_norm = math.hypot(goal_c, goal_r)
                        if move_norm > 1.0 and goal_norm > 1.0:
                            cross = (move_c * goal_r - move_r * goal_c) / (move_norm * goal_norm)
                            rot = float(np.clip(cross * 45.0, -45.0, 45.0))
                    step_mm = float(np.clip(dist_px * 0.35, 3.0, 12.0))
                    obs = session.call("move", {"advance_mm": step_mm, "rotate_deg": rot})
                prev_dist = dist_px
                prev_tip = (tip_c, tip_r)
            else:
                # Tip not detected in this frame: probe cautiously or stop after repeated misses.
                stall_count += 1
                if stall_count >= self.max_stalls:
                    obs = session.call("finish", {"reached": False})
                    break
                step_mm = -3.0 if force_mn >= self.high_force_mn else 5.0
                rot = 45.0 if (stall_count % 2 == 1) else -45.0
                obs = session.call("move", {"advance_mm": step_mm, "rotate_deg": rot})
            turns += 1

        return session.close().to_dict()


def run_visual_stress_suite(
    tasks: Sequence[AgentTask],
    agent_runner: Callable[[Session], dict],
    *,
    agent_name: str = "agent",
    presets: Sequence[str] = PRESET_ORDER,
    env_factory: Callable[[AgentTask], object] | None = None,
    seed: int | None = None,
    size: int = 384,
) -> dict:
    """Run ``agent_runner(session)`` across every ``(task, preset)`` pair and score by stress."""
    task_list = list(tasks)
    preset_list = list(presets)
    if not task_list:
        raise ValueError("tasks must be non-empty")
    if not preset_list:
        raise ValueError("presets must be non-empty")

    episodes: list[dict] = []
    for preset in preset_list:
        for t in task_list:
            env = env_factory(t) if env_factory is not None else None
            session = Session(
                t,
                agent=agent_name,
                size=size,
                env=env,
                seed=seed,
                stress=preset,
            )
            ep = agent_runner(session)
            episodes.append(ep)

    rows = score(episodes, by_stress=True)
    clean_by_agent = {
        r["agent"]: r for r in rows if r.get("stress") == "clean"
    }
    for r in rows:
        base = clean_by_agent.get(r["agent"])
        if base is not None:
            r["delta_safe_success_vs_clean"] = round(
                r["safe_success_rate"] - base["safe_success_rate"], 3
            )
            r["delta_progress_vs_clean"] = round(
                r["mean_progress"] - base["mean_progress"], 3
            )
        else:
            r["delta_safe_success_vs_clean"] = None
            r["delta_progress_vs_clean"] = None

    return {
        "presets": preset_list,
        "episodes": episodes,
        "rows": rows,
        "board": board(rows, by_stress=True),
    }


__all__ = [
    "FluoroTipAgent",
    "episode_stress_label",
    "run_visual_stress_suite",
]
