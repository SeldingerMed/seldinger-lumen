"""Tests for tip-localization stress evaluation, stressed agent sessions, and visual-stress suites."""

from __future__ import annotations

import json
import struct
import zlib

import numpy as np
import pytest

from lumen.agent import render
from lumen.agent.mcp import Server
from lumen.agent.session import AgentTask, Session, episode_digest, verify_episode
from lumen.agent.stress_bench import FluoroTipAgent, run_visual_stress_suite
from lumen.assets import procedural
from lumen.sensors.dsa_stress import (
    DSAStressParams,
    calibrate_stress_to_stats,
    measure_dsa_stats,
)
from lumen.sensors.tip_eval import (
    decode_png_gray,
    detect_wire_tip_dark,
    evaluate_external_pairs,
    evaluate_tip_detector,
    tip_stress_sweep,
)


def _branching_scene(size: int = 128):
    asset = procedural.bifurcation(trunk=45.0, branch=40.0, radius=2.4, angle_deg=35.0)
    pts = np.concatenate([np.asarray(asset.edge_arrays(e)[0], float) for e in asset.edges], axis=0)
    center = tuple(float(x) for x in 0.5 * (pts.min(0) + pts.max(0)))
    field = float(max(np.max(pts.max(0) - pts.min(0)) * 1.3, 40.0))
    view = render.View(0.0, 0.0, center, field, size=size)
    trunk_pts = np.asarray(asset.edge_arrays(asset.edges[0])[0], float)
    branch_pts = np.asarray(asset.edge_arrays(asset.edges[1])[0], float)
    full_path = np.vstack([trunk_pts, branch_pts[1:]])
    return asset, view, full_path


class _DeterministicStraightEnv:
    """Fast pure-NumPy stand-in for TreeNavEnv for deterministic Session / CLI tests."""

    def __init__(self, max_steps: int = 40):
        self.asset = procedural.straight_tube(40.0, 2.2, n=41)
        pts = np.asarray(self.asset.edge_arrays(self.asset.edges[0])[0], float)
        cum_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        self._pts = pts
        self._cum_s = cum_s
        self.L = float(cum_s[-1])
        self.start_node = self.asset.edges[0].node_a
        self.target_node = self.asset.edges[0].node_b
        self.device_radius_mm = 0.2
        self.max_insertion = 2.0
        self.max_twist = 1.0
        self.max_steps = max_steps
        self._tip_s = 10.0
        self._tip_best = 10.0
        self._hub_turn = 0.0
        self.steps = 0

        class _Route:
            def __init__(self, p, s):
                self.points = p
                self.cum_s = s

            def project(self, pt):
                d = np.linalg.norm(self.points - np.asarray(pt, float), axis=1)
                return type("Proj", (), {"s": float(self.cum_s[int(np.argmin(d))])})()

        class _Sim:
            def __init__(self, owner):
                self._owner = owner

            def body_positions(self):
                s_hi = self._owner._tip_s
                s_lo = max(0.0, s_hi - 10.0)
                ss = np.linspace(s_lo, s_hi, 8)
                return np.column_stack(
                    [
                        np.interp(ss, self._owner._cum_s, self._owner._pts[:, 0]),
                        np.interp(ss, self._owner._cum_s, self._owner._pts[:, 1]),
                        np.interp(ss, self._owner._cum_s, self._owner._pts[:, 2]),
                    ]
                )

        self.route_frame = _Route(pts, cum_s)
        self.sim = _Sim(self)

    def reset(self):
        self._tip_s = 10.0
        self._tip_best = 10.0
        self._hub_turn = 0.0
        self.steps = 0
        return None, {}

    def step(self, action):
        self.steps += 1
        feed = float(action[0]) * self.max_insertion
        turn = float(action[1]) * self.max_twist
        self._tip_s = float(np.clip(self._tip_s + feed, 2.0, self.L))
        self._tip_best = max(self._tip_best, self._tip_s)
        self._hub_turn += turn
        reached = self._tip_s >= self.L - 1.5
        truncated = self.steps >= self.max_steps
        info = {
            "success": reached,
            "max_pen": 0.05,
            "wall_force_n": 0.002,
            "hub_turn": self._hub_turn,
        }
        return None, 0.0, reached, truncated, info


def _stub_task(max_calls: int = 25, max_steps: int = 40) -> AgentTask:
    return AgentTask("stub-straight", "procedural", "n1", "easy", max_steps=max_steps, max_calls=max_calls)


def _encode_png_with_filter(img: np.ndarray, filter_type: int) -> bytes:
    """Encode an 8-bit grayscale image using a specific PNG scanline filter (0..4)."""
    h, w = img.shape
    rows = []
    prev = np.zeros(w, dtype=np.int32)
    for y in range(h):
        cur = img[y].astype(np.int32)
        if filter_type == 0:
            filt = cur
        elif filter_type == 1:
            left = np.concatenate([[0], cur[:-1]])
            filt = (cur - left) & 0xFF
        elif filter_type == 2:
            filt = (cur - prev) & 0xFF
        elif filter_type == 3:
            left = np.concatenate([[0], cur[:-1]])
            filt = (cur - ((left + prev) >> 1)) & 0xFF
        elif filter_type == 4:
            left = np.concatenate([[0], cur[:-1]])
            up_left = np.concatenate([[0], prev[:-1]])
            p = left + prev - up_left
            pa, pb, pc = np.abs(p - left), np.abs(p - prev), np.abs(p - up_left)
            pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, up_left))
            filt = (cur - pred) & 0xFF
        else:
            raise ValueError(filter_type)
        rows.append(bytes([filter_type]) + filt.astype(np.uint8).tobytes())
        prev = cur

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
        + chunk(b"IEND", b"")
    )


def test_decode_png_gray_supports_all_standard_filters_and_rejects_bad_data():
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(23, 31), dtype=np.uint8)
    np.testing.assert_array_equal(decode_png_gray(render.png(img)), img)
    for flt in range(5):
        decoded = decode_png_gray(_encode_png_with_filter(img, flt))
        np.testing.assert_array_equal(decoded, img)
    with pytest.raises(ValueError):
        decode_png_gray(b"not a png")
    with pytest.raises(ValueError):
        decode_png_gray(render.png(img)[:-10])


def test_detect_wire_tip_dark_localizes_clean_tip_and_rejects_empty_frames():
    asset, view, path = _branching_scene(size=128)
    base = render.roadmap(asset, view)
    entry_uv = tuple(view.project(path[:1])[0])
    wire = path[:18]
    true_tip = view.project(wire[-1:])[0]
    target = path[-1]

    img = render.frame(base, view, wire, target=target, seed=4)
    c1, r1, ok1 = detect_wire_tip_dark(img, base_roadmap=base, reference_uv=entry_uv)
    assert ok1 is True
    assert np.hypot(c1 - true_tip[0], r1 - true_tip[1]) < 2.5

    c2, r2, ok2 = detect_wire_tip_dark(img, reference_uv=entry_uv)
    assert ok2 is True
    assert np.hypot(c2 - true_tip[0], r2 - true_tip[1]) < 3.0

    # Empty frame (no wire): clean roadmap should not trigger false positive.
    empty = render.frame(base, view, np.zeros((0, 3)), target=target, seed=4)
    _, _, ok_empty = detect_wire_tip_dark(empty, reference_uv=entry_uv)
    assert ok_empty is False


def test_tip_stress_sweep_measures_error_fpr_and_pulsed_lag():
    asset, view, path = _branching_scene(size=128)
    entry_uv = tuple(view.project(path[:1])[0])
    target = path[-1]
    poses = [
        path[:8],
        path[:14],
        path[:20],
        path[:26],
        None,  # wire-absent negative control
    ]

    def detector(gray):
        return detect_wire_tip_dark(gray, reference_uv=entry_uv)

    sweep = tip_stress_sweep(
        asset,
        view,
        poses,
        detector,
        presets=("clean", "mild", "moderate", "severe"),
        target=target,
        seed=7,
    )
    clean_res = sweep["results"]["clean"]
    severe_res = sweep["results"]["severe"]

    assert clean_res["n_positives"] == 4
    assert clean_res["n_negatives"] == 1
    assert clean_res["recall"] == 1.0
    assert clean_res["false_positive_rate"] == 0.0
    assert clean_res["mean_error_mm"] is not None and clean_res["mean_error_mm"] < 2.0

    # Severe stress (low dose + clutter + halos + perspective + frame_stride=2) degrades
    # either localization error, recall, or false-positive rate relative to clean.
    severe_worse = (
        severe_res["mean_error_mm"] is None
        or severe_res["mean_error_mm"] > clean_res["mean_error_mm"] * 1.5
        or severe_res["recall"] < clean_res["recall"]
        or (severe_res["false_positive_rate"] or 0.0) > 0.0
    )
    assert severe_worse

    # Pulsed frame_stride=2 holds frame 0 on frame 1 when wire jumps forward, adding real lag.
    jump_poses = [path[:6], path[:24]]
    stride1 = evaluate_tip_detector(
        asset, view, jump_poses, detector, stress=DSAStressParams(frame_stride=1, seed=0)
    )
    stride2 = evaluate_tip_detector(
        asset, view, jump_poses, detector, stress=DSAStressParams(frame_stride=2, seed=0)
    )
    assert stride2["mean_error_mm"] > stride1["mean_error_mm"] + 5.0

    # A wire-absent pose immediately following a wire-present pulse under frame_stride=2
    # displays the held wire exposure and must not inflate false_positive_rate.
    held_neg = evaluate_tip_detector(
        asset, view, [path[:14], None], detector, stress=DSAStressParams(frame_stride=2, seed=0)
    )
    assert held_neg["n_negatives"] == 0 and held_neg["false_positive_rate"] is None
    held_then_empty = evaluate_tip_detector(
        asset,
        view,
        [path[:14], None, None],
        detector,
        stress=DSAStressParams(frame_stride=2, seed=0),
    )
    assert held_then_empty["n_negatives"] == 1 and held_then_empty["false_positive_rate"] == 0.0


def test_evaluate_external_pairs_supports_coords_masks_and_negatives():
    img_pos = np.full((64, 64), 205, dtype=np.uint8)
    img_pos[20:45, 31:34] = 28  # vertical dark wire ending at row 20, col 32
    img_neg = np.full((64, 64), 205, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[19:22, 31:34] = True

    pairs = [
        (img_pos, (32.0, 20.0)),
        (img_pos, mask),
        (img_neg, None),
        (img_neg, np.zeros((64, 64), dtype=bool)),
    ]
    res = evaluate_external_pairs(
        pairs,
        lambda g: detect_wire_tip_dark(g, reference_uv=(32.0, 55.0)),
        px_mm=0.5,
    )
    assert res["n_frames"] == 4
    assert res["n_positives"] == 2
    assert res["n_negatives"] == 2
    assert res["recall"] == 1.0
    assert res["false_positive_rate"] == 0.0
    assert res["mean_error_mm"] is not None and res["mean_error_mm"] < 1.5


def test_dsa_stress_paired_predicates_eroded_laplacian_and_wire_calibration():
    # Paired inactive controls do not activate visual stress.
    assert DSAStressParams(clutter_count=3, clutter_opacity=0.0).has_visual_stress is False
    assert DSAStressParams(bone_contrast=0.5, motion_shift_px=0.0).has_visual_stress is False

    # Sharp noiseless vessels do not contaminate bg_noise_std when vessel_mask is given.
    synthetic = np.full((64, 64), 0.8, dtype=float)
    vmask = np.zeros((64, 64), dtype=bool)
    vmask[:, 20:24] = True
    vmask[:, 40:44] = True
    synthetic[vmask] = 0.2
    st = measure_dsa_stats(synthetic, vessel_mask=vmask)
    assert st["bg_noise_std"] == 0.0

    # Calibration supports wire_contrast_drop and can choose noiseless i0=None when read_noise==0.
    wmask = np.zeros((64, 64), dtype=bool)
    wmask[16:48, 31:33] = True
    clean_img = synthetic.copy()
    clean_img[wmask] = 0.12

    def noiseless_target_render(p: DSAStressParams) -> np.ndarray:
        if p.i0 is None:
            return clean_img
        rng = np.random.default_rng(p.seed)
        return np.clip(clean_img + rng.normal(0.0, 0.04, clean_img.shape), 0.0, 1.0)

    target = {
        "bg_noise_std": 0.0,
        "wire_contrast_drop": 0.68,
    }
    fitted, report = calibrate_stress_to_stats(
        noiseless_target_render,
        target,
        vessel_mask=vmask,
        wire_mask=wmask,
        initial=DSAStressParams(i0=400.0),
        max_iters=2,
        seed=3,
    )
    assert fitted.i0 is None
    assert report["final_distance"] < report["initial_distance"]


def test_session_stress_pulsed_hold_seed_preservation_and_verify_episode():
    task = _stub_task()
    # Clean session leaves episode.stress omitted and preserves exact digest format.
    s_clean = Session(task, agent="tester", size=64, env=_DeterministicStraightEnv())
    s_clean.start()
    s_clean.call("move", {"advance_mm": 6.0})
    ep_clean = s_clean.close().to_dict()
    assert "stress" not in ep_clean
    assert verify_episode(ep_clean, task, env=_DeterministicStraightEnv())["ok"]

    # Explicit DSAStressParams.seed is preserved when Session seed is omitted.
    custom = DSAStressParams(i0=300.0, frame_stride=2, perspective_sdd_mm=900.0, seed=17)
    s_str = Session(task, agent="tester", size=64, env=_DeterministicStraightEnv(), stress=custom)
    assert s_str.seed == 17 and s_str.stress.seed == 17
    assert s_str.view.sdd_mm == 900.0

    # Pulsed frame_stride=2 renders the post-move frame on call 1 (differs from start),
    # holds call 1's exposure on call 2, refreshes on call 3, and invalidates on set_view.
    o0 = s_str.start()
    o1 = s_str.call("move", {"advance_mm": 6.0})
    assert o1["image_png"] != o0["image_png"]
    o2 = s_str.call("move", {"advance_mm": 6.0})
    assert o2["image_png"] == o1["image_png"]
    o3 = s_str.call("move", {"advance_mm": 6.0})
    assert o3["image_png"] != o2["image_png"]
    o4 = s_str.call("set_view", {"cra_deg": 25.0})
    assert o4["image_png"] != o3["image_png"]

    ep_str = s_str.close().to_dict()
    assert "stress" in ep_str and ep_str["stress"]["frame_stride"] == 2
    assert ep_str["frame_size"] == 64 and isinstance(ep_str["start_image_sha256"], str)
    assert all("image_sha256" in c for c in ep_str["calls"])
    assert verify_episode(ep_str, task, env=_DeterministicStraightEnv())["ok"]

    # Tampering with or stripping stress fails digest verification.
    tampered = json.loads(json.dumps(ep_str))
    tampered["stress"]["i0"] = 999.0
    res_tamp = verify_episode(tampered, task, env=_DeterministicStraightEnv())
    assert not res_tamp["ok"] and "digest" in res_tamp["errors"][0]

    stripped = json.loads(json.dumps(ep_str))
    del stripped["stress"]
    assert not verify_episode(stripped, task, env=_DeterministicStraightEnv())["ok"]

    # Even with a recomputed digest, flipping frame_stride or perspective_sdd_mm is caught
    # by stressed visual replay (frame SHA-256 mismatch).
    for mutate_fn in (
        lambda e: e["stress"].update(frame_stride=1),
        lambda e: e["stress"].update(perspective_sdd_mm=None),
    ):
        forged_stress = json.loads(json.dumps(ep_str))
        mutate_fn(forged_stress)
        forged_stress["digest"] = episode_digest(
            task.name,
            forged_stress["actions"],
            forged_stress["outcome"],
            forged_stress["calls"],
            forged_stress["usage"],
            forged_stress["agent"],
            stress=forged_stress["stress"],
            frame_size=forged_stress["frame_size"],
            start_image_sha256=forged_stress["start_image_sha256"],
        )
        res_forged = verify_episode(forged_stress, task, env=_DeterministicStraightEnv())
        assert not res_forged["ok"] and any("image_sha256" in err for err in res_forged["errors"])

    # Invalid stress record fails validation even with a recomputed digest.
    bad_stress = json.loads(json.dumps(ep_str))
    bad_stress["stress"]["i0"] = -50.0
    bad_stress["digest"] = episode_digest(
        task.name,
        bad_stress["actions"],
        bad_stress["outcome"],
        bad_stress["calls"],
        bad_stress["usage"],
        bad_stress["agent"],
        stress=bad_stress["stress"],
        frame_size=bad_stress["frame_size"],
        start_image_sha256=bad_stress["start_image_sha256"],
    )
    res_bad = verify_episode(bad_stress, task, env=_DeterministicStraightEnv())
    assert not res_bad["ok"] and any("stress" in e for e in res_bad["errors"])

    # Act-only (scripted-style) stressed episodes also replay-verify opening & closing frames.
    s_act = Session(task, agent="scripted", size=64, env=_DeterministicStraightEnv(), stress=custom)
    for _ in range(4):
        if s_act.act([1.0, 0.0]):
            break
    ep_act = s_act.close().to_dict()
    assert ep_act["calls"] == []
    assert isinstance(ep_act["start_image_sha256"], str)
    assert isinstance(ep_act["final_image_sha256"], str)
    assert verify_episode(ep_act, task, env=_DeterministicStraightEnv())["ok"]

    # Claiming stress on a clean act()-only episode (even with recomputed digest) fails.
    s_act_clean = Session(task, agent="scripted", size=64, env=_DeterministicStraightEnv())
    for _ in range(4):
        if s_act_clean.act([1.0, 0.0]):
            break
    forged_act = s_act_clean.close().to_dict()
    forged_act["stress"] = custom.to_dict()
    forged_act["frame_size"] = 64
    forged_act["digest"] = episode_digest(
        task.name,
        forged_act["actions"],
        forged_act["outcome"],
        forged_act["calls"],
        forged_act["usage"],
        forged_act["agent"],
        stress=forged_act["stress"],
        frame_size=forged_act["frame_size"],
    )
    res_forged_act = verify_episode(forged_act, task, env=_DeterministicStraightEnv())
    assert not res_forged_act["ok"] and any("start_image_sha256" in e for e in res_forged_act["errors"])

    # Flipping frame_stride on a real act()-only stressed episode fails final_image_sha256 replay.
    flipped_act = json.loads(json.dumps(ep_act))
    flipped_act["stress"]["frame_stride"] = 1
    flipped_act["digest"] = episode_digest(
        task.name,
        flipped_act["actions"],
        flipped_act["outcome"],
        flipped_act["calls"],
        flipped_act["usage"],
        flipped_act["agent"],
        stress=flipped_act["stress"],
        frame_size=flipped_act["frame_size"],
        start_image_sha256=flipped_act["start_image_sha256"],
        final_image_sha256=flipped_act["final_image_sha256"],
    )
    res_flipped_act = verify_episode(flipped_act, task, env=_DeterministicStraightEnv())
    assert not res_flipped_act["ok"] and any("final_image_sha256" in e for e in res_flipped_act["errors"])


def test_fluoro_tip_agent_visual_stress_suite_board_mcp_and_cli(tmp_path, capsys):
    task = _stub_task(max_calls=25, max_steps=40)
    agent = FluoroTipAgent()
    report = run_visual_stress_suite(
        [task],
        agent.run_episode,
        agent_name=agent.name,
        presets=("clean", "mild", "severe"),
        env_factory=lambda _t: _DeterministicStraightEnv(),
        seed=2,
        size=96,
    )
    assert len(report["episodes"]) == 3
    assert [r["stress"] for r in report["rows"]] == ["clean", "mild", "severe"]
    assert "| Agent | Stress |" in report["board"]
    clean_ep = report["episodes"][0]
    assert clean_ep["outcome"]["progress"] > 0.5
    for ep in report["episodes"]:
        res = verify_episode(ep, task, env=_DeterministicStraightEnv())
        assert res["ok"], res["errors"]

    # Save episodes and verify suite.board / CLI --by-stress work end-to-end.
    for idx, ep in enumerate(report["episodes"]):
        (tmp_path / f"ep-{idx}.json").write_text(json.dumps(ep))
    from lumen.cli import agent_main

    agent_main(["board", str(tmp_path), "--by-stress"])
    out = capsys.readouterr().out
    assert "| Stress |" in out and "clean" in out and "severe" in out

    # MCP Server propagates requested stress into session_factory when supported.
    seen_stress = []
    server = Server(
        agent="mcp-test",
        stress="mild",
        session_factory=lambda t, stress=None: (
            seen_stress.append(stress),
            Session(task, agent="mcp-test", size=64, env=_DeterministicStraightEnv(), stress=stress),
        )[1],
    )
    reply = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "start_task", "arguments": {"task": "tof-right-ica", "stress": "moderate"}},
        }
    )
    assert not reply["result"]["isError"]
    assert seen_stress[-1].preset == "moderate"
    assert server.session is not None and server.session.stress.preset == "moderate"


def test_cli_stress_eval_and_seed_preservation(tmp_path, monkeypatch, capsys):
    from lumen.agent import suite as agent_suite
    from lumen.cli import agent_main

    # Explicit DSAStressParams.seed is preserved by evaluate_tip_detector when seed=None.
    asset, view, path = _branching_scene(size=96)
    st = DSAStressParams(i0=300.0, seed=19)
    r_eval = evaluate_tip_detector(
        asset,
        view,
        [path[:12]],
        lambda g: (None, None, True),  # invalid non-numeric prediction handled gracefully as miss
        stress=st,
    )
    assert r_eval["stress"]["seed"] == 19
    assert r_eval["n_detected"] == 0 and r_eval["recall"] == 0.0

    # CLI stress-eval executes cleanly end-to-end with stubbed task env.
    class _StubTask(AgentTask):
        def make_env(self):
            return _DeterministicStraightEnv(max_steps=self.max_steps)

    stub = _StubTask("stub-straight", "procedural", "n1", "easy", max_steps=30, max_calls=15)
    monkeypatch.setattr(agent_suite, "task", lambda name: stub)
    out_dir = tmp_path / "seval"
    agent_main(
        [
            "stress-eval",
            "--tasks",
            "stub-straight",
            "--presets",
            "clean",
            "mild",
            "--out",
            str(out_dir),
            "--size",
            "64",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["presets"] == ["clean", "mild"]
    assert [r["stress"] for r in payload["rows"]] == ["clean", "mild"]
    assert len(list(out_dir.glob("*.json"))) == 2


def test_clean_import_order_sensors_and_agent():
    import subprocess
    import sys

    for stmt in (
        "import lumen.sensors",
        "from lumen.sensors.carm import CArm",
        "import lumen.agent",
        "import lumen.sensors.tip_eval",
        "import lumen.agent.stress_bench",
    ):
        proc = subprocess.run([sys.executable, "-c", stmt], capture_output=True, text=True)
        assert proc.returncode == 0, f"{stmt} failed: {proc.stderr}"


