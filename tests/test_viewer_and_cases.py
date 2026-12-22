"""The viewer, the shipped cases and compact meshes."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from lumen import cases
from lumen.assets import mesh
from lumen.viewer import page, record
from lumen.viewer.scene import resolve, scene_dict, tube_mesh


def _signed_volume(v, f):
    p = np.asarray(v, float)[np.asarray(f)]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


# ------------------------------------------------------------------ shipped cases
def test_every_shipped_case_loads_and_credits_an_open_licence():
    ids = cases.names()
    assert len(ids) >= 4
    for cid in ids:
        card = cases.card(cid)
        assert card["licence"] in ("CC0", "CC BY 4.0", "CC BY-SA 4.0", "CC BY 3.0")
        assert card["citation"] and card["source_url"].startswith("https://")
        asset, names = cases.load(cid)
        assert len(asset.edges) >= 3
        assert card["vessels"], cid
        for vessel in card["vessels"]:                       # every listed target is reachable
            assert names["vessels"][vessel]["target_node"] in {n.id for n in asset.nodes}
        v, f = mesh.load_npz(cases.case_folder(cid) / "surface.npz")
        assert len(f) > 1000 and _signed_volume(v, f) > 0       # closed, facing out


def test_shipped_cases_are_small():
    for cid in cases.names():
        size = sum(p.stat().st_size for p in cases.case_folder(cid).iterdir())
        assert size < 3_000_000, (cid, size)


def test_case_names_cannot_escape_the_cases_folder():
    for bad in ("../lumen", "..", "/etc", "", ".hidden", "a/b"):
        assert cases.case_folder(bad) is None
    with pytest.raises(KeyError):
        cases.card("no-such-case")


def _solver():
    pytest.importorskip("warp")
    pytest.importorskip("newton")


def test_a_shipped_case_drives_like_an_import():
    _solver()
    env = cases.make_env("head-tof-mra", "right middle cerebral artery", max_steps=3)
    _, _, _, _, info = env.step(np.array([1.0, 0.0], np.float32))
    assert np.isfinite(info["dist"])


def test_a_shipped_case_picks_the_wire_an_operator_would_use():
    """An iliac route is crossed on a 0.035 inch wire; an intracranial one on the microwire."""
    _solver()
    iliac = cases.make_env("aorta-cta", "left iliac artery", max_steps=3, settle_steps=0)
    assert iliac.wire == "0.035"
    mca = cases.make_env("head-tof-mra", "right middle cerebral artery", max_steps=3,
                         settle_steps=0)
    assert mca.wire == "micro"
    assert cases.make_env("aorta-cta", "left iliac artery", max_steps=3, settle_steps=0,
                          wire="micro").wire == "micro"


def test_a_shipped_case_parks_the_guide_catheter_where_an_operator_would():
    """On a head and neck scan the wire starts above the guide parked high in the neck, not at
    the aortic arch; a caller can still drive the whole way from the entry."""
    _solver()
    env = cases.make_env("head-neck-cta", "left middle cerebral artery", max_steps=3, settle_steps=0)
    whole = cases.make_env("head-neck-cta", "left middle cerebral artery", max_steps=3,
                           settle_steps=0, guide_radius_mm=None)
    assert env.L < 0.5 * whole.L
    assert float(np.mean(env.tree.edges[env.route[0]].lf.R)) < 2.5
    assert any(float(np.mean(whole.tree.edges[i].lf.R)) >= 5.0 for i in whole.route)


# ------------------------------------------------------------------ meshes
def test_compact_surface_round_trips_within_storage_precision(tmp_path):
    rng = np.random.default_rng(0)
    v = rng.uniform(-80, 120, (500, 3)).astype(np.float32)
    f = rng.integers(0, 500, (900, 3)).astype(np.uint32)
    mesh.save_npz(tmp_path / "s.npz", v, f)
    v2, f2 = mesh.load_npz(tmp_path / "s.npz")
    assert np.array_equal(f, f2)
    assert np.abs(v - v2).max() <= mesh.QUANTUM_MM / 2 + 1e-4


def test_simplify_returns_page_dtypes_even_when_nothing_is_dropped():
    v = np.zeros((3, 3), np.float64)
    f = np.array([[0, 1, 2]], np.int64)
    v2, f2 = mesh.simplify_to(v, f, 10)
    assert v2.dtype == np.float32 and f2.dtype == np.uint32


def test_simplify_keeps_shape_and_drops_triangles():
    a = resolve("arch").asset
    v, f = tube_mesh(a, n_theta=32, step_mm=0.5)
    v2, f2 = mesh.simplify_to(v, f, len(f) // 3)
    assert len(f2) <= len(f) // 3
    lo, hi = v.min(0), v.max(0)
    assert np.allclose(v2.min(0), lo, atol=2.0) and np.allclose(v2.max(0), hi, atol=2.0)
    assert _signed_volume(v2, f2) == pytest.approx(_signed_volume(v, f), rel=0.1)


def test_generated_tubes_are_closed_and_face_outward():
    v, f = tube_mesh(resolve("arch").asset)
    assert _signed_volume(v, f) > 0
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all()                                  # watertight: no open ends


# ------------------------------------------------------------------ scenes and pages
def test_generated_anatomy_gets_names_to_aim_at():
    a = resolve("arch")
    assert {"carotid", "subclavian", "brachio", "descending"} <= set(a.names["vessels"])


def test_unknown_anatomy_lists_what_is_available():
    with pytest.raises(ValueError, match="head-tof-mra"):
        resolve("no-such-anatomy")


def test_page_is_self_contained_and_carries_the_scene():
    html = page.build("head-tof-mra")
    assert "<script src" not in html and "http://" not in html.split("lumen-data")[0]
    data = json.loads(re.search(r'id="lumen-data">(.*?)</script>', html, re.S).group(1))
    s = data["scene"]
    assert s["mesh"]["kind"] == "scan surface" and s["mesh"]["triangle_count"] > 1000
    assert any(lbl["name"] == "right middle cerebral artery" for lbl in s["labels"])
    assert s["source"]["licence"] == "CC0"


def test_every_code_folder_is_a_regular_package_so_wheels_include_it():
    # setuptools' find skips folders without an __init__.py, so their modules are left out of
    # the wheel; on Python 3.10/3.11 such a folder's resources are also a MultiplexedPath.
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "lumen"
    missing = sorted(str(d.relative_to(root)) for d in {p.parent for p in root.rglob("*.py")}
                     if not (d / "__init__.py").exists())
    assert missing == []


def test_names_cannot_break_out_of_the_data_block():
    a = resolve("arch")
    a.label = "x</script><script>alert(1)</script>"
    html = page.build(a)
    assert html.count("</script>") == 2                          # the data block and the code


def test_scene_mesh_is_capped_for_the_page():
    from lumen.viewer import scene as sc

    s = scene_dict(resolve("head-neck-cta"))
    assert s["mesh"]["triangle_count"] <= sc.MAX_PAGE_TRIANGLES


# ------------------------------------------------------------------ runs
def _embedded(html):
    match = re.search(r'id="lumen-data">(.*?)</script>', html, re.S)
    assert match
    return json.loads(match.group(1))["replay"]


def test_original_wire_replay_still_opens(tmp_path):
    from pathlib import Path

    from lumen.cli import view_main

    old = Path(__file__).parent / "fixtures" / "viewer-v0.json"
    out = tmp_path / "legacy.html"
    view_main(["tube", "--replay", str(old), "--out", str(out)])
    assert _embedded(out.read_text()) == json.loads(old.read_text()) == record.load(old)


def test_paired_recording_replays_both_rods(tmp_path):
    _solver()
    env = cases.make_env("head-neck-cta", "left common carotid artery", device="cpu",
                         catheter="chaperon-5f", **record.ENV_DEFAULTS)
    actions = [[.5, 0, 0, 0], [0, 0, .5, 0]]
    commands = iter(actions)
    run = record.record(env, policy=lambda _: next(commands), steps=2)
    assert run["version"] == "lumen-replay/1"
    assert env._pair is not None
    assert run["catheter_radius_mm"] == env._pair.profile.outer_radius_mm
    assert len(run["frames"]) == 3
    env.reset()
    for i, f in enumerate(run["frames"]):
        info = env.step(actions[i - 1])[-1] if i else {}
        assert f["nodes"] == np.round(env.sim.body_positions().astype(float), 2).tolist()
        assert f["catheter"]["nodes"] == np.round(env.sim.catheter_positions().astype(float), 2).tolist()
        for rod in ("wire", "catheter"):
            assert f[rod]["wall_n"] == (round(info[rod]["wall_force_n"], 5) if i else 0)
        assert f["wire"]["advance_force_n"] == (info["wire"]["advance_force_n"] if i else 0)
    saved = record.save(run, tmp_path / "pair.json")
    assert run == record.load(saved) == _embedded(page.build("head-neck-cta", record.load(saved)))


def test_paired_replay_requires_both_rods_and_forces(tmp_path):
    path = tmp_path / "pair.json"
    frame = {"nodes": [[0, 0, 0], [0, 0, 2]], "left_mm": 1., "overlap_mm": 0.,
             "action": [0] * 4, "dt_s": 0., "wall_n": 0.,
             "wire": {"wall_n": 0., "overlap_mm": 0., "advance_force_n": 0.},
             "catheter": {"wall_n": 0., "overlap_mm": 0., "nodes": [[0, 0, 0], [0, 0, 1]]}}
    run = {"version": "lumen-replay/1", "bore_friction": .1, "device_radius_mm": .2,
           "catheter_radius_mm": .65, "frames": [frame], "outcome": {}}
    assert record.load(record.save(run, path)) == run
    for obj, key, bad, reason in [
        (run, "catheter_radius_mm", 0, "radius"), (run, "version", "lumen-replay/0", "version"),
        (frame["catheter"], "overlap_mm", -1, "overlap_mm"),
        (frame, "catheter", None, "catheter"), (frame["catheter"], "nodes", [[0, 0, 0]], "catheter"),
        (frame["catheter"], "nodes", [[0, 0, 0], [0, True, 2]], "catheter"),
        (frame["catheter"], "wall_n", -1, "wall_n"), (frame["wire"], "wall_n", None, "wall_n"),
    ]:
        original = obj[key]
        obj[key] = bad
        with pytest.raises(ValueError, match=reason):
            record.load(record.save(run, path))
        obj[key] = original
    # A short-lived /0 writer recorded drag and four controls but no catheter geometry.
    del run["catheter_radius_mm"], frame["catheter"]
    run["version"] = "lumen-replay/0"
    assert record.load(record.save(run, path)) == run


def test_view_records_a_wire_and_catheter(tmp_path, capsys):
    _solver()
    from lumen.cli import view_main

    path, out = tmp_path / "pair.json", tmp_path / "pair.html"
    view_main(["head-neck-cta", "--target", "left common carotid artery", "--run",
               "--catheter", "chaperon-5f", "--steps", "8", "--save-run", str(path), "--out", str(out)])
    summary = capsys.readouterr().out
    assert "both devices: peak wall force" in summary and "tightest wire bend" in summary
    run = record.load(path)
    assert _embedded(out.read_text()) == run
    first, *moves = run["frames"]
    assert len(moves) == 8 and not any(f["unsafe"] for f in moves)
    for rod, control in ((first, 0), (first["catheter"], 2)):
        assert any(f["action"][control] > 0 for f in moves)
        end = moves[-1] if control == 0 else moves[-1]["catheter"]
        assert np.linalg.norm(np.subtract(rod["nodes"][-1], end["nodes"][-1])) > 1


def test_paired_frame_keeps_the_device_that_touched_the_wall():
    from types import SimpleNamespace

    poses = np.array([[0., 0., 0.], [0., 0., 2.]])
    sim = SimpleNamespace(body_positions=lambda: poses, catheter_positions=lambda: poses)
    env = SimpleNamespace(sim=sim, _pair=object(), L=10.)
    info = {"wall_force_n": .4, "max_pen": .4, "unsafe": True, "dt_s": .05,
            "wire": {"wall_force_n": .01, "max_pen": 0., "advance_force_n": -.03},
            "catheter": {"wall_force_n": .4, "max_pen": .4}}
    f = record._frame(env, 1, [0, 0, .5, 0], info)
    assert f is not None
    assert f["catheter"]["wall_n"] == f["wall_n"] == .4
    assert f["wire"]["wall_n"] == .01 and f["wire"]["advance_force_n"] == -.03
    assert f["wire"]["overlap_mm"] == 0 and f["catheter"]["overlap_mm"] == .4


def test_a_recorded_run_replays_and_reloads(tmp_path):
    _solver()
    from lumen.envs.tree_nav import TreeNavEnv

    a = resolve("arch")
    env = TreeNavEnv(a.asset, target_node="carotid_out", max_steps=12)
    run = record.record(env, steps=12, anatomy="arch", target="carotid")
    assert run["frames"][0]["step"] == 0 and len(run["frames"]) == 13
    assert run["version"] == "lumen-replay/0"
    assert run["wire"] == "micro" and run["device_radius_mm"] == 0.2
    assert np.asarray(run["frames"][-1]["nodes"]).shape[1] == 3
    p = record.save(run, tmp_path / "run.json")
    again = record.load(p)
    assert again["outcome"] == run["outcome"]
    html = page.build(a, again)
    assert '"replay":{' in html


def test_the_tightest_bend_is_the_radius_of_the_sharpest_joint():
    assert record.tightest_bend_mm([[0, 0, 0], [0, 0, 2], [0, 0, 4]]) is None      # straight
    right_angle = [[0, 0, 0], [0, 0, 2], [2, 0, 2], [4, 0, 2]]
    assert record.tightest_bend_mm(right_angle) == pytest.approx(2.0 / (np.pi / 2), abs=0.01)
    assert record.tightest_bend_mm([[1, 1, 1]] * 4) is None                          # degenerate


def test_the_tip_roll_is_unwrapped_across_half_a_turn():
    track = record._WireTrack(type("E", (), {"_tip_roll": lambda self: 3.0})())
    assert track.tip_deg(-3.0) == pytest.approx(np.degrees(2 * np.pi - 6.0))         # +16 deg
    assert track.tip_deg(None) == pytest.approx(np.degrees(2 * np.pi - 6.0))         # kept


def test_a_recorded_run_reports_the_wire():
    _solver()
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.wire_data import device_force_n

    a = resolve("arch")
    env = TreeNavEnv(a.asset, target_node="carotid_out", max_steps=30)
    turns = iter([[0.0, 0.5]] * 4)
    run = record.record(env, policy=lambda info: next(turns, [1.0, 0.0]), steps=30,
                        anatomy="arch", target="carotid")
    wire = [f["wire"] for f in run["frames"]]
    assert wire[0]["hub_deg"] == 0.0 and wire[0]["tip_deg"] == 0.0
    # four half turns of max_twist (1 rad) at the hand, all while the wire was clear of the wall
    assert wire[4]["hub_deg"] == pytest.approx(np.degrees(4 * 0.5 * env.max_twist), abs=0.2)
    assert wire[4]["tip_deg"] * wire[4]["hub_deg"] > 0                  # the tip turned with it
    assert all(w["wall_n"] >= 0.0 for w in wire)
    assert run["outcome"]["peak_wall_force_n"] == max(w["wall_n"] for w in wire)
    assert run["outcome"]["tightest_bend_mm"] == min(
        w["bend_r_mm"] for w in wire if w["bend_r_mm"] is not None)
    _, _, _, _, info = env.step([1.0, 0.0])
    assert info["wall_force_n"] == pytest.approx(device_force_n(info["wall_load_max"]))


class _BlowUpEnv:
    """Stands in for TreeNavEnv: the solver diverges (NaN positions) on step 3."""

    def __init__(self, asset):
        self.asset, self.L, self.k = asset, 100.0, 0
        self.route_frame = type("R", (), {"points": np.zeros((2, 3))})()
        self.sim = type("S", (), {"body_positions": lambda s: self._pos()})()

    def _pos(self):
        pos = np.full((5, 3), float(self.k))
        return pos * np.nan if self.k >= 3 else pos

    def reset(self):
        self.k = 0

    def step(self, action):
        self.k += 1
        info = {"dist": 50.0 - self.k, "diverged": self.k >= 3}
        return None, 0.0, self.k >= 3, False, info


def test_a_diverged_run_ends_on_the_last_good_frame_and_stays_strict_json(tmp_path):
    a = resolve("arch")
    run = record.record(_BlowUpEnv(a.asset), steps=10, anatomy="arch", target="carotid")
    assert [f["step"] for f in run["frames"]] == [0, 1, 2]
    assert run["outcome"]["diverged"] is True and run["outcome"]["steps"] == 2
    again = record.load(record.save(run, tmp_path / "run.json"))
    assert "NaN" not in (tmp_path / "run.json").read_text() and again["outcome"] == run["outcome"]


def test_run_without_the_solver_is_a_clear_error_not_a_traceback(monkeypatch, capsys):
    import lumen.envs.tree_nav as tree_nav
    from lumen.cli import view_main

    class _NoSolver:
        def __init__(self, *a, **k):
            raise ModuleNotFoundError("No module named 'warp'")

    monkeypatch.setattr(tree_nav, "TreeNavEnv", _NoSolver)
    with pytest.raises(SystemExit) as exc:
        view_main(["arch", "--run", "--target", "carotid", "--steps", "2"])
    assert exc.value.code == 2
    assert "--run needs the solver" in capsys.readouterr().err


@pytest.mark.parametrize("anatomy,target,wire", [
    ("arch", "carotid", "micro"), ("aorta-cta", "left iliac artery", "auto")])
def test_a_viewer_run_on_real_anatomy_gets_the_wire_an_operator_would_use(
        monkeypatch, anatomy, target, wire):
    import lumen.envs.tree_nav as tree_nav
    from lumen.cli import view_main

    seen = {}

    class _Env:
        def __init__(self, *a, **k):
            seen.update(k)
            raise ModuleNotFoundError("stop here")

    monkeypatch.setattr(tree_nav, "TreeNavEnv", _Env)
    with pytest.raises(SystemExit):
        view_main([anatomy, "--run", "--target", target, "--steps", "2"])
    assert seen["wire"] == wire


def test_a_damaged_replay_is_refused(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"version": record.REPLAY_VERSION,
                             "frames": [{"step": 0, "nodes": [[0, 0, "x"]]}]}))
    with pytest.raises(ValueError):
        record.load(p)
    p.write_text("{}")
    with pytest.raises(ValueError, match="not a Lumen replay"):
        record.load(p)


def test_follow_policy_backs_off_and_turns_when_stuck():
    pol = record.FollowPolicy(stall_steps=2, max_back=2, turn_steps=1)
    acts = [tuple(pol({"dist": 10.0, "off_route": False})) for _ in range(7)]
    assert (1.0, 0.0) in acts and (-1.0, 0.0) in acts and (0.0, 1.0) in acts


def test_view_command_writes_a_page(tmp_path, capsys):
    from lumen.cli import view_main

    out = tmp_path / "v.html"
    view_main(["arch", "--out", str(out)])
    assert out.exists() and out.stat().st_size > 10_000
    assert "Viewer written" in capsys.readouterr().out


def test_cases_command_lists_credits(capsys):
    from lumen.cli import cases_main

    cases_main([])
    text = capsys.readouterr().out
    assert "head-tof-mra" in text and "CC0" in text and "CC BY 4.0" in text


@pytest.mark.parametrize("look", ["monitor", "anatomy", "glass"])
def test_each_look_is_offered_and_chosen_at_start(look):
    from lumen.viewer.page import build

    html = build("arch", look=look)
    assert f'"look":"{look}"' in html
    for name in ("monitor", "anatomy", "glass"):
        assert f'<option value="{name}">' in html and f"{name}: {{" in html


def test_an_unknown_look_is_refused():
    from lumen.viewer.page import build

    with pytest.raises(ValueError):
        build("arch", look="neon")


# ------------------------------------------------------------------ review round 2
@pytest.mark.parametrize("argv, message", [
    (["arch", "--replay", "r.json", "--run"], "cannot be combined"),
    (["arch", "--save-run", "r.json"], "--save-run needs --run"),
    (["arch", "--catheter", "straight"], "--catheter needs --run"),
    (["arch", "--run", "--target", "x", "--steps", "0"], "positive whole number"),
])
def test_view_refuses_contradictory_options(argv, message, capsys):
    from lumen.cli import view_main

    with pytest.raises(SystemExit):
        view_main(argv)
    assert message in capsys.readouterr().err


def test_a_replay_is_refused_on_other_anatomy(tmp_path, capsys):
    from lumen.cli import view_main
    from lumen.viewer.scene import fingerprint

    frames = [{"step": 0, "nodes": [[0, 0, 0], [0, 0, 1]], "action": [0, 0], "left_mm": 1.0,
               "overlap_mm": 0.0, "off_route": False}]
    rep = {"version": record.REPLAY_VERSION, "anatomy": "arch", "anatomy_id":
           fingerprint(resolve("arch").asset), "target": None, "frames": frames,
           "route": [[0, 0, 0], [0, 0, 1]], "outcome": {}}
    path = record.save(rep, tmp_path / "r.json")
    view_main(["arch", "--replay", str(path), "--out", str(tmp_path / "ok.html")])
    assert (tmp_path / "ok.html").exists()
    with pytest.raises(SystemExit):
        view_main(["tortuous", "--replay", str(path), "--out", str(tmp_path / "no.html")])
    assert "recorded on different anatomy (arch)" in capsys.readouterr().err


def test_the_fingerprint_follows_the_geometry_not_the_object():
    from lumen.viewer.scene import fingerprint

    a, b = resolve("arch").asset, resolve("arch").asset
    assert fingerprint(a) == fingerprint(b) != fingerprint(resolve("tortuous").asset)


def test_a_title_cannot_take_the_place_of_the_data():
    scene = scene_dict(resolve("arch"))
    scene["label"] = "x __DATA__ __TITLE__ y"
    html = page.render_page(scene)
    head, _, body = html.partition("</title>")
    assert head.endswith("x __DATA__ __TITLE__ y")
    assert '"label":"x __DATA__ __TITLE__ y"' in body and '"mesh":{' in body


def test_scene_provenance_names_the_file_without_its_folder(tmp_path):
    from lumen.assets import procedural

    p = tmp_path / "deep" / "mine.json"
    p.parent.mkdir()
    procedural.aortic_arch_tree().save(str(p))
    s = scene_dict(resolve(str(p)))
    assert str(tmp_path) not in json.dumps(s) and s["source"] == {"kind": "asset", "name": "mine.json"}


def test_the_c_arm_draws_a_closed_surface():
    # A scan surface is open where the scan cut the vessel; the C-arm image adds path length
    # through a surface and needs a closed one, so it draws the lumen model instead.
    for cid in cases.names():
        s = scene_dict(resolve(cid))
        if s["mesh"]["kind"] != "scan surface":
            continue
        import base64

        v = np.frombuffer(base64.b64decode(s["carm_mesh"]["positions"]), np.float32).reshape(-1, 3)
        f = np.frombuffer(base64.b64decode(s["carm_mesh"]["indices"]), np.uint32).reshape(-1, 3)
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert (counts == 2).all(), cid                        # every edge shared by two faces
        assert _signed_volume(v, f) > 0
    assert scene_dict(resolve("arch"))["carm_mesh"] is None     # the model itself is used


def test_a_replay_starts_at_the_real_distance_to_target():
    _solver()
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer.record import record
    from lumen.viewer.scene import resolve

    env = TreeNavEnv(resolve("arch").asset, target_node="carotid_out", max_steps=5)
    rep = record(env, steps=1)
    env.reset()
    want = abs(env._features()["s"] - env.target_s)
    assert abs(rep["frames"][0]["left_mm"] - want) < 0.5 and want < env.L - 1.0


def test_a_copied_case_folder_opens_by_path(tmp_path):
    import shutil

    from lumen import cases
    from lumen.viewer.scene import resolve

    name = cases.names()[0]
    copy = tmp_path / "copy"
    shutil.copytree(cases.case_folder(name), copy)
    a = resolve(str(copy))
    assert a.asset.edges and a.surface is not None


def test_follow_policy_pulls_back_behind_the_tip_toward_the_nearest_branch():
    from lumen.viewer.record import FollowPolicy

    pol = FollowPolicy()
    # stuck at 91 mm with branches at 85 and 100: back off from the nearer (100), and never to
    # a point ahead of the tip
    target = pol._pullback_target({"tip_mm": 91.0, "branch_mm": (85.0, 100.0)})
    assert target <= 91.0 - pol.approach_mm
    assert pol._pullback_target({"tip_mm": 104.0, "branch_mm": (100.0,)}) == 100.0 - pol.approach_mm
