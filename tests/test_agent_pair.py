"""Unranked wire and catheter tasks on the agent seat."""
import pytest

from lumen.agent import suite
from lumen.cli import agent_main


def test_two_device_tasks_stay_out_of_rankings(capsys):
    agent_main(["tasks"])
    ranked, sep, pairs = capsys.readouterr().out.partition("Two devices (unranked)")
    assert sep and len(suite.SUITE) == 12
    assert all(t.name in ranked for t in suite.SUITE)
    assert [t.name for t in suite.PAIRED] == ["pair-neck", "pair-arch", "pair-left-m1"]
    for t in suite.PAIRED:
        assert suite.task(t.name) == t and t.name in pairs and t.name not in ranked
        episode = {"agent": "operator", "task": t.name, "outcome": {"safe": True}}
        assert suite.score([episode]) == suite.score([episode], by_stress=True) == []
    with pytest.raises(SystemExit):
        agent_main(["stress-eval", "--tasks", "pair-neck"])
    assert "ranked" in capsys.readouterr().err


@pytest.fixture
def solver():
    pytest.importorskip("warp")
    pytest.importorskip("newton")


def test_mcp_moves_one_hub_at_a_time(solver):
    from lumen.agent.mcp import Server

    server = Server()
    tools = {t["name"]: t["inputSchema"]["properties"] for t in server.tools()}
    assert "pair-neck" in tools["start_task"]["task"]["enum"]
    device = tools["move"]["device"]
    assert device["default"] == "wire" and device["enum"] == ["wire", "catheter"]
    assert "pair-neck" in server.call_tool("list_tasks", {})["content"][0]["text"]
    for tool, args in [("start_task", {"task": "pair-neck"}),
                       ("move", {"advance_mm": 2}),
                       ("move", {"advance_mm": 1, "device": "catheter", "rotate_deg": 5})]:
        res = server.call_tool(tool, args)
        assert not res["isError"]
        text, image = res["content"]
        assert "Wire fed" in text["text"] and "Catheter fed" in text["text"]
        assert image["mimeType"] == "image/png"
    assert "Catheter fed in 1.0 mm, turned +5" in text["text"]
    actions = server.session.episode.actions
    assert actions[0] == [1, 0, 0, 0]
    assert actions[1][:3] == [0, 0, .5] and actions[1][3] > 0
    assert server.call_tool("move", {"device": "both"})["isError"]
    assert len(actions) == 2
    server.call_tool("finish", {"reached": True})
    assert server.session.episode.outcome["false_claim"]


def test_wire_only_rejects_catheter(solver):
    from lumen.agent import Session

    s = Session(suite.SUITE[0], size=64)
    assert "wire only" in s.call("move", {"device": "catheter"})["text"]
    assert not s.episode.actions
    for args in ({}, {"device": "wire"}):
        s.call("move", {**args, "advance_mm": 1})
    assert s.episode.actions == [[.5, 0], [.5, 0]]


@pytest.mark.parametrize("stress", [None, "mild"])
def test_paired_frame_contains_both_shafts_and_parking_mark(solver, monkeypatch, stress):
    from lumen.agent import Session

    s = Session(suite.task("pair-arch"), size=128, stress=stress)
    obs = s.start()
    assert "catheter" in obs["text"] and "left subclavian" in obs["text"]
    sim = s.env.sim
    for method in ("catheter_positions", "body_positions"):
        with monkeypatch.context() as m:
            shifted = getattr(sim, method)() + [6., 0., 0.]
            m.setattr(sim, method, lambda: shifted)
            assert s.image() != obs["image_png"], method


def test_parking_brief_points_at_the_branch_not_its_far_end(solver):
    import numpy as np

    from lumen.agent import Session

    s = Session(suite.task("pair-left-m1"), size=128)
    assert "hold" in s.start()["text"]
    assert s.env.route_frame.project(s._target).s == pytest.approx(
        s.env._branch_mm[-1] + s.env.tree.blend_len, abs=.001)
    assert np.isfinite(s._target).all()


@pytest.mark.parametrize("name, steps, ending", [("pair-neck", 15, "parked"),
                                                 ("pair-arch", 95, "reached the target"),
                                                 ("pair-left-m1", 14, "parked")])
def test_paired_reference(solver, name, steps, ending):
    ep = suite.run_scripted(suite.task(name))
    o = ep["outcome"]
    assert o["reached"] and o["safe"] and o["progress"] == 1
    assert o["ended_by"] == ending and o["steps"] == len(ep["actions"]) == steps
    assert o["max_overlap_mm"] == o["wire_overlap_mm"] == o["catheter_overlap_mm"] == 0
    assert o["peak_advance_n"] > 0
    if ending == "parked":
        assert ep["actions"][-2][2] > 0 and ep["actions"][-1] == [0.] * 4
    if name == "pair-left-m1":
        assert o["wire_wall_n"] > 0 and o["catheter_wall_n"] > 0
    assert suite.verify(ep)["ok"]


def _reseal(ep):
    from lumen.agent.session import episode_digest

    ep["digest"] = episode_digest(ep["task"], ep["actions"], ep["outcome"], ep["calls"],
                                  ep["usage"], ep["agent"])
    return suite.verify(ep)


def test_verifier_replays_tools_and_peaks_even_after_resealing(solver):
    from copy import deepcopy

    from lumen.agent import Session

    s = Session(suite.task("pair-arch"), size=80)
    s.call("move", {"device": "catheter", "advance_mm": .25})
    s.call("finish", {"reached": True})
    ep = s.episode.to_dict()
    assert suite.verify(ep)["ok"] and ep["outcome"]["false_claim"]
    changed = deepcopy(ep)
    changed["outcome"].update(wire_overlap_mm=.30001, catheter_overlap_mm=.2,
                              wire_wall_n=13, catheter_wall_n=14, peak_advance_n=15,
                              claimed=False, false_claim=False, progress=1., safe=True)
    assert not suite.verify(changed)["ok"]
    errors = _reseal(changed)["errors"]
    for key in ("wire_overlap_mm", "catheter_overlap_mm", "wire_wall_n", "catheter_wall_n",
                "peak_advance_n", "claimed", "false_claim", "progress", "safe"):
        assert any(e.startswith(key + ":") for e in errors)
    changed = deepcopy(ep)
    changed["calls"][0]["args"]["device"] = "wire"
    assert not _reseal(changed)["ok"]
    changed = deepcopy(ep)
    changed["actions"][0][2] += 1e-7
    assert not _reseal(changed)["ok"]
    changed["actions"][0] = [0., 0.]
    assert not _reseal(changed)["ok"]
    ep["calls"][0]["steps"] = 15
    assert not _reseal(ep)["ok"]


def test_no_hold_no_park(solver):
    from lumen.agent import Session

    s = Session(suite.task("pair-arch"), size=80)
    ep = s.close().to_dict()
    ep["outcome"]["ended_by"] = "parked"
    assert not _reseal(ep)["ok"]
    del ep["outcome"]["claimed"]
    ep["outcome"]["ended_by"] = "stopped"
    assert not _reseal(ep)["ok"]


def test_access_requires_both_tips_and_an_actual_release(solver, monkeypatch):
    from lumen.agent import Session, paired

    session = Session(suite.task("pair-arch"), size=80)
    env = session.env
    assert session.access is not None
    monkeypatch.setattr(paired, "observe_access", lambda *_: False)
    info = dict(wire={"tip_mm": env.L}, catheter={"tip_mm": env.L}, unsafe=False,
                success=True, off_route=False)
    assert session.access.step([1, 0, 0, 0], info, True, False) == "wire only"
    assert not session.access.reached
    monkeypatch.setattr(paired, "observe_access", lambda *_: True)
    for cause, reason in [("bore_conflict", "bore stop"), ("unsafe", "unsafe"),
                          ("diverged", "diverged")]:
        assert session.access.step([0] * 4, {**info, cause: True}, True, False) == reason
        assert not session.access.reached
    info["success"] = False
    park = paired.Access(env, "arch", park=True)
    push = [0, 0, 1, 0]
    for term, trunc in [(False, True), (True, False)]:
        expired = paired.Access(env, "arch", park=True)
        assert expired.step(push, info, False, False) is None and expired.pending
        assert expired.step([0] * 4, info, term, trunc) == "out of procedure time"
        assert not expired.reached and not expired.outcome(.3)["safe"]
    assert park.step(push, info, False, False) is None
    assert park.step([0, .1, 0, 0], info, False, False) is None
    assert park.step([0] * 4, info, False, False) is None
    assert not park.reached
    assert park.step(push, info, False, False) is None
    assert park.step([0] * 4, info, False, False) == "parked"
    for key in ("wire_overlap_mm", "catheter_overlap_mm"):
        park.report[key] = .30001
        assert not park.outcome(.3)["safe"]
        park.report[key] = .3
        assert park.outcome(.3)["safe"]


def test_tool_replay_from_json(solver):
    import json

    from lumen.agent import Session

    session = Session(suite.task("pair-arch"), size=96, stress="mild")
    session.call("move", {"advance_mm": 1})
    session.call("move", {"advance_mm": .5, "device": "catheter"})
    ep = json.loads(json.dumps(session.close().to_dict()))
    assert suite.verify(ep)["ok"]


def test_paired_sessions_cannot_emit_unverifiable_mixed_controls(solver):
    from lumen.agent import Session

    s = Session(suite.task("pair-arch"), size=64)
    s.act([0, 0, 0, 0])
    with pytest.raises(ValueError, match="mix"):
        s.call("finish", {"reached": False})
    assert suite.verify(s.close().to_dict())["ok"]
    s = Session(suite.task("pair-arch"), size=64)
    s.call("set_view", {})
    with pytest.raises(ValueError, match="mix"):
        s.act([0, 0, 0, 0])
    assert suite.verify(s.close().to_dict())["ok"]


def test_ranked_model_tools_keep_the_original_wire_instructions():
    from lumen.agent.session import TOOLS

    assert suite.PAIRED[0].tools == TOOLS
    move, _, finish = suite.SUITE[0].tools
    assert "device" not in move["parameters"]["properties"]
    assert "shaped tip" in move["description"]
    assert "wire tip is in the ringed target" in finish["description"]


@pytest.mark.parametrize("task", suite.PAIRED, ids=lambda t: t.name)
def test_both_tips_visible_against_dense_contrast(solver, task):
    import numpy as np

    from lumen.agent import Session, render

    s = Session(task)
    sim = s.env.sim
    wire, cath = sim.body_positions(), sim.catheter_positions()
    view = s.view
    base = render.roadmap(s.env.asset, view)
    assert s.env._pair is not None
    pair: dict = dict(catheter_nodes=cath, catheter_radius_mm=s.env._pair.profile.outer_radius_mm,
                      wire_radius_mm=s.env.device_radius_mm, seed=0)
    both = render.frame(base, view, wire, s._target, **pair)
    # Compare on the same display scale. Move the other layer out of view,
    # since a changed pixel anywhere on a shaft need not reveal its tip.
    for tip, other in [(wire[-1], render.frame(base, view, [], s._target, **pair)),
                       (cath[-1], render.frame(base, view, wire, s._target,
                                               **{**pair, "catheter_nodes": cath + 500}))]:
        col, row = np.rint(view.project(tip)[0]).astype(int)
        region = np.s_[row - 4:row + 5, col - 4:col + 5]
        assert np.count_nonzero(other[region].astype(int) - both[region] > 30) >= 3
