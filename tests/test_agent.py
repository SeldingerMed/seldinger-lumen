"""Lumen for agents: rendering, the session's tools, the model runner, MCP, the suite."""

import io
import json
import struct
import zlib

import numpy as np
import pytest

from lumen.agent import render
from lumen.agent.session import (AGENT_PROTOCOL, BRIEFING, AgentTask, Session, episode_digest,
                                 verify_episode)


# -- rendering ------------------------------------------------------------------------------

def test_c_arm_angles_follow_the_viewer_convention():
    assert np.allclose(render.view_direction(0, 0), [0, -1, 0])          # AP: intensifier in front
    assert np.allclose(render.view_direction(90, 0), [1, 0, 0])          # LAO 90: patient left
    assert np.allclose(render.view_direction(0, 90), [0, 0, 1])          # cranial
    v = render.View(0.0, 0.0, (0, 0, 0), 100.0, size=100)
    (col_r, row_r), (col_up, row_up) = v.project([[-10, 0, 0], [0, 0, 10]])
    assert col_r < 50 and row_up < 50          # patient right on the left, superior at the top


def test_frames_are_valid_png():
    img = (np.arange(12 * 7) % 256).astype(np.uint8).reshape(7, 12)
    data = render.png(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (12, 7)
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    rows = zlib.decompress(idat)
    assert len(rows) == 7 * (12 + 1)
    assert rows[1:13] == img[0].tobytes()


def test_the_wire_and_vessels_darken_the_frame():
    class Edge:
        id = "e"

    class Field:
        s = np.array([0.0, 40.0])
        R = np.full((2, 4), 2.0)

    class Asset:
        edges = [Edge()]

        def edge_arrays(self, e):
            return np.array([[0, 0, -20.0], [0, 0, 20.0]]), Field()

    v = render.View(0.0, 0.0, (0, 0, 0), 60.0, size=120)
    base = render.roadmap(Asset(), v)
    assert base[60, 60] < base[60, 10] == pytest.approx(render.BACKGROUND)
    img = render.frame(base, v, [[0, 0, -10.0], [0, 0, 10.0]], target=[0, 0, 15.0], seed=3)
    assert img[60, 60] < 60 < img[60, 10]                    # the wire is dark, tissue light
    assert np.array_equal(img, render.frame(base, v, [[0, 0, -10.0], [0, 0, 10.0]],
                                            target=[0, 0, 15.0], seed=3))


# -- the session ----------------------------------------------------------------------------

def _solver():
    pytest.importorskip("warp")
    pytest.importorskip("newton")


def _arch_task(max_calls=60, max_steps=60):
    return AgentTask("arch-carotid", "synthetic arch", "carotid", "easy", max_steps=max_steps,
                     max_calls=max_calls)


def _arch_env(max_steps=60):
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer.scene import resolve

    return TreeNavEnv(resolve("arch").asset, target_node="carotid_out", max_steps=max_steps)


def _session(**kw):
    _solver()
    task = _arch_task(**kw)
    return Session(task, agent="test", env=_arch_env(task.max_steps))


def test_a_move_is_spread_over_simulator_steps():
    s = _session()
    first = s.start()
    assert first["image_png"][:4] == b"\x89PNG" and "Wire fed in 0 mm" in first["text"]
    s.call("move", {"advance_mm": 6.0, "rotate_deg": 90.0})
    # 6 mm at 2 mm a step, and 90 deg at max_twist (1 rad) a step: three steps carry both
    assert len(s.episode.actions) == 3
    assert np.allclose(s.episode.actions[0], [1.0, np.radians(90) / 3 / s.env.max_twist])
    out = s.call("move", {"advance_mm": 4.0})
    assert "Wire fed in" in out["text"] and "turned +90 deg" in out["text"]
    assert out["image_png"][:4] == b"\x89PNG"


def test_the_frame_shows_the_wire_back_to_the_entry():
    import zlib as _z

    s = _session()
    s.start()
    s.call("move", {"advance_mm": 20.0})
    png = s.image()
    raw = _z.decompress(png[png.index(b"IDAT") + 4:png.index(b"IEND") - 8])
    img = np.frombuffer(raw, np.uint8).reshape(s.size, s.size + 1)[:, 1:]
    route = s.env.route_frame
    behind = np.asarray(route.points)[np.asarray(route.cum_s) < s._base_s() - 4.0]
    assert len(behind) >= 2                                  # the base has left the entry
    col, row = np.round(s.view.project(behind[len(behind) // 2])[0]).astype(int)
    assert img[row - 1:row + 2, col - 1:col + 2].min() < 80  # the shaft is drawn there


def test_the_view_changes_without_using_procedure_time():
    s = _session()
    s.start()
    out = s.call("set_view", {"lao_deg": 30, "cra_deg": -20})
    assert s.episode.actions == [] and "LAO 30, caudal 20" in out["text"]
    out = s.call("set_view", {"lao_deg": -45, "field_mm": 30})
    assert "RAO 45" in out["text"] and "30 mm field" in out["text"]


def test_bad_calls_are_explained_and_cost_a_call():
    s = _session()
    s.start()
    for name, args, words in (("move", {"advance_mm": "far"}, "advance_mm must be a number"),
                              ("move", {"advance_mm": float("nan")}, "finite"),
                              ("fly", {}, "no tool called 'fly'"),
                              ("finish", {"reached": "yes"}, "true or false"),
                              ("move", {"_unparsed": "{"}, "not a JSON object")):
        out = s.call(name, args)
        assert words in out["text"] and not out["done"]
    assert len(s.episode.calls) == 5 and s.episode.actions == []
    s.call("move", {"advance_mm": 500})                      # clipped to the per-call limit
    assert len(s.episode.actions) == 10


def test_a_false_claim_of_success_is_recorded():
    s = _session()
    s.start()
    s.call("move", {"advance_mm": 2.0})
    out = s.call("finish", {"reached": True})
    o = s.episode.outcome
    assert out["done"] and o["claimed"] and not o["reached"] and o["false_claim"]
    assert s.call("move", {"advance_mm": 2.0})["done"]           # nothing moves afterwards
    assert len(s.episode.actions) == 1


def test_the_attempt_ends_when_the_calls_run_out():
    s = _session(max_calls=3)
    s.start()
    for _ in range(3):
        out = s.call("set_view", {"lao_deg": 10})
    assert out["done"] and s.episode.outcome["ended_by"] == "out of tool calls"


def test_an_episode_replays_to_the_same_result_and_tampering_is_caught():
    s = _session()
    s.start()
    s.call("move", {"advance_mm": 10.0, "rotate_deg": 45.0})
    s.call("move", {"advance_mm": -4.0})
    ep = s.close().to_dict()
    task = _arch_task()
    assert verify_episode(ep, task, env=_arch_env())["ok"]
    forged = json.loads(json.dumps(ep))
    forged["outcome"]["reached"] = True
    assert "digest" in verify_episode(forged, task, env=_arch_env())["errors"][0]
    forged["digest"] = episode_digest(task.name, forged["actions"], forged["outcome"],
                                      forged["calls"], forged["usage"], forged["agent"])
    res = verify_episode(forged, task, env=_arch_env())
    assert not res["ok"] and any(e.startswith("reached") for e in res["errors"])
    # every field the board ranks on is recomputed, so a re-digested forgery still fails
    for key, value in (("safe", True), ("progress", 0.99), ("claimed", True),
                       ("false_claim", True), ("max_overlap_mm", 0.0),
                       ("peak_wall_force_n", 9.0), ("ended_by", "reached the target")):
        forged = json.loads(json.dumps(ep))
        forged["outcome"][key] = value
        if ep["outcome"][key] == value:
            continue
        forged["digest"] = episode_digest(task.name, forged["actions"], forged["outcome"],
                                          forged["calls"], forged["usage"], forged["agent"])
        res = verify_episode(forged, task, env=_arch_env())
        assert not res["ok"] and any(e.startswith(key) for e in res["errors"]), key
    # the cost cannot be replayed, but editing it breaks the digest
    forged = json.loads(json.dumps(ep))
    forged["usage"]["cost_usd"] = 0.0
    assert "digest" in verify_episode(forged, task, env=_arch_env())["errors"][0]
    forged = json.loads(json.dumps(ep))              # nor can the result be credited elsewhere
    forged["agent"] = "someone else"
    assert "digest" in verify_episode(forged, task, env=_arch_env())["errors"][0]


def test_a_claim_is_replayed_from_the_finish_call():
    s = _session()
    s.start()
    s.call("move", {"advance_mm": 6.0})
    s.call("finish", {"reached": True})
    ep = s.episode.to_dict()
    assert ep["outcome"]["claimed"] is True and ep["outcome"]["false_claim"] is True
    res = verify_episode(ep, _arch_task(), env=_arch_env())
    assert res["ok"], res["errors"]
    assert res["replayed"]["claimed"] is True and res["replayed"]["false_claim"] is True


def test_a_recentred_zoom_draws_a_fresh_road_map():
    s = _session()
    s.start()
    s.call("set_view", {"field_mm": 40.0})
    s.call("move", {"advance_mm": 15.0})
    s.call("set_view", {"field_mm": 40.0})        # same angles and field, new centre
    assert len(s._roadmaps) == 3
    for lao in range(20):                         # and the cache stays bounded
        s.call("set_view", {"lao_deg": lao})
    assert len(s._roadmaps) <= 8


# -- the model runner -----------------------------------------------------------------------

def _reply(*calls, cost=0.01, content=""):
    tool_calls = [{"id": f"c{i}", "type": "function",
                   "function": {"name": n, "arguments": json.dumps(a)}}
                  for i, (n, a) in enumerate(calls)]
    msg = {"role": "assistant", "content": content, **({"tool_calls": tool_calls} if calls else {})}
    usage = {"prompt_tokens": 1000, "completion_tokens": 50}
    if cost is not None:
        usage["cost"] = cost
    return {"choices": [{"message": msg}], "usage": usage}


class _Model:
    def __init__(self, replies):
        self.replies, self.payloads = list(replies), []

    def __call__(self, payload):
        self.payloads.append(json.loads(json.dumps(payload)))
        return self.replies.pop(0)


def test_a_model_drives_the_wire_and_its_claim_is_judged():
    _solver()
    from lumen.agent.openai_runner import run_model

    model = _Model([_reply(("move", {"advance_mm": 4})), _reply(("set_view", {"lao_deg": 30})),
                    _reply(), _reply(("move", {"advance_mm": 2}), ("finish", {"reached": True}))])
    ep = run_model(_arch_task(), "test/model", model, budget_usd=1.0, env=_arch_env(),
                   keep_images=2)
    o, u = ep["outcome"], ep["usage"]
    assert o["false_claim"] and len(ep["actions"]) == 3 and o["calls"] == 4
    assert u["model_turns"] == 4 and u["cost_usd"] == pytest.approx(0.04)
    first = model.payloads[0]
    assert [t["function"]["name"] for t in first["tools"]] == ["move", "set_view", "finish"]
    assert first["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png")
    last = model.payloads[-1]["messages"]
    images = [p for m in last if isinstance(m.get("content"), list) for p in m["content"]
              if p.get("type") == "image_url"]
    assert len(images) == 2                                  # older frames were dropped
    assert any(m["role"] == "user" and m["content"] == "Reply with a tool call: move, "
               "set_view or finish." for m in last)


def test_the_spending_cap_stops_the_run():
    _solver()
    from lumen.agent.openai_runner import Prices, run_model

    model = _Model([_reply(("move", {"advance_mm": 2}), cost=0.6)] * 5)
    ep = run_model(_arch_task(), "m", model, budget_usd=1.0, env=_arch_env())
    assert ep["outcome"]["ended_by"] == "spending cap reached"
    assert ep["usage"]["model_turns"] == 2 and ep["usage"]["cost_usd"] == pytest.approx(1.2)
    # an endpoint that reports no cost needs prices, or the attempt stops
    ep = run_model(_arch_task(), "m", _Model([_reply(("move", {}), cost=None)]), budget_usd=1.0,
                   env=_arch_env())
    assert ep["outcome"]["ended_by"] == "cost unknown"
    ep = run_model(_arch_task(), "m", _Model([_reply(("move", {}), cost=None),
                                              _reply(("finish", {"reached": False}), cost=None)]),
                   budget_usd=1.0, env=_arch_env(), prices=Prices(4.0, 20.0))
    assert ep["usage"]["cost_usd"] == pytest.approx(2 * (1000 * 4 + 50 * 20) / 1e6)
    assert ep["outcome"]["ended_by"] == "gave up"


def test_a_model_that_stops_calling_tools_ends_the_attempt():
    _solver()
    from lumen.agent.openai_runner import run_model

    ep = run_model(_arch_task(), "m", _Model([_reply()] * 3), budget_usd=1.0, env=_arch_env())
    assert ep["outcome"]["ended_by"] == "stopped calling tools"

    def broken(payload):
        raise RuntimeError("HTTP 401 from example")

    ep = run_model(_arch_task(), "m", broken, budget_usd=1.0, env=_arch_env())
    assert ep["outcome"]["ended_by"] == "API error" and ep["usage"]["error"].startswith("HTTP 401")


def test_the_cap_is_never_waived_by_missing_or_negative_costs():
    _solver()
    from lumen.agent.openai_runner import Prices, run_model

    bare = {"choices": [{"message": {"role": "assistant", "content": "",
                                     "tool_calls": _reply(("move", {"advance_mm": 2}))
                                     ["choices"][0]["message"]["tool_calls"]}}]}
    # no usage at all: prices cannot be applied to nothing, so the attempt stops
    ep = run_model(_arch_task(), "m", _Model([bare]), budget_usd=1.0, env=_arch_env(),
                   prices=Prices(1.0, 1.0))
    assert ep["outcome"]["ended_by"] == "cost unknown"
    negative = _reply(("move", {"advance_mm": 2}), cost=-5.0)
    ep = run_model(_arch_task(), "m", _Model([negative]), budget_usd=1.0, env=_arch_env())
    assert ep["outcome"]["ended_by"] == "cost unknown"
    with pytest.raises(ValueError):
        Prices(-1.0, 2.0)


def test_the_runner_sends_the_briefing_once_and_usage_only_when_asked():
    _solver()
    from lumen.agent.openai_runner import run_model

    model = _Model([_reply(("finish", {"reached": False}))])
    run_model(_arch_task(), "m", model, budget_usd=1.0, env=_arch_env(), request_usage=False)
    sent = model.payloads[0]
    assert "usage" not in sent
    text = json.dumps(sent["messages"])
    assert text.count(json.dumps(BRIEFING)[1:40]) == 1


def test_tool_arguments_sent_as_an_object_are_accepted():
    _solver()
    from lumen.agent.openai_runner import run_model

    reply = _reply(("move", {"advance_mm": 4.0}))
    reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = {"advance_mm": 4.0}
    model = _Model([reply, _reply(("finish", {"reached": False}))])
    ep = run_model(_arch_task(), "m", model, budget_usd=1.0, env=_arch_env())
    assert ep["calls"][0]["args"] == {"advance_mm": 4.0} and "error" not in ep["calls"][0]


def test_an_unreadable_reply_is_not_retried(monkeypatch):
    import io

    from lumen.agent import openai_runner

    hits = []

    def fake_urlopen(req, timeout):
        hits.append(1)
        return io.BytesIO(b"<html>not json")

    monkeypatch.setattr(openai_runner.urllib.request, "urlopen", fake_urlopen)
    post = openai_runner.http_transport("https://example.invalid/v1", "k", retries=3)
    with pytest.raises(RuntimeError, match="unreadable"):
        post({})
    assert hits == [1]


def test_a_crash_inside_an_attempt_keeps_the_attempt_and_the_suite_going(tmp_path):
    _solver()
    from lumen.agent.openai_runner import run_suite

    class Exploding(_Model):
        def __call__(self, payload):
            if len(self.payloads) == 1:
                raise KeyError("boom")
            return super().__call__(payload)

    model = Exploding([_reply(("move", {"advance_mm": 2}))] * 2 +
                      [_reply(("finish", {"reached": False}))])
    eps = run_suite([_arch_task(), _arch_task()], "m", model, budget_usd=1.0, out_dir=tmp_path,
                    env=_arch_env())
    assert len(eps) == 2 and eps[0]["outcome"]["ended_by"] == "internal error"
    assert "KeyError" in eps[0]["usage"]["error"] and len(list(tmp_path.iterdir())) == 2


def test_an_http_error_reports_the_providers_reason_without_the_key(monkeypatch):
    import io
    import urllib.error

    from lumen.agent import openai_runner

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {},
                                     io.BytesIO(b'{"error": "insufficient credits for sk-xyz"}'))

    monkeypatch.setattr(openai_runner.urllib.request, "urlopen", fake_urlopen)
    post = openai_runner.http_transport("https://example.invalid/v1", "sk-xyz", retries=0)
    with pytest.raises(RuntimeError) as exc:
        post({})
    assert "402" in str(exc.value) and "insufficient credits" in str(exc.value)
    assert "sk-xyz" not in str(exc.value)


def test_the_suite_shares_one_cap(tmp_path):
    _solver()
    from lumen.agent.openai_runner import run_suite

    tasks = [_arch_task(), _arch_task()]
    model = _Model([_reply(("finish", {"reached": False}), cost=0.7)] * 3)
    eps = run_suite(tasks, "a/b", model, budget_usd=1.0, out_dir=tmp_path,
                    env=_arch_env())
    assert len(eps) == 2 and eps[1]["usage"]["budget_usd"] == pytest.approx(0.3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a__b--arch-carotid--1.json",
                                                      "a__b--arch-carotid--2.json"]


# -- MCP ------------------------------------------------------------------------------------

def _server(tmp_path):
    from lumen.agent.mcp import Server

    return Server(agent="client", out_dir=str(tmp_path),
                  session_factory=lambda t: Session(_arch_task(), agent="client",
                                                    env=_arch_env()))


def test_an_mcp_client_lists_tools_and_drives_the_wire(tmp_path):
    _solver()
    server = _server(tmp_path)
    init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                          "params": {"protocolVersion": "2025-06-18"}})
    assert init["result"]["capabilities"] == {"tools": {}}
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = [t["name"] for t in server.handle({"jsonrpc": "2.0", "id": 2,
                                               "method": "tools/list"})["result"]["tools"]]
    assert names == ["list_tasks", "start_task", "move", "set_view", "finish"]

    def call(name, args, i=[10]):
        i[0] += 1
        return server.handle({"jsonrpc": "2.0", "id": i[0], "method": "tools/call",
                              "params": {"name": name, "arguments": args}})["result"]

    assert call("move", {})["isError"]                       # no task yet
    assert call("start_task", {"task": "nope"})["isError"]
    started = call("start_task", {"task": "tof-right-mca"})
    assert [c["type"] for c in started["content"]] == ["text", "image"]
    moved = call("move", {"advance_mm": 4})
    assert not moved["isError"] and moved["content"][1]["mimeType"] == "image/png"
    assert call("move", {"advance_mm": "x"})["isError"]
    done = call("finish", {"reached": False})
    assert "Judged by the simulator: not reached" in done["content"][0]["text"]
    saved = json.loads((tmp_path / "client--arch-carotid--1.json").read_text())
    assert saved["outcome"]["ended_by"] == "gave up" and len(saved["actions"]) == 2
    err = server.handle({"jsonrpc": "2.0", "id": 99, "method": "resources/list"})
    assert err["error"]["code"] == -32601


def test_the_mcp_server_answers_with_a_protocol_version_it_speaks(tmp_path):
    server = _server(tmp_path)

    def init(version):
        return server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                              "params": {"protocolVersion": version}})["result"]["protocolVersion"]

    assert init("2025-03-26") == "2025-03-26"
    assert init("1999-01-01") == "2025-06-18"


def test_the_agent_cli_explains_bad_task_names_and_unreadable_episodes(tmp_path, capsys):
    from lumen.cli import agent_main

    with pytest.raises(SystemExit) as exc:
        agent_main(["run", "--model", "scripted", "--tasks", "tof-rihgt-ica", "--out",
                    str(tmp_path)])
    assert exc.value.code == 2 and "tof-rihgt-ica" in capsys.readouterr().err
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({"protocol": AGENT_PROTOCOL, "task": "no-such-task"}))
    with pytest.raises(SystemExit) as exc:
        agent_main(["verify", str(bad)])
    assert exc.value.code == 1 and "cannot be checked" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        agent_main(["run", "--model", "m", "--budget-usd", "nan", "--out", str(tmp_path)])


def test_the_mcp_stream_carries_only_protocol_messages(tmp_path, capsys):
    from lumen.agent.mcp import serve

    server = _server(tmp_path)
    lines = io.StringIO("\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
        "not json",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "list_tasks", "arguments": {}}}),
    ]) + "\n")
    out = io.StringIO()
    serve(server, stdin=lines, stdout=out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert replies[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert replies[1]["error"]["code"] == -32700
    assert "tof-right-mca" in replies[2]["result"]["content"][0]["text"]
    assert capsys.readouterr().out == ""


# -- the suite ------------------------------------------------------------------------------

def test_every_task_names_a_shipped_case_and_vessel():
    from lumen import cases
    from lumen.agent.suite import SUITE, TIERS

    assert len({t.name for t in SUITE}) == len(SUITE)
    assert {t.tier for t in SUITE} == set(TIERS)
    for t in SUITE:
        _, names = cases.load(t.case)
        assert t.target in names["vessels"], (t.name, t.target)


def _tapered_end(end_radius, span_mm, flat_mm=0.0):
    """A 40 mm straight vessel 0.6 mm in radius that narrows linearly to ``end_radius`` over
    ``span_mm`` and then runs on at that radius for its last ``flat_mm``."""
    from lumen.assets import procedural
    from lumen.core.lumen_field import LumenField

    asset = procedural.straight_tube(40.0, 0.6, n=161)
    s = np.linspace(0.0, 40.0, 161)
    start = 40.0 - flat_mm - span_mm
    R = np.clip(0.6 + (end_radius - 0.6) * (s - start) / span_mm, end_radius, 0.6)
    lf = LumenField(s, np.array([0.0]), R[:, None])
    pts = np.stack([np.zeros_like(s), np.zeros_like(s), s], axis=1)
    asset.edges = [procedural._edge_from_polyline("e0", "n0", "n1", pts, lf)]
    return asset


def test_the_narrowest_lumen_is_the_one_the_wall_holds():
    _solver()
    from lumen.envs.tree_nav import TreeNavEnv

    # a narrowing that runs on into the route's end does not close there, so it is not a scan
    # cap: the wall holds it as it is, and it is reported inside the last 2 mm
    env = TreeNavEnv(_tapered_end(0.12, 10.0, flat_mm=1.5), target_node="n1", device="cpu",
                     device_radius_mm=0.2)
    radius, at = env.narrowest_lumen()
    assert radius == pytest.approx(0.12, abs=0.005) and at > env.L - 2.0
    # a vessel that closes sharply at its free end is a scan cap, held open by the wall
    env = TreeNavEnv(_tapered_end(0.05, 0.8), target_node="n1", device="cpu",
                     device_radius_mm=0.2)
    radius, _ = env.narrowest_lumen()
    assert radius > 0.5


def test_every_task_can_be_reached_without_going_through_the_wall():
    # a route narrower than the wire anywhere (on scans, signal lost in a small artery) can
    # only be "reached" through the wall, which no agent should be asked to do
    _solver()
    from lumen import cases
    from lumen.agent.suite import SUITE

    for t in SUITE:
        env = cases.make_env(t.case, t.target, device="cpu")
        radius, at = env.narrowest_lumen()
        assert radius >= env.device_radius_mm, (t.name, radius, at)
    # the check finds a real one: the TOF scan's left MCA thins to about 0.11 mm at 217 mm
    env = cases.make_env("head-tof-mra", "left middle cerebral artery", device="cpu")
    radius, at = env.narrowest_lumen()
    assert radius < env.device_radius_mm and 210.0 < at < 225.0


def test_the_board_ranks_safe_reach_then_progress_then_cost(tmp_path):
    from lumen.agent import suite

    def ep(agent, task, reached, progress, cost=0.0, claimed=None):
        return {"protocol": AGENT_PROTOCOL, "agent": agent, "task": task,
                "outcome": {"reached": reached, "safe": reached, "progress": progress,
                            "calls": 3, "claimed": claimed,
                            "false_claim": bool(claimed) and not reached},
                "usage": {"cost_usd": cost}}

    eps = [ep("a", "neck-left-ica", True, 1.0, 2.0), ep("a", "tof-right-mca", False, 0.4, 2.0),
           ep("b", "neck-left-ica", True, 1.0, 1.0, claimed=True),
           ep("b", "tof-right-mca", False, 0.2, 1.0, claimed=True),
           ep("c", "neck-left-cca", False, 0.9)]
    for i, e in enumerate(eps):
        (tmp_path / f"{i}.json").write_text(json.dumps(e))
    (tmp_path / "junk.json").write_text("{")
    (tmp_path / "bad.json").write_text(json.dumps({"protocol": AGENT_PROTOCOL, "agent": "z",
                                                   "task": "x", "outcome": None}))
    rows = suite.score(suite.load_episodes(tmp_path))
    assert [r["agent"] for r in rows] == ["a", "b", "c"]
    assert rows[1]["false_claim_rate"] == 0.5 and rows[0]["false_claim_rate"] is None
    assert rows[0]["by_tier"]["hard"] == [1, 1] and rows[0]["by_tier"]["open"] == [0, 1]
    table = suite.board(rows)
    assert "| a | 1/2 | 1/2 | 0.70 | - | - | 1/1 | 0/1 | - | 4.00 |" in table
