"""The two-device reference runs through the ordinary environment guards."""
from types import SimpleNamespace

import numpy as np
import pytest


def test_close_support_uses_the_live_wire_lead():
    from lumen.experiments.paired_routes import Operator

    wire = np.array([[0., 0., 9.]])
    sim = SimpleNamespace(body_positions=lambda: wire,
                          catheter_positions=lambda: np.array([[0., 0., 1.], [0., 0., 3.]]))
    drive = Operator(SimpleNamespace(sim=sim), "close")
    drive.reset()
    assert drive({}) == [.5, 0., 0., 0.]
    assert drive({}) == [0., 0., .5, 0.]
    assert drive({}) == [0., 0., .5, 0.]
    wire[0, 2] = 5.
    assert drive({}) == [.5, 0., 0., 0.]


@pytest.mark.parametrize("technique,order", [("alternate", "wcwc"), ("probe", "wwcc")])
def test_longer_strokes(technique, order):
    from lumen.experiments.paired_routes import Operator

    drive = Operator(None, technique)
    for hand in order:
        assert drive({}) == ([1., 0., 0., 0.] if hand == "w" else [0., 0., 1., 0.])
    drive.reset()
    assert drive({}) == [1., 0., 0., 0.]


def test_follow_holds_the_wire_after_entry():
    from lumen.experiments.paired_routes import Operator

    wire = np.array([[0., 0., 10.]])
    sim = SimpleNamespace(body_positions=lambda: wire,
                          catheter_positions=lambda: np.array([[0., 0., 1.], [0., 0., 3.]]))
    env = SimpleNamespace(sim=sim, _tip_s=10., _branch_mm=[6.], tree=SimpleNamespace(blend_len=4.))
    drive = Operator(env, "follow")
    assert drive({}) == [1., 0., 0., 0.]
    assert drive({}) == [0., 0., 1., 0.]
    env._tip_s += .1
    assert drive({}) == [0., 0., .5, 0.]
    wire[0, 2] = 5.
    assert drive({}) == [1., 0., 0., 0.]
    drive.hold = True
    assert drive({}) == [0.] * 4


def test_narrow_vessel_stops_before_first_action():
    from lumen.experiments.paired_routes import _run

    env = SimpleNamespace(narrowest_lumen=lambda: (.27, 11.),
                          _pair=SimpleNamespace(profile=SimpleNamespace(outer_radius_mm=.28)))
    with pytest.raises(ValueError, match="0.27 mm at 11.*0.28 mm"):
        _run(env, "arch", "close")


@pytest.mark.parametrize("route,edge,status", [("arch", "left_subclavian", "reached"),
                                               ("neck", "e37", "parked"),
                                               ("left-m1", "e23", "parked")])
def test_pair_enters_branch(route, edge, status, tmp_path):
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.experiments.paired_routes import attempt
    from lumen.viewer import record

    replay = attempt(route)
    report = replay["access"]
    assert report["status"] == status
    assert report["wire_edge"] == report["catheter_edge"] == edge
    assert report["minimum_radius_mm"] >= replay["catheter_radius_mm"]
    assert not replay["outcome"].get("diverged")
    assert not any(f["unsafe"] for f in replay["frames"])
    assert report["peak_advance_n"] > 0
    assert 0 < report["bore_offset_mm"] <= report["clearance_mm"]
    if route == "left-m1":
        assert report["clearance_mm"] == pytest.approx(.032)
        assert report["start"] == "j9"
        assert report["start_wire_edge"] == report["start_catheter_edge"] == "e20"
        assert report["trial_offset_mm"] > report["clearance_mm"]
        assert report["technique"] == "follow"
        # Five short strokes, then resume the alternating schedule.
        assert [f["action"][2] for f in replay["frames"][-7:-1]] == [.5] * 5 + [1.]
        assert report["start_wire_mm"] < report["branch_mm"]
        assert report["start_catheter_mm"] < report["start_wire_mm"]
        assert report["branch_mm"] + report["blend_mm"] < report["catheter_mm"] < report["wire_mm"]
        assert replay["frames"][-1]["dt_s"] == pytest.approx(.05)
    for rod in ("wire", "catheter"):
        assert report[rod + "_overlap_mm"] == 0.
        assert round(report[rod + "_wall_n"], 5) == max(
            frame[rod]["wall_n"] for frame in replay["frames"])
    if status == "parked":
        assert replay["frames"][-1]["action"] == [0.] * 4
        assert replay["frames"][-2]["action"][2] > 0
    else:
        assert replay["outcome"]["reached"]
    assert record.load(record.save(replay, tmp_path / "run.json")) == replay


def test_bore_stop_does_not_count_as_a_reach():
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.experiments.paired_routes import attempt

    replay = attempt("m1")
    assert not replay["outcome"].get("diverged")
    assert not replay["outcome"]["reached"]
    assert replay["access"]["status"] == "bore stop"
    assert replay["access"]["shared_mm"] < 2.
    assert replay["frames"][-1]["unsafe"]
    pushes = [f["wire"]["advance_force_n"] for f in replay["frames"] if f["action"][0] > 0]
    assert len(pushes) > 1
    assert replay["access"]["peak_advance_n"] == max(pushes)


def test_existing_output_refused_before_running(tmp_path, monkeypatch):
    from lumen.experiments import paired_routes

    path = tmp_path / "existing.json"
    path.write_text("preserve")
    monkeypatch.setattr("sys.argv", ["paired_routes", "arch", "--out", str(path)])
    monkeypatch.setattr(paired_routes, "attempt", lambda *_: pytest.fail("already exists"))
    with pytest.raises(SystemExit, match="2"):
        paired_routes.main()
    assert path.read_text() == "preserve"


@pytest.mark.parametrize("close_first", [False, True])
def test_partial_file_does_not_block_retry(tmp_path, monkeypatch, close_first):
    from pathlib import Path

    from lumen.experiments import paired_routes

    path = tmp_path / "retry.json"
    monkeypatch.setattr("sys.argv", ["paired_routes", "arch", "--out", str(path)])
    monkeypatch.setattr(paired_routes, "attempt", lambda *_: {"access": {}, "outcome": {}})
    original = Path.open
    handles = []

    def limited(self, mode):
        stream = original(self, mode)
        handles.append(stream)
        write = stream.write

        def partial(data):
            write(data[:3])
            raise OSError("quota")

        stream.write = partial
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", limited)
        if close_first:
            real = paired_routes.os

            def same(a, b):
                assert not handles[-1].closed
                return real.path.samestat(a, b)

            patch.setattr(paired_routes, "os", SimpleNamespace(
                name="nt", fstat=real.fstat, path=SimpleNamespace(samestat=same)))
        with pytest.raises(SystemExit, match="2"):
            paired_routes.main()
    assert not path.exists()
    paired_routes.main()
    assert path.read_text() == '{"access":{},"outcome":{}}'
