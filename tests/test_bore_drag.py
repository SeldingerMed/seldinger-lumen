"""Axial wire drag. All solver inputs here are test parameters."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("newton")

from lumen.newton.tube_barrier_kernel import accumulate_coaxial_coupling


@pytest.mark.parametrize("z", [[1., 3.], [-1., 1.], [3., 5.], [0., 4.]])
@pytest.mark.parametrize("wire, cath, mu", [(.05, 0., .1), (0., .05, .1), (.03125, .03125, .1), (.05, 0., 0.)])
@pytest.mark.parametrize("rotate", [False, True])
def test_axial_reaction(z, wire, cath, mu, rotate):
    q = np.zeros((4, 7), np.float32)
    q[:, 6] = 1.
    q[:, 2] = [*z, 0., 4.]
    q[:2, 0] = .25
    prev = q.copy()
    prev[:, 2] -= [wire, wire, cath, cath]
    if rotate:  # common 90 degree turn plus translation, exactly representable
        prev[:, [0, 2]] = prev[:, [2, 0]] * [-1, 1] + [2., 1.]
    with wp.ScopedDevice("cpu"):
        forces = wp.zeros(4, dtype=wp.vec3)
        drag = wp.zeros(1, dtype=float)
        wp.launch(accumulate_coaxial_coupling, dim=2, inputs=[
            wp.array([0, 1], dtype=wp.int32), wp.array([1, 1, 0, 0], dtype=wp.int32),
            wp.array(q, dtype=wp.transform), wp.array([2, 3], dtype=wp.int32),
            2, 2, 4, .3, 100., .1, 1, wp.array(prev, dtype=wp.transform), mu, .0025,
        ], outputs=[forces, wp.zeros(4, dtype=wp.mat33), drag, wp.zeros(4, dtype=wp.vec3)])
    f = forces.numpy()
    np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-5)
    assert f[:2, 0].sum() < -4.
    expected = -f[:2, 0] * mu * np.sign(wire - cath)
    np.testing.assert_allclose(-f[:2, 2], expected, atol=1e-5)
    assert drag.numpy()[0] == pytest.approx(expected.sum(), abs=1e-5)
    np.testing.assert_allclose(np.cross(q[:, :3], f).sum(axis=0), 0, atol=1e-5)


@pytest.mark.parametrize("bad", [-.01, np.inf, np.nan, 1e50])
def test_bore_friction_validation(bad):
    from lumen.catheter import Catheter
    from lumen.newton.sim import NewtonGuidewireSim

    with pytest.raises(ValueError, match="bore_friction"):
        Catheter(bore_friction=bad)
    with pytest.raises(ValueError, match="bore_friction"):
        NewtonGuidewireSim(np.zeros((2, 3)), 2., np.zeros((2, 3)), bore_friction=bad)


def _curve(profile="straight", **kw):
    from lumen import cases
    return cases.make_env("head-neck-cta", "right anterior cerebral artery", wire="micro",
                          device="cpu", catheter=profile, **kw)


def test_advance_force():
    from lumen.assets.procedural import straight_tube
    from lumen.catheter import Catheter
    from lumen.envs.tree_nav import TreeNavEnv

    straight = TreeNavEnv(straight_tube(), catheter="straight", tip_deg=0., device="cpu")
    for env, loaded in [(straight, False), (_curve(Catheter(bore_friction=0.)), False), (_curve(), True)]:
        pos = env.sim.body_positions().copy()
        c = env.sim.catheter_positions()
        info = env.step([.5, 0, 0, 0])[-1]
        assert not info["unsafe"] and not info.get("diverged")
        assert np.linalg.norm(env.sim.body_positions()[0] - pos[0]) > .9
        force = info["wire"]["advance_force_n"]
        if loaded:
            links = np.diff(c, axis=0)
            directions = links / np.linalg.norm(links, axis=1)[:, None]
            assert (directions @ directions.T).min() < .95
            assert np.isfinite(force) and force > 0
        else:
            assert abs(force) < 1e-6


def test_recorded_force(tmp_path):
    from lumen.viewer.record import load, record, save

    env = _curve()
    actions = [[.5, 0., 0., 0.], [-.25, 0., .125, 0.]]
    infos = [env.step(a)[-1] for a in actions]
    forces = [i["wire"]["advance_force_n"] for i in infos]
    assert forces[0] > 0 > forces[1]
    commands = iter(actions)
    run = record(env, policy=lambda _: next(commands), steps=len(actions))
    frames = load(save(run, tmp_path / "paired.json"))["frames"]
    assert [f["wire"]["advance_force_n"] for f in frames] == pytest.approx([0., *forces])
    assert [f["action"] for f in frames] == [[0.] * 4, *actions]
    assert frames[1]["dt_s"] == pytest.approx(.05)
    assert frames[1]["wire"]["wall_n"] == round(infos[0]["wire"]["wall_force_n"], 5)
    assert frames[1]["wall_n"] == round(infos[0]["wall_force_n"], 5)
    assert run["outcome"]["peak_wall_force_n"] == max(f["wall_n"] for f in frames)
    # A bore stop can end the reverse action partway through. Store the
    # actual duration and status, not a full step or a zero drag reading.
    assert frames[2]["dt_s"] == infos[1]["dt_s"]
    assert [f["unsafe"] for f in frames[1:]] == [i["unsafe"] for i in infos]
    assert run["bore_friction"] == env._pair.profile.bore_friction
    frames[1]["wire"]["advance_force_n"] = float("nan")
    import json
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({**run, "frames": frames}))
    with pytest.raises(ValueError, match="advance_force_n"):
        load(path)
    with pytest.raises(ValueError, match="four controls"):
        record(env, steps=1)


def test_slip_under_drag(monkeypatch):
    from lumen.wire_data import GRIP_STRAIN, device_force_n, hand_push_limit_n

    env = _curve()
    step = env.sim.step
    trace = []

    def measure(**kw):
        before = env._hand_strain()
        step(**kw)
        trace.append((before, kw["insertion"], env.sim.solver.bore_drag()[0], env._hand_strain()))

    monkeypatch.setattr(env.sim, "step", measure)
    for grip in [GRIP_STRAIN, .001]:  # provoke real slip with a lighter test grip
        env.reset()
        assert not env.sim.solver.bore_drag().any()
        env.grip_strain = grip
        trace.clear()
        info = env.step([.5, 0, 0, 0])[-1]
        assert not info["unsafe"] and not info.get("diverged")
        before, push, drag, after = np.asarray(trace).T
        assert info["wire"]["advance_force_n"] == pytest.approx(device_force_n(drag.mean()))
        assert drag.mean() > 0
        if grip == GRIP_STRAIN:
            assert push.sum() == pytest.approx(1.)
            assert 0 < -after.min() / GRIP_STRAIN * hand_push_limit_n() < hand_push_limit_n()
        else:
            assert (before < -grip).any() and 0 < push.sum() < 1.
            assert (push[before < -grip] == 0).all()


def test_batched_drag_is_local():
    from lumen.newton.sim import NewtonGuidewireSim
    from test_newton_coaxial import _rod, _vessel

    sim = NewtonGuidewireSim(_vessel(), 2., _rod(9, 2., x=.25), radius=.2,
                             catheter_points=_rod(12, 0., x=0.), catheter_inner_radius=.5,
                             n_envs=2, bore_friction=.1, vbd_iterations=10, device="cpu")
    sim.step(dt=.0025, substeps=1, insertion=np.array([.05, -.05]))
    advance, pull = sim.solver.bore_drag()
    assert advance > 0 > pull


def test_failed_step_preserves_drag_without_nonfinite_pose(monkeypatch, tmp_path):
    from lumen.viewer.record import load, record, save

    env = _curve()
    step = env.sim.step

    def fail_after_contact(**kw):
        step(**kw)
        if kw.get("insertion", 0) > 0:
            poses = env.sim.state_0.body_q.numpy()
            poses[env.sim.bodies[-1], 0] = np.nan
            env.sim.state_0.body_q.assign(poses)

    monkeypatch.setattr(env.sim, "step", fail_after_contact)
    run = record(env, policy=lambda _: [.5, 0., 0., 0.], steps=1)
    assert len(run["frames"]) == 1 and run["outcome"]["diverged"]
    failed = run["outcome"]["failed_step"]
    assert failed["dt_s"] > 0 and failed["advance_force_n"] != 0
    assert run["dt_s"] == failed["dt_s"]
    path = tmp_path / "failure.json"
    assert load(save(run, path))["outcome"] == run["outcome"]
    failed["advance_force_n"] = True
    with pytest.raises(ValueError, match="advance_force_n"):
        load(save(run, path))


def test_invalid_reading_counts_elapsed_solve(monkeypatch):
    env = _curve()
    monkeypatch.setattr(env.sim.solver, "bore_drag", lambda: [np.nan])
    info = env.step([.5, 0., 0., 0.])[-1]
    assert info["diverged"] and info["unsafe"] and info["dt_s"] > 0
    assert info["wire"]["advance_force_n"] == 0
