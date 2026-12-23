"""Draw a fresh set of device parameters without changing ordinary navigation."""
import pytest

from lumen import wire_data


def test_ranges_follow_sheet_and_keep_friction_dimensionless(monkeypatch):
    from lumen.wire_data import parameter_ranges

    assert parameter_ranges("0.035") == {
        "wall_friction": (.02, .04), "wire_scale": (2 / 6, 15 / 6),
    }
    pair = parameter_ranges("micro", paired=True)
    load = wire_data.tip_buckling_load_n(wire_data.flexural_rigidity_nmm2(50.))
    assert pair["wire_scale"] == pytest.approx((.0065 / load, .014 / load))
    assert pair["catheter_scale"] == pytest.approx((8 / 27, 35 / 27))
    assert pair["bore_friction"] == (.003, .1)
    monkeypatch.setitem(wire_data.PUBLISHED["wall_friction"], "micro", [("test", (.021, .03), "ref")])
    assert parameter_ranges("micro")["wall_friction"] == (.021, .03)


def scan(**kwargs):
    pytest.importorskip("newton")
    from lumen import cases

    return cases.make_env("head-neck-cta", "right anterior cerebral artery", device="cpu", **kwargs)


@pytest.mark.parametrize("paired", [False, True])
def test_seeded_solver_and_motion(paired):
    import numpy as np

    env = scan(draw_physics=True, catheter="straight" if paired else None)
    bounds = wire_data.parameter_ranges(env.wire, paired=paired)
    baseline = env.bend_stiffness

    def probe(seed):
        obs, info = env.reset(seed=seed)
        draw = info["physics"]
        assert draw.keys() == bounds.keys()
        assert all(low <= draw[k] <= high for k, (low, high) in bounds.items())
        solver, m = env.sim.solver, env.sim.model
        assert solver._tree_mu_along == solver._tree_mu_across == draw["wall_friction"]
        ke = m.joint_target_ke.numpy()[m.joint_qd_start.numpy()[:m.joint_count] + 1]
        assert ke[0] == pytest.approx(baseline * draw["wire_scale"] * 2.35)
        assert ke[env.wire_nodes - 3] == pytest.approx(baseline * draw["wire_scale"])
        if paired:
            from lumen.catheter import STRAIGHT
            assert solver._bore_mu == draw["bore_friction"]
            assert ke[-1] == pytest.approx(STRAIGHT.bend_stiffness * draw["catheter_scale"])
        step = env.step([.25, .1] + ([0., 0.] if paired else []))
        assert step[-1]["physics"] == draw == env._diverged()[-1]["physics"]
        assert not step[-1].get("diverged")
        step[-1]["physics"].clear()
        assert env.physics == draw
        return draw, np.concatenate((obs, step[0], env.sim.body_positions().ravel())).tobytes()

    first = probe(42)
    other = probe(43)
    assert first[0] != other[0] and first[1] != other[1]
    assert probe(42) == first
    assert env.reset()[1]["physics"] != first[0]


@pytest.mark.parametrize("bad", [None, {}, 1, {"unknown": (0, 1)}, {"wire_scale": (1, True)},
                                 {"bore_friction": (.02, .04)}, {"wire_scale": "12"},
                                 {"wall_friction": (.03,)}, {"wall_friction": (.04, .02)},
                                 {"wall_friction": (.01, .04)}, {"wall_friction": (.02, .041)},
                                 {"wire_scale": (1., float("nan"))}, {"wire_scale": (1., 10**400)}])
def test_reject_bad_ranges(bad):
    with pytest.raises(ValueError, match="draw_physics"):
        scan(draw_physics=bad)


def test_single_factor_and_seed_contract():
    limits = {"wire_scale": [1.25, 1.25]}
    env = scan(draw_physics=limits, physics_seed=9)
    assert env.physics == {"wire_scale": 1.25}
    assert env.physics_seed == 9
    limits["wire_scale"][0] = -1
    for seed in (True, -1, 1.5, "2"):
        with pytest.raises(ValueError, match="seed"):
            env.reset(seed=seed)
    assert env.reset(seed=10)[1]["physics"] == {"wire_scale": 1.25}
    assert env.sim.solver._tree_mu_along == env.wall_friction


@pytest.mark.parametrize("catheter", [None, "straight"])
def test_saved_draw_replays_exact_controls(tmp_path, catheter):
    from lumen.viewer import record

    env = scan(draw_physics=True, physics_seed=1, catheter=catheter)
    controls = [.2317654, -.12656] + ([.12, 0.] if catheter else [])
    run = record.record(env, policy=lambda info: controls, steps=2, seed=17)
    path = tmp_path / "episode.json"
    record.save(run, path)
    saved = record.load(path)
    assert saved["physics_seed"] == 17
    assert saved["physics"] == env.physics
    if catheter:
        assert saved["bore_friction"] == saved["physics"]["bore_friction"]
    assert record.verify_draw(env, saved)
    saved["frames"][-1]["nodes"][0][0] += 1
    with pytest.raises(ValueError, match="replay mismatch"):
        record.verify_draw(env, saved)
    saved["physics"]["wall_friction"] = .03
    record.save(saved, path)
    with pytest.raises(ValueError, match="physics"):
        record.load(path)


def test_sensitivity_counts_the_whole_episode():
    from lumen.experiments.parameter_sweep import summarize

    start = dict(max_pen=.31, wall_force_n=.12, success=False)
    end = dict(max_pen=.01, wall_force_n=.07, success=True)
    result = summarize([start, end])
    assert result["reached"] and not result["safe_reached"]
    assert result["peak_n"] == .12 and result["overlap_mm"] == .31
    assert summarize([dict(start, max_pen=.3), end])["safe_reached"]
    for failure in ("diverged", "bore_conflict"):
        assert not summarize([dict(end, **{failure: True})])["safe_reached"]
    with pytest.raises(ValueError, match="finite"):
        summarize([dict(start, wall_force_n=float("nan")), end])


def test_real_sensitivity_arm():
    pytest.importorskip("newton")
    from lumen.experiments.parameter_sweep import attempt

    row = attempt("head-neck-cta", "right anterior cerebral artery", True, "bore_friction", "low")
    assert row["draw"] == {"bore_friction": wire_data.BORE_PROXY[0]}
    assert row["steps"] > 0 and not row["diverged"]
    assert row["peak_n"] > 0


def test_paired_stall_preserves_the_last_peak(monkeypatch):
    from lumen.experiments import parameter_sweep as sweep

    class Stalled:
        max_steps, wire, physics = 400, "micro", None
        start_node, target_node, L = "a", "b", 80.
        steps = 0

        def step(self, action):
            self.steps += 1
            rod = {"tip_mm": 1.}
            return None, None, False, False, dict(wire=rod, catheter=rod, unsafe=False,
                                                  max_pen=.1, success=False, wall_force_n=self.steps)

    monkeypatch.setattr(sweep.cases, "make_env", lambda *a, **kw: Stalled())
    row = sweep.attempt("test", "target", True)
    assert row["stalled"] and row["steps"] == 11 and row["peak_n"] == 11
    assert not row["reached"]
