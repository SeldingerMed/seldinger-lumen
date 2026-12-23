"""Two independently driven rods on a vascular tree. All dimensions are test parameters."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("newton")

from lumen.newton.tube_barrier_kernel import accumulate_coaxial_coupling


@pytest.mark.parametrize("end", [0, 1])
@pytest.mark.parametrize("z", [[-1., 1.], [1., -1.], [-1., 0., 1.]])
def test_opening_reaction(end, z):
    # Outside node at x=.8, inside node on axis, offset .4 at the plane.
    # One contact even with an explicit middle node. All forces are transverse.
    n = len(z)
    pose = np.zeros((n + 2, 7), np.float32)
    pose[:, 6] = 1
    pose[:n, 2] = np.asarray(z) + 4 * end
    pose[:n, 0] = .4 + (2 * end - 1) * .4 * np.asarray(z)
    pose[-1, 2] = 4
    with wp.ScopedDevice("cpu"):
        forces = wp.zeros(n + 2, dtype=wp.vec3)
        wp.launch(accumulate_coaxial_coupling, dim=n, inputs=[
            wp.array(np.arange(n), dtype=wp.int32),
            wp.array([1] * n + [0, 0], dtype=wp.int32), wp.array(pose, dtype=wp.transform),
            wp.array([n, n + 1], dtype=wp.int32), 2, 2, n + 2, .3, 100., .1, 1,
            wp.array(pose, dtype=wp.transform), 0., .0025,
        ], outputs=[forces, wp.zeros(n + 2, dtype=wp.mat33), wp.zeros(1, dtype=float), wp.zeros(n + 2, dtype=wp.vec3)])
    f = forces.numpy()
    np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(f[:, 1:], 0, atol=1e-6)
    assert f[n + end, 0] == pytest.approx(20.)
    np.testing.assert_allclose(f[:n, 0], [-10., -10.] if n == 2 else [0., -20., 0.], atol=1e-5)


@pytest.mark.parametrize("wire, cath", [(1.7, 0.), (0., 1.25), (1.7, 1.25)])
def test_wall_cells_split_by_rod(wire, cath):
    from lumen.assets.procedural import straight_tube
    from lumen.core.tree import VascularTree
    from lumen.newton.sim import NewtonGuidewireSim

    # Coincident wall cells, same model clearance .1 mm, .2 mm inside the band.
    # Disable bore contact here so all nodes stay at the prescribed offset
    # for the first (only) VBD iteration of this load measurement.
    axis = np.array([[0., 0., 0.], [0., 0., 80.]])
    points = np.array([[0., 0., z] for z in range(10, 22, 2)])
    sim = NewtonGuidewireSim(axis, 2., points + [wire, 0., 0.],
                             tree=VascularTree(straight_tube(80.)), device="cpu",
                             catheter_points=points + [cath, 0., 0.],
                             couple_coaxial=False, vbd_iterations=1)
    sim.solver.split_tree_loads(sim.bodies, sim.cath_bodies)
    sim.step(dt=.0025, substeps=1)
    grids = sim.solver.rod_loads()
    np.testing.assert_allclose(grids.sum(axis=0), sim.wall_load_grid(), rtol=1e-6)
    np.testing.assert_allclose(grids.sum(axis=1), np.array([wire > 0, cath > 0]) * 2000., rtol=1e-5)


def _straight(**kwargs):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv
    return TreeNavEnv(straight_tube(), catheter="straight", device="cpu", wire_nodes=10,
                      tip_deg=0., settle_steps=0, **kwargs)


def test_independent_controls_reset_and_guide_stop():
    env = _straight()
    if hasattr(env, "action_space"):
        assert env.action_space.shape == (4,)
    sim = env.sim
    initial = sim.state_0.body_q.numpy().copy()
    for bad in ([0, 0], [0, 0, 0, np.nan], [0, 2, 0, 0], [[0, 0], [0, 0]]):
        with pytest.raises(ValueError, match="four finite"):
            env.step(bad)
    for turn, moving, held in [([0, .3, 0, 0], sim.bases, sim.cath_bases),
                               ([0, 0, 0, -.3], sim.cath_bases, sim.bases)]:
        env.reset()
        info = env.step(turn)[-1]
        q = sim.state_0.body_q.numpy()
        np.testing.assert_array_equal(q[held], initial[held])
        assert np.linalg.norm(q[moving, 3:] - initial[moving, 3:]) > .1
        assert info["wire"]["hub_turn"] == pytest.approx(turn[1])
        assert info["catheter"]["hub_turn"] == pytest.approx(turn[3])
    env.reset()
    np.testing.assert_array_equal(sim.state_0.body_q.numpy(), initial)
    for _ in range(4):
        info = env.step([0, 0, 1, 0])[-1]
        assert not info.get("diverged") and not info["unsafe"]
        assert sim.catheter_positions()[-1, 2] < sim.body_positions()[-1, 2]
    assert sim.catheter_positions()[-1, 2] > initial[sim.cath_bodies[-1], 2] + 1.
    assert abs(sim.body_positions()[-1, 2] - initial[sim.bodies[-1], 2]) < .1


def test_bad_pair_before_solver_construction():
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv
    assert TreeNavEnv(straight_tube(), device="cpu", feed_stop_pen_mm=None).feed_stop_pen_mm is None
    with pytest.raises(ValueError, match="finite non-negative feed_stop_pen_mm"):
        _straight(feed_stop_pen_mm=None)
    with pytest.raises(NotImplementedError, match="batched"):
        _straight(n_envs=2)
    with pytest.raises(ValueError, match="inner radius"):
        _straight(device_radius_mm=.5)
    with pytest.raises(ValueError, match="at least"):
        TreeNavEnv(straight_tube(length=10.), catheter="straight")


def test_coupling_owns_one_ordered_wire_index():
    sim = _straight().sim
    assert sim._guidewire_body_ids is sim.solver._coax_gw_ids
    np.testing.assert_array_equal(sim._guidewire_body_ids.numpy(), sim.bodies)
    # Callers cannot supply device ids that differ from the host mask.
    with pytest.raises(TypeError, match="wire_ids_device"):
        sim.solver.set_coaxial_coupling(sim.bodies, sim.cath_bodies, .5, wire_ids_device=sim.body_ids)


def test_rails_do_not_steer_the_other_hand():
    sim = _straight().sim
    origin = sim.body_positions()[0]
    c0 = sim.catheter_positions()[0]
    sim.solver.set_actuation_rail([origin, origin + [1., 0., 0.]])
    sim.solver.set_actuation_rail([c0, c0 + [0., 1., 0.]], catheter=True)
    sim.step(dt=.0025, substeps=1, insertion=.1, insertion_cath=.1)
    np.testing.assert_allclose(sim.body_positions()[0] - origin, [.1, 0., 0.], atol=1e-6)
    np.testing.assert_allclose(sim.catheter_positions()[0] - c0, [0., .1, 0.], atol=1e-6)


def test_neck_arch_follow():
    from lumen import cases
    from test_tree_coaxial_real import _offsets

    env = cases.make_env("head-neck-cta", "left common carotid artery", device="cpu",
                         guide_radius_mm=None, wire="micro", catheter="straight")
    sim = env.sim
    initial = sim.state_0.body_q.numpy().copy()
    start = sim.catheter_positions()[-1]
    wire, cath = [], []
    for action in [[.5, 0, 0, 0]] * 4 + [[0, 0, .5, 0]] * 4:
        info = env.step(action)[-1]
        assert not info.get("diverged") and not info["unsafe"], info
        for key in ("wire", "catheter"):
            assert 0 <= info[key]["max_pen"] <= .3
        w = sim.body_positions().astype(float)
        c = sim.catheter_positions().astype(float)
        assert max(_offsets(w, c)) <= .3
        wire.append(w[-1])
        cath.append(c[-1])
    assert np.linalg.norm(wire[3] - wire[0]) > 1.
    assert np.linalg.norm(cath[-1] - cath[3]) > 2.
    assert np.linalg.norm(cath[3] - start) < .5
    assert np.max(np.linalg.norm(np.array(wire[4:]) - wire[3], axis=1)) < .5
    # The catheter turns on this scan, not just a straight slide.
    links = np.diff(sim.catheter_positions(), axis=0)
    directions = links / np.linalg.norm(links, axis=1)[:, None]
    assert (directions @ directions.T).min() < np.cos(np.deg2rad(15.))
    env.reset()
    np.testing.assert_array_equal(sim.state_0.body_q.numpy(), initial)


def test_pull_back_inside_and_reemerge():
    env = _straight()
    sim = env.sim
    for action, count, expected in [([0, 0, .5, 0], 5, 1), ([-.5, 0, 0, 0], 4, -1),
                                    ([.5, 0, 0, 0], 4, 1)]:
        for _ in range(count):
            info = env.step(action)[-1]
            assert not info["unsafe"] and not info.get("diverged")
        diff = sim.body_positions()[-1] - sim.catheter_positions()[-1]
        assert expected * diff[2] > 1.
        assert np.linalg.norm(diff[:2]) <= .3
    before = sim.catheter_positions()[-1, 2]
    for _ in range(2):
        assert not env.step([0, 0, -.5, 0])[-1]["unsafe"]
    assert sim.catheter_positions()[-1, 2] < before - 1.


@pytest.mark.parametrize("i", [0, 1])
def test_slip_and_feed_stop_are_independent(monkeypatch, i):
    env = _straight()
    sim = env.sim
    monkeypatch.setattr(env, "_hand_strain", lambda *, catheter: -.1 if catheter == bool(i) else 0.)
    start = sim.state_0.body_q.numpy().copy()
    env.step([.2, 0, .2, 0])
    q = sim.state_0.body_q.numpy()
    assert q[env._pair.ids[i][0], 2] == start[env._pair.ids[i][0], 2]
    assert q[env._pair.ids[1-i][0], 2] > start[env._pair.ids[1-i][0], 2]
    env.reset()
    monkeypatch.setattr(env, "_contain", lambda *, catheter=False: .25 if catheter == bool(i) else 0.)
    info = env.step([.2, .2, .2, .2])[-1]
    assert info[("wire", "catheter")[i]]["hub_turn"] == 0.
    assert info[("wire", "catheter")[1-i]]["hub_turn"] == pytest.approx(.2)


def test_wire_support_stop():
    env = _straight()
    sim = env.sim
    env._route_s = lambda *a, **kw: env._support_gap
    start = sim.body_positions()[0]
    env.step([.5, 0, 0, 0])
    np.testing.assert_array_equal(sim.body_positions()[0], start)


@pytest.mark.parametrize("i", [0, 1])
def test_breach_preserved_if_corrected_or_unresolvable(i):
    env = _straight(terminate_on_unsafe=True)
    sim = env.sim
    pose = sim.state_0.body_q.numpy()
    radius = (sim.device_radius, sim.catheter_radius)[i]
    pose[env._pair.ids[i][-1], 0] = 2. - radius + .5
    sim.state_0.body_q.assign(pose)
    _, _, terminated, _, info = env.step([0, 0, 0, 0])
    assert terminated and info["unsafe"] and not info["safe_success"]
    assert info[("wire", "catheter")[i]]["max_pen"] >= .499
    assert sim.state_0.body_q.numpy()[env._pair.ids[i][-1], 0] <= 2. - radius + .001


def test_per_rod_wall_force_is_peak_cell_newtons():
    from lumen.wire_data import device_force_n
    env = _straight(vbd_iterations=1)
    sim = env.sim
    pose = sim.state_0.body_q.numpy()
    pose[sim.bodies[-1], 0] = 1.75  # just inside the vessel wall
    sim.state_0.body_q.assign(pose)
    info = env.step([0, 0, 0, 0])[-1]
    assert info["wire"]["wall_force_n"] == pytest.approx(device_force_n(info["wall_load_max"]))
    assert info["wire"]["wall_force_n"] > 0
    assert info["catheter"]["wall_force_n"] == 0


def test_automatic_guide_leaves_room_for_pair():
    from test_real_bends import _chain_asset
    from lumen.envs.tree_nav import TreeNavEnv
    asset = _chain_asset(6., 3., 1.5, last_mm=12.)
    env = TreeNavEnv(asset, "n3", guide_radius_mm="auto", catheter="straight", device="cpu")
    assert env.start_node == "n1"


def test_both_factories_refuse_batched_navigation():
    from lumen import cases
    from lumen.scan import pipeline
    for make, source in ((cases.make_env, "head-neck-cta"),
                         (pipeline.make_env, cases.case_folder("head-neck-cta"))):
        with pytest.raises(NotImplementedError, match="batched"):
            make(source, "left common carotid artery", catheter="straight", n_envs=2)


def test_stopped_pull_does_not_consume_hand_history(monkeypatch):
    env = _straight()
    env.step([.1, 0, .1, 0])
    drive = env._pair
    path = np.array(drive.paths[1])
    monkeypatch.setattr(drive, "_span", lambda sim: drive.spacing)
    env.step([0, 0, -.5, 0])
    np.testing.assert_array_equal(drive.paths[1], path)


def test_failure_keeps_earlier_force_and_reset_clears_it(monkeypatch):
    env = _straight(vbd_iterations=1)
    sim = env.sim
    pose = sim.state_0.body_q.numpy()
    pose[sim.bodies[-1], 0] = 1.75
    sim.state_0.body_q.assign(pose)
    advance = sim.step

    def fail_after_contact(**kw):
        advance(**kw)
        q = sim.state_0.body_q.numpy()
        q[sim.cath_bodies[-1], 0] = np.nan
        sim.state_0.body_q.assign(q)

    monkeypatch.setattr(sim, "step", fail_after_contact)
    _, _, done, _, info = env.step([0, 0, 0, 0])
    assert done and info["diverged"] and info["unsafe"]
    assert info["wall_force_n"] == info["wire"]["wall_force_n"] > 0
    env.reset()
    assert not sim.solver.rod_loads().any()


def test_conservative_chord_and_multiple_crossing_checks():
    from lumen.envs.paired_tree import shared_length
    c = np.array([[0., 0., 0.], [1., 1., 0.], [2., 0., 0.]])
    assert shared_length(c[[0, 2]], c, .3) == 0.
    c[1, 1] = 0.
    w = np.array([[-1., 0., 0.], [3., 0., 0.], [1., 1., 0.]])
    assert shared_length(w[:2], c, .3) == pytest.approx(2.)
    assert shared_length(w, c, .3) == 0.


def test_finite_bore_failure_keeps_the_real_route(monkeypatch):
    env = _straight()
    monkeypatch.setattr(env._pair, "_span", lambda sim: 0.)
    obs, reward, done, _, info = env.step([0, 0, 0, 0])
    assert done and info["unsafe"] and info["bore_conflict"] and not info["diverged"]
    assert not info["off_route"] and info["route_s"] > 0 and info["dist"] < env.L
    assert reward > -100 and np.any(obs) and not info["success"]


def test_nonfinite_observation_takes_precedence_over_conflict(monkeypatch):
    env = _straight()
    monkeypatch.setattr(env._pair, "_span", lambda sim: 0.)
    monkeypatch.setattr(env, "_obs", lambda f: np.full(5, np.nan))
    info = env.step([0, 0, 0, 0])[-1]
    assert info["diverged"] and info["unsafe"]


def test_stop_reads_live_tip_and_latches_breach(monkeypatch):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv
    env = TreeNavEnv(straight_tube(length=19.5), catheter="straight", wire_nodes=10,
                     device="cpu", tip_deg=0., settle_steps=0, max_insertion=4.)
    env.step([1, 0, 0, 0])
    assert env.sim.body_positions()[0, 2] < 3.
    env.reset()
    samples = iter([.25])
    monkeypatch.setattr(env, "_contain", lambda *, catheter=False: 0. if catheter else next(samples, 0.))
    info = env.step([.1, .1, 0, .1])[-1]
    assert info["wire"]["hub_turn"] == 0.
    assert info["catheter"]["hub_turn"] == pytest.approx(.1)


def test_withdrawal_traverses_finely_sampled_history():
    env = _straight()
    env.step([.04, 0, .04, 0])
    pos = env.sim.catheter_positions()[0]
    env.step([0, 0, -.5, 0])
    assert pos[2] - env.sim.catheter_positions()[0, 2] == pytest.approx(1., abs=.001)


def test_near_disengagement_allows_corrective_motion():
    env = _straight()
    s = env.sim
    # Wire entering from behind with its tip still inside the catheter.
    q = s.state_0.body_q.numpy()
    q[s.bodies, 2] -= 7.99
    s.state_0.body_q.assign(q)
    start = s.catheter_positions()[0, 2]
    assert env._pair._span(s) == pytest.approx(2.01)
    assert not env.step([-.5, 0, -.2, 0])[-1]["unsafe"]
    assert s.catheter_positions()[0, 2] < start - .25
    # With the wire threaded out past the distal end, it is the wire
    # base nearing the exit. A further wire push now loses overlap.
    env.reset()
    q = s.state_0.body_q.numpy()
    q[s.bodies, 2] += 7.99
    s.state_0.body_q.assign(q)
    assert env._pair._span(s) == pytest.approx(2.01)
    assert not env.step([.5, 0, 0, 0])[-1]["unsafe"]
    assert env._pair._span(s) >= 2.
    assert not env.step([-.5, 0, 0, 0])[-1]["unsafe"]
    assert env._pair._span(s) > 2.5


def test_coplanar_link_outside_rim():
    from lumen.envs.paired_tree import shared_length
    c = np.array([[0., 0., 0.], [.1, 0., 0.], [.1, .5, 0.], [2., .5, 0.]])
    w = np.array([[0., .5, 0.], [0., .1, 0.], [.1, .1, 0.]])
    assert shared_length(w, c, .3) == 0.
    w[0, 1] = .2
    assert shared_length(w, c, .3) > 0


@pytest.mark.parametrize("ids", [[0, 1, 2, 3], [0, 2, 1, 3]])
def test_no_double_load_at_rim(ids):
    # Two wire nodes, one just inside and the other just outside. Moving
    # the inner node onto the rim must not abruptly halve the reaction.
    with wp.ScopedDevice("cpu"):
        for depth in (0., .00001, .5):
            q = np.zeros((4, 7), np.float32)
            q[:, 6] = 1.
            q[ids, 2] = [4. - depth, 5., 0., 4.]
            q[ids[:2], 0] = .4
            f = wp.zeros(4, dtype=wp.vec3)
            wp.launch(accumulate_coaxial_coupling, dim=2, inputs=[
                wp.array(ids[:2], dtype=wp.int32),
                wp.array(np.isin(np.arange(4), ids[:2]).astype(np.int32), dtype=wp.int32),
                wp.array(q, dtype=wp.transform), wp.array(ids[2:], dtype=wp.int32),
                2, 2, 4, .3, 100., .1, 1,
                wp.array(q, dtype=wp.transform), 0., .0025,
            ], outputs=[f, wp.zeros(4, dtype=wp.mat33), wp.zeros(1, dtype=float), wp.zeros(4, dtype=wp.vec3)])
            if depth == .5:
                assert f.numpy()[ids[1], 0] == pytest.approx(-20. / 3., abs=.001)
            else:
                assert f.numpy()[ids[3], 0] == pytest.approx(20., abs=.001)


def test_tight_pair_survives_first_two_cycles():
    from lumen import cases

    env = cases.make_env("head-cta-aneurysm", "j2", start_node="inlet", guide_radius_mm=None,
                         device="cpu", catheter="sl-10", wire="micro", device_radius_mm=.178,
                         tip_deg=0., wire_nodes=16, terminate_on_unsafe=True)
    assert env.sim.solver.bore_clearance == pytest.approx(.032)
    assert env._pair is not None
    trials = []
    for action in [[1, 0, 0, 0], [0, 0, 1, 0]] * 2:
        info = env.step(action)[-1]
        assert not info.get("bore_conflict") and not info["unsafe"]
        assert env._pair._span(env.sim) >= 2.
        assert 0 < info["wire"]["bore_offset_mm"] <= env.sim.solver.bore_clearance
        trials.append(info["wire"]["trial_offset_mm"])
    assert max(trials) > env.sim.solver.bore_clearance


@pytest.mark.parametrize("excess,corrected", [(.002, True), (.2, False)])
def test_bore_projection_is_two_way_and_bounded(excess, corrected):
    env = _straight()
    env.step([0., 0., 0., 0.])  # allocate the solver position history
    sim, drive = env.sim, env._pair
    assert drive is not None
    state = sim.state_0
    ids = sim.bodies + sim.cath_bodies
    wire, catheter = sim.bodies[4], sim.cath_bodies[1]
    q = state.body_q.numpy().copy()
    q[wire, 0] += sim.solver.bore_clearance + excess
    state.body_q.assign(q)
    vel = state.body_qd.numpy().copy()
    vel[ids, 0] = 1.
    state.body_qd.assign(vel)
    history = sim.solver.body_q_prev.numpy().copy()
    assert not drive._span(sim)
    assert drive._project(sim) is corrected
    current = state.body_q.numpy()
    if corrected:
        assert drive._span(sim) >= drive.spacing
        assert drive.bore.offset <= sim.solver.bore_clearance
        assert current[wire, 0] < q[wire, 0]
        assert current[catheter, 0] > q[catheter, 0]
        hands = [sim.bodies[0], sim.cath_bodies[0]]
        np.testing.assert_array_equal(current[hands], q[hands])
    else:
        np.testing.assert_array_equal(current, q)
        np.testing.assert_array_equal(sim.solver.body_q_prev.numpy(), history)
    np.testing.assert_allclose(state.body_qd.numpy(), vel, atol=1.e-6)


def test_small_preexisting_breach_is_not_repaired():
    env = _straight()
    sim = env.sim
    q = sim.state_0.body_q.numpy().copy()
    q[sim.bodies[4], 0] += sim.solver.bore_clearance + .002
    sim.state_0.body_q.assign(q)
    info = env.step([.5, 0., 0., 0.])[-1]
    assert info["unsafe"] and info["bore_conflict"] and info["dt_s"] == 0.
    np.testing.assert_array_equal(sim.state_0.body_q.numpy(), q)

def test_staggered_coaxial_span_is_certified_despite_reporting_budget():
    from lumen.envs.paired_tree import shared_length
    # The catheter joint lies one third along the wire chord. Repeated
    # bisection can never put it on a dyadic boundary.
    w = np.array([[0., 0., 0.], [0., 0., 15.]])
    c = np.array([w[0], [0., 0., 5.], w[1]])
    assert shared_length(w, c, .032) == pytest.approx(15.)
    assert shared_length(w, c, 1.e-10) == 0.  # no proof at this depth


def test_nonfinite_interior_cannot_certify_a_span():
    from lumen.envs.paired_tree import shared_length
    c = np.zeros((7, 3))
    c[:, 2] = np.arange(7.)
    w = c.copy()
    c[3, 0] = np.nan
    assert shared_length(w, c, .032) == 0.
    assert shared_length(c, w, .032) == 0.


def test_opposing_contacts_preserve_common_and_tangential_motion():
    from lumen.envs.paired_tree import _project_motion
    # The second correction pushes the shared node back into the first.
    normals = np.zeros((2, 3, 3))
    normals[:, :, 0] = [[1., -1., 0.], [-1., 0., 1.]]
    motion = np.array([[2., 1., 2.], [1., 2., 3.], [4., 3., 4.]])
    result = _project_motion(motion, normals, np.ones(3))
    assert result is not None
    assert (normals * result).sum(axis=(1, 2)).max() <= 1.e-10
    np.testing.assert_allclose(result.sum(axis=0), motion.sum(axis=0))
    np.testing.assert_array_equal(result[:, 1:], motion[:, 1:])


def test_idle_hand_stays_stopped_after_final_projection(monkeypatch):
    env = _straight(quasi_static=True)
    sim = env.sim
    advance = sim.step
    steps = max(env._solver_substeps(.05), 20)
    calls = 0

    def inject(**kw):
        nonlocal calls
        advance(**kw)
        calls += 1
        if calls == steps:
            b = sim.bodies[4]
            q = sim.state_0.body_q.numpy()
            q[b, 0] += sim.solver.bore_clearance + .002
            sim.state_0.body_q.assign(q)
            vel = sim.state_0.body_qd.numpy()
            vel[b, 0] = 1.
            sim.state_0.body_qd.assign(vel)

    monkeypatch.setattr(sim, "step", inject)
    info = env.step([.01, 0., 0., 0.])[-1]
    assert calls == steps and not info["unsafe"]
    assert info["wire"]["trial_offset_mm"] > sim.solver.bore_clearance
    assert info["wire"]["bore_offset_mm"] <= sim.solver.bore_clearance
    np.testing.assert_array_equal(sim.state_0.body_qd.numpy()[sim.cath_bodies], 0.)
