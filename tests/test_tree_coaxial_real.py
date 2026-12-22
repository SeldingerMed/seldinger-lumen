"""Wire first, then catheter, on the shipped arch to left common carotid route."""

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("newton")

from lumen import cases
from lumen.newton.sim import NewtonGuidewireSim


# Model dimensions in mm, not a device specification.
INNER, OUTER = 0.5, 0.65
STEPS = 40


def _make(*, pair):
    env = cases.make_env("head-neck-cta", "left common carotid artery",
                         guide_radius_mm=None, wire="micro", device="cpu")
    # Start in the arch, without parking a guide past the branch. Straight
    # rods point down a chord of the route; the wire leads by two segments.
    start, end = env._route_seed(np.array([12., 24.]))[0]
    axis = (end - start) / np.linalg.norm(end - start)
    wire = start + np.arange(0., 18., 2.)[:, None] * axis
    route = env.route_frame.points
    sim = NewtonGuidewireSim(
        route, env.R, wire, tree=env.tree, route_centerline=route, device="cpu",
        radius=env.device_radius_mm, density=env.density, kappa=env.wall_stiffness,
        bend_stiffness=env.bend_stiffness, bend_grade=env.bend_grade,
        bend_damping=env.bend_damping, vbd_iterations=env.vbd_iterations,
        mu_along=env.wall_friction, mu_across=env.wall_friction,
        catheter_points=wire[:-2] if pair else None, catheter_radius=OUTER,
        catheter_inner_radius=INNER, couple_coaxial=True, coax_two_way=True,
    )
    return env, sim


def _advance(sim, step):
    lead = (step - 1) % (2 * STEPS) < STEPS
    sim.step(dt=0.0025, substeps=1, insertion=0.1 if lead else 0.,
             insertion_cath=0. if lead else 0.1)


def _offsets(wire, cath):
    """Bound the distance from every point of the shared wire to the catheter axis."""
    segments = np.diff(cath, axis=0)
    # Clip to both opening planes. This short fixture must remain forward-going
    # across both, so no re-entry or second interval can silently drop out.
    s = np.arange(len(wire))
    proximal = (wire - cath[0]) @ segments[0]
    distal = (wire - cath[-1]) @ segments[-1]
    assert np.all(np.diff(proximal) > 0) and np.all(np.diff(distal) > 0)
    a, b = np.interp(0, proximal, s), np.interp(0, distal, s)
    assert b > a, "lost coaxial overlap"
    t = np.unique(np.r_[a, s[(s > a) & (s < b)], b])
    grid = np.unique(np.linspace(t[:-1], t[1:], 33))
    points = np.column_stack([np.interp(grid, s, x) for x in wire.T])
    delta = points[:, None] - cath[:-1]
    u = (delta * segments).sum(axis=2) / (segments * segments).sum(axis=1)
    d = np.linalg.norm(delta - np.clip(u, 0, 1)[..., None] * segments, axis=2)
    # Distance to a fixed segment is convex along a straight subinterval.
    # Use the same segment at both ends, then take the tightest bound.
    bounds = np.maximum(d[:-1], d[1:]).min(axis=1)
    # Separate the last (exit) chord from the rest of the shared span.
    before_exit = grid[1:] <= t[-2]
    # At either opening measure from that rim's centre, even when a bend
    # brings some other part of the catheter closer. A wire base already
    # inside the bore has no proximal crossing.
    entry = np.linalg.norm(points[0] - cath[0]) if proximal[0] <= 0 else d[0].min()
    interior = bounds[before_exit].max(initial=0.)
    rim = np.linalg.norm(points[-1] - cath[-1]) if distal[-1] >= 0 else d[-1].min()
    return entry, interior, bounds.max(), rim


def test_lumen_check_catches_a_chord_cutting_across_a_bend():
    cath = np.array([[0., 0., 0.], [1., 1., 0.], [2., 0., 0.]])
    wire = cath[[0, 2]]
    assert _offsets(wire, cath)[2] > 0.7


def test_openings_clip_the_wire_without_hiding_entry_or_interior_errors():
    cath = np.array([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]])
    wire = np.array([[-1., 0.8, 0.], [1., 0., 0.], [3., 0., 0.], [5., 0., 0.]])
    # Outside portion reaches 0.8, but the entry plane cuts the segment at 0.4.
    entry, interior, bound, rim = _offsets(wire, cath)
    assert (entry, interior, bound, rim) == pytest.approx((0.4, 0.4, 0.4, 0.))
    wire[0, 1] = 0.
    wire[2, 1] = 0.6
    assert _offsets(wire, cath)[1] == pytest.approx(0.6)


def test_bent_catheter_does_not_hide_a_proximal_rim_crossing():
    cath = np.array([[0., 0., 0.], [0.1, 0., 0.], [0.2, 0.4, 0.], [1., 0.4, 0.]])
    wire = np.array([[-1., 0.4, 0.], [0., 0.4, 0.], [0.2, 0.4, 0.], [2., 0.4, 0.]])
    # A later segment comes within 0.2 mm, but the entry radius is 0.4 mm.
    for start in (wire, wire[1:], wire[[0, 2, 3]]):
        assert _offsets(start, cath)[0] == pytest.approx(0.4)
    assert _offsets(wire[2:], cath)[0] == pytest.approx(0.)


@pytest.fixture(scope="module")
def neck_run():
    env, sim = _make(pair=True)
    assert sim.tree is env.tree and sim.solver._coax_enabled
    assert sim.catheter_radius == OUTER and sim.device_radius == 0.2
    tips, offsets = [], []
    for step in range(6 * STEPS + 1):
        if step:
            _advance(sim, step)
        assert np.isfinite(sim.state_0.body_q.numpy()).all(), step
        assert np.isfinite(sim.state_0.body_qd.numpy()).all(), step
        wire = sim.body_positions().astype(float)
        cath = sim.catheter_positions().astype(float)
        for rod, radius in ((wire, sim.device_radius), (cath, OUTER)):
            for p in rod:
                pr = env.tree.project(p)
                pen = pr.r + radius - pr.R
                assert np.isfinite(pen) and pen <= 0.3, (step, radius, pen)
        assert (wire[-1] - cath[-1]) @ (cath[-1] - cath[-2]) > 0, step
        offsets.append(_offsets(wire, cath))
        tips.append([env.route_frame.project(rod[-1]).s for rod in (wire, cath)])
    return np.asarray(tips), np.asarray(offsets), INNER - sim.device_radius


def test_wire_then_catheter_on_neck_cta(neck_run):
    tips, offsets, clearance = neck_run
    travel = np.diff(tips[::STEPS], axis=0)
    assert np.all(travel[::2, 0] > 1.) and np.all(travel[1::2, 1] > 1.)
    # Each feed must also gain on the other device.
    assert np.all(travel[::2, 0] > travel[::2, 1])
    assert np.all(travel[1::2, 1] > travel[1::2, 0])
    entry, interior, bound, rim = offsets.T
    assert entry.max() <= clearance
    assert interior.max() <= clearance
    assert bound[:4 * STEPS + 1].max() <= clearance
    assert rim[:4 * STEPS + 1].max() <= clearance
    # An upper bound alone cannot prove a breach. Require the actual
    # wire/exit-plane intersection to account for every over-limit reading.
    over = bound > clearance
    assert np.all(rim[over] > clearance)
    np.testing.assert_allclose(bound[over], rim[over], rtol=0, atol=1e-12)
    assert rim.max() < OUTER - (INNER - clearance)  # no escape through the outer surface


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Node-only coupling misses the wire segment crossing the distal rim")
def test_wire_fits_through_distal_opening(neck_run):
    _, offsets, clearance = neck_run
    assert offsets[:, 3].max() <= clearance