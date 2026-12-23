"""Wire and bore sampled independently along the same bend (mm)."""
import numpy as np
import pytest

from lumen.catheter import CATHETERS
from lumen.envs.paired_tree import shared_length


def _pair(radius, phase=1.):
    # At least two links to define the bend, even for a sub-2 mm radius.
    n = max(2, round(radius / 2))

    def arc(s):
        return radius * np.column_stack((np.sin(s / radius), 1 - np.cos(s / radius), np.zeros_like(s)))

    return arc(np.arange(-1, n + (2 if radius >= 3 else 1)) * 2. + phase), arc(np.arange(n + 1) * 2.)


@pytest.mark.parametrize("radius", [50, 30, 20, 15, 10, 7, 5, 3, 2, 1.49, 1.37])
@pytest.mark.parametrize("profile,wire", [("sl-10", .178), ("straight", .178), ("chaperon-5f", .45)])
def test_staggered_arc(profile, wire, radius):
    clearance = CATHETERS[profile].inner_radius_mm - wire
    w, c = _pair(radius)
    assert shared_length(w, c, clearance) > 2.
    assert shared_length(w + [0., 0., clearance + .001], c, clearance) == 0.
    straight = np.array([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]])
    assert shared_length(straight + [0., 0., clearance + .001], straight, clearance) == 0.


def _forces(w, c, clearance):
    wp = pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.newton.tube_barrier_kernel import accumulate_coaxial_coupling

    n, m = len(w), len(c)
    pose = np.zeros((n + m, 7), np.float32)
    pose[:, :3] = np.vstack((w, c))
    pose[:, 6] = 1
    with wp.ScopedDevice("cpu"):
        forces = wp.zeros(n + m, dtype=wp.vec3)
        wp.launch(accumulate_coaxial_coupling, dim=n, inputs=[
            wp.array(np.arange(n), dtype=wp.int32),
            wp.array([1] * n + [0] * m, dtype=wp.int32), wp.array(pose, dtype=wp.transform),
            wp.array(np.arange(n, n + m), dtype=wp.int32), m, m, n + m, clearance, 100., clearance / 2, 1,
            wp.array(pose, dtype=wp.transform), 0., .0025,
        ], outputs=[forces, wp.zeros(n + m, dtype=wp.mat33), wp.zeros(1, dtype=float)])
    return forces.numpy()


@pytest.mark.parametrize("radius", [30, 10, 3, 1.37])
def test_no_load_from_sampling(radius):
    w, c = _pair(radius)
    np.testing.assert_array_equal(_forces(w, c, .032), 0.)
    f = _forces(w + [0., 0., .04], c, .032)
    assert f[:len(w), 2].sum() < 0
    assert f[len(w), 2] > 0 and f[-1, 2] > 0
    np.testing.assert_allclose(f.sum(axis=0, dtype=float), 0., atol=1.e-5)


@pytest.mark.parametrize("nodes", [10, 12, 16])
def test_first_carotid_push(nodes):
    pytest.importorskip("newton")
    from lumen import cases

    env = cases.make_env("head-cta-aneurysm", "j2", start_node="inlet", guide_radius_mm=None,
                         device="cpu", catheter="sl-10", tip_deg=0., wire="micro",
                         device_radius_mm=.178, wire_nodes=nodes)
    start = env.sim.body_positions()[0].copy()
    info = env.step([.5 if nodes == 12 else 1., 0., 0., 0.])[-1]
    assert not info.get("diverged") and not info["unsafe"]
    assert env._pair._span(env.sim) >= 2.
    assert np.linalg.norm(env.sim.body_positions()[0] - start) > .9


@pytest.mark.parametrize("flip", [False, True])
def test_crossing_not_hidden_by_nearby_shaft(flip):
    # A very short entry link puts the following shaft close enough
    # to mask a crossing if only nearest-point contact is used.
    c = np.array([[0., 0., 0.], [.1, 0., 0.], [.2, .4, 0.], [1., .4, 0.]])
    w = np.array([[-1., .4, 0.], [.2, .4, 0.], [2., .4, 0.]])
    if flip:
        c, w = c[::-1], w[::-1]
    assert shared_length(w, c, .3) == 0.
    force = _forces(w, c, .3)
    assert force[-1 if flip else len(w), 1] > 0


def test_local_escape_on_bend():
    w, c = _pair(10)
    w[-3:, 2] = .05
    assert shared_length(w, c, .032) == 0.
    f = _forces(w, c, .032)
    assert f[-1, 2] > 0 and f[len(w), 2] == 0


def test_changing_turn():
    # Smoothly increasing curvature. Integrate one unit tangent at
    # a time with a fine midpoint rule to get independent samples.
    s = (np.arange(14000) + .5) / 1000
    theta = .06 * s + .002 * s**2
    axis = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(s)))
    points = np.vstack((np.zeros(3), axis.cumsum(axis=0) / 1000))[::1000]
    w, c = points[::2], points[1::2]
    assert shared_length(w, c, .032) > 11.
    np.testing.assert_array_equal(_forces(w, c, .032), 0.)


def test_single_straight_bore_sees_bowed_wire():
    # Nodes on the axis, but the wire bows between them.
    c = np.array([[0., 0., 0.], [2., 0., 0.]])
    w = np.array([[-1., 1., 0.], *c, [3., 1., 0.]])
    assert shared_length(w, c, .032) == 0.
    assert _forces(w, c, .032)[:len(w), 1].sum() > 0
