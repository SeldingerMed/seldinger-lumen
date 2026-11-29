"""External forces reach the wire as forces.

Newton (1.4) reads a body wrench as (linear force, torque): ``spatial_top`` is the force and
``spatial_bottom`` the torque. A force written into the torque half spins each capsule
instead of pushing it, so a world preload or flow drag bends the wire sideways rather than
moving it along the force.
"""

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("newton")

import warp as wp  # noqa: E402

from lumen.newton.forces import add_body_forces, add_world_force  # noqa: E402
from lumen.newton.sim import NewtonGuidewireSim  # noqa: E402


def _free_wire():
    vessel = np.stack([np.zeros(40), np.zeros(40), np.linspace(-10.0, 60.0, 40)], axis=1)
    z = np.linspace(4.0, 24.0, 11)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    return NewtonGuidewireSim(vessel, 40.0, pts, radius=0.2, vbd_iterations=12, device="cpu")


def test_a_world_preload_pushes_the_wire_along_it():
    sim = _free_wire()
    before = np.asarray(sim.body_positions(), float)
    for _ in range(10):
        sim.step(dt=2.5e-2, substeps=5, preload=(5.0, 0.0, 0.0))
    move = np.asarray(sim.body_positions(), float)[1:] - before[1:]
    # the base is held, so the wire swings like a cantilever: the far half moves along +x
    # (before the fix every body stayed put, the force spinning the capsules in place)
    assert move[len(move) // 2:, 0].min() > 0.3
    assert np.abs(move[:, 1]).max() < 0.1 * move[:, 0].max()


@pytest.mark.parametrize("kernel", ["world", "per_body"])
def test_the_force_kernels_write_the_linear_half_of_the_wrench(kernel):
    body_f = wp.zeros(2, dtype=wp.spatial_vector, device="cpu")
    ids = wp.array([0, 1], dtype=wp.int32, device="cpu")
    if kernel == "world":
        wp.launch(add_world_force, dim=2, inputs=[ids, 1.0, 2.0, 3.0, 0], outputs=[body_f],
                  device="cpu")
    else:
        f = wp.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=wp.vec3, device="cpu")
        wp.launch(add_body_forces, dim=2, inputs=[ids, f, 0], outputs=[body_f], device="cpu")
    w = body_f.numpy()
    np.testing.assert_allclose(w[:, :3], [[1.0, 2.0, 3.0]] * 2)   # spatial_top: the force
    np.testing.assert_allclose(w[:, 3:], 0.0)                    # spatial_bottom: no torque
