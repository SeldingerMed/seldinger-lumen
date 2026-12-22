"""Lumen's wires against published measurements (``lumen.wire_data``)."""

import json
import math

import numpy as np
import pytest

from lumen.envs.tree_nav import WIRE_SEG_MM, WIRES
from lumen.wire_data import (DEVICE_FORCE_N, GRAM_FORCE_N, SEGMENT_MM, device_force_n,
                             flexural_rigidity_nmm2, format_sheet, tip_buckling_load_n,
                             wire_sheet)


def _row(sheet, quantity):
    return next(r for r in sheet["rows"] if r["quantity"] == quantity)


def test_the_sheet_uses_the_simulated_wires_joint_spacing():
    assert SEGMENT_MM == WIRE_SEG_MM


def test_the_0035_preset_is_the_glidewire_it_is_fitted_to():
    sheet = wire_sheet("0.035")
    ei = _row(sheet, "distal_ei_nmm2")
    assert ei["lumen"] == pytest.approx(6.0)
    assert ei["basis"] == "calibration point"
    assert ei["within_published_range"] is True
    assert sheet["diameter_in"] == pytest.approx(0.035, abs=0.001)


def test_the_microwire_tip_buckles_like_real_neuro_microwires():
    # a prediction: nothing about the microwire was fitted
    row = _row(wire_sheet("micro"), "tip_buckle_10mm_n")
    assert row["basis"] == "prediction"
    assert row["within_published_range"] is True
    assert 0.5 < row["lumen"] / GRAM_FORCE_N < 1.5                     # about 1 gf


def test_the_microwire_stiffens_back_from_the_tip_like_real_ones():
    from lumen.envs.tree_nav import WIRE_GRADE

    row = _row(wire_sheet("micro"), "three_point_10mm_1mm_n")
    # the stiffest joint, 28 mm back, is 2.35 times the tip: 0.038 N, just under 0.04-0.07 N
    assert row["basis"] == "model parameter" and row["within_published_range"] is False
    assert row["lumen"] == pytest.approx(48 * flexural_rigidity_nmm2(50.0) * 2.35 / 1000.0)
    assert "28 mm" in row["note"]
    assert wire_sheet("micro")["bend_grade"] == {"factor": 2.5, "soft_mm": 10.0, "full_mm": 30.0}
    assert "0.035" not in WIRE_GRADE and wire_sheet("0.035")["bend_grade"] is None


def test_the_graded_wire_stiffens_joint_by_joint():
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.newton.sim import NewtonGuidewireSim

    pts = np.stack([np.zeros(16), np.zeros(16), np.arange(16) * 2.0], axis=1)    # tip last
    vessel = np.stack([np.zeros(40), np.zeros(40), np.arange(40) * 1.0 - 5.0], axis=1)
    sim = NewtonGuidewireSim(vessel, 3.0, pts, bend_stiffness=50.0, device="cpu",
                             bend_grade=(2.5, 10.0, 30.0))
    m = sim.model
    child = m.joint_child.numpy()
    ke = m.joint_target_ke.numpy()[m.joint_qd_start.numpy()[:m.joint_count] + 1]
    assert len(child) == 14
    # a cable joint has two DOFs, one linear (stretch) and one angular (bend/twist; Newton's
    # add_joint_cable): the stretch DOF keeps its stiffness, the angular one is graded
    starts = m.joint_qd_start.numpy()
    assert (np.diff(starts) == 2).all() and m.joint_dof_count == 2 * len(child)
    assert (m.joint_target_ke.numpy()[starts[:m.joint_count]] == 1.0e4).all()
    for j, c in enumerate(child):
        d = 30.0 - 2.0 * (int(c) - sim.bodies[0])          # joint c sits at point c, 2c mm up
        want = 50.0 * (1.0 + 1.5 * min(max((d - 10.0) / 20.0, 0.0), 1.0))
        assert ke[j] == pytest.approx(want), (j, d)
    with pytest.raises(ValueError, match="bend_grade"):
        NewtonGuidewireSim(vessel, 3.0, pts, device="cpu", bend_grade=(2.5, 30.0, 10.0))


def test_the_sheet_measures_the_wire_the_environment_simulates():
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.assets import procedural
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.wire_data import SIMULATED_MM

    env = TreeNavEnv(procedural.straight_tube(80.0, 2.0), device="cpu")
    assert (env.wire_nodes - 1) * WIRE_SEG_MM == SIMULATED_MM


def test_the_sheet_reports_where_lumen_misses_the_data():
    sheet = wire_sheet("micro")
    torque = _row(sheet, "torque_out_deg_at_360_in")
    assert torque["basis"] == "model limit" and torque["within_published_range"] is False
    push = _row(sheet, "insertion_force_n")
    assert push["basis"] == "simulation" and push["within_published_range"] is False
    assert [p["value"] for p in push["published"]] == [.14, .16, .21, .36]
    assert "head-neck-cta" in push["note"] and "right anterior cerebral" in push["note"]
    assert "manufacturer" in push["note"] and "bore" in push["note"]
    assert any("wall friction is isotropic Coulomb" in a for a in sheet["assumptions"])


def test_the_wall_friction_is_the_measured_one_and_reaches_the_simulator():
    import inspect

    from lumen.envs.tree_nav import WALL_FRICTION, TreeNavEnv

    for wire in ("micro", "0.035"):
        row = _row(wire_sheet(wire), "wall_friction")
        assert row["lumen"] == WALL_FRICTION and row["within_published_range"] is True
        assert row["published"][0]["source"] == "lin2020"
    sig = inspect.signature(TreeNavEnv.__init__)
    assert sig.parameters["wall_friction"].default == WALL_FRICTION


def test_the_environment_hands_its_wall_friction_to_the_contact_solve():
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.assets import procedural
    from lumen.envs.tree_nav import TreeNavEnv

    with pytest.raises(ValueError):
        TreeNavEnv(procedural.straight_tube(80.0, 2.0), device="cpu", wall_friction=-0.1)
    env = TreeNavEnv(procedural.straight_tube(80.0, 2.0), device="cpu", wall_friction=0.05)
    env.reset()
    solver = env.sim.solver
    assert (solver._tree_mu_along, solver._tree_mu_across) == pytest.approx((0.05, 0.05))


def test_the_hand_constants_are_the_simulators_defaults():
    import inspect

    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.wire_data import GRIP_STRAIN, STRETCH_STIFFNESS, hand_push_limit_n

    assert inspect.signature(TreeNavEnv).parameters["grip_strain"].default == GRIP_STRAIN
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    from lumen.newton.sim import NewtonGuidewireSim

    assert (inspect.signature(NewtonGuidewireSim).parameters["stretch_stiffness"].default
            == STRETCH_STIFFNESS)
    row = _row(wire_sheet("micro"), "hand_push_limit_n")
    assert row["lumen"] == pytest.approx(hand_push_limit_n()) == pytest.approx(1.33, abs=0.01)
    assert row["basis"] == "model parameter" and row["within_published_range"] is False
    # the grip and the stretch stiffness are the same for both wires
    assert _row(wire_sheet("0.035"), "hand_push_limit_n")["lumen"] == row["lumen"]


def test_every_published_value_names_a_source():
    for wire in WIRES:
        sheet = wire_sheet(wire)
        for r in sheet["rows"]:
            assert all(p["source"] in sheet["sources"] for p in r["published"])


def test_forces_convert_with_the_device_factor():
    assert device_force_n(1000.0) == pytest.approx(1000.0 * DEVICE_FORCE_N)
    assert flexural_rigidity_nmm2(WIRES["micro"][1]) == pytest.approx(
        WIRES["micro"][1] * WIRE_SEG_MM * DEVICE_FORCE_N)


def test_an_unknown_wire_is_refused():
    with pytest.raises(ValueError, match="unknown wire"):
        wire_sheet("0.018")


def test_the_cli_prints_the_sheet(capsys):
    from lumen.cli import main

    main(["wires", "micro"])
    out = capsys.readouterr().out
    assert "Tip buckling load" in out and "in range" in out and "OUT of range" in out
    main(["wires", "--json"])
    sheets = json.loads(capsys.readouterr().out)
    assert [s["wire"] for s in sheets] == sorted(WIRES)
    assert format_sheet(wire_sheet("micro")).startswith("Lumen wire 'micro'")


# -- the simulated wire buckles where the formula on the sheet says it does --------------------

def _buckles(load_solver, nseg, k, steps):
    pytest.importorskip("warp")
    pytest.importorskip("newton")
    import warp as wp

    from lumen.newton.forces import add_body_forces
    from lumen.newton.sim import NewtonGuidewireSim

    z = np.arange(nseg + 1) * SEGMENT_MM
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    vessel = np.stack([np.zeros(40), np.zeros(40), np.linspace(-20.0, z[-1] + 40.0, 40)], axis=1)
    sim = NewtonGuidewireSim(vessel, 60.0, pts, radius=WIRES["micro"][0], bend_stiffness=k,
                             vbd_iterations=2 * (nseg + 1), device="cpu")
    ids = wp.array([int(sim.bodies[-1])], dtype=wp.int32, device=sim.device)
    # axial compression on the tip, with a sideways nudge of 0.1 % to pick the buckling plane
    force = wp.array([[1e-3 * load_solver, 0.0, -load_solver]], dtype=wp.vec3, device=sim.device)
    solver_step = sim.solver.step

    def step(s0, s1, control, contacts, dt):
        wp.launch(add_body_forces, dim=1, inputs=[ids, force, 0], outputs=[s0.body_f],
                  device=sim.device)
        return solver_step(s0, s1, control, contacts, dt)

    sim.solver.step = step
    for _ in range(steps):
        sim.step(dt=0.02, substeps=4)
        tip = np.asarray(sim.body_positions(), float)[-1]
        if math.hypot(tip[0], tip[1]) > 1.0:
            return True
    return False


def test_the_simulated_tip_buckles_at_the_euler_load():
    k = WIRES["micro"][1]
    nseg = 6                       # the first segment is held, leaving a 10 mm free column
    euler = tip_buckling_load_n(flexural_rigidity_nmm2(k), free_mm=10.0) / DEVICE_FORCE_N
    assert not _buckles(0.7 * euler, nseg, k, steps=400)
    assert _buckles(1.6 * euler, nseg, k, steps=1500)


def test_paired_advance_matches_the_sheet():
    pytest.importorskip("newton")
    from lumen import cases

    env = cases.make_env("head-neck-cta", "right anterior cerebral artery",
                         device="cpu", wire="micro", catheter="straight")
    assert (env.start_node, env.target_node) == ("j14", "end9")
    info = env.step([.5, 0., 0., 0.])[-1]
    assert not info["unsafe"] and not info.get("diverged") and not info["off_route"]
    assert info["dt_s"] == pytest.approx(.05)
    measured = _row(wire_sheet("micro"), "insertion_force_n")["lumen"]
    assert measured == .018
    assert info["wire"]["advance_force_n"] == pytest.approx(measured, abs=.0005)
