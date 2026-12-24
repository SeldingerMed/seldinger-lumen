"""Known-answer controls for the registered Newton fork."""

import math

import numpy as np
import pytest

from lumen.experiments import phantom_solver as solver


@pytest.mark.parametrize(
    "name,value",
    [
        ("wall_friction", 0.041),
        ("wire_scale", False),
        ("bore_friction", 0.0),
        ("catheter_scale", 1.0),
    ],
)
def test_outside_phantom_search_space(name, value):
    with pytest.raises(ValueError, match="phantom parameter"):
        solver.PhantomReplayInterface(True, parameters={name: value})


@pytest.mark.parametrize("paired", [False, True])
def test_each_parameter_moves_the_tip(paired):
    pytest.importorskip("newton")
    samples = [
        dict(t_s=i * 0.02, wire=[i * 1.5, 0], catheter=[i, 0] if paired else None)
        for i in range(24)
    ]

    def wire(**params):
        result = solver.replay(samples, {"wire": [1, 1], "catheter": [1, 1]}, parameters=params)
        return np.array([row["wire"] for row in result])

    base = wire()
    for name, (lo, hi) in solver.bounds(paired).items():
        assert np.max(abs(wire(**{name: lo}) - base)) > 1e-5, name


TRUTH = dict(wall_friction=0.039, wire_scale=1.36, bore_friction=0.008)


def test_synthetic_track_has_noise_gaps_and_no_answer_in_export():
    pytest.importorskip("newton")
    from lumen.experiments.phantom_capture import admit
    from lumen.experiments import phantom_fit

    run = phantom_fit.synthetic_track("design", TRUTH, seed=13)
    rows = admit(run)
    assert run["metadata"]["provenance"] == "synthetic"
    assert not any(name in str(run) for name in TRUTH)
    truth = solver.replay(rows, run["metadata"]["signs"], parameters=TRUTH)
    for tool in ("wire", "catheter"):
        errors = [
            np.subtract(r["measured_xy"][tool], t[tool])
            for r, t in zip(rows, truth)
            if r["measured_xy"][tool] is not None
        ]
        assert 0.8 * len(rows) < len(errors) < len(rows)
        assert np.mean(errors, axis=0) == pytest.approx([0.3, -0.2], abs=0.03)
        assert np.std(errors, axis=0) == pytest.approx([0.05, 0.05], abs=0.015)


def test_recover_from_calibration_only_and_score_the_other_motion(tmp_path):
    pytest.importorskip("newton")
    from lumen.experiments import phantom_replay as pr
    from lumen.experiments.phantom_fit import synthetic_track

    pr.write(tmp_path / "plan.json", dict(method=pr.METHOD, calibration=["a"], holdout=["b"]))
    pr.write(tmp_path / "a.json", synthetic_track("a", TRUTH, seed=13))
    frozen = pr.calibrate(tmp_path)  # holdout does not exist
    fit = pr.read(tmp_path / "fit.json")
    assert frozen == pr.digest(fit)
    for k, tolerance in dict(wall_friction=0.003, wire_scale=0.06, bore_friction=0.012).items():
        assert fit["identifiability"][k]["status"] == "identified", fit["identifiability"]
        assert fit["parameters"][k] == pytest.approx(TRUTH[k], abs=tolerance)
    pr.write(tmp_path / "b.json", synthetic_track("b", TRUTH, seed=29, advance=1.4, roll=3))
    pr.evaluate(tmp_path, frozen)
    report = pr.read(tmp_path / "evaluation/b.json")
    html = (tmp_path / "evaluation/b.html").read_text()
    assert "Default (mm)" in html and "Fitted (mm)" in html
    for tool in ("wire", "catheter"):
        means = []
        for name, field in (("default_metrics", "default_sim_xy"), ("metrics", "sim_xy")):
            errors = [
                math.dist(row["measured_xy"][tool], row[field][tool])
                for row in report["rows"]
                if row["measured_xy"][tool] is not None
            ]
            metric = report[name]["matched_xy_errors"][tool]
            assert metric["count"] == len(errors) == 48
            assert metric["mean_mm"] == pytest.approx(np.mean(errors))
            assert f"{metric['mean_mm']:.4f}" in html
            means.append(metric["mean_mm"])
        assert means[1] < means[0]


def test_reset_only_freezes_without_estimating_and_shows_coverage(tmp_path):
    pytest.importorskip("newton")
    from lumen.experiments import phantom_replay as pr

    pr.write(tmp_path / "plan.json", dict(method=pr.METHOD, calibration=["a"], holdout=["b"]))
    pr.write(tmp_path / "a.json", pr.synthetic_run("a", "A", n=1))
    frozen = pr.calibrate(tmp_path)
    fit = pr.read(tmp_path / "fit.json")
    assert fit["parameters"] == {}
    assert fit["identifiability"] == {k: {"status": "unidentified", "gap_mm2": 0.0} for k in TRUTH}
    pr.write(tmp_path / "b.json", pr.synthetic_run("b", "B", "partial"))
    pr.evaluate(tmp_path, frozen)
    report = pr.read(tmp_path / "evaluation/b.json")
    assert report["default_metrics"] == report["metrics"]
    html = (tmp_path / "evaluation/b.html").read_text()
    assert "4/5" in html and "unidentified" in html


def test_short_and_mixed_tracks(monkeypatch):
    from lumen.experiments import phantom_fit as fit
    from lumen.experiments.phantom_capture import synthetic_run

    # Motion with a stiffness signal but no response to either friction parameter.
    run = synthetic_run("a", "rec", n=10)

    def motion(run, parameters):
        scale = parameters["wire_scale"]
        return [
            dict(wire=[1.45 + (0.5 + scale - 1.35) * i, 17], catheter=[1.45 + 0.5 * i, 17])
            for i, _ in enumerate(run["rows"])
        ]

    monkeypatch.setattr(fit, "simulate", motion)
    default = motion(run, solver.DEFAULTS)
    values, status = fit.identify([(run, default)])
    assert values == {"wire_scale": 1.35}
    for k in ("bore_friction", "wall_friction"):
        assert status[k] == dict(status="unidentified", gap_mm2=0)
    run["rows"] = run["rows"][:3]
    assert fit.identify([(run, default[:3])])[0] == {}


def test_frozen_estimates_cannot_disagree_with_status(tmp_path):
    pytest.importorskip("newton")
    from lumen.experiments import phantom_replay as pr

    pr.write(tmp_path / "plan.json", dict(method=pr.METHOD, calibration=["a"], holdout=["b"]))
    pr.write(tmp_path / "a.json", pr.synthetic_run("a", "A", "partial", n=2))
    pr.calibrate(tmp_path)
    path = tmp_path / "fit.json"
    fit = pr.read(path)
    assert "bore_friction" not in fit["identifiability"]
    for patch in (
        dict(bounds={}),
        dict(sigma_mm=0.5),
        dict(translation_mm=[4, 4]),
        dict(identifiability={k: dict(status="invalid") for k in fit["identifiability"]}),
        dict(
            parameters={"wire_scale": 1.05},
            identifiability=fit["identifiability"]
            | {"wire_scale": dict(status="identified", gap_mm2=1.0)},
        ),
    ):
        with pytest.raises(ValueError, match="inconsistent frozen"):
            pr._check_fit(fit | patch, False)
    fit["parameters"]["wall_friction"] = 0.02
    path.unlink()
    pr.write(path, fit)
    with pytest.raises(ValueError, match="inconsistent frozen"):
        pr.evaluate(tmp_path, pr.digest(fit))  # before any read of b


def test_unidentified_nuisance_cannot_leave_an_unsupported_point(monkeypatch):
    from lumen.experiments import phantom_fit as fit
    from lumen.experiments.phantom_capture import synthetic_run

    run = synthetic_run("a", "rec", n=10)

    def motion(run, parameters):
        # Both friction extremes fit, but default wall friction makes the
        # otherwise preferred scale worse than leaving the defaults alone.
        slope = abs(parameters["wire_scale"] - 1.35)
        if parameters["wall_friction"] == 0.03:
            slope = parameters["wire_scale"]
        return [
            dict(wire=[1.45 + (0.5 + slope) * i, 17], catheter=None)
            for i, _ in enumerate(run["rows"])
        ]

    monkeypatch.setattr(fit, "simulate", motion)
    estimates, statuses = fit.identify([(run, motion(run, solver.DEFAULTS))])
    assert estimates == {}
    assert statuses["wire_scale"]["status"] == "unidentified"


def test_wire_only_recovers_without_bore():
    pytest.importorskip("newton")
    from lumen.experiments import phantom_fit as fit

    truth = {"wall_friction": 0.04, "wire_scale": 1.35}
    run = fit.synthetic_track("solo", truth, seed=71, paired=False)
    estimates, report = fit.identify([(run, fit.simulate(run))])
    assert estimates == truth, report
    assert "bore_friction" not in report


@pytest.mark.parametrize("n", [6, 501, 3001])
def test_same_noisy_observations_give_zero_gap_for_identical_paths(monkeypatch, n):
    from lumen.experiments import phantom_fit as fit

    # Every candidate sees the *same* camera errors, not a fresh draw.
    path = [dict(wire=[math.sin(i / 20), 17.0], catheter=[0.0, 14.0]) for i in range(n)]
    rng = np.random.default_rng(51)
    rows = [
        dict(
            catheter=[0, 0],
            measured_xy={k: rng.normal(xy, fit.SIGMA_MM).tolist() for k, xy in state.items()},
        )
        for state in path
    ]
    run = dict(rows=rows)
    monkeypatch.setattr(fit, "simulate", lambda run, parameters: path)
    loss, dof = fit._loss(run, path)
    assert dof == 4 * (n - 1) and loss > 9 * fit.SIGMA_MM**2
    estimates, report = fit.identify([(run, path)])
    assert estimates == {}
    assert report == {k: dict(status="unidentified", gap_mm2=0.0) for k in TRUTH}
    assert fit._loss(dict(rows=rows[:5]), path[:5]) == (0.0, 0)


def test_bad_residual_with_a_clear_winner_returns_no_scale(monkeypatch):
    from lumen.experiments import phantom_fit as fit
    from lumen.experiments.phantom_capture import synthetic_run

    run = synthetic_run("bad", "rec", n=8)

    def wrong_shape(run, parameters):
        return [
            dict(wire=[i * parameters["wire_scale"], 17.0 + (-1) ** i], catheter=None)
            for i in range(len(run["rows"]))
        ]

    monkeypatch.setattr(fit, "simulate", wrong_shape)
    estimates, report = fit.identify([(run, wrong_shape(run, solver.DEFAULTS))])
    assert not estimates and report["wire_scale"]["status"] == "poor_fit"


def test_grid_includes_bounds_and_defaults_but_no_nonfinite_inputs():
    from lumen.experiments.phantom_fit import grid

    for name, (lo, hi) in solver.bounds(True).items():
        assert {lo, hi, solver.DEFAULTS[name]} <= set(grid(True)[name])
        for v in grid(True)[name]:
            solver.validate_parameters({name: v}, True)
        for v in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="phantom parameter"):
                solver.validate_parameters({name: v}, True)
