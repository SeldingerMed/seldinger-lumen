"""Synthetic study to calibrated navigation and replay."""

import hashlib

import pytest

from lumen import __version__, cli
from lumen.experiments import phantom_replay as pr
from lumen.experiments.phantom_fit import synthetic_track


def study(root, *, flat=False):
    pytest.importorskip("newton")
    plan = dict(method=pr.METHOD, calibration=["a"], holdout=["b"])
    if flat:
        plan["description"] = "synthetic flat control"
    pr.write(root / "plan.json", plan)
    if flat:
        a, b = pr.synthetic_run("a", "A", n=1), pr.synthetic_run("b", "B", "partial")
    else:
        truth = dict(wall_friction=0.039, wire_scale=1.36, bore_friction=0.008)
        a = synthetic_track("a", truth, seed=13)
        b = synthetic_track("b", truth, seed=29, advance=1.4, roll=3)
    pr.write(root / "a.json", a)
    pr.write(root / "b.json", b)
    cli.main(["calibrate", "--from-recording", str(root)])
    return root / "evaluation" / "fitted.device.json"


@pytest.fixture(scope="module")
def device(tmp_path_factory):
    return study(tmp_path_factory.mktemp("informative"))


def test_export_from_recording(device):
    root = device.parent.parent
    fit = pr.read(root / "fit.json")
    report = pr.read(device.parent / "b.json")
    data = pr.read(device)
    assert data.pop("sha256") == pr.digest(data)
    assert data["lumen_version"] == __version__
    assert data["fit"] == fit and data["fit_sha256"] == pr.digest(fit) == report["fit_sha256"]
    assert fit["records"] == [pr.trial(root, "a")[1]]
    assert set(fit["parameters"]) == {"wall_friction", "bore_friction", "wire_scale"}
    result, = data["holdout"]
    assert result["source"] == pr.trial(root, "b")[1]
    for tool in pr.TOOLS:
        for arm, key in [("default", "default_metrics"), ("fitted", "metrics")]:
            assert result[arm][tool] == report[key]["matched_xy_errors"][tool]
        assert result["fitted"][tool]["mean_mm"] < result["default"][tool]["mean_mm"]

@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return study(tmp_path_factory.mktemp("flat"), flat=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_unidentified_defaults(flat):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv, WALL_FRICTION, WIRES

    with pytest.warns(UserWarning, match="defaults.*bore_friction.*wall_friction.*wire_scale"):
        env = TreeNavEnv(straight_tube(), device_file=flat, catheter="straight", device="cpu")
    assert env.device_sha256 == sha(flat)
    assert env.wall_friction == WALL_FRICTION
    assert env.bend_stiffness == WIRES["micro"][1]
    assert env._pair.profile.bore_friction == 0.1

@pytest.mark.parametrize("change,reason", [("lumen_version", "version"), ("sha256", "hash"),
                                           ("holdout", "hash"), ("fit", "hash")])
def test_refuse_wrong_device(flat, tmp_path, change, reason):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv

    data = pr.read(flat)
    data[change] = "other"
    pr.write(tmp_path / "bad", data)
    with pytest.raises(ValueError, match=reason):
        TreeNavEnv(straight_tube(), device_file=tmp_path / "bad")


@pytest.mark.parametrize("kwargs", [dict(draw_physics=True), dict(wire="0.035"),
                                    dict(bend_stiffness=3), dict(wall_friction=0)])
def test_refuse_conflicts(flat, kwargs):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv

    with pytest.raises(ValueError, match="device_file requires"):
        TreeNavEnv(straight_tube(), device_file=flat, **kwargs)


def test_factories_apply_fit_to_solver(device, tmp_path):
    from lumen import cases
    from lumen.envs.tree_nav import WIRES
    from lumen.scan import pipeline

    case, target = "head-neck-cta", "right anterior cerebral artery"
    params = pr.read(device)["fit"]["parameters"]
    for env in (cases.make_env(case, target, device_file=device, device="cpu"),
                pipeline.make_env(cases.case_folder(case), target, device_file=device,
                                  catheter="straight", device="cpu")):
        assert env.wire == "micro" and env.device_sha256 == sha(device)
        env.reset()
        solver, m = env.sim.solver, env.sim.model
        assert solver._tree_mu_along == solver._tree_mu_across == params["wall_friction"]
        ke = m.joint_target_ke.numpy()[m.joint_qd_start.numpy()[:m.joint_count] + 1]
        bend = WIRES["micro"][1] * params["wire_scale"]
        assert ke[0] == pytest.approx(bend * 2.35)
        assert ke[env.wire_nodes - 3] == pytest.approx(bend)
    assert solver._bore_mu == params["bore_friction"]
    from lumen.viewer import record

    replay = record.record(env, lambda _: [0.] * 4, steps=2)
    saved = record.save(replay, tmp_path / "paired.json")
    assert record.verify_device(env, record.load(saved, device_file=device))

@pytest.fixture
def other(tmp_path, flat):
    # Same parameters, different bytes: a physics comparison alone cannot catch it.
    path = tmp_path / "other.json"
    path.write_bytes(flat.read_bytes() + b" ")
    return path


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.filterwarnings("ignore:Using defaults")
def test_recorded_controls(flat, other, tmp_path, paired):
    import numpy as np
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer import record

    def make(path):
        return TreeNavEnv(straight_tube(), device_file=path, device="cpu",
                          catheter="straight" if paired else None)

    action = [.2134567, .012345] + ([0., 0.] if paired else [])
    run = record.record(make(flat), lambda _: action, steps=2)
    assert run["device_sha256"] == sha(flat)
    assert run["frames"][1]["action"] == np.asarray(action, np.float32).tolist()
    path = record.save(run, tmp_path / "run.json")
    for wrong in (None, other):
        with pytest.raises(ValueError, match="device file"):
            record.load(path, device_file=wrong)
        with pytest.raises(ValueError, match="device file"):
            record.verify_device(make(wrong), run)
    saved = record.load(path, device_file=flat)
    assert record.verify_device(make(flat), saved)
    saved["frames"][-1]["nodes"][0][0] += 1
    with pytest.raises(ValueError, match="replay mismatch"):
        record.verify_device(make(flat), saved)


@pytest.mark.filterwarnings("ignore:Using defaults")
def test_viewer_binding(flat, other, tmp_path, capsys):
    path, page = tmp_path / "run.json", tmp_path / "view.html"
    args = ["arch", "--out", str(page)]
    cli.view_main([*args, "--target", "carotid", "--run", "--steps", "2",
                   "--device-file", str(flat), "--save-run", str(path)])
    assert pr.read(path)["device_sha256"] == sha(flat)
    cli.view_main([*args, "--replay", str(path), "--device-file", str(flat)])
    assert page.stat().st_size > 0
    with pytest.raises(SystemExit):
        cli.view_main([*args, "--replay", str(path), "--device-file", str(other)])
    assert "device file" in capsys.readouterr().err

@pytest.mark.filterwarnings("ignore:Using defaults")
@pytest.mark.parametrize("name", ["neck-right-aca", "pair-left-m1"])
def test_agent_device_binding(flat, other, name):
    from lumen.agent import suite
    from lumen.agent.session import Session

    task = suite.task(name)
    env = task.make_env(device_file=flat)
    s = Session(task, env=env)
    s.act([.05, 0.] * (2 if task.pair_route else 1))
    ep = s.close().to_dict()
    assert ep["device_sha256"] == sha(flat)
    assert suite.score([ep]) == []
    assert suite.verify(ep, device_file=flat)["ok"]
    assert suite.verify(ep, env=env)["ok"]
    for kwargs in ({}, {"device_file": other}, {"env": task.make_env(device_file=other)}):
        result = suite.verify(ep, **kwargs)
        assert not result["ok"] and "device file" in str(result["errors"])
    ep["device_sha256"] = sha(other)
    assert "digest" in str(suite.verify(ep, device_file=other)["errors"])


@pytest.mark.filterwarnings("ignore:Using defaults")
def test_scripted_device_cli(flat, other, tmp_path, capsys):
    folder = tmp_path / "episodes"
    cli.agent_main(["run", "--model", "scripted", "--tasks", "pair-left-m1",
                    "--out", str(folder), "--device-file", str(flat)])
    path, = [p for p in folder.glob("*.json") if not p.name.startswith("._")]
    assert pr.read(path)["device_sha256"] == sha(flat)
    cli.agent_main(["verify", str(path), "--device-file", str(flat)])
    with pytest.raises(SystemExit) as exc:
        cli.agent_main(["verify", str(path), "--device-file", str(other)])
    assert exc.value.code == 1 and "device file" in capsys.readouterr().out

@pytest.mark.filterwarnings("ignore:Using defaults")
def test_wrong_file_rejected_before_starting_solver(flat, other, monkeypatch):
    from lumen.agent import suite
    from lumen.agent.session import AgentTask, episode_digest

    task = suite.SUITE[0]
    ep = dict(task=task.name, protocol=suite.AGENT_PROTOCOL, actions=[], outcome={},
              device_sha256=sha(flat), digest=episode_digest(task.name, [], {}, device_sha256=sha(flat)))
    monkeypatch.setattr(AgentTask, "make_env", lambda *a, **kw: pytest.fail("started solver"))
    assert "device file" in str(suite.verify(ep, device_file=other)["errors"])

@pytest.mark.parametrize("key,reason", [("source", "recording or hash"),
                                        ("recording_id", "duplicate recording_id"),
                                        ("run_id", "duplicate run ID")])
def test_resealed_source(flat, tmp_path, key, reason):
    from lumen.calibrated_device import load_device

    data = pr.read(flat)
    data.pop("sha256")
    data["holdout"][0]["source"][key] = "?" if key == "source" else data["fit"]["records"][0][key]
    data["sha256"] = pr.digest(data)
    pr.write(tmp_path / "bad", data)
    with pytest.raises(ValueError, match=reason):
        load_device(tmp_path / "bad")


def test_partial_fit(flat, tmp_path):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv, WIRES

    data = pr.read(flat)
    data.pop("sha256")
    fit = data["fit"]
    fit["parameters"]["wall_friction"] = 0.04
    fit["identifiability"]["wall_friction"].update(status="identified", gap_mm2=1.)
    data["fit_sha256"] = pr.digest(fit)
    data["sha256"] = pr.digest(data)
    pr.write(tmp_path / "partial", data)
    with pytest.warns(UserWarning, match="defaults.*bore_friction, wire_scale$"):
        env = TreeNavEnv(straight_tube(), device_file=tmp_path / "partial", catheter="straight")
    assert env.wall_friction == 0.04
    assert env.bend_stiffness == WIRES["micro"][1] and env._pair.profile.bore_friction == 0.1


def test_cli_refusals(tmp_path, flat, capsys):
    pr.write(tmp_path / "plan.json", {})
    for path, reason in [(tmp_path, "unsupported frozen method"), (flat.parent.parent, "fresh study")]:
        with pytest.raises(SystemExit):
            cli.calibrate_main(["--from-recording", str(path)])
        assert reason in capsys.readouterr().err
    data = pr.read(flat)
    data["lumen_version"] = "old"
    pr.write(tmp_path / "old", data)
    with pytest.raises(SystemExit):
        cli.view_main(["arch", "--run", "--target", "carotid", "--device-file", str(tmp_path / "old")])
    assert "version" in capsys.readouterr().err


def test_incompatible_paired_task_before_run(flat, tmp_path, capsys, monkeypatch):
    from lumen.agent import suite

    monkeypatch.setattr(suite, "run_scripted", lambda *a, **kw: pytest.fail("started batch"))
    with pytest.raises(SystemExit):
        cli.agent_main(["run", "--model", "scripted", "--tasks", "pair-arch", "pair-neck",
                        "--out", str(tmp_path), "--device-file", str(flat)])
    assert "pair-neck" in capsys.readouterr().err

@pytest.mark.parametrize("key,value", [("run_id", "c"), ("samples", 5.5), ("samples", 0),
                                       ("samples", 3002), ("max_mm", -1), ("max_mm", 0)])
def test_inconsistent_receipt(flat, tmp_path, key, value):
    from lumen.calibrated_device import load_device

    data = pr.read(flat)
    data.pop("sha256")
    result, = data["holdout"]
    if key == "run_id":
        result["source"][key] = value
    elif key == "samples":
        result[key] = value
        if value == 0:
            for arm in ("default", "fitted"):
                for metric in result[arm].values():
                    metric.update(count=0, mean_mm=None, max_mm=None)
    else:
        assert result["default"]["wire"]["mean_mm"] > 0
        result["default"]["wire"][key] = value
    data["sha256"] = pr.digest(data)
    pr.write(tmp_path / "bad", data)
    with pytest.raises(ValueError, match="device plan" if key == "run_id" else "device comparison"):
        load_device(tmp_path / "bad")


def test_bore_mismatch(flat, tmp_path):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer import record

    data = pr.read(flat)
    data.pop("sha256")
    fit = data["fit"]
    fit["parameters"]["bore_friction"] = 0.003
    fit["identifiability"]["bore_friction"].update(status="identified", gap_mm2=1.)
    data["fit_sha256"] = pr.digest(fit)
    data["sha256"] = pr.digest(data)
    path = tmp_path / "identified"
    pr.write(path, data)
    with pytest.warns(UserWarning, match="defaults.*wall_friction, wire_scale$"):
        env = TreeNavEnv(straight_tube(), device_file=path, device="cpu", catheter="straight")
    run = record.record(env, lambda _: [0.] * 4, steps=1)
    assert run["bore_friction"] == 0.003
    run["bore_friction"] = 0.1
    saved = record.save(run, tmp_path / "changed.json")
    with pytest.raises(ValueError, match="bore friction"):
        record.load(saved, device_file=path)


@pytest.mark.parametrize("size,field", [(None, "frame_size"), (384, "start_image_sha256")])
def test_stress_before_factory(flat, size, field, monkeypatch):
    from lumen.agent import suite
    from lumen.agent.session import AgentTask, DSAStressParams, episode_digest

    task = suite.SUITE[0]
    extra: dict = dict(stress=DSAStressParams().to_dict(), frame_size=size, device_sha256=sha(flat))
    ep = dict(task=task.name, protocol=suite.AGENT_PROTOCOL, actions=[], outcome={}, **extra,
              digest=episode_digest(task.name, [], {}, **extra))
    monkeypatch.setattr(AgentTask, "make_env", lambda *a, **kw: pytest.fail("started solver"))
    assert f"missing {field}" in str(suite.verify(ep, device_file=flat)["errors"])


def test_exclude_before_conversion():
    from lumen.agent import suite

    ranked = dict(agent="test", task=suite.SUITE[0].name, outcome=dict(progress=0.5))
    bad = dict(ranked, device_sha256="0" * 64, outcome=dict(progress=10**400))
    assert suite.score([bad, ranked]) == suite.score([ranked]) != []


def test_missing_solver(tmp_path, monkeypatch, capsys):
    import sys

    pr.write(tmp_path / "plan.json", dict(method=pr.METHOD, calibration=["a"], holdout=["b"]))
    pr.write(tmp_path / "a.json", pr.synthetic_run("a", "A", n=1))
    pr.write(tmp_path / "b.json", pr.synthetic_run("b", "B", "partial"))
    monkeypatch.setitem(sys.modules, "lumen.newton.sim", None)
    with pytest.raises(SystemExit):
        cli.calibrate_main(["--from-recording", str(tmp_path)])
    assert ".[solver]" in capsys.readouterr().err

@pytest.mark.filterwarnings("ignore:Using defaults")
def test_auto_before_device_file(flat, tmp_path, monkeypatch, capsys):
    from lumen.agent import suite
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv

    wide = straight_tube(radius=4.)
    assert TreeNavEnv(wide, wire="auto").wire == "0.035"
    with pytest.raises(ValueError, match="0.035"):
        TreeNavEnv(wide, wire="auto", device_file=flat)
    assert TreeNavEnv(wide, wire="auto", catheter="sl-10", device_file=flat).wire == "micro"
    monkeypatch.setattr(suite, "run_scripted", lambda *a, **kw: pytest.fail("started batch"))
    with pytest.raises(SystemExit):
        cli.agent_main(["run", "--model", "scripted", "--tasks", "tof-right-ica", "neck-left-cca",
                        "--out", str(tmp_path), "--device-file", str(flat)])
    assert "neck-left-cca" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore:Using defaults")
def test_recorded_settings(flat, tmp_path):
    from lumen.assets.procedural import straight_tube
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer import record

    env = TreeNavEnv(straight_tube(), device_file=flat)
    run = record.record(env, steps=1)
    for key in ("wall_friction", "bend_stiffness"):
        assert run[key] == getattr(env, key)
        for value in (True, None, run[key] * 0.95):
            path = record.save(dict(run, **{key: value}), tmp_path / f"{key}-{value}.json")
            with pytest.raises(ValueError, match=key):
                record.load(path, device_file=flat)

@pytest.mark.filterwarnings("ignore:Using defaults")
def test_unestimated_bore_binding(flat, tmp_path):
    from lumen.assets.procedural import straight_tube
    from lumen.catheter import BORE_FRICTION, Catheter
    from lumen.envs.tree_nav import TreeNavEnv
    from lumen.viewer import record

    with pytest.raises(ValueError, match="custom bore friction"):
        TreeNavEnv(straight_tube(), device_file=flat, catheter=Catheter(bore_friction=0.02))
    env = TreeNavEnv(straight_tube(), device_file=flat, catheter="straight")
    replay = record.record(env, lambda _: [0.] * 4, steps=1)
    assert replay["bore_friction"] == BORE_FRICTION
    for value in (0.02, True, "0.1", None):
        changed = dict(replay, bore_friction=value)
        if value is None:
            del changed["bore_friction"]
        with pytest.raises(ValueError, match="bore friction"):
            record.load(record.save(changed, tmp_path / "replay.json"), device_file=flat)
