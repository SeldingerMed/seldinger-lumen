"""Optional embedded bend_test / feed_forces admission (phantom_capture.admit).

Both records are optional top-level run keys, hashed with the whole run by the
parent. Existing rows, units and the single inlet channel are unchanged.
"""

import copy

import pytest

from lumen.experiments.phantom_capture import AdmissionError, admit, synthetic_run

SHA = "a" * 64
SHA2 = "b" * 64


def _bend():
    return {
        "recording_id": "rec-1",
        "tool_id": "wire-0",
        "site": "fixture_tip_load_cell",
        "positive_direction": "+Y toward load",
        "tare_n": 0.002,
        "calibration_id": "cal-bend-1",
        "calibration_sha256": SHA,
        "free_length_mm": 40.0,
        "load_position_mm": 40.0,
        "load_n": 0.05,
        "orientation": "horizontal, gravity -Y",
        "deflection_position_mm": 40.0,
        "deflection_mm": 3.2,
        "t_s": 0.04,
    }


def _tool(tool_id, baseline, site):
    return {
        "tool_id": tool_id,
        "site": site,
        "positive_direction": "toward phantom",
        "tare_n": 0.01,
        "calibration_id": "cal-feed-1",
        "calibration_sha256": SHA2,
        "baseline_recording_id": baseline,
    }


def _feed(run, tools=("wire", "catheter")):
    ts = [r["t_s"] for r in run["rows"]]
    ids = {"wire": "wire-0", "catheter": "cath-0"}
    sites = {"wire": "wire_drive_load_cell", "catheter": "catheter_drive_load_cell"}
    out = {"recording_id": run["metadata"]["recording_id"], "tools": {}}
    for k in tools:
        t = _tool(ids[k], f"base-{k}", sites[k])
        t["samples"] = [
            {"t_s": x, "force_n": (None if i == 1 else 0.1 * i)} for i, x in enumerate(ts)
        ]
        out["tools"][k] = t
    return out


def _with(**extra):
    run = synthetic_run("run-1", "rec-1", variant="straight")
    run.update(extra)
    return run


def _wire_only(**extra):
    run = synthetic_run("run-1", "rec-1", variant="partial")
    run.update(extra)
    return run


# ---------------------------------------------------------------- optional


def test_absent_records_still_admit_and_rows_unchanged():
    run = _with()
    before = copy.deepcopy(run["rows"])
    assert admit(run) == before


def test_valid_records_admit_and_are_preserved():
    run = _with(bend_test=_bend())
    run["feed_forces"] = _feed(run)
    snap = copy.deepcopy(run)
    rows = admit(run)
    assert run == snap and rows is run["rows"]


def test_null_record_rejected():
    for key in ("bend_test", "feed_forces"):
        with pytest.raises(AdmissionError):
            admit(_with(**{key: None}))


# -------------------------------------------------------------- bend_test


@pytest.mark.parametrize(
    "key",
    list(_bend()),
)
def test_bend_missing_key_rejected(key):
    b = _bend()
    del b[key]
    with pytest.raises(AdmissionError):
        admit(_with(bend_test=b))


def test_bend_extra_key_or_non_dict_rejected():
    b = _bend()
    b["note"] = "x"
    with pytest.raises(AdmissionError):
        admit(_with(bend_test=b))
    with pytest.raises(AdmissionError):
        admit(_with(bend_test=[_bend()]))


@pytest.mark.parametrize(
    "key,val",
    [
        ("recording_id", "rec-2"),
        ("tool_id", "wire-9"),
        ("tool_id", ""),
        ("site", "inlet_axial"),
        ("site", " "),
        ("positive_direction", ""),
        ("orientation", ""),
        ("calibration_id", "unknown"),
        ("calibration_id", ""),
        ("calibration_sha256", "A" * 64),
        ("calibration_sha256", "a" * 63),
        ("calibration_sha256", "g" * 64),
        ("tare_n", True),
        ("tare_n", float("nan")),
        ("tare_n", "0"),
        ("load_n", 0.0),
        ("load_n", float("inf")),
        ("load_n", False),
        ("free_length_mm", 0.0),
        ("free_length_mm", -1.0),
        ("free_length_mm", 1e13),
        ("load_position_mm", 0.0),
        ("load_position_mm", 40.5),
        ("deflection_position_mm", 0.0),
        ("deflection_position_mm", 41.0),
        ("deflection_mm", float("nan")),
        ("deflection_mm", None),
        ("deflection_mm", "3"),
        ("t_s", -0.02),
        ("t_s", 0.09),  # after last row (rows end at 0.08)
        ("t_s", True),
        ("t_s", float("nan")),
    ],
)
def test_bend_bad_value_rejected(key, val):
    b = _bend()
    b[key] = val
    with pytest.raises(AdmissionError):
        admit(_with(bend_test=b))


def test_bend_signed_load_and_deflection_and_integer_numbers_ok():
    b = _bend()
    b.update(load_n=-0.05, deflection_mm=-3, tare_n=0, free_length_mm=40, load_position_mm=20)
    admit(_with(bend_test=b))


def test_bend_tool_id_may_be_catheter_id_when_paired():
    b = _bend()
    b["tool_id"] = "cath-0"
    admit(_with(bend_test=b))


def test_bend_catheter_tool_id_without_catheter_rejected():
    run = _wire_only()
    b = _bend()
    b["tool_id"] = "cath-0"
    run["bend_test"] = b
    with pytest.raises(AdmissionError):
        admit(run)


def test_bend_does_not_touch_inlet_requirements():
    run = _with(bend_test=_bend())
    del run["metadata"]["inlet_sensor"]
    with pytest.raises(AdmissionError):
        admit(run)  # rows still carry inlet_force_n


# ------------------------------------------------------------ feed_forces


def test_wire_only_feed_admits_with_wire_alone():
    run = _wire_only()
    run["feed_forces"] = _feed(run, tools=("wire",))
    admit(run)


def test_paired_run_requires_both_tools():
    run = _with()
    run["feed_forces"] = _feed(run, tools=("wire",))
    with pytest.raises(AdmissionError):
        admit(run)


def test_wire_only_run_rejects_catheter_entry():
    run = _wire_only()
    run["feed_forces"] = _feed(run)
    with pytest.raises(AdmissionError):
        admit(run)


def test_feed_top_level_keys_strict():
    run = _with()
    f = _feed(run)
    f["extra"] = 1
    run["feed_forces"] = f
    with pytest.raises(AdmissionError):
        admit(run)
    f = _feed(run)
    del f["recording_id"]
    run["feed_forces"] = f
    with pytest.raises(AdmissionError):
        admit(run)
    run["feed_forces"] = _feed(run)
    run["feed_forces"]["recording_id"] = "rec-2"
    with pytest.raises(AdmissionError):
        admit(run)
    run["feed_forces"] = _feed(run)
    run["feed_forces"]["tools"]["inlet"] = run["feed_forces"]["tools"]["wire"]
    with pytest.raises(AdmissionError):
        admit(run)


@pytest.mark.parametrize("tool", ["wire", "catheter"])
@pytest.mark.parametrize(
    "key",
    [
        "tool_id",
        "site",
        "positive_direction",
        "tare_n",
        "calibration_id",
        "calibration_sha256",
        "baseline_recording_id",
        "samples",
    ],
)
def test_feed_missing_tool_key_rejected(tool, key):
    run = _with()
    f = _feed(run)
    del f["tools"][tool][key]
    run["feed_forces"] = f
    with pytest.raises(AdmissionError):
        admit(run)


@pytest.mark.parametrize(
    "key,val",
    [
        ("tool_id", "cath-0"),  # wrong tool's id
        ("site", "inlet_axial"),
        ("site", ""),
        ("positive_direction", ""),
        ("tare_n", float("nan")),
        ("tare_n", True),
        ("calibration_id", "uncalibrated"),
        ("calibration_sha256", "xyz"),
        ("baseline_recording_id", "rec-1"),  # own recording
        ("baseline_recording_id", ""),
        ("extra", 1),
    ],
)
def test_feed_bad_wire_value_rejected(key, val):
    run = _with()
    f = _feed(run)
    f["tools"]["wire"][key] = val
    run["feed_forces"] = f
    with pytest.raises(AdmissionError):
        admit(run)


def test_feed_baseline_must_be_distinct_from_own_per_tool():
    run = _with()
    f = _feed(run)
    f["tools"]["catheter"]["baseline_recording_id"] = "rec-1"
    run["feed_forces"] = f
    with pytest.raises(AdmissionError):
        admit(run)


def test_feed_samples_must_match_row_times_exactly():
    run = _with()
    n = len(run["rows"])
    for mutate in (
        lambda s: s.pop(),
        lambda s: s.append({"t_s": 9.0, "force_n": 0.0}),
        lambda s: s.reverse(),
        lambda s: s[2].update(t_s=s[2]["t_s"] + 1e-9),
        lambda s: s[0].pop("force_n"),
        lambda s: s[0].update(extra=1),
        lambda s: s.__setitem__(0, [0.0, 0.0]),
    ):
        f = _feed(run)
        mutate(f["tools"]["catheter"]["samples"])
        run["feed_forces"] = f
        with pytest.raises(AdmissionError):
            admit(run)
    assert n > 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0.1", 1e13])
def test_feed_force_value_strict(bad):
    run = _with()
    f = _feed(run)
    f["tools"]["wire"]["samples"][0]["force_n"] = bad
    run["feed_forces"] = f
    with pytest.raises(AdmissionError):
        admit(run)


def test_feed_signed_force_zero_and_null_ok_and_all_null_ok():
    run = _with()
    f = _feed(run)
    for i, s in enumerate(f["tools"]["wire"]["samples"]):
        s["force_n"] = [-0.2, 0.0, None, 3, -1e-6][i % 5]
    for s in f["tools"]["catheter"]["samples"]:
        s["force_n"] = None
    run["feed_forces"] = f
    admit(run)


def test_feed_leaves_inlet_force_and_units_untouched():
    run = _with()
    run["feed_forces"] = _feed(run)
    run["metadata"]["units"] = dict(run["metadata"]["units"], feed_force_n="N")
    with pytest.raises(AdmissionError):
        admit(run)
    run["metadata"]["units"].pop("feed_force_n")
    admit(run)


def test_changed_sensor_certificate_refused_before_holdout(tmp_path):
    pytest.importorskip("newton")
    from lumen.experiments import phantom_replay as pr

    run = _with(bend_test=_bend())
    run["feed_forces"] = _feed(run)
    pr.write(tmp_path / "plan.json", dict(method=pr.METHOD, calibration=["run-1"], holdout=["new"]))
    path = tmp_path / "run-1.json"
    pr.write(path, run)
    frozen = pr.calibrate(tmp_path)
    assert pr.read(tmp_path / "fit.json")["records"][0]["source"] == pr.digest(run)
    run["feed_forces"]["tools"]["wire"]["calibration_sha256"] = "c" * 64
    path.unlink()
    pr.write(path, run)
    with pytest.raises(ValueError, match="calibration source changed"):
        pr.evaluate(tmp_path, frozen)
