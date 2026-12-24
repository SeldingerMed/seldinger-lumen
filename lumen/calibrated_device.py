"""Load a local phantom fit. Keep source identifiers out of navigation records."""

import math
from pathlib import Path
import re
import warnings

from lumen import __version__
from lumen.experiments import phantom_replay as replay
from lumen.experiments.phantom_capture import MAX_RUN_LENGTH


def load_device(path):
    """Return only identified settings and the SHA-256 of the same bytes we parsed."""
    try:
        data, sha = replay.read_with_hash(Path(path))
        if not isinstance(data, dict) or data.get("lumen_version") != __version__:
            raise ValueError(f"device file requires Lumen version {__version__}")
        if data.pop("sha256", None) != replay.digest(data):
            raise ValueError("device file hash mismatch")
        fit = data.get("fit")
        if not isinstance(fit, dict) or data.get("fit_sha256") != replay.digest(fit):
            raise ValueError("device fit hash mismatch")
        if fit.get("method") != replay.METHOD or not isinstance(fit.get("identifiability"), dict):
            raise ValueError("unsupported device fit")
        replay._check_fit(fit, "bore_friction" in fit["identifiability"])
        _check_sources(fit, data["holdout"], data.get("plan_metadata", {}))
    except (KeyError, TypeError, OverflowError, RecursionError, OSError) as exc:
        raise ValueError(f"invalid device file: {exc}") from exc
    return fit["parameters"], sha


def _check_sources(fit, holdout, metadata):
    records = fit["records"]
    if not isinstance(records, list) or not isinstance(holdout, list):
        raise ValueError("missing device study records")
    all_runs = records + [h["source"] for h in holdout]
    for rec in all_runs:
        if not (isinstance(rec["recording_id"], str) and rec["recording_id"].strip()
                and all(re.fullmatch("[0-9a-f]{64}", rec[k]) for k in ("source", "motion", "setup"))):
            raise ValueError("invalid device recording or hash")
    plan = dict(method=replay.METHOD, calibration=[r["run_id"] for r in records],
                holdout=[h["source"]["run_id"] for h in holdout])
    replay.validate_plan(plan)
    if (not isinstance(metadata, dict) or plan.keys() & metadata.keys()
            or replay.digest(plan | metadata) != fit["plan"]):
        raise ValueError("device plan does not match frozen fit")
    replay.distinct(all_runs)
    for result in holdout:
        samples = result["samples"]
        if type(samples) is not int or not 1 <= samples <= MAX_RUN_LENGTH:
            raise ValueError("invalid device comparison sample count")
        for tool in replay.TOOLS:
            for arm in ("default", "fitted"):
                metric = result[arm][tool]
                count = metric["count"]
                if not (type(count) is int and 0 <= count <= samples
                        and count == result["default"][tool]["count"]
                        and _valid_errors(count, metric["mean_mm"], metric["max_mm"])):
                    raise ValueError("invalid device comparison")


def _valid_errors(count, mean, peak):
    if not count:
        return mean is None and peak is None
    if not all(type(v) in (int, float) and v >= 0 for v in (mean, peak)):
        return False
    # The producer sums floating-point errors before dividing by count.
    return (mean <= peak or math.isclose(mean, peak, rel_tol=1e-12)) and (
        peak <= count * mean or math.isclose(peak, count * mean, rel_tol=1e-12))


def settings(path, paired):
    params, sha = load_device(path)
    missing = sorted(replay.bounds(paired).keys() - params.keys())
    if missing:
        warnings.warn("Using defaults for unestimated parameters: " + ", ".join(missing), stacklevel=3)
    return params, sha


def check_binding(record, sha):
    """No record without a device may be verified as calibrated, or vice versa."""
    if "device_sha256" in record or sha is not None:
        if sha is None or record.get("device_sha256") != sha:
            raise ValueError("missing or mismatched device file (expected the recorded SHA-256)")
