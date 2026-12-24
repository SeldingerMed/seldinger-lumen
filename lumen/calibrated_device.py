"""Load a local phantom fit. Keep source identifiers out of navigation records."""

from pathlib import Path
import re
import warnings

from lumen import __version__
from lumen.experiments import phantom_replay as replay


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
        _check_sources(fit["records"], data["holdout"])
    except (KeyError, TypeError, OverflowError, RecursionError, OSError) as exc:
        raise ValueError(f"invalid device file: {exc}") from exc
    return fit["parameters"], sha


def _check_sources(records, holdout):
    if not all(isinstance(split, list) and 1 <= len(split) <= 32 for split in (records, holdout)):
        raise ValueError("missing device study records")
    all_runs = records + [h["source"] for h in holdout]
    for rec in all_runs:
        if not (isinstance(rec["recording_id"], str) and rec["recording_id"].strip()
                and all(re.fullmatch("[0-9a-f]{64}", rec[k]) for k in ("source", "motion", "setup"))):
            raise ValueError("invalid device recording or hash")
    replay.validate_plan(dict(method=replay.METHOD, calibration=[r["run_id"] for r in records],
                              holdout=[h["source"]["run_id"] for h in holdout]))
    replay.distinct(all_runs)
    for result in holdout:
        for tool in replay.TOOLS:
            for arm in ("default", "fitted"):
                metric = result[arm][tool]
                count, mean = metric["count"], metric["mean_mm"]
                if not (type(count) is int and 0 <= count <= result["samples"]
                        and count == result["default"][tool]["count"]
                        and (type(mean) in (int, float) and mean >= 0 if count else mean is None)):
                    raise ValueError("invalid device comparison")


def settings(path, paired):
    params, sha = load_device(path)
    names = {"wall_friction", "wire_scale"}
    if paired:
        names.add("bore_friction")
    missing = sorted(names - params.keys())
    if missing:
        warnings.warn("Using defaults for unestimated parameters: " + ", ".join(missing), stacklevel=3)
    return params, sha

def check_binding(record, sha):
    """No record without a device may be verified as calibrated, or vice versa."""
    if "device_sha256" in record or sha is not None:
        if sha is None or record.get("device_sha256") != sha:
            raise ValueError("missing or mismatched device file (expected the recorded SHA-256)")
