"""Discrete identification on the CPU fork. All lengths are in mm."""

from itertools import product

import numpy as np

from lumen.experiments.phantom_capture import synthetic_run
from lumen.experiments.phantom_solver import DEFAULTS, bounds, replay

# Model assumption per camera coordinate, not an instrument specification.
SIGMA_MM = 0.05


def synthetic_track(run_id, parameters, *, seed, paired=True, advance=1.5, roll=0):
    """Drive a fresh Newton replay, then simulate a shifted, noisy camera with gaps."""
    run = synthetic_run(run_id, "synthetic-" + run_id, n=1)
    meta = run["metadata"]
    del meta["inlet_sensor"]
    meta["measured_xy_source"] = "synthetic planar tracker"
    rows = run["rows"] = []
    for i in range(53):
        distance = min(i, 60 - i)
        rows.append(
            dict(
                t_s=round(i * 0.02, 3),
                wire=[round(advance * distance, 6), roll * distance],
                catheter=[distance, 0] if paired else None,
                command=None,
                inlet_force_n=None,
            )
        )
    sim = replay(rows, meta["signs"], parameters=parameters)
    rng = np.random.default_rng(seed)
    for i, (row, state) in enumerate(zip(rows, sim, strict=True)):
        xy = {}
        for tool, phase in (("wire", 5), ("catheter", 8)):
            point = state[tool]
            xy[tool] = None
            if point is not None and i % 11 != phase:
                xy[tool] = (np.asarray(point) + rng.normal([0.3, -0.2], SIGMA_MM)).tolist()
        row.update(
            measured_xy=xy,
            visibility={k: v is not None for k, v in xy.items()},
            confidence=dict.fromkeys(xy),
        )
    return run


def simulate(run, parameters=None):
    if parameters and run["rows"][0]["catheter"] is None:
        parameters = {k: v for k, v in parameters.items() if k != "bore_friction"}
    return replay(run["rows"], run["metadata"]["signs"], parameters=parameters)


def grid(paired):
    limits = bounds(paired)
    lo, hi = limits["wire_scale"]
    axes = {
        "wall_friction": [
            limits["wall_friction"][0],
            DEFAULTS["wall_friction"],
            limits["wall_friction"][1],
        ],
        "wire_scale": [lo, 1.0, round((1 + hi) / 2, 2), hi],
    }
    if paired:
        axes["bore_friction"] = list(map(float, np.geomspace(*limits["bore_friction"], 5)))
    return axes


def _loss(run, prediction):
    # Compare trajectory shape, not the unknown camera origin. A track with
    # a single point has no shape information. Never fill gaps or swap tools.
    loss = 0.0
    count = 0
    for tool in ("wire", "catheter"):
        residual = [
            np.subtract(row["measured_xy"][tool], step[tool])
            for row, step in zip(run["rows"], prediction, strict=True)
            if row["measured_xy"][tool] is not None and step[tool] is not None
        ]
        if len(residual) >= 6:  # require at least 100 ms of observed motion per track
            loss += float(np.sum((residual - np.mean(residual, axis=0)) ** 2))
            count += 2 * (len(residual) - 1)
    return loss, count


def identify(trials):
    """Profile each parameter over all settings of the others, including defaults."""
    paired = any(run["rows"][0]["catheter"] is not None for run, _ in trials)
    axes = grid(paired)
    candidates = [dict(zip(axes, values)) for values in product(*axes.values())]
    scores = np.zeros(len(candidates))
    count = 0
    for run, default in trials:
        loss, n = _loss(run, default)
        count += n
        if not n:
            continue
        # Cache scalar losses per distinct setting for this maneuver only.
        keys = tuple(bounds(run["rows"][0]["catheter"] is not None))
        losses = {tuple(DEFAULTS[k] for k in keys): loss}
        for i, params in enumerate(candidates):
            key = tuple(params[k] for k in keys)
            if key not in losses:
                losses[key] = _loss(run, simulate(run, params))[0]
            scores[i] += losses[key]
    best = int(np.argmin(scores))
    chosen = candidates[best]
    estimates, report = {}, {}
    for k in axes:
        alternative = min(s for s, p in zip(scores, candidates) if p[k] != chosen[k])
        gap = float(alternative - scores[best])
        if gap <= 9 * SIGMA_MM**2:
            status = "unidentified"
        elif scores[best] > count * (2 * SIGMA_MM) ** 2:
            status = "poor_fit"
        else:
            status = "identified"
            estimates[k] = chosen[k]
        report[k] = dict(status=status, gap_mm2=gap)
    # The point replayed with unidentified axes at default must itself be
    # supported. A well-separated conditional winner may rely on a nuisance
    # value that the measurements could not distinguish from other values.
    deployed = {k: estimates.get(k, DEFAULTS[k]) for k in axes}
    fallback = scores[candidates.index(deployed)]
    if fallback > min(scores[best] + 9 * SIGMA_MM**2, count * (2 * SIGMA_MM) ** 2):
        for k in estimates:
            report[k]["status"] = "unidentified"
        estimates.clear()
    return estimates, report
