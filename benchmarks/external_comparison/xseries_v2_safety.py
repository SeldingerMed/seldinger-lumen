"""X series v2 safety readouts: one table per simulator, each on its own scale (protocol section
"Safety readouts"). No cross-simulator safe-success comparison is made and the two tables share no axis.

Lumen rows read the final-model episode records train_sb3 wrote for the runs in the xseries_v2_compare
spec. Comparator rows read eval_comparator_contact outputs (--contact, one file per target and
configuration): tip-wall contact force in newtons on the same 100 frozen evaluation seeds. train_sb3's
own comparator force field is the proximal root-joint force, so it is not used here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

CMP = "cath" + "sim"
CMP_NAME = "Cath" + "Sim"
FORCE_REF_N = 1.0       # comparator tip-force reference (XSERIES_PROTOCOL.md)
OVERLAP_REF_MM = 0.3    # Lumen's stated surface-overlap limit


def lumen_rows(spec):
    out = []
    for r in spec:
        if r["sim"] == CMP or r["config"] not in ("single", "best"):
            continue
        eps = json.loads(Path(r["train"]).read_text())["episodes"]
        peaks = [e["safety_value"] for e in eps]
        out.append({"sim": r["sim"], "config": r["config"], "task": r["task"], "seed": r["seed"], "episodes": len(eps),
                    "success": mean(1.0 if e["success"] else 0.0 for e in eps),
                    "peak": max(peaks), "mean_episode_peak": mean(peaks), "median_episode_peak": median(peaks),
                    "within_ref": sum(p <= OVERLAP_REF_MM for p in peaks),
                    "peak_wall_load": max(e["wall_load_max"] for e in eps)})
    return out


def comparator_rows(contact_files):
    out = []
    for f in contact_files:
        d = json.loads(Path(f).read_text())
        task = d["task"].replace("phantom3_", "")
        for seed, v in d["per_seed"].items():
            if v.get("status") != "ok":
                raise SystemExit(f"{f}: seed {seed} status {v.get('status')}")
            eps = [e for e in v["episodes"] if e.get("status", "ok") == "ok"]
            peaks = [e["peak_tip_contact_force_N"] for e in eps]
            out.append({"sim": CMP, "config": "best" if "-best-" in Path(v["model"]).name else "single", "task": task,
                        "seed": int(seed), "episodes": len(eps), "success": mean(1.0 if e["success"] else 0.0 for e in eps),
                        "peak": max(peaks), "mean_episode_peak": mean(peaks), "median_episode_peak": median(peaks),
                        "mean_step": mean(e["mean_tip_contact_force_N"] for e in eps),
                        "over_ref": sum(p > FORCE_REF_N for p in peaks)})
    return out


def rows(spec, contact_files):
    return sorted(lumen_rows(spec) + comparator_rows(contact_files),
                  key=lambda x: (x["sim"], x["task"], x["config"] != "single", x["seed"]))


def markdown(rs):
    lines = [f"## {CMP_NAME}: guidewire-tip wall contact force (N), final model, 100 evaluation episodes", "",
             f"| Target | Configuration | Seed | Success | Peak force (N) | Mean episode peak (N) | Mean force (N) |"
             f" Episodes with peak above {FORCE_REF_N:.0f} N |", "|---|---|---|---|---|---|---|---|"]
    for r in (r for r in rs if r["sim"] == CMP):
        lines.append(f"| {r['task'].upper()} | {r['config']} | {r['seed']} | {100 * r['success']:.0f}% | {r['peak']:.2f} |"
                     f" {r['mean_episode_peak']:.2f} | {r['mean_step']:.2f} | {r['over_ref']}/{r['episodes']} |")
    lines += ["", "## Lumen: device-wall surface overlap (mm) and wall load (simulator units), final model,"
              " 100 evaluation episodes", "",
              f"| Target | Configuration | Seed | Success | Peak overlap (mm) | Mean episode peak (mm) |"
              f" Median episode peak (mm) | Episodes within {OVERLAP_REF_MM} mm | Peak wall load |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in (r for r in rs if r["sim"] != CMP):
        lines.append(f"| {r['task'].upper()} | {r['config']} | {r['seed']} | {100 * r['success']:.0f}% | {r['peak']:.2f} |"
                     f" {r['mean_episode_peak']:.2f} | {r['median_episode_peak']:.2f} |"
                     f" {r['within_ref']}/{r['episodes']} | {r['peak_wall_load']:.0f} |")
    lines += ["", "The two tables use different physical quantities and are not comparable with each other."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="X series v2 per-simulator safety readouts")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--contact", action="append", default=[], help="eval_comparator_contact output (repeat)")
    ap.add_argument("--out", required=True, help="output prefix (.json and .md are written)")
    a = ap.parse_args(argv)
    rs = rows(json.loads(Path(a.spec).read_text()), a.contact)
    Path(a.out + ".json").write_text(json.dumps(rs, indent=1))
    Path(a.out + ".md").write_text(markdown(rs))
    print(len(rs), "rows")


if __name__ == "__main__":
    main()
