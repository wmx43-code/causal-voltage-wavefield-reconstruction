"""Review-18 item 7: sensitivity of the bounded-noise prefix-overlap count to the noise radius.

Replicates r6c_源址相容性与波场投影/overlap.py exactly (same pairs, same clean-signal
reconstruction, same 100-ms horizon) but evaluates several per-channel radii:
  paper   : max(4*max|q|, 6*RMS(q))   (value used in the manuscript)
  max1    : 1*max|q|                  (observed pre-event noise envelope)
  rms3    : 3*RMS(q)
  max2    : 2*max|q|
Also cross-tabulates overlap with the r6c (AC-Compat) timely-release outcome.
Read-only on frozen folders; writes only to this folder.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
R6C = OUT.parent / "r6c_源址相容性与波场投影"
sys.path.append("F:/claude1/tmp/review4/runtime")
sys.path.insert(0, str(R6C))
import numpy as np
from blind_data import generator  # evaluator-side generator (noise injector)

RADII = {
    "paper": lambda dx: np.maximum(4 * np.max(abs(dx), axis=0), 6 * np.sqrt(np.mean(abs(dx) ** 2, axis=0))),
    "max2": lambda dx: 2 * np.max(abs(dx), axis=0),
    "rms3": lambda dx: 3 * np.sqrt(np.mean(abs(dx) ** 2, axis=0)),
    "max1": lambda dx: np.max(abs(dx), axis=0),
}


def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    root = R6C / "cohort"
    schedule = read(root / "schedule.csv")
    good = {r["packet"] for r in read(root / "integrations.csv") if r["status"] == "ok"}
    scores = {r["case"]: r for r in read(R6C / "blind_scores.csv")}
    inj = generator.simulator.previous.rc.RealLBNLNoiseInjector()
    rows = []
    for r in schedule:
        if r["arm"] != "pulse" or r["packet"] not in good:
            continue
        h = next(a for a in schedule if a["arm"] == "held" and a["seed"] == r["seed"] and a["grid"] == r["grid"])
        if h["packet"] not in good:
            continue
        with np.load(root / "packets" / (r["packet"] + ".npz")) as zp, np.load(root / "packets" / (h["packet"] + ".npz")) as zh:
            p, hv, pre, pc = zp["u"], zh["u"], zp["pu"], zp["pc"]
            nv, na = inj.sample_real_noise(len(pre.T), len(pre) + len(p), np.random.default_rng(int(r["seed"])), native_scale=True)

            def clean(v):
                return (abs(v) - nv[len(pre):]) * np.exp(1j * (np.angle(v) - na[len(pre):]))

            dv = abs(clean(p) - clean(hv))
            di = abs(zp["c"] - zh["c"])
        end = float(r["duration"]) + float(r["on_delay"])
        until = int(np.floor((end + 0.100) / 0.02 + 1e-9)) + 1
        row = dict(grid=r["grid"], case=r["packet"], held=h["packet"])
        for name, f in RADII.items():
            rv = (dv / (2 * (f(pre - pre.mean(0)) + 1e-12))).max(1)
            ri = (di / (2 * (f(pc - pc.mean(0)) + 1e-12))).max(1)
            ratio = np.maximum(rv, ri)
            row[f"overlap_{name}"] = int(ratio[:until].max() <= 1)
        sc = scores.get(r["packet"], {})
        row["r6_delay"] = sc.get("r6_delay", "")
        rows.append(row)
    with open(OUT / "prefix_radius_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print("pairs", n)
    for name in RADII:
        ov = [x for x in rows if x[f"overlap_{name}"]]
        print(name, "overlap", len(ov), "/", n)


if __name__ == "__main__":
    main()
