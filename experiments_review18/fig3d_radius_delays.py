"""Review-18 follow-up: first bounded-noise disjoint delay per pulse/held pair, for two radii.

Same pairs, clean-signal reconstruction and 100-ms horizon as r6c overlap.py.
  paper : max(4*max|q|, 6*RMS(q))   -> must reproduce r6c/blind_prefix_overlap.csv
  max1  : 1*max|q|                  (observed pre-event noise envelope)
Read-only on frozen folders; writes fig3d_radius_delays.csv in this folder.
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
from blind_data import generator

RADII = {
    "paper": lambda dx: np.maximum(4 * np.max(abs(dx), axis=0), 6 * np.sqrt(np.mean(abs(dx) ** 2, axis=0))),
    "max1": lambda dx: np.max(abs(dx), axis=0),
}


def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    root = R6C / "cohort"
    schedule = read(root / "schedule.csv")
    good = {r["packet"] for r in read(root / "integrations.csv") if r["status"] == "ok"}
    ref = {r["case"]: r for r in read(R6C / "blind_prefix_overlap.csv")}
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
        row = dict(grid=r["grid"], case=r["packet"])
        for name, f in RADII.items():
            rv = (dv / (2 * (f(pre - pre.mean(0)) + 1e-12))).max(1)
            ri = (di / (2 * (f(pc - pc.mean(0)) + 1e-12))).max(1)
            ratio = np.maximum(rv, ri)
            dist = np.flatnonzero(ratio > 1)
            row[f"overlap_{name}"] = int(ratio[:until].max() <= 1)
            row[f"delay_{name}_ms"] = (20 * dist[0] - 1000 * end) if len(dist) else ""
        o = ref[r["packet"]]
        assert int(o["overlap"]) == row["overlap_paper"], r["packet"]
        if o["first_disjoint_delay_ms"] not in ("", "None"):
            assert abs(float(o["first_disjoint_delay_ms"]) - float(row["delay_paper_ms"])) < 1e-6, r["packet"]
        rows.append(row)
    with open(OUT / "fig3d_radius_delays.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name in RADII:
        d = np.array([float(x[f"delay_{name}_ms"]) for x in rows if x[f"delay_{name}_ms"] != ""])
        print(name, "pairs", len(rows), "overlap", sum(x[f"overlap_{name}"] for x in rows),
              "never disjoint", len(rows) - len(d), "median delay", np.median(d), "<=100ms", int((d <= 100).sum()))


if __name__ == "__main__":
    main()
