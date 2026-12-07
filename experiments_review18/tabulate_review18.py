"""Review-18 tabulations from existing frozen outputs (read-only)."""
from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path(__file__).resolve().parent
V8 = OUT.parent
R6C = V8 / "r6c_源址相容性与波场投影"

# Item 7: overlap vs actual timely release (r6c = AC-Compat)
d = pd.read_csv(OUT / "prefix_radius_sensitivity.csv")
d["delay"] = pd.to_numeric(d.r6_delay, errors="coerce")
d["timely"] = (d.delay <= 100 + 1e-9) & (d.delay >= 0)
print("== item 7 ==")
print("timely total", int(d.timely.sum()), "/", len(d))
for k in ["paper", "max2", "rms3", "max1"]:
    o = d[d["overlap_" + k] == 1]
    print(k, "overlap", len(o), "timely among overlap", int(o.timely.sum()), "per grid", o.groupby("grid").size().to_dict())

# Item 2: first-frame candidate-set size on Blind A faults
s = pd.read_csv(R6C / "blind_scores.csv")
f = s[s.kind == "fault"].copy()
n_bus = {"IEEE14": 14, "IEEE39": 39, "IEEE118": 118, "IBR30": 39, "WECC": 243}
f["n"] = f.grid.map(n_bus)
print("== item 2 ==")
rows = []
for g, x in list(f.groupby("grid")) + [("ALL", f)]:
    r = dict(grid=g, faults=len(x))
    for v in ("r5", "r6"):
        r[f"{v}_mean"] = x[f"{v}_size"].mean()
        r[f"{v}_median"] = x[f"{v}_size"].median()
        r[f"{v}_p90"] = x[f"{v}_size"].quantile(0.9)
        r[f"{v}_frac_median"] = (x[f"{v}_size"] / x.n).median()
        r[f"{v}_unique_ok"] = int(x[f"{v}_unique"].sum())
        r[f"{v}_wrong1"] = int(x[f"{v}_wrong"].sum())
        r[f"{v}_contains1"] = int(x[f"{v}_contains"].sum())
        r[f"{v}_le5_contains"] = int(((x[f"{v}_size"] <= 5) & (x[f"{v}_contains"] == 1)).sum())
    rows.append(r)
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.round(3).to_string())
t.to_csv(OUT / "source_set_size_blindA.csv", index=False)

# Item 11: integration failures per cohort
print("== item 11 ==")
for name, p in [("BlindA r6c", R6C / "cohort"), ("BlindB r8", V8 / "r8_多站恢复与五项独立复验" / "cohort")]:
    try:
        sch = pd.read_csv(p / "schedule.csv")
        it = pd.read_csv(p / "integrations.csv")
        m = sch.merge(it, on="packet", how="left")
        bad = m[m.status != "ok"]
        cols = [c for c in ("grid", "configuration", "arm", "bus", "status") if c in m.columns]
        print(name, "planned", len(m), "failed", len(bad))
        print(bad[cols].to_string())
    except Exception as e:  # noqa
        print(name, "ERR", e)
