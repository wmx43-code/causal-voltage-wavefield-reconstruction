"""Review-18 item 5: VI-Dyn (r5) on the post-freeze fresh confirmation cohort (seed 202612051).

The 938-record nominal benchmark was also used to diagnose r2-r4 before r5 was frozen,
so the never-seen 310-record cohort is the clean blind check. Pooled hidden-bus RMSE
ratio = sqrt(sum size*bb^2 / sum size*ref^2) over fault records; seed-cluster bootstrap.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
d = pd.read_csv(OUT.parent / "r5" / "results" / "r5全新独立确认.csv")
f = d[d.kind == "fault"].copy()
for c in ("bb", "V", "VI"):
    f[c + "_sse"] = f[c]  # columns are per-record SSE over size cells
rng = np.random.default_rng(20261204)
rows = []
for g, x in list(f.groupby("grid")) + [("ALL", f)]:
    r_vi = np.sqrt(x.bb_sse.sum() / x.VI_sse.sum())
    r_v = np.sqrt(x.bb_sse.sum() / x.V_sse.sum())
    seeds = x.seed.unique()
    grp = {s: x[x.seed == s] for s in seeds}
    boots = []
    for _ in range(2000):
        pick = rng.choice(seeds, len(seeds))
        b = pd.concat([grp[s] for s in pick])
        boots.append(np.sqrt(b.bb_sse.sum() / b.VI_sse.sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append(dict(grid=g, faults=len(x), seeds=len(seeds), bb_mpu=1000 * np.sqrt(x.bb_sse.sum() / x["size"].sum()),
                     vidyn_over_V=r_v, vidyn_over_VI=r_vi, ci_lo=lo, ci_hi=hi,
                     wrong1=int(x.wrong1.sum()), contains1=int(x.contains1.sum())))
t = pd.DataFrame(rows)
print(t.round(3).to_string())
t.to_csv(OUT / "fresh_r5_confirmation_summary.csv", index=False)

