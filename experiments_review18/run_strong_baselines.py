"""Review-18 supplementary same-channel (V+I) supervised baselines.

Answers reviewer item 1 (is GRU-VI a straw man?). Two label-trained comparators on
the exact Ohm's-law known boundary K used by VI-Dyn (r5), same dev sets, same
seed-based validation split and the same 458 nominal-OP test faults as
supplementary_vi_baseline/run_gru_vi.py:

  * Ridge-VI(L): causal linear MMSE map from the last L frames of
    [|p_K|-|p_K,pre|, angle(p_K/p_K,pre)] to hidden-bus magnitude deviations.
    lambda chosen on the validation seeds, then refit on all dev records.
    L = 1 and L = 3 are both reported (pre-specified, no selection on test).
  * GRU-VI-long: identical GRU-SHRED recipe but 1200 epochs instead of 240
    (the 240-epoch runs all reported best_epoch == 240, i.e. not converged).

Read-only on frozen directories; writes only to this folder.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

RUNTIME_SITE = Path("F:/claude1/tmp/review4/runtime")
if RUNTIME_SITE.is_dir():
    sys.path.append(str(RUNTIME_SITE))

OUT = Path(__file__).resolve().parent
V8 = OUT.parent
R5 = V8 / "r5"
sys.path.insert(0, str(R5))
sys.path.insert(0, str(R5 / "core"))
sys.path.insert(0, str(V8))
sys.path.insert(0, str(V8 / "supplementary_vi_baseline"))
sys.path.insert(0, str(V8.parent / "E21_强非线性端口与三维时空图波模型"))

import numpy as np
import pandas as pd
from build_banks import dev_root
from evaluate_v8 import collections
from runtime_r5 import CachedNetwork, load_public
from e21_shred_baseline import GRU_SHRED
from run_gru_vi import load_records, vi_boundary_features, load_truth

GRIDS = ["IEEE14", "IEEE39", "IEEE118", "IBR30", "WECC"]
LAMBDAS = [10.0 ** k for k in range(-4, 5)]
GRU_EPOCHS = int(os.environ.get("GRU_EPOCHS", "1200"))


def lagged(X: np.ndarray, L: int) -> np.ndarray:
    """X: (B, T, d) -> (B, T, L*d) causal stack [x_t, x_{t-1}, ...], zero-padded."""
    out = [X]
    for k in range(1, L):
        sh = np.zeros_like(X)
        sh[:, k:, :] = X[:, :-k, :]
        out.append(sh)
    return np.concatenate(out, axis=2)


class Ridge:
    def __init__(self, L: int):
        self.L = L

    def _design(self, X):
        F = lagged(X, self.L)
        F = F.reshape(-1, F.shape[-1]) / self.scale
        return np.hstack([F, np.ones((len(F), 1))])

    def fit(self, Xtr, Ytr, Xva, Yva):
        self.scale = np.maximum(lagged(Xtr, self.L).reshape(-1, Xtr.shape[-1] * self.L).std(0), 1e-6)
        A = self._design(Xtr)
        y = Ytr.reshape(-1, Ytr.shape[-1])
        G, b = A.T @ A, A.T @ y
        I = np.eye(len(G))
        I[-1, -1] = 0.0
        Av = self._design(Xva)
        yv = Yva.reshape(-1, Yva.shape[-1])
        errs = {}
        for lam in LAMBDAS:
            W = np.linalg.solve(G + lam * len(A) * 1e-3 * I, b)
            errs[lam] = float(np.mean((Av @ W - yv) ** 2))
        self.lam = min(errs, key=errs.get)
        return dict(lam=self.lam, val_rmse={str(k): float(np.sqrt(v)) for k, v in errs.items()})

    def refit_all(self, X, Y):
        self.scale = np.maximum(lagged(X, self.L).reshape(-1, X.shape[-1] * self.L).std(0), 1e-6)
        A = self._design(X)
        y = Y.reshape(-1, Y.shape[-1])
        I = np.eye(A.shape[1])
        I[-1, -1] = 0.0
        self.W = np.linalg.solve(A.T @ A + self.lam * len(A) * 1e-3 * I, A.T @ y)

    def predict(self, X):
        T = X.shape[1]
        return (self._design(X) @ self.W).reshape(X.shape[0], T, -1)


def main() -> None:
    t0 = time.perf_counter()
    cmp_df = pd.read_csv(R5 / "results" / "组件与静态基线.csv")
    cmp_new = cmp_df[(cmp_df["set"] == "new") & (cmp_df["kind"] == "fault")]
    gru240 = pd.read_csv(V8 / "supplementary_vi_baseline" / "gru_vi_summary.csv").set_index("grid")
    colls = [(t, r) for t, r in collections() if t.startswith("new")]
    rows = []
    for g in GRIDS:
        tg = time.perf_counter()
        p = load_public(g)
        net = CachedNetwork(p)
        hidden = np.setdiff1d(np.arange(len(p["u0"])), p["obs"])
        dev = dev_root(g)
        dev_recs = load_records(dev, g)
        X_dev = np.stack([vi_boundary_features(net, dev, r) for r in dev_recs])
        Y_dev = np.stack([load_truth(dev, r)[:, hidden] for r in dev_recs])
        seeds = sorted(set(r.seed for r in dev_recs))
        val = np.array([r.seed in seeds[::4] for r in dev_recs])

        models, info = {}, {}
        for L in (1, 3):
            m = Ridge(L)
            info[f"ridge_L{L}"] = m.fit(X_dev[~val], Y_dev[~val], X_dev[val], Y_dev[val])
            m.refit_all(X_dev, Y_dev)
            models[f"ridge_L{L}"] = m
        gru = GRU_SHRED(X_dev.shape[-1], len(hidden))
        info["gru_long"] = gru.fit(X_dev[~val], Y_dev[~val], X_dev[val], Y_dev[val], epochs=GRU_EPOCHS)
        models["gru_long"] = gru

        sse = {k: 0.0 for k in models}
        n = 0
        cnt = 0
        for tag, root in colls:
            for r in load_records(root, g):
                if r.arm not in ("clear", "trip"):
                    continue
                x = vi_boundary_features(net, root, r)[None]
                y = load_truth(root, r)[:, hidden]
                for k, m in models.items():
                    sse[k] += float(np.sum((m.predict(x)[0] - y) ** 2))
                n += y.size
                cnt += 1
        vid = float(cmp_new[(cmp_new["grid"] == g) & (cmp_new["model"] == "bb")]["rmse"].iloc[0])
        row = dict(grid=g, dev_records=len(dev_recs), train_records=int((~val).sum()),
                   val_records=int(val.sum()), fault_events=cnt, vidyn_rmse=vid,
                   gru240_rmse=float(gru240.loc[g, "gru_vi_fault_rmse"]))
        for k in models:
            row[f"{k}_rmse"] = float(np.sqrt(sse[k] / n))
            row[f"vidyn_over_{k}"] = vid / row[f"{k}_rmse"]
        row["gru_long_best_epoch"] = info["gru_long"]["best_epoch"]
        row["ridge_L1_lambda"] = info["ridge_L1"]["lam"]
        row["ridge_L3_lambda"] = info["ridge_L3"]["lam"]
        row["elapsed_s"] = round(time.perf_counter() - tg, 1)
        rows.append(row)
        (OUT / f"info_{g}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(row), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "strong_baselines_summary.csv", index=False)
    print(f"done {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
