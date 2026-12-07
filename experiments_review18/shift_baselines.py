"""Label-trained baselines under operating-point shift (model mismatch between labels and test).

Training sets are the nominal-OP labeled records of learning_curve.py:
  '48'  : the 48 (IBR30: 28) development records of main Table II
  '384' : the Stage-C training set (non-test pool P + benchmark T, capped at 384)
Test: faults of the shifted-OP cohort (r5_真实运行点偏移验证/cohort), scored separately on its
nominal records ('名义') and its truly shifted records ('真偏移'); same cohort, same seeds draw.
VI-Dyn per-record SSE comes from r5_true_shift_scores.csv (column bb).

usage: python shift_baselines.py [--workers 7]
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import sys, json, time, argparse
from pathlib import Path
sys.path.append('F:/claude1/tmp/review4/runtime')
OUT = Path(__file__).resolve().parent
V8 = OUT.parent
sys.path.insert(0, str(OUT))
import numpy as np
import learning_curve as lc

SHIFT = V8 / 'r5_真实运行点偏移验证'
ROOT = SHIFT / 'cohort'
RES = OUT / 'shift_baselines'


def build_shift_cache(g):
    import run_strong_baselines as rsb  # noqa: F401  (sets sys.path)
    from run_gru_vi import load_records, vi_boundary_features, load_truth
    from runtime_r5 import CachedNetwork, load_public
    import pandas as pd
    f = lc.CACHE / f'{g}_shift.npz'
    if f.exists(): return
    mode = pd.read_csv(SHIFT / 'r5_true_shift_scores.csv').set_index('case')['mode']
    p = load_public(g); net = CachedNetwork(p)
    hidden = np.setdiff1d(np.arange(len(p['u0'])), p['obs'])
    X, Y, meta = [], [], []
    for r in load_records(ROOT, g):
        if str(r.packet) not in mode.index: continue
        X.append(vi_boundary_features(net, ROOT, r)); Y.append(load_truth(ROOT, r)[:, hidden])
        meta.append((str(r.packet), int(r.seed), str(r.arm), 'shift' if mode[str(r.packet)] == '真偏移' else 'nominal'))
    np.savez(f, X=np.stack(X).astype(np.float64), Y=np.stack(Y), meta=np.array(meta))


def run(task):
    g, size, epochs = task
    dst = RES / f'{g}_{size}.json'
    if dst.exists(): return str(dst), 0
    tic = time.time()
    X, Y, pool, tag, packet, seed, arm = lc.load(g)
    with np.load(lc.CACHE / f'{g}_shift.npz') as z:
        Xs, Ys, ms = z['X'], z['Y'], z['meta']
    s_packet, s_seed, s_arm, s_mode = ms.T
    s_seed = s_seed.astype(np.int64)
    assert not set(seed.tolist()) & set(s_seed.tolist()), 'seed overlap with training pools'
    P = np.flatnonzero(pool == 'P'); T = np.flatnonzero(pool == 'T')
    orderP = lc.nested_order(P, tag, seed, 20261204, first_tag='dev')
    if size == '48':
        n = int((tag[P] == 'dev').sum()) if g == 'IBR30' else 48
        tr = lc.take(orderP, n)
    else:
        tr = lc.take(orderP + lc.nested_order(T, tag, seed, 20261209), lc.CAP)  # = Stage C training set
    n0 = len(X)
    Xall = np.concatenate([X, Xs]); Yall = np.concatenate([Y, Ys])
    seed_all = np.concatenate([seed, s_seed])
    fault = np.isin(s_arm, ['clear', 'trip'])
    out = dict(grid=g, size=size, n_train=len(tr))
    tests = {m: n0 + np.flatnonzero(fault & (s_mode == m)) for m in ('nominal', 'shift')}
    models, info = _fit(Xall, Yall, tr, seed_all, epochs)
    out.update(info)
    out['per_mode'] = {}
    for m, idx in tests.items():
        sse = {k: float(sum(np.sum((mod.predict(Xall[i:i + 1])[0] - Yall[i]) ** 2) for i in idx)) for k, mod in models.items()}
        out['per_mode'][m] = dict(n_test=len(idx), n_cells=int(sum(Yall[i].size for i in idx)),
                                  packets=[str(s_packet[i - n0]) for i in idx], sse=sse)
    out['elapsed_s'] = round(time.time() - tic, 1)
    RES.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1), encoding='utf8')
    return str(dst), out['elapsed_s']


def _fit(X, Y, tr, seed, epochs):
    """Same recipe as learning_curve.fit_predict (validation = every fourth seed)."""
    import run_strong_baselines as rsb
    from e21_shred_baseline import GRU_SHRED
    seeds = sorted(set(seed[tr].tolist()))
    val = np.isin(seed[tr], seeds[::4])
    Xtr, Ytr = X[tr], Y[tr]
    models, info = {}, {'n_val': int(val.sum())}
    for L in (1, 3):
        m = rsb.Ridge(L)
        info[f'ridge_L{L}_lambda'] = m.fit(Xtr[~val], Ytr[~val], Xtr[val], Ytr[val])['lam']
        m.refit_all(Xtr, Ytr); models[f'ridge_L{L}'] = m
    if epochs:
        gru = GRU_SHRED(X.shape[-1], Y.shape[-1])
        info['gru_best_epoch'] = gru.fit(Xtr[~val], Ytr[~val], Xtr[val], Ytr[val], epochs=epochs)['best_epoch']
        models['gru'] = gru
    return models, info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=7); ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--grids', nargs='+', default=lc.GRIDS)
    a = ap.parse_args()
    from multiprocessing import Pool
    with Pool(min(a.workers, len(a.grids)), maxtasksperchild=1) as pool:
        list(pool.imap_unordered(build_shift_cache, a.grids))
    print('shift cache ready', flush=True)
    big = {'WECC': 0, 'IEEE118': 1, 'IEEE39': 2, 'IEEE14': 3, 'IBR30': 4}
    tasks = sorted([(g, s, a.epochs) for g in a.grids for s in ('384', '48')], key=lambda t: (t[1] == '48', big[t[0]]))
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run, tasks): print(*r, flush=True)
