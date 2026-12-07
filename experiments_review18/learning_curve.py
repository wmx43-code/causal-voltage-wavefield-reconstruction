"""Learning curve of the label-trained same-channel baselines (Ridge-VI, GRU-VI).

Same features, models, lambda grid, validation rule and GRU recipe (1200 epochs) as
run_strong_baselines.py, which produced main Table II with 48 labeled records per grid.

Labeled pools (per grid):
  P  = dev (the 48/28 records of Table II) + replay0 + replay1 + evaluation/修复后验证.
       None of these is a test cohort of the paper.
  T  = evaluation/新队列0..2 (Table II test set: 458 faults).
  C  = r5/confirmation_cohort (post-freeze cohort, 150 faults).

Stage A (no test labels): nested training subsets of P (dev first, then seed groups in a
         fixed random order), sizes 48, 96, 192, all; scored on all T faults.
Stage B (cross-fitting): T split into 4 seed-grouped folds; for each fold train on
         P + the other three folds (nested, P first), size min(384, available);
         score the held-out fold; pooled over folds.
Stage C: train on P + all of T (capped at 384) and score the C faults.
Blind cohorts A/B are never read.

usage: python learning_curve.py [--workers 7] [--stages A B C]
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

CACHE = OUT / 'lc_cache'
RES = OUT / 'learning_curve'
GRIDS = ['IEEE14', 'IEEE39', 'IEEE118', 'IBR30', 'WECC']
SIZES = [48, 96, 192]
CAP = 384


def roots(g):
    from build_banks import dev_root
    P = [('dev', dev_root(g)),
         ('replay0', V8.parent / '三步因果物理反演_独立研究' / '队列0'),
         ('replay1', V8.parent / '三步因果物理反演_独立研究' / '队列1'),
         ('fixcheck', V8 / 'evaluation' / '修复后验证')]
    T = [(f'new{i}', V8 / 'evaluation' / f'新队列{i}') for i in range(3)]
    C = [('conf', V8 / 'r5' / 'confirmation_cohort')]
    return P, T, C


def build_cache(g):
    """Features/truth for every labeled record of grid g (computed once)."""
    import run_strong_baselines as rsb  # sets sys.path for r5 / baseline helpers
    from run_gru_vi import load_records, vi_boundary_features, load_truth
    from runtime_r5 import CachedNetwork, load_public
    f = CACHE / f'{g}.npz'
    if f.exists(): return
    p = load_public(g); net = CachedNetwork(p)
    hidden = np.setdiff1d(np.arange(len(p['u0'])), p['obs'])
    X, Y, meta = [], [], []
    P, T, C = roots(g)
    for pool, items in (('P', P), ('T', T), ('C', C)):
        for tag, root in items:
            for r in load_records(root, g):
                X.append(vi_boundary_features(net, root, r)); Y.append(load_truth(root, r)[:, hidden])
                meta.append((pool, tag, str(r.packet), int(r.seed), str(r.arm)))
    CACHE.mkdir(exist_ok=True)
    np.savez(f, X=np.stack(X).astype(np.float64), Y=np.stack(Y), meta=np.array(meta))


def load(g):
    with np.load(CACHE / f'{g}.npz') as z:
        X, Y, meta = z['X'], z['Y'], z['meta']
    pool, tag, packet, seed, arm = meta.T
    return X, Y, pool, tag, packet, seed.astype(np.int64), arm


def nested_order(idx, tag, seed, rng_seed, first_tag=None):
    """Seed groups in fixed random order; groups with tag == first_tag come first (original order)."""
    first = [int(i) for i in idx if tag[i] == first_tag]  # original record order (reproduces Table II)
    groups = {}
    for i in idx:
        if tag[i] != first_tag: groups.setdefault((tag[i], seed[i]), []).append(int(i))
    rest = list(groups)
    rng = np.random.default_rng(rng_seed)
    rest = [rest[j] for j in rng.permutation(len(rest))]
    return first + [i for k in rest for i in groups[k]]


def take(order, n):
    return np.array(order[:n])


def fit_predict(X, Y, tr, seed, test_idx, gru_epochs):
    import run_strong_baselines as rsb
    from e21_shred_baseline import GRU_SHRED
    seeds = sorted(set(seed[tr].tolist()))
    val = np.isin(seed[tr], seeds[::4])
    Xtr, Ytr = X[tr], Y[tr]
    out, info = {}, {}
    for L in (1, 3):
        m = rsb.Ridge(L)
        info[f'ridge_L{L}_lambda'] = m.fit(Xtr[~val], Ytr[~val], Xtr[val], Ytr[val])['lam']
        m.refit_all(Xtr, Ytr)
        out[f'ridge_L{L}'] = m
    if gru_epochs:
        gru = GRU_SHRED(X.shape[-1], Y.shape[-1])
        info['gru_best_epoch'] = gru.fit(Xtr[~val], Ytr[~val], Xtr[val], Ytr[val], epochs=gru_epochs)['best_epoch']
        out['gru'] = gru
    sse = {}
    for k, m in out.items():
        sse[k] = float(sum(np.sum((m.predict(X[i:i + 1])[0] - Y[i]) ** 2) for i in test_idx))
    return sse, info, int(val.sum())


def run(task):
    stage, g, arg, epochs = task
    dst = RES / f'{stage}_{g}_{arg}.json'
    if dst.exists(): return str(dst), 0
    tic = time.time()
    X, Y, pool, tag, packet, seed, arm = load(g)
    fault = np.isin(arm, ['clear', 'trip'])
    P = np.flatnonzero(pool == 'P'); T = np.flatnonzero(pool == 'T')
    Tf = np.flatnonzero((pool == 'T') & fault); Cf = np.flatnonzero((pool == 'C') & fault)
    orderP = nested_order(P, tag, seed, 20261204, first_tag='dev')
    # Stage B folds: seed groups of T, four folds, fixed assignment
    tg = sorted({(tag[i], seed[i]) for i in T}); rng = np.random.default_rng(7)
    fold_of = {k: f for k, f in zip([tg[j] for j in rng.permutation(len(tg))], np.arange(len(tg)) % 4)}
    fold = np.array([fold_of.get((tag[i], seed[i]), -1) for i in range(len(X))])
    if stage == 'A':
        n = len(P) if arg == 'all' else int(arg)
        if n > len(P): return str(dst), -1
        if g == 'IBR30' and arg == '48': n = int((tag[P] == 'dev').sum())  # Table II used all 28 IBR dev records
        tr = take(orderP, n); test = Tf
    elif stage == 'B':
        k = int(arg)
        rest = nested_order(T[fold[T] != k], tag, seed, 20261205 + k)
        order = orderP + rest
        tr = take(order, min(CAP, len(order))); test = Tf[fold[Tf] == k]
    else:
        order = orderP + nested_order(T, tag, seed, 20261209)
        tr = take(order, min(CAP, len(order))); test = Cf
    assert not set(tr) & set(test)
    sse, info, nval = fit_predict(X, Y, tr, seed, test, epochs)
    res = dict(stage=stage, grid=g, arg=arg, n_train=len(tr), n_val=nval,
               train_from_T=int((pool[tr] == 'T').sum()), n_test=len(test),
               n_cells=int(sum(Y[i].size for i in test)), sse=sse, test_packets=[f'{tag[i]}/{packet[i]}' for i in test],
               elapsed_s=round(time.time() - tic, 1), **info)
    RES.mkdir(exist_ok=True)
    dst.write_text(json.dumps(res, indent=1), encoding='utf8')
    return str(dst), res['elapsed_s']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=7); ap.add_argument('--stages', nargs='+', default=['A', 'B', 'C'])
    ap.add_argument('--grids', nargs='+', default=GRIDS); ap.add_argument('--epochs', type=int, default=1200)
    ap.add_argument('--cache-only', action='store_true')
    a = ap.parse_args()
    from multiprocessing import Pool
    with Pool(min(a.workers, len(a.grids)), maxtasksperchild=1) as pool:
        list(pool.imap_unordered(build_cache, a.grids))
    for g in a.grids:  # leakage check: no simulation seed shared between pools
        _, _, pool_, _, _, seed_, _ = load(g)
        sp, st, sc = (set(seed_[pool_ == k].tolist()) for k in 'PTC')
        print(g, 'P', (pool_ == 'P').sum(), 'T', (pool_ == 'T').sum(), 'C', (pool_ == 'C').sum(),
              'seed overlap P&T', len(sp & st), 'P&C', len(sp & sc), 'T&C', len(st & sc), flush=True)
    print('cache ready', flush=True)
    if a.cache_only: sys.exit()
    tasks = []
    for g in a.grids:
        if 'A' in a.stages: tasks += [('A', g, str(n), a.epochs) for n in SIZES] + [('A', g, 'all', a.epochs)]
        if 'B' in a.stages: tasks += [('B', g, str(k), a.epochs) for k in range(4)]
        if 'C' in a.stages: tasks += [('C', g, 'max', a.epochs)]
    big = {'WECC': 0, 'IEEE118': 1, 'IEEE39': 2, 'IEEE14': 3, 'IBR30': 4}
    tasks.sort(key=lambda t: ({'B': 0, 'C': 1, 'A': 2}[t[0]], big[t[1]]))
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run, tasks): print(*r, flush=True)
