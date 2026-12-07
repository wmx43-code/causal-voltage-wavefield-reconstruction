"""One-at-a-time sensitivity of the hand-set constants on the DEVELOPMENT benchmark only.

Development benchmark = evaluation/新队列0..2 (938 records, native noise), the records behind
main Table I Panel A. No blind cohort is read. Frozen code folders are read-only: the
constants are swapped by exec-ing patched source text into fresh module namespaces.

Estimator (r5/core/bb_receiver.py):   FLOOR 0.005 (eq. whiten), MARGIN 0.35 (candidate set),
                                      PI 2.0 (mixing weights pi_s).
Decision layer (r6c mechanism.py / load_filter.py): KEPS 2 (the 2*eps in eq. compat, A_gamma,
                                      invisibility), LEVEL 0.01 (eq. loadpen).

usage: python constant_sensitivity.py est|dec  [--workers 6] [--grids ...]
Output: sensitivity/<layer>_<config>_<grid>.csv (one row per record), resumable.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys, csv, argparse, time
sys.path.append('F:/claude1/tmp/review4/runtime')
import numpy as np

HERE = Path(__file__).resolve().parent
V8 = HERE.parent
R5 = V8 / 'r5'
R6C = V8 / 'r6c_源址相容性与波场投影'
OUT = HERE / 'sensitivity'
COHORTS = [V8 / 'evaluation' / ('新队列' + str(i)) for i in range(3)]
GRIDS = ['IEEE14', 'IEEE39', 'IEEE118', 'IBR30', 'WECC']

EST = {'base': dict(FLOOR=0.005, MARGIN=0.35, PI=2.0)}
for x in (0.001, 0.0025, 0.01, 0.02): EST[f'floor{x:g}'] = dict(EST['base'], FLOOR=x)
for x in (0.15, 0.25, 0.5, 0.75): EST[f'margin{x:g}'] = dict(EST['base'], MARGIN=x)
for x in (0.5, 1.0, 4.0, 8.0): EST[f'pi{x:g}'] = dict(EST['base'], PI=x)
DEC = {'base': dict(KEPS=2.0, LEVEL=0.01)}
for x in (1.0, 1.5, 3.0, 4.0): DEC[f'keps{x:g}'] = dict(DEC['base'], KEPS=x)
for x in (1e-4, 1e-3, 0.05, 0.1): DEC[f'level{x:g}'] = dict(DEC['base'], LEVEL=x)


def patch(module, path, swaps):
    src = path.read_text(encoding='utf8')
    for old, new, count in swaps:
        assert src.count(old) == count, (path.name, old, src.count(old))
        src = src.replace(old, new)
    exec(compile(src, str(path) + ' [sensitivity patch]', 'exec'), module.__dict__)


def setup(layer):
    if layer == 'est':
        for p in (V8, R5 / 'core', R5): sys.path.insert(0, str(p))
        import bb_receiver
        patch(bb_receiver, R5 / 'core' / 'bb_receiver.py', [
            ('axis=0)/2.0),0.005)', 'axis=0)/2.0),_FLOOR)', 1),
            ('0.35*float(rss.min())', '_MARGIN*float(rss.min())', 1),
            ('wm=np.exp(-2.0*(', 'wm=np.exp(-_PI*(', 1)])
        import runtime_r5
        runtime_r5.Receiver = bb_receiver.Receiver  # Engine.open uses the patched class
        return bb_receiver, runtime_r5.Engine
    for p in (V8, R5 / 'core', R5, R6C): sys.path.insert(0, str(p))
    import mechanism, load_filter
    patch(mechanism, R6C / 'mechanism.py', [
        ('cost <= cost.min()+2*eps', 'cost <= cost.min()+_KEPS*eps', 1),
        ('np.linalg.norm(x)<=2*eps', 'np.linalg.norm(x)<=_KEPS*eps', 1),
        ('absolute.append(cost<=2*eps)', 'absolute.append(cost<=_KEPS*eps)', 1)])
    patch(load_filter, R6C / 'load_filter.py', [('(t+1)**2)/.01)', '(t+1)**2)/_LEVEL)', 2)])
    import runtime  # r6c; imports the patched classes from sys.modules
    assert runtime.LoadTest is load_filter.LoadTest
    return (mechanism, load_filter), runtime.Engine


def read(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def records(g):
    for c in COHORTS:
        ok = {a['packet'] for a in read(c / 'integrations.csv') if a['status'] == 'ok'}
        for a in read(c / 'schedule.csv'):
            if a['grid'] == g and a['packet'] in ok: yield c, a


def run(task):
    layer, name, g = task
    dst = OUT / f'{layer}_{name}_{g}.csv'
    if dst.exists(): return str(dst), 0.0
    mods, Engine = setup(layer)
    cfg = (EST if layer == 'est' else DEC)[name]
    for m in (mods if isinstance(mods, tuple) else (mods,)):
        for k, v in cfg.items(): setattr(m, '_' + k, v)
    sys.path.append(str(V8 / 'evaluation'))
    from ac_kcl_cut import harmonic
    E = Engine(g); N = E.N
    VI = harmonic(E.p['Ybus'], N.known)
    hidden = np.setdiff1d(np.arange(N.n), N.o); bid = list(E.p['bus_id'])
    rows = []; tic = time.time()
    for c, a in records(g):
        name_ = a['packet']
        with np.load(c / 'packets' / (name_ + '.npz')) as p: pre, pc, V, I = (p[k] for k in ('pu', 'pc', 'u', 'c'))
        with np.load(c / 'truth' / (name_ + '.npz')) as z: truth = z['v']
        r = E.open(pre, pc)
        pts = []; src = []; offs = []; lo = []; hi = []; line = []; vi = []
        for v, cc in zip(V, I):
            q = r.step(v, cc)
            pts.append(q['point']); src.append(q['source']); offs.append(q['off'])
            lo.append(q['lo']); hi.append(q['hi']); line.append(q['line'])
            probe = N.probes_at(v, cc)
            vi.append(VI @ (abs(probe[N.probes]) - abs(r.preprobe[N.probes])))
        pts = np.array(pts); src = np.array(src); offs = np.array(offs); lo = np.array(lo); hi = np.array(hi)
        line = np.array(line); vi = np.array(vi)
        dv = abs(V) - r.rv; stv = dv @ N.H.T
        j = bid.index(int(a['source']))
        edge = [-1, *E.p['edge_id']].index(int(a['line']))
        on = 1 + int(np.floor(float(a['on_delay']) / .02 + 1e-9))
        end = float(a['on_delay']) + float(a['duration'])
        off = min(128, 1 + int(np.floor(end / .02 + 1e-9)))
        T = truth[:, hidden]
        row = dict(cohort=c.name, case=a['packet'], grid=g, mode=a['configuration'], kind=a['kind'], arm=a['arm'],
                   seed=a['seed'], nh=len(hidden))
        for key, y in (('bb', pts), ('V', stv), ('VI', vi)):
            e = (y[:, hidden] - T) ** 2
            row[key] = float(e.sum()); row[key + '_rec'] = float(e[off:].sum())
        for k in (1, 5):
            m = src[min(on + k - 1, 127)]
            row[f'unique{k}'] = int(m.sum() == 1 and m[j]); row[f'wrong{k}'] = int(m.sum() == 1 and not m[j])
            row[f'contains{k}'] = int(m[j]); row[f'size{k}'] = int(m.sum())
        tt, hh = np.unravel_index(T.argmin(), T.shape); kw = hidden[hh]; tv = float(T[tt, hh])
        row.update(nadir=tv, nadir_cov=int(lo[tt, kw] <= tv <= hi[tt, kw]), nadir_err=float(abs(pts[tt, kw] - tv)))
        eq = next((set(x) for x in N.classes if edge in x), {edge})
        row.update(false_trip=int(not line[:, 0].all()), line_ok=int(set(np.flatnonzero(line[-1])) == eq))
        first = np.flatnonzero(offs >= 0)
        row['delay_ms'] = (.02 * first[0] - end) * 1000 if len(first) else ''
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    tmp = dst.with_suffix('.part')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(dst)
    return str(dst), time.time() - tic


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('layer', choices=['est', 'dec'])
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--grids', nargs='+', default=GRIDS)
    ap.add_argument('--configs', nargs='+')
    a = ap.parse_args()
    names = a.configs or list((EST if a.layer == 'est' else DEC))
    order = {'WECC': 0, 'IEEE118': 1, 'IBR30': 2, 'IEEE39': 3, 'IEEE14': 4}
    tasks = sorted([(a.layer, n, g) for n in names for g in a.grids], key=lambda t: (order[t[2]], t[1] != 'base'))
    if a.workers == 1:
        for t in tasks: print(*run(t), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(a.workers, maxtasksperchild=1) as pool:
            for res in pool.imap_unordered(run, tasks): print(*res, flush=True)
