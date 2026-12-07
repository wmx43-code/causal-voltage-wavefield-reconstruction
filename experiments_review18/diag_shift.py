"""Diagnose why nominal-trained Ridge-VI scores poorly on the shifted-OP cohort (even its nominal records)."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import sys
from pathlib import Path
sys.path.append('F:/claude1/tmp/review4/runtime')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import numpy as np, pandas as pd
import learning_curve as lc
import run_strong_baselines as rsb

g = sys.argv[1] if len(sys.argv) > 1 else 'WECC'
X, Y, pool, tag, packet, seed, arm = lc.load(g)
with np.load(lc.CACHE / f'{g}_shift.npz') as z:
    Xs, Ys, ms = z['X'], z['Y'], z['meta']
s_packet, s_seed, s_arm, s_mode = ms.T
P = np.flatnonzero(pool == 'P'); fault = np.isin(arm, ['clear', 'trip'])
Tf = np.flatnonzero((pool == 'T') & fault)
sf = np.isin(s_arm, ['clear', 'trip'])
orderP = lc.nested_order(P, tag, seed, 20261204, first_tag='dev')
tr = lc.take(orderP, 48 if g != 'IBR30' else int((tag[P] == 'dev').sum()))
seeds = sorted(set(seed[tr].tolist())); val = np.isin(seed[tr], seeds[::4])
m = rsb.Ridge(3); m.fit(X[tr][~val], Y[tr][~val], X[tr][val], Y[tr][val]); m.refit_all(X[tr], Y[tr])
print(g, 'lambda', m.lam, 'X', X.shape, 'Xs', Xs.shape, 'Y', Y.shape, 'Ys', Ys.shape)

def summ(name, Xa, Ya):
    pr = m.predict(Xa)
    e = (pr - Ya) ** 2
    nd = Xa.shape[-1] // 2
    print(f'{name:14s} n={len(Xa):3d} ridgeRMSE={1000*np.sqrt(e.mean()):7.2f}mpu  pre-frames(0:48) RMSE={1000*np.sqrt(e[:, :48].mean()):6.2f}'
          f'  |Y|rms={1000*np.sqrt((Ya**2).mean()):6.2f}  Y[0]max={1000*np.abs(Ya[:, 0]).max():6.2f}'
          f'  dv pre-std={1000*Xa[:, :48, :nd].std():6.3f} da pre-std={1000*Xa[:, :48, nd:].std():6.3f}'
          f'  da |last|={np.abs(Xa[:, -1, nd:]).mean():7.4f}  dv rms={1000*np.sqrt((Xa[:, :, :nd]**2).mean()):6.2f}')
    return e

eT = summ('bench faults', X[Tf], Y[Tf])
eN = summ('shift-nominal', Xs[sf & (s_mode == 'nominal')], Ys[sf & (s_mode == 'nominal')])
eS = summ('shift-shifted', Xs[sf & (s_mode == 'shift')], Ys[sf & (s_mode == 'shift')])
eP = summ('train(P48)', X[tr], Y[tr])
# per-frame error profile (every 8 frames)
prof = lambda e: ' '.join(f'{1000*np.sqrt(e[:, t].mean()):5.1f}' for t in range(0, e.shape[1], 8))
print('frame idx     ', ' '.join(f'{t:5d}' for t in range(0, eT.shape[1], 8)))
print('bench err     ', prof(eT)); print('shift-nom err ', prof(eN)); print('shift-sh err  ', prof(eS))
# same for |Y|
profY = lambda Ya: ' '.join(f'{1000*np.sqrt((Ya[:, t]**2).mean()):5.1f}' for t in range(0, Ya.shape[1], 8))
print('bench |Y|     ', profY(Y[Tf])); print('shift-nom |Y| ', profY(Ys[sf & (s_mode == 'nominal')]))
nd = X.shape[-1] // 2
profA = lambda Xa: ' '.join(f'{np.abs(Xa[:, t, nd:]).mean():5.3f}' for t in range(0, Xa.shape[1], 8))
print('bench |da|    ', profA(X[Tf])); print('shift-nom |da|', profA(Xs[sf & (s_mode == 'nominal')]))
profV = lambda Xa: ' '.join(f'{1000*np.abs(Xa[:, t, :nd]).mean():5.1f}' for t in range(0, Xa.shape[1], 8))
print('bench |dv|    ', profV(X[Tf])); print('shift-nom |dv|', profV(Xs[sf & (s_mode == 'nominal')]))
