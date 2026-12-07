"""Per-record diagnosis: Ridge-VI (48 dev labels) vs VI-Dyn on benchmark faults and on the shifted-OP cohort, joined with fault parameters."""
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

V8 = OUT.parent
g = sys.argv[1] if len(sys.argv) > 1 else 'WECC'
X, Y, pool, tag, packet, seed, arm = lc.load(g)
with np.load(lc.CACHE / f'{g}_shift.npz') as z:
    Xs, Ys, ms = z['X'], z['Y'], z['meta']
s_packet, s_seed, s_arm, s_mode = ms.T
P = np.flatnonzero(pool == 'P'); fault = np.isin(arm, ['clear', 'trip'])
Tf = np.flatnonzero((pool == 'T') & fault)
sf = np.flatnonzero(np.isin(s_arm, ['clear', 'trip']))
orderP = lc.nested_order(P, tag, seed, 20261204, first_tag='dev')
tr = lc.take(orderP, 48 if g != 'IBR30' else int((tag[P] == 'dev').sum()))
seeds = sorted(set(seed[tr].tolist())); val = np.isin(seed[tr], seeds[::4])
m = rsb.Ridge(3); m.fit(X[tr][~val], Y[tr][~val], X[tr][val], Y[tr][val]); m.refit_all(X[tr], Y[tr])

# benchmark: per-record VI-Dyn SSE and schedule
bsch = pd.concat([pd.read_csv(V8 / 'evaluation' / f'新队列{i}' / 'schedule.csv').assign(q=f'新队列{i}') for i in range(3)])
bsch = bsch[bsch.grid == g]
print('bench packet sample', packet[Tf][:3])
ssch = pd.read_csv(V8 / 'r5_真实运行点偏移验证' / 'cohort' / 'schedule.csv'); ssch = ssch[ssch.grid == g]
ssc = pd.read_csv(V8 / 'r5_真实运行点偏移验证' / 'r5_true_shift_scores.csv'); ssc = ssc[ssc.grid == g].set_index('case')

rows = []
for i in sf:
    e = ((m.predict(Xs[i:i + 1]) - Ys[i:i + 1]) ** 2)
    s = ssch[ssch.packet == s_packet[i]].iloc[0]; c = ssc.loc[s_packet[i]]
    assert int(c['size']) == e.size, (c['size'], e.size)
    rows.append(dict(set='shift-' + s_mode[i], packet=s_packet[i], arm=s_arm[i], z=np.hypot(s.r, s.x), dur=s.duration,
                     load_scale=s.load_scale, inertia=s.inertia, zip=s.zip_fraction,
                     ridge=1000 * np.sqrt(e.mean()), vidyn=1000 * np.sqrt(c.bb / c['size']), staticVI=1000 * np.sqrt(c.VI / c['size']),
                     Ypk=1000 * np.abs(Ys[i]).max(), sse_r=e.sum(), sse_b=c.bb, n=e.size))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.drop(columns=['sse_r', 'sse_b', 'n']).sort_values(['set', 'ridge']).round(3).to_string(index=False))
for k, x in R.groupby('set'):
    rr = np.sqrt(x.sse_r.sum() / x.n.sum()); bb = np.sqrt(x.sse_b.sum() / x.n.sum())
    # leave-out the worst ridge record
    w = x.sse_r.idxmax(); y = x.drop(index=w)
    print(f'{k}: ridge {1000*rr:.2f} vidyn {1000*bb:.2f} ratio {bb/rr:.3f} | without worst-ridge record {x.packet[w]}: ratio {np.sqrt(y.sse_b.sum()/y.sse_r.sum()):.3f}'
          f' | median per-record ratio {np.median(x.vidyn/x.ridge):.3f}')
# benchmark per-record ridge error + fault parameters (VI-Dyn per record unavailable here -> ridge only)
eb = ((m.predict(X[Tf]) - Y[Tf]) ** 2).reshape(len(Tf), -1).mean(1)
print('bench ridge per-record RMSE quantiles (mpu)', np.round(1000 * np.sqrt(np.quantile(eb, [.1, .5, .9, 1])), 2),
      ' Ypk q', np.round(1000 * np.quantile(np.abs(Y[Tf]).reshape(len(Tf), -1).max(1), [.1, .5, .9, 1]), 1))
print('shift ridge per-record RMSE quantiles (mpu)', np.round(np.quantile(R.ridge, [.1, .5, .9, 1]), 2),
      ' Ypk q', np.round(np.quantile(R.Ypk, [.1, .5, .9, 1]), 1))
R.to_csv(OUT / f'diag_shift2_{g}.csv', index=False, encoding='utf-8-sig')
