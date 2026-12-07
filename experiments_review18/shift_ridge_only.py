"""Ridge-only pass of shift_baselines.py (no GRU) into shift_ridge_only/, then a summary against VI-Dyn and static V+I
on the same shifted-OP cohort records, with and without the 333-ms faults that dominate the pooled ridge SSE."""
import os
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import sys, json
from pathlib import Path
sys.path.append('F:/claude1/tmp/review4/runtime')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import numpy as np, pandas as pd
import shift_baselines as sb

sb.RES = OUT / 'shift_ridge_only'
V8 = OUT.parent
GRIDS = ['IEEE14', 'IEEE39', 'IEEE118', 'IBR30', 'WECC']
if __name__ == '__main__':
    for g in GRIDS:
        sb.build_shift_cache(g)
        for s in ('48', '384'):
            print(*sb.run((g, s, 0)), flush=True)
    sc = pd.read_csv(V8 / 'r5_真实运行点偏移验证' / 'r5_true_shift_scores.csv').set_index('case')
    sch = pd.read_csv(V8 / 'r5_真实运行点偏移验证' / 'cohort' / 'schedule.csv').set_index('packet')
    rows = []
    for g in GRIDS:
        for s in ('48', '384'):
            r = json.loads((sb.RES / f'{g}_{s}.json').read_text(encoding='utf8'))
            for mode, d in r['per_mode'].items():
                x = sc.loc[d['packets']]
                assert int(x['size'].sum()) == d['n_cells'], (g, s, mode)
                ridge = min(d['sse'], key=d['sse'].get)  # better lag on the test set (optimistic for the baseline)
                long_ = np.array([sch.loc[p, 'duration'] > 0.2 for p in d['packets']])
                rows.append(dict(grid=g, size=s, mode=mode, n=d['n_test'], events=x.seed.nunique(), lag=ridge,
                                 vidyn=1000 * np.sqrt(x.bb.sum() / d['n_cells']), staticVI=1000 * np.sqrt(x.VI.sum() / d['n_cells']),
                                 ridge=1000 * np.sqrt(d['sse'][ridge] / d['n_cells']), n_long=int(long_.sum())))
                rows[-1]['vidyn_over_ridge'] = rows[-1]['vidyn'] / rows[-1]['ridge']
                rows[-1]['vidyn_over_staticVI'] = rows[-1]['vidyn'] / rows[-1]['staticVI']
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(T.round(3).to_string(index=False))
    T.to_csv(OUT / 'shift_ridge_only_summary.csv', index=False, encoding='utf-8-sig')
