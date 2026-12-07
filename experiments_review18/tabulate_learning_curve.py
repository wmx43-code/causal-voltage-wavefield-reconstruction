"""Tabulate learning_curve.py results: VI-Dyn RMSE / baseline RMSE (values < 1 favor VI-Dyn)."""
import sys, json
sys.path.append('F:/claude1/tmp/review4/runtime')
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
V8 = HERE.parent
RES = HERE / 'learning_curve'
GRIDS = ['IEEE14', 'IEEE39', 'IEEE118', 'IBR30', 'WECC']
vid_T = pd.read_csv(HERE / 'strong_baselines_summary.csv').set_index('grid')['vidyn_rmse']
conf = pd.read_csv(V8 / 'r5' / 'results' / 'r5全新独立确认.csv')

rows = []
for g in GRIDS:
    res = [json.loads(f.read_text(encoding='utf8')) for f in RES.glob(f'*_{g}_*.json')]
    groups = {}
    for r in res:
        key = (r['stage'], r['arg'] if r['stage'] == 'A' else ('cross-fit' if r['stage'] == 'B' else 'post-freeze'))
        groups.setdefault(key, []).append(r)
    for (stage, label), rs in groups.items():
        if stage == 'B' and len(rs) < 4: continue
        cells = sum(r['n_cells'] for r in rs)
        sse = {k: sum(r['sse'][k] for r in rs) for k in rs[0]['sse']}
        rmse = {k: np.sqrt(v / cells) for k, v in sse.items()}
        if stage == 'C':
            pk = [p.split('/')[1] for p in rs[0]['test_packets']]
            x = conf[(conf.grid == g) & conf.case.isin(pk)]
            assert len(x) == len(pk) and int(x['size'].sum()) == cells, (g, len(x), len(pk))
            v = float(np.sqrt(x.bb.sum() / x['size'].sum()))
        else:
            v = float(vid_T[g])
        ridge = min(rmse['ridge_L1'], rmse['ridge_L3'])
        rows.append(dict(grid=g, stage=stage, size=label, n_train=int(np.mean([r['n_train'] for r in rs])),
                         from_test_cohort=int(np.mean([r['train_from_T'] for r in rs])), n_test=sum(r['n_test'] for r in rs),
                         vidyn_mpu=1000 * v, ridge_mpu=1000 * ridge, gru_mpu=1000 * rmse['gru'] if 'gru' in rmse else np.nan,
                         vidyn_over_ridge=v / ridge, vidyn_over_ridge_L1=v / rmse['ridge_L1'], vidyn_over_ridge_L3=v / rmse['ridge_L3'],
                         vidyn_over_gru=v / rmse['gru'] if 'gru' in rmse else np.nan,
                         gru_best_epoch=[r.get('gru_best_epoch') for r in rs]))
T = pd.DataFrame(rows)
order = {'48': 0, '96': 1, '192': 2, 'all': 3, 'cross-fit': 4, 'post-freeze': 5}
T['o'] = T['size'].map(order); T = T.sort_values(['grid', 'o']).drop(columns='o')
T.to_csv(HERE / 'learning_curve_summary.csv', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(T.round(3).to_string(index=False))

# Supplementary table: VI-Dyn RMSE / baseline RMSE, "Ridge / GRU" per cell
PAPER = V8 / 'Causal_Voltage_Wavefield_Reconstruction'
NAME = {'IEEE14': 'IEEE 14', 'IEEE39': 'IEEE 39', 'IEEE118': 'IEEE 118', 'IBR30': 'IBR 30', 'WECC': 'WECC 243'}
COLS = ['48', '96', '192', 'all', 'cross-fit', 'post-freeze']
def cell(x):
    if x is None: return '--'
    f = lambda v: (r'\textbf{%.2f}' if v > 1 else '%.2f') % v
    return f'{f(x.vidyn_over_ridge)} / {f(x.vidyn_over_gru)}'
lines = [r'\begin{table}[t]', r'\centering',
         r'\caption{Learning Curve of the Label-Trained Same-Channel Baselines (\texttt{VI-Dyn} Fault RMSE Divided by \texttt{Ridge-VI} / \texttt{GRU-VI} Fault RMSE; Bold: Baseline Better)}',
         r'\label{tab:s_lc}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}lcccccccc@{}}', r'\toprule',
         r' & \multicolumn{2}{c}{\texttt{VI-Dyn} (mpu)} & \multicolumn{4}{c}{Non-test labels only (scored on benchmark faults)} & Cross-fit (bench.) & Post-freeze cohort \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-7}',
         r'Grid & Bench. & Post-fr. & 48 & 96 & 192 & All $P$ ($n$) & ($n$, $n_T$) & ($n$, $n_T$) \\', r'\midrule']
for g in GRIDS:
    s = T[T.grid == g].set_index('size')
    get = lambda k: s.loc[k] if k in s.index else None
    a = get('all'); b = get('cross-fit'); c = get('post-freeze')
    lines.append(' & '.join([NAME[g], '%.2f' % b.vidyn_mpu, '%.2f' % c.vidyn_mpu,
                             cell(get('48')), cell(get('96')), cell(get('192')),
                             f'{cell(a)} ({a.n_train})', f'{cell(b)} ({b.n_train}, {b.from_test_cohort})',
                             f'{cell(c)} ({c.n_train}, {c.from_test_cohort})']) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
          r'\begin{minipage}{\textwidth}\raggedright\footnotesize Values below 1 favor \texttt{VI-Dyn}, which uses no labels. '
          r"Columns 48--All: training on non-test labeled records only (the 48 development records of the paper's comparator table first,"
          r' 28 on IBR~30, whose non-test pool has 89 records), scored on all benchmark faults. '
          r'Cross-fit: benchmark split into four seed-grouped folds; each fold is scored by a model trained on the non-test pool plus the other three folds ($n_T$ records from the benchmark), capped at 384. '
          r'Post-freeze: trained on the non-test pool plus the whole benchmark, scored on the post-freeze cohort faults (32, 26, 32, 28, 32). '
          r'Ridge lag (1 or 3) is the better one on the test set, as in the paper, so the ridge column is optimistic for the baseline.\end{minipage}',
          r'\end{table}']
(PAPER / 'supp_lc.tex').write_text('\n'.join(lines) + '\n', encoding='utf8')
print('wrote', PAPER / 'supp_lc.tex')
