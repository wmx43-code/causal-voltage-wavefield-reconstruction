"""Write supp_shift.tex (technical report) from shift_ridge_only_summary.csv and strong_baselines_summary.csv."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / 'Causal_Voltage_Wavefield_Reconstruction'
T = pd.read_csv(HERE / 'shift_ridge_only_summary.csv', dtype={'size': str})
B = pd.read_csv(HERE / 'strong_baselines_summary.csv').set_index('grid')
GRIDS = ['IEEE14', 'IEEE39', 'IEEE118', 'IBR30', 'WECC']
NAME = {'IEEE14': 'IEEE 14', 'IEEE39': 'IEEE 39', 'IEEE118': 'IEEE 118', 'IBR30': 'IBR 30', 'WECC': 'WECC 243'}
f = lambda v: (r'\textbf{%.2f}' if v > 1 else '%.2f') % v
lines = [r'\begin{table}[t]', r'\centering',
         r'\caption{Label-Trained \texttt{Ridge-VI} on the Shifted-OP Cohort (\texttt{VI-Dyn} Fault RMSE Divided by \texttt{Ridge-VI} Fault RMSE; Bold: Baseline Better)}',
         r'\label{tab:s_shift}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
         r' & Bench. & \multicolumn{2}{c}{Faults (events)} & \multicolumn{2}{c}{\texttt{VI-Dyn} (mpu)} & 48 labels & 384 labels \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
         r'Grid & 48 labels & Nominal & Shifted & Nominal & Shifted & Nominal / Shifted & Nominal / Shifted \\', r'\midrule']
for g in GRIDS:
    s = T[T.grid == g].set_index(['size', 'mode'])
    b = B.loc[g]; bench = b.vidyn_rmse / min(b.ridge_L1_rmse, b.ridge_L3_rmse)
    n, sh = s.loc[('48', 'nominal')], s.loc[('48', 'shift')]
    for size in ('48', '384'):  # VI-Dyn and counts do not depend on the training size
        assert abs(s.loc[(size, 'nominal'), 'vidyn'] - n.vidyn) < 1e-9 and s.loc[(size, 'shift'), 'n'] == sh.n
    lines.append(' & '.join([NAME[g], '%.2f' % bench, f'{n.n} ({n.events})', f'{sh.n} ({sh.events})',
                             '%.2f' % n.vidyn, '%.2f' % sh.vidyn,
                             f"{f(s.loc[('48', 'nominal'), 'vidyn_over_ridge'])} / {f(s.loc[('48', 'shift'), 'vidyn_over_ridge'])}",
                             f"{f(s.loc[('384', 'nominal'), 'vidyn_over_ridge'])} / {f(s.loc[('384', 'shift'), 'vidyn_over_ridge'])}"]) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
          r'\begin{minipage}{\textwidth}\raggedright\footnotesize Values below 1 favor \texttt{VI-Dyn}, which uses no labels. '
          r'Bench.: the 48-label value on the nominal-OP benchmark (Table~\ref{tab:s_lc}). '
          r'48 labels: the development records of the paper\textquotesingle s comparator table (28 on IBR~30); '
          r'384 labels: the post-freeze training set of Table~\ref{tab:s_lc} (non-test pool plus the whole benchmark; 268 on IBR~30). '
          r'No simulation seed is shared between the training sets and this cohort. '
          r'Events: distinct excitations; the clearing and tripping records of one excitation share their fault-on frames. '
          r'Nominal and shifted records come from independently drawn excitations. '
          r'Ridge lag (1 or 3) is the better one on the scored records, so the ratios are optimistic for the baseline. \texttt{GRU-VI} was not run on this cohort.\end{minipage}',
          r'\end{table}']
(PAPER / 'supp_shift.tex').write_text('\n'.join(lines) + '\n', encoding='utf8')
print('\n'.join(lines[10:16]))
