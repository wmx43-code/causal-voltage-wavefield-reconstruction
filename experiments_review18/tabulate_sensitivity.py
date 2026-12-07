"""Summarize constant_sensitivity.py outputs (development benchmark, 938 records)."""
import sys
sys.path.append('F:/claude1/tmp/review4/runtime')
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
S = HERE / 'sensitivity'
GRIDS = ['IEEE14', 'IEEE39', 'IEEE118', 'IBR30', 'WECC']


def load(layer):
    out = {}
    for f in sorted(S.glob(layer + '_*.csv')):
        _, name, g = f.stem.split('_', 2)
        out.setdefault(name, []).append(pd.read_csv(f, encoding='utf-8-sig'))
    return {k: pd.concat(v) for k, v in out.items() if len(v) == len(GRIDS)}


def r(d, a='bb', b='VI'): return float(np.sqrt(d[a].sum() / d[b].sum()))


def summarize(d):
    f = d[d.kind == 'fault']; L = d[d.kind == 'load']
    p = L[L.arm == 'pulse']; h = L[L.arm == 'held']
    dl = pd.to_numeric(p.delay_ms, errors='coerce'); dh = pd.to_numeric(h.delay_ms, errors='coerce')
    deep = f[f.nadir < -0.1]
    row = dict(records=len(d), faults=len(f))
    for g in GRIDS: row['fault_VI_' + g] = r(f[f.grid == g])
    row.update(fault_VI_pool=r(f), fault_V_pool=r(f, b='V'), load_V_pool=r(L, b='V'),
               load_V_min=min(r(L[L.grid == g], b='V') for g in GRIDS),
               load_V_max=max(r(L[L.grid == g], b='V') for g in GRIDS),
               wrong1=int(f.wrong1.sum()), unique1=int(f.unique1.sum()), contains1=int(f.contains1.sum()),
               contains5=int(f.contains5.sum()), wrong5=int(f.wrong5.sum()),
               size1_median=float(f.size1.median()), size1_mean=float(f.size1.mean()),
               size1_wecc_median=float(f[f.grid == 'WECC'].size1.median()),
               deep=len(deep), deep_cov=int(deep.nadir_cov.sum()),
               false_trip=int(f[f.arm == 'clear'].false_trip.sum()), intact=int((f.arm == 'clear').sum()),
               line_ok=int(f[f.arm == 'trip'].line_ok.sum()), trips=int((f.arm == 'trip').sum()),
               pulses=len(p), timely=int(((dl >= 0) & (dl <= 100)).sum()), early=int((dl < 0).sum()),
               late=int((dl > 100).sum()), held=len(h), false_release=int(dh.notna().sum()))
    return row


LABEL = {'est': [('floor', 'Floor', ' pu'), ('margin', 'Margin', ''), ('pi', r'$\pi_s$ factor', '')],
         'dec': [('keps', r'Compat.\ margin', r'$\epsilon$'), ('level', 'Load level', '')]}
BASE = {'est': dict(floor=0.005, margin=0.35, pi=2), 'dec': dict(keps=2, level=0.01)}


def latex(tables):
    lines = [r'\begin{table*}[!htbp]', r'\centering',
             r'\caption{One-at-a-Time Sensitivity of Hand-Set Constants on the Development Benchmark (458 Faults, 240 Pulse and 240 Held Loads; Native Noise)}',
             r'\label{tab:s_sens}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{@{}llcccccccccc@{}}', r'\toprule',
             r'Constant & Value & IEEE 14 & IEEE 39 & IEEE 118 & IBR 30 & WECC 243 & Pooled & Wrong/Corr.\ 1st & Contain 5th & WECC Set & Timely/False \\',
             r'\midrule']
    for layer, T in tables.items():
        lines.append(r'\multicolumn{12}{@{}l}{\emph{' + ('Estimator (\\texttt{VI-Dyn})' if layer == 'est' else 'Decision layer (\\texttt{AC-Compat})') + r'}} \\')
        for key, lab, unit in LABEL[layer]:
            sub = T[(T.config == 'base') | T.config.str.startswith(key)].copy()
            sub['val'] = [BASE[layer][key] if c == 'base' else float(c[len(key):]) for c in sub.config]
            sub = sub.sort_values('val')
            for i, (_, x) in enumerate(sub.iterrows()):
                v = f"{x.val:g}{unit}"
                if x.config == 'base': v = r'\textbf{' + v + '}'
                cells = [lab if i == 0 else '', v] + [f"{x['fault_VI_' + g]:.3f}" for g in GRIDS] + [f"{x.fault_VI_pool:.3f}",
                         f"{x.wrong1}/{x.unique1}", f"{x.contains5}", f"{x.size1_wecc_median:g}", f"{x.timely}/{x.false_release}"]
                lines.append(' & '.join(cells) + r' \\')
        lines.append(r'\midrule' if layer == 'est' else r'\bottomrule')
    lines += [r'\end{tabular}', r'\par\smallskip',
              r'\begin{minipage}{\textwidth}\raggedright\footnotesize Grid and pooled columns: hidden-bus fault RMSE relative to same-channel static \texttt{V+I}. Wrong/Corr.\ 1st: wrong and correct first-frame source singletons (of 458 faults); Contain 5th: fifth-frame sets containing the source; WECC Set: median first-frame set size on WECC~243; Timely/False: pulse releases confirmed within 100\,ms (of 240) and held-load false releases (of 240). Estimator release flags come from its own weak-load detector, which none of the three estimator constants affects. Frozen values in bold.\end{minipage}',
              r'\end{table*}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    tables = {}
    for layer in ('est', 'dec'):
        res = load(layer)
        if not res: continue
        T = pd.DataFrame([dict(config=k, **summarize(v)) for k, v in res.items()])
        T.to_csv(HERE / f'sensitivity_{layer}_summary.csv', index=False, encoding='utf-8-sig')
        pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
        print(T.T.to_string())
        tables[layer] = T
    if len(tables) == 2:
        p = HERE.parent / 'Causal_Voltage_Wavefield_Reconstruction' / 'supp_sens.tex'
        p.write_text(latex(tables), encoding='utf8'); print('wrote', p)
