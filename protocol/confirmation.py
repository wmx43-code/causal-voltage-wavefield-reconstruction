"""Post-repair untouched confirmation. No changes to the registered receiver or original analysis."""
from pathlib import Path
import sys,json,csv
R=Path(__file__).resolve().parent;sys.path.append(str(R/'evaluation'))
import simulator
from evaluate_v8 import Engine,harmonic,np,predict
from audit_zero_dae import freeze,sha
from freeze_v8 import seal
def main():
 seal()
 root=R/'evaluation'/'修复后验证';root.mkdir(exist_ok=True)
 freeze(root/'pre.json',dict(receiver=sha(R/'模型与计划冻结_r2.json'),runner=sha(Path(__file__)),generator=sha(Path(simulator.make_packets.__file__)),seed=102731831,n_per_mode=8,comparison='native hidden SSE vs static V and VI, stratify by network and event family; no model or parameter changes',grids=simulator.ALL))
 if not (root/'integrations.csv').exists():
  simulator.make_packets.GRIDS=simulator.ALL;simulator.make_packets.main(str(root),102731831,8)
 with (root/'schedule.csv').open(encoding='utf-8-sig') as f:schedule=list(csv.DictReader(f))
 with (root/'integrations.csv').open(encoding='utf-8-sig') as f:success={a['packet'] for a in csv.DictReader(f) if a['status']=='ok'}
 rows=[]
 for g in simulator.ALL:
  E=Engine(g);N=E.N;h=np.setdiff1d(np.arange(N.n),N.o);VI=harmonic(E.p['Ybus'],N.known)
  for a in schedule:
   if a['grid']!=g or a['packet'] not in success:continue
   name=a['packet']+'.npz'
   with np.load(root/'packets'/name) as z:inp=tuple(z[k] for k in ['pu','pc','u','c'])
   q,y,_,dig=predict(E,inp,VI);off=min(128,1+int((float(a['on_delay'])+float(a['duration']))/.02))
   with np.load(root/'truth'/name) as z:v=z['v'][:,h]
   row=dict(case=a['packet'],grid=g,kind=a['kind'],arm=a['arm'],seed=a['seed'],mode=a['configuration'],size=v.size,falsetrip=int(a['arm']!='trip' and not q['line'][:,0].all()),released=int(q['off'][-1]>=0),digest=dig)
   for k in ['bb','V','VI']:
    err=(y[k][:,h]-v)**2;row[k]=float(err.sum());row[k+'_rec']=float(err[off:].sum())
   rows.append(row)
 with (R/'results/修复后全新确认.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
 print('Untouched confirmation',len(rows),flush=True)
if __name__=='__main__':main()
