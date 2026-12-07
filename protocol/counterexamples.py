"""Archived counterexamples and an inverse-electrical-distance visible-station comparator."""
from evaluate_v8 import *
import simulator
from scipy.sparse.csgraph import shortest_path
def run():
 rows=[];weighted=[]
 hold=next(ROOT.parent.rglob('保留原波场的独立复核'))
 for g in ['IEEE14','IEEE39','IEEE118','WECC','IBR30']:
  E=Engine(g);N=E.N;VI=harmonic(E.p['Ybus'],N.known);hidden=np.setdiff1d(np.arange(N.n),N.o)
  graph=abs(E.p['Ybus']).copy();np.fill_diagonal(graph,0);cost=np.divide(1.,graph,out=np.zeros_like(graph),where=graph>0);dist=shortest_path(cost,directed=False,indices=N.o).T;W=1/np.maximum(dist[hidden],np.finfo(float).eps);W/=W.sum(1,keepdims=True)
  for tag,root in collections():
   with (root/'schedule.csv').open(encoding='utf-8-sig') as f:cases=list(csv.DictReader(f))
   for a in cases:
    path=root/'packets'/(a['packet']+'.npz')
    if a['grid']!=g or not path.exists():continue
    with np.load(path) as p,np.load(root/'truth'/path.name) as z:
     diff=(abs(p['u'])-abs(p['pu']).mean(0))@W.T-z['v'][:,hidden];weighted.append(dict(case=tag+'/'+a['packet'],grid=g,sse=float((diff**2).sum()),n=diff.size))
  if g not in ('IEEE39','WECC'):continue
  cases=[(hold/'独立四网',x,37) for x in ['p0161','p0169']] if g=='IEEE39' else [(hold/'独立四网','p0088',2605)]
  if g=='WECC':cases += [(simulator.OLD/'最终交叉盲测',x,6304) for x in ['p0042','p0087']]
  for root,name,bus in cases:
   with (root/'schedule.csv').open(encoding='utf-8-sig') as f:a=next(z for z in csv.DictReader(f) if z['packet']==name)
   with np.load(root/'packets'/(name+'.npz')) as p:inp=tuple(p[k] for k in ['pu','pc','u','c'])
   with np.load(root/'truth'/(name+'.npz')) as z:y=z['v']
   j=list(E.p['bus_id']).index(bus);q,out,*_=predict(E,inp,VI);on=1+int(float(a['on_delay'])/.02);off=1+int((float(a['on_delay'])+float(a['duration']))/.02)
   for t in range(len(y)):
    rows.append(dict(grid=g,case=name,bus=bus,t=t,phase='pre' if t<on else 'active' if t<off else 'recovery',truth=y[t,j],estimate=q['point'][t,j],V=out['V'][t,j],VI=out['VI'][t,j],outer_lo=q['outerlo'][t,j],outer_hi=q['outerhi'][t,j],inner_lo=q['lo'][t,j],inner_hi=q['hi'][t,j]))
 for file,table in [('历史反例逐帧.csv',rows),('距离加权基线.csv',weighted)]:
  with (ROOT/'evaluation'/file).open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
if __name__=='__main__':run()
