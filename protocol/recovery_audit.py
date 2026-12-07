"""Post hoc oracle-line diagnostic. Source and release decision still use arrived PMUs."""
from evaluate_v8 import *
from summarize_v8 import pd,save
def main():
 rows=[]
 for g in ['IEEE118','WECC']:
  E=Engine(g);N=E.N;V=harmonic(E.p['Ybus'],N.known);h=np.setdiff1d(np.arange(N.n),N.o)
  for cohort,root in collections()[:3]:
   sched=pd.read_csv(root/'schedule.csv').merge(pd.read_csv(root/'integrations.csv')).query("grid==@g and status=='ok' and kind=='fault'")
   for a in sched.itertuples():
    j=[-1,*E.p['edge_id']].index(a.line);off=min(128,1+int((a.on_delay+a.duration)/.02));eq=next((e for e in N.classes if j in e),np.array([j]))
    with np.load(root/'packets'/(a.packet+'.npz')) as z:pu,pc,u,c=[z[k] for k in ['pu','pc','u','c']]
    natural=E.open(pu,pc);known=E.open(pu,pc);old=known.physical.frame
    def constrained(probe,mask):
     take=np.zeros_like(mask);take[j]=True;return old(probe,take)
    with np.load(root/'truth'/(a.packet+'.npz')) as z:y=z['v']
    for t,(vv,ii) in enumerate(zip(u,c)):
     if t==off:known.physical.frame=constrained
     q=natural.step(vv,ii);r=known.step(vv,ii)
     if t<off:continue
     pred=q['point'][h];actual=y[t,h];static=(N.H@(abs(vv)-natural.rv))[h]
     cls='undetected' if natural.off<0 else 'truth_excluded' if not q['line'][j] else 'exact_class' if np.array_equal(np.flatnonzero(q['line']),eq) else 'ambiguous'
     rows.append(dict(grid=g,case=cohort+'/'+a.packet,mode=a.configuration,arm=a.arm,t=t,state=cls,n=len(h),bb=float(((pred-actual)**2).sum()),oracle=float(((r['point'][h]-actual)**2).sum()),static=float(((static-actual)**2).sum())))
 d=save(rows,'恢复段真线诊断逐帧');x=d.groupby(['grid','arm','state']).agg(frames=('t','size'),records=('case','nunique'),n=('n','sum'),bb=('bb','sum'),oracle=('oracle','sum'),static=('static','sum')).reset_index()
 for k in ['bb','oracle','static']:x[k]=np.sqrt(x[k]/x.n)
 save(x,'恢复段真线诊断')
if __name__=='__main__':main()
