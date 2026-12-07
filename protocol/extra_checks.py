from evaluate_v8 import *
from summarize_v8 import pd,save
def main():
 rows=[];checks=[]
 for g in ['IEEE14','IEEE39','IEEE118','WECC','IBR30']:
  E=Engine(g);p=E.p;o=p['obs'];n=len(p['u0']);h=np.setdiff1d(np.arange(n),o)
  w=abs(p['Ybus'].imag);np.fill_diagonal(w,0);w=(w+w.T)/2;L=np.diag(w.sum(1))-w;L/=np.trace(L)/n;M=np.eye(n)[o]
  A=np.linalg.solve(M.T@M+.4*(L+1e-6*np.eye(n)),M.T)
  for tag,root in collections():
   sched=pd.read_csv(root/'schedule.csv').merge(pd.read_csv(root/'integrations.csv')).query("grid==@g and status=='ok'")
   for a in sched.itertuples():
    rr=json.loads((ROOT/'scores_r2'/tag/g/(a.packet+'.json')).read_text())
    with np.load(root/'packets'/(a.packet+'.npz')) as p,np.load(root/'truth'/(a.packet+'.npz')) as y:
     for rec,(sig,inp) in zip(rr,signals(p,int(a.seed))):
      assert rec['sigma']==sig
      v=(abs(inp[2])-abs(inp[0]).mean(0))@A[h].T;err=(v-y['v'][:,h])**2
      rows.append(dict(case=tag+'/'+a.packet,grid=g,kind=a.kind,mode=a.configuration,sigma=sig,sse=err.sum(),bb=rec['bb'],n=err.size))
    if tag.startswith('new'):
     opened=(ROOT/'scores'/tag/g/(a.packet+'.json')).exists();checks.append(dict(case=tag+'/'+a.packet,grid=g,kind=a.kind,r1_completed=opened,bb=rr[0]['bb'],v=rr[0]['V']))
 df=save(rows,'原稿LSE逐事件');df['set']=np.where(df.case.str.startswith('new'),'new','replay')
 tmp=df.groupby(['set','grid','kind','mode','sigma'],as_index=False)[['bb','sse','n']].sum();tmp['ratio']=np.sqrt(tmp.bb/tmp.sse);save(tmp,'原稿LSE分组')
 z=pd.DataFrame(checks).groupby(['grid','kind','r1_completed']).agg(events=('bb','size'),bb=('bb','sum'),v=('v','sum')).reset_index();z['ratio']=np.sqrt(z.bb/z.v);save(z,'首轮已完成记录敏感性')
if __name__=='__main__':main()
