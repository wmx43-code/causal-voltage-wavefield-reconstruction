from pathlib import Path
import json,sys
import numpy as np
sys.path.append('F:/claude1/tmp/review4/runtime')
import pandas as pd
R=Path(__file__).resolve().parent;S=R/'results';S.mkdir(exist_ok=True)
def save(rows,name):
 d=pd.DataFrame(rows);d.to_csv(S/(name+'.csv'),index=False,encoding='utf-8-sig');return d
def arr(g,k):return g[k].to_numpy(dtype=float)
def ratio(g,k='bb',b='V'):return np.sqrt(g[k].sum()/g[b].sum())
def run():
 d=pd.DataFrame([v for f in (R/'scores_r2').glob('*/*/*.json') for v in json.loads(f.read_text())]);d['cohort']=d.case.str.split('/').str[0];d['set']=np.where(d.cohort.str.startswith('new'),'new','replay');d['size']=128*d.n
 assert d.groupby('case').size().eq(5).all()
 a=d[d.sigma==d.sigma.min()];keys=['set','grid','mode','kind'];groups=[];rng=np.random.default_rng(174351)
 for ix,g in a.groupby(keys):
  seed=g.groupby(['cohort','seed'])[['bb','V','VI','size']].sum();z=arr(seed,'bb')-arr(seed,'V');n=len(z);sg=rng.choice([-1,1],(100000,n));p=(1+((sg@z)<=z.sum()).sum())/100001;b=rng.integers(n,size=(10000,n));ci=np.sqrt(arr(seed,'bb')[b].sum(1)/arr(seed,'V')[b].sum(1))
  rm=np.sqrt(g.bb/g['size']);bm=np.sqrt(np.stack(g.bus_mse).mean(0));info=np.load(R/'public'/(ix[1]+'.npz'));ids=info['bus_id'][np.setdiff1d(np.arange(len(info['bus_id'])),info['obs'])]
  groups.append(dict(zip(keys,ix),events=len(g),seeds=n,distinct_sites=g.site.nunique(),bb=np.sqrt(g.bb.sum()/g['size'].sum()),V=np.sqrt(g.V.sum()/g['size'].sum()),VI=np.sqrt(g.VI.sum()/g['size'].sum()),ratio=ratio(g),ratio_VI=ratio(g,b='VI'),recovery=ratio(g[g.nrec>0],'bb_rec','V_rec'),recovery_VI=ratio(g[g.nrec>0],'bb_rec','VI_rec'),ci_lo=np.quantile(ci,.025),ci_hi=np.quantile(ci,.975),p=p,median=rm.median(),p95=rm.quantile(.95),worstbus=ids[bm.argmax()],worstbus_rmse=bm.max(),max_event_bus=g.worst.max(),valley4=g.valley4.mean()))
 G=pd.DataFrame(groups);G['holm']=np.nan
 for _,g in G[G.grid!='IBR30'].groupby('set'):
  idx=g.p.sort_values().index;G.loc[idx,'holm']=np.maximum.accumulate(np.minimum(1,G.loc[idx,'p'].values*np.arange(len(idx),0,-1)))
 save(G,'分组主检验');noise=[];loc=[];actions=[];interval=[];ab=[];stress=[]
 for ix,g in d.groupby(keys+['sigma']):noise.append(dict(zip(keys+['sigma'],ix),events=len(g),ratio=ratio(g),ratio_VI=ratio(g,b='VI'),rmse=np.sqrt(g.bb.sum()/g['size'].sum())))
 save(noise,'五档噪声')
 for (tag,grid,kind),g in a.groupby(['set','grid','kind']):
  for k in [1,2,3,5]:loc.append(dict(set=tag,grid=grid,kind=kind,k=k,n=len(g),unique=g['unique'+str(k)].sum(),wrong=g['wrong'+str(k)].sum(),coverage=g['contains'+str(k)].mean(),mean_size=g['sources'+str(k)].mean()))
  for arm,h in g.groupby('arm'):actions.append(dict(set=tag,grid=grid,arm=arm,n=len(h),false_cut_any=h.falsecut.sum(),true_line_excluded_frames=h.missing.sum(),unique_final=h.unique_line.sum(),exact_class_final=h.eq_correct.sum(),intact_possible=h.intact.sum(),early_release=h.early.sum(),ever_release=h.release.sum(),conflict_bus_frames=h.conflict.sum()))
  if kind=='fault':stress.append(dict(set=tag,grid=grid,n=len(g),natural=np.sqrt(g.bb.sum()/g['size'].sum()),forced=np.sqrt(g.forced_sse.sum()/g['size'].sum()),max_abs=g.forced_peak.max()))
  for k in ['bb','network','dynamic','fixed','pooled','V','VI','two','mean']:ab.append(dict(set=tag,grid=grid,kind=kind,model=k,rmse=np.sqrt(g[k].sum()/g['size'].sum())))
 for _,r in a.iterrows():
  for bus,layer,finite,miss,width,score in r.interval:interval.append(dict(set=r['set'],grid=r.grid,bus=bus,layer=layer,n=128,finite=finite,miss=miss,width=width,score=score))
 I=pd.DataFrame(interval).groupby(['set','grid','bus','layer'],as_index=False).sum();I['coverage']=1-I.miss/I.n;I['mean_finite_width']=I.width/I.finite;I['finite_winkler']=I.score/I.finite;I['mean_width_including_infinite']=np.where(I.finite<I.n,np.inf,I.width/I.n);I['winkler_including_infinite']=np.where(I.finite<I.n,np.inf,I.score/I.n)
 for rows,name in [(I,'弱站双层区间'),(actions,'动作与拓扑'),(stress,'强制一跳'),(ab,'组件与静态基线'),(loc,'源址收敛')]:save(rows,name)
 clock=pd.read_csv(R/'evaluation/WECC时钟.csv');last=clock.groupby(['cohort','case']).tail(1).copy();last['casekey']='replay'+last.cohort.astype(str)+'/'+last.case;hh=dict(zip(a.case,a.hash));assert len(clock)==20480 and all(hh[x]==v for x,v in zip(last.casekey,last.digest))
 save([dict(metric=k,n=len(clock),median=clock[k].median(),p95=clock[k].quantile(.95),maximum=clock[k].max(),over20=(clock[k]>20).sum()) for k in ['compute_ms','sender_ms','arrival_ms','end_ms']],'独立时钟')
 integration=[]
 for i in range(3):
  r=R/'evaluation'/('新队列'+str(i));v=pd.read_csv(r/'schedule.csv').merge(pd.read_csv(r/'integrations.csv'));v['cohort']=i;integration.append(v)
 save(pd.concat(integration),'全部积分状态')
 ref=[]
 for f in (R/'evaluation/references').glob('*/*.csv'):ref.append(pd.read_csv(f))
 if (R/'evaluation/距离加权基线.csv').exists():
  q=pd.read_csv(R/'evaluation/距离加权基线.csv');q['algorithm']='distance';ref.append(q)
 if ref:
  rr=pd.concat(ref).merge(a[['case','grid','set','mode','kind','bb','size']],on=['case','grid'],validate='many_to_one');stat=[]
  for ix,g in rr.groupby(['set','grid','algorithm','kind']):
   stat.append(dict(zip(['set','grid','algorithm','kind'],ix),events=len(g),rmse=np.sqrt(g.sse.sum()/g.n.sum()),bb=np.sqrt(g.bb.sum()/g['size'].sum()),ratio=np.sqrt(g.bb.sum()/g.sse.sum())))
  save(stat,'跨模型对照')
 print(G[G['set']=='new'][['grid','kind','mode','ratio','ratio_VI','holm']].to_string(index=False));print(pd.read_csv(S/'独立时钟.csv').to_string(index=False))
if __name__=='__main__':run()
