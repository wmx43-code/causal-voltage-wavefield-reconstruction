"""External references. This executable may read labels; the V8 runtime never imports this file."""
from pathlib import Path
import sys,json,csv
from types import SimpleNamespace
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'三步因果物理反演_独立研究'))
import kf_p123 as kf
import dynamics6,feedback6
from runtime import Engine,load_public,np
from build_banks import dev_root
from evaluate_v8 import collections,predict
from ac_kcl_cut import harmonic
sys.path.insert(0,str(R.parent/'E21_强非线性端口与三维时空图波模型'))
from e21_shred_baseline import GRU_SHRED
def records(root,g):
 df=kf.pd.read_csv(root/'schedule.csv').merge(kf.pd.read_csv(root/'integrations.csv'))
 return list(df.query("grid==@g and status=='ok'").itertuples())
def signals(root,a):
 with np.load(root/'packets'/(a.packet+'.npz')) as p:
  pu,pc,u,c=[p[k] for k in ('pu','pc','u','c')]
 return (pu,pc,u,c),np.c_[abs(u)-abs(pu).mean(0),np.angle(u/pu.mean(0))]
def labels(root,a):
 with np.load(root/'truth'/(a.packet+'.npz')) as p:return p['v']
def oracle(g,p,d):
 n=len(p['u0']);base=kf.OLD/'物理响应';name=g+'_1.00'
 if not (base/(name+'.npy')).exists():
  dynamics6.ROOT=d;dynamics6.build(g,1.);base=d/'物理响应'
 K=np.load(base/(name+'.npy'),mmap_mode='r');U=np.load(base/(name+'_u.npy'));ks=d/'physical_K.npy';ls=d/'physical_L.npy'
 if not ks.exists():
  out=np.lib.format.open_memmap(ks,mode='w+',shape=K.shape,dtype='c8');out[:-1]=K[1:];out[-1]=K[-1];del out
 if not ls.exists():
  out=np.lib.format.open_memmap(ls,mode='w+',shape=(129,len(p['edge_id']),n),dtype='c8')
  P=SimpleNamespace(n=n,g=g,U={1:U},bank={1:K})
  for i,ell in enumerate(p['edge_id']):
   f=kf.OLD/'补偿切线库'/f'{g}_{ell}.npy'
   v=np.load(f) if f.exists() else feedback6.response(P,int(ell))[0];out[:128,i]=v;out[-1,i]=v[-1]
  del out
 return Engine(g,'physical',d)
class V7:
 def __init__(self,g,p):
  src=R.parent/'sparse-pmu-voltage-reconstruction/method'
  sys.path[:0]=[str(src/'r9_wecc243'),str(src)]
  import r9_wecc240_common as rc,e21_wave3d as wave
  hp=json.loads((src/'r9_wecc243/prereg/r9_method_lock.json').read_text())
  from collections.abc import Mapping
  def find(x,k):
   if isinstance(x,Mapping):
    if k in x:return x[k]
    for v in x.values():
     z=find(v,k)
     if z is not None:return z
  self.p=p;self.rc=rc;self.wave=wave;o=p['obs'];u=p['u0'];bid=p['bus_id'];ix=p['type']>0
  self.st=dict(bus_ids=bid,gen_bus=bid[ix],gen_sn=p['rating'][ix].sum(1),op_ids=[0],V0=abs(u)[None],theta0=np.angle(u)[None],Ybus=p['Ybus'],Ybus_line=p['Ybus'],pmu_idx=o,pmu_bus=bid[o])
  self.bb=rc.WeccCalBGBackbone(self.st,tuple(find(hp,'calbg_psi_bg')),float(find(hp,'calbg_ridge')))
  self.cache={}
 def run(self,s,x):
  o=self.p['obs'];v,a=np.split(x,2,axis=1)
  if s not in self.cache:self.cache[s]=self.wave.Wave3DPortSTGW(self.rc.WeccPortSpace(self.st,0,s),self.st,o)
  base=self.bb.solve_one(0,s,o,v,a)
  return self.cache[s]._solve_single(base,v,a,gate=True)[0]
def main(g,model):
 p=load_public(g);hidden=np.setdiff1d(np.arange(len(p['u0'])),p['obs']);dev=dev_root(g);d=R/'evaluation/references'/g;d.mkdir(parents=True,exist_ok=True)
 if model=='gru':
  rec=records(dev,g);X=np.stack([signals(dev,a)[1] for a in rec]);Y=np.stack([labels(dev,a)[:,hidden] for a in rec]);seeds=sorted(set(a.seed for a in rec));val=np.array([a.seed in seeds[::4] for a in rec])
  net=GRU_SHRED(X.shape[-1],len(hidden));info=net.fit(X[~val],Y[~val],X[val],Y[val]);(d/'gru.json').write_text(json.dumps(info));np.savez_compressed(d/'gru.npz',**net.p,u_scale=net.u_scale,y_scale=net.y_scale)
 if model=='oracle':
  E=oracle(g,p,d);VI=harmonic(p['Ybus'],E.N.known)
 if model=='v7':v7=V7(g,p)
 if model=='kf':
  w,F,H,V,u0,k=kf.matrices(g)
  def corr(c):return kf.corrections(g,w,u0,c) if g!='IBR30' else (np.zeros((len(c),128,H.shape[0])),np.zeros((len(c),128,len(u0))))
  cfg=kf.W/('KF开发冻结_'+g+'.json')
  if cfg.exists():
   z=json.loads(cfg.read_text());q=z['q'];rv=np.array(z['R'])
  else:
   arr,y,pre,_,c=kf.dataset(dev,g,True);base=pre.reshape(-1,pre.shape[-1]);rv=np.maximum(np.r_[base.real.var(0),base.imag.var(0)]*(1+1/pre.shape[1]),np.finfo(float).eps)
   err=[np.mean((kf.run_filter(F,H,V,k,arr,rv,q,corr(c))[:,:,hidden]-y[:,:,hidden])**2) for q in kf.Q_TRIAL];q=kf.Q_TRIAL[np.argmin(err)]
   (d/'kf.json').write_text(json.dumps(dict(q=q,mse=list(map(float,err)))))
 details=[]
 for tag,root in collections():
  rec=records(root,g)
  if not rec:continue
  if model=='kf':
   arr,_,_,names,c=kf.dataset(root,g);fit=dict(zip(names,kf.run_filter(F,H,V,k,arr,rv,q,corr(c))))
  for a in rec:
   inp,x=signals(root,a)
   if model=='kf':out=fit[a.packet][:,hidden]
   if model=='oracle':out=predict(E,inp,VI)[1]['bb'][:,hidden]
   if model=='v7':out=v7.run(int(a.source),x)[:,hidden]
   if model=='gru':out=net.predict(x[None])[0]
   y=labels(root,a)[:,hidden];sse=(out-y)**2;assert np.isfinite(sse).all()
   off=min(128,1+int(np.floor((a.on_delay+a.duration)/.02+1e-9)))
   details.append(dict(case=tag+'/'+a.packet,grid=g,algorithm=model,sse=float(sse.sum()),recovery=float(sse[off:].sum()),n=y.size))
  with (d/(model+'.csv')).open('w',newline='') as f:
   wr=csv.DictWriter(f,fieldnames=list(details[0]));wr.writeheader();wr.writerows(details)
  print(g,model,tag,len(rec),flush=True)
if __name__=='__main__':main(*sys.argv[1:3])
