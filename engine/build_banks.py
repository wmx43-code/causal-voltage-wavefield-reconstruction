"""I/O boundary. The optimizer only sees projected public fields and development PMU packets."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from audit_zero_dae import RULE,sha,inspect_code,freeze
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'core'))
from blackbox_bank import PortModel
GRIDS=['IEEE14','IEEE39','IEEE118','WECC','IBR30']
def load_public(g):
    with np.load(ROOT/'public'/(g+'.npz'),allow_pickle=False) as p:
        if set(p.files)!=set(RULE['network_fields']):raise ValueError(p.files)
        return {k:p[k] for k in p.files}
def dev_root(g):
    return ROOT/'evaluation/IBR开发' if g=='IBR30' else next((ROOT.parent/'因果电压波场_独立研究版').rglob('机网方程与复合扰动复验'))/'开发'
def samples(g):
    hist=[];files={}
    for p in sorted((dev_root(g)/'packets').glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            if set(z.files)!=set(RULE['development_fields']):raise ValueError(p)
            if str(z['grid'])!=g:continue
            u=z['u'];pre=z['pu'];hist.append((u-pre.mean(0),pre-pre.mean(0)));files[p.name]=sha(p)
    if not hist:raise ValueError('Missing development PMUs '+g)
    return hist,files
def prep_folds(events):
    folds=[]
    for data,pre in events:
        for j in range(data.shape[1]):
            mask=np.arange(data.shape[1])!=j
            v=data[:,mask];r=np.max(np.linalg.norm(pre[:,mask],axis=1))
            times=np.flatnonzero(np.linalg.norm(v,axis=1)>2*r)
            if not len(times):folds.append((j,mask,0,False,v,data[:,j]));continue
            folds.append((j,mask,int(times[0]),True,v,data[:,j]))
    return folds
def objective(raw,folds):
    k=raw.reshape(len(raw),raw.shape[1],2,-1).transpose(0,3,1,2);loss=0;rel=[];nframe=0
    indexes={}
    for j,mask,t,active,v,truth in folds:
        prediction=np.zeros(len(truth),complex)
        if active:
            if j not in indexes:
                z=k[0,:,mask,:] if False else k[0][:,mask,:]
                real=np.concatenate([z.real,z.imag],axis=1);indexes[j]=np.linalg.pinv(real),real
            inv,real=indexes[j];a=np.r_[v[t].real,v[t].imag];beta=inv@a
            idx=np.argmin(np.sum((np.einsum('soi,si->so',real,beta)-a)**2,axis=1))
            basis=k[:len(v)-t,idx];on=basis@beta[idx];meas=v[t:];held=on[:,mask]
            end=None
            for h in range(1,len(meas)):
                gap=meas[h]-meas[h-1]
                if (np.vdot(meas[0],gap).real<0 and
                    np.linalg.norm(meas[h]-held[h]+held[0])+np.linalg.norm(meas[h-1]-held[h-1])<np.linalg.norm(meas[h]-held[h])):
                    end=h;break
            if end is not None:on[end:]-=(basis[:len(on)-end]@beta[idx])
            prediction[t:]=on[:,j]
        residual=abs(prediction-truth);loss+=residual@residual;nframe+=len(truth)
        rel.append(float(np.linalg.norm(residual)/max(np.linalg.norm(truth),np.finfo(float).eps)))
    return float(loss/nframe),float(np.quantile(rel,.95))
def build(g):
    for p in (ROOT/'core').glob('*.py'):inspect_code(p.read_text(encoding='utf8'))
    net=load_public(g);events,files=samples(g);folds=prep_folds(events);dst=ROOT/'banks'/g;dst.mkdir(parents=True,exist_ok=True)
    # Fixed search design in physical units. Candidates are evaluated only by leave-one-station-out voltage.
    start=np.array([.25,5.,2.,.25,-.25,.2,.04,.05,.08,.3])
    trials=[start]
    for lo,hi in [(0,5),(5,10)]:
        if not net['rating'][:,lo//5].any():continue
        for f in [.5,2.]:
            for j in range(lo,hi):
                v=start.copy();v[j]*=f;trials.append(v)
    scores=[];best=None
    for v in trials:
        model=PortModel(net,v)
        if np.linalg.eigvals(model.F).__abs__().max()>1.000001:continue
        score,eta=objective(model.steps(obs=net['obs']),folds);scores.append([v.tolist(),score,eta])
        if best is None or score<best[0]:best=(score,eta,v)
    if best is None:raise RuntimeError('No stable surrogate')
    score,eta,v=best;model=PortModel(net,v)
    for label,mod in [('main',model),('pooled',PortModel(net,v,True))]:
        if label=='pooled' and not net['rating'][:,1].any():continue
        np.save(dst/(label+'_K.npy'),mod.steps());np.save(dst/(label+'_L.npy'),mod.openings(net['ends'],net['stamp']))
    meta=dict(grid=g,theta=v.tolist(),eta=eta,loo_mse=score,dev_events=len(events),folds=len(folds),trials=scores,public=sha(ROOT/'public'/(g+'.npz')),dev=files)
    (dst/'calibration.json').write_text(json.dumps(meta,indent=1),encoding='utf8')
    print(g,len(events),score,eta,flush=True)
if __name__=='__main__':build(sys.argv[1])
