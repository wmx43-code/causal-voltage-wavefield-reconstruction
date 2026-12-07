from runtime import *
from build_banks import dev_root
from ac_kcl_cut import harmonic
import csv,hashlib,time
sys.path.append(str(ROOT/'evaluation'))
from sweep import signals,SIG
def collections():
 return [(f'new{i}',ROOT/'evaluation'/('新队列'+str(i))) for i in range(3)]+[(f'replay{i}',ROOT.parent/'三步因果物理反演_独立研究'/('队列'+str(i))) for i in range(2)]
def predict(E,inp,VI,pooled=None,forced=None,full=False,prefix=False):
    pre,pc,V,I=inp;r=E.open(pre,pc,forced=forced);r.ablation=full
    peer=pooled.open(pre,pc) if pooled else None;N=E.N
    ys={};raw=[];lat=[];digest=hashlib.sha256()
    prev=abs(pre[-1])-r.rv;older=abs(pre[-2])-r.rv
    for t,(v,c) in enumerate(zip(V,I)):
        start=time.perf_counter_ns();q=r.step(v,c);lat.append((time.perf_counter_ns()-start)*1e-6)
        for k in ['point','source','line']:digest.update(q[k].tobytes())
        raw.append(q)
        if forced is not None:continue
        dv=abs(v)-r.rv;probe=N.probes_at(v,c)
        outputs={'bb':q['point'],'V':N.H@dv,'VI':VI@(abs(probe[N.probes])-abs(r.preprobe[N.probes])),'two':N.H@(2*prev-older),'mean':np.full(N.n,dv.mean())}
        prev,older=dv,prev
        if full:outputs.update(r.alternatives);outputs['pooled']=peer.step(v,c)['point'] if peer else q['point']
        for k,x in outputs.items():ys.setdefault(k,[]).append(x)
    if prefix:
        shorter=E.open(pre,pc)
        for t,(v,c) in enumerate(zip(V[:41],I[:41])):
            q=shorter.step(v,c)
            for k in q:np.testing.assert_array_equal(q[k],raw[t][k])
    packet={k:np.stack([row[k] for row in raw]) for k in raw[0]}
    return packet,{k:np.stack(v) for k,v in ys.items()},lat,digest.hexdigest()
def main(g):
    E=Engine(g);N=E.N;pooled=Engine(g,'pooled') if E.p['rating'][:,1].any() else None
    VI=harmonic(E.p['Ybus'],N.known);hidden=np.setdiff1d(np.arange(N.n),N.o);bid=E.p['bus_id']
    for cohort,r in collections():
        if not (r/'integrations.csv').exists():raise RuntimeError('Generator incomplete '+cohort)
        dst=ROOT/'scores_r2'/cohort/g;dst.mkdir(parents=True,exist_ok=True)
        with (r/'integrations.csv').open(encoding='utf-8-sig') as f:ok={a['packet'] for a in csv.DictReader(f) if a['status']=='ok'}
        with (r/'schedule.csv').open(encoding='utf-8-sig') as f:cases=[a for a in csv.DictReader(f) if a['grid']==g and a['packet'] in ok]
        for ei,a in enumerate(cases):
            name=a['packet'];dest=dst/(name+'.json')
            if dest.exists():continue
            j=list(bid).index(int(a['source']));line=[-1,*E.p['edge_id']].index(int(a['line']));on=1+int(np.floor(float(a['on_delay'])/.02+1e-9));off=min(128,1+int(np.floor((float(a['on_delay'])+float(a['duration']))/.02+1e-9)))
            prefix=dict(case=cohort+'/'+name,grid=g,mode=a['configuration'],kind=a['kind'],arm=a['arm'],seed=int(a['seed']),site=int(a['source']))
            records=[]
            with np.load(r/'packets'/(name+'.npz'),allow_pickle=False) as p:
             assert set(p.files)=={'grid','pu','pc','u','c'}
             for sig,inp in signals(p,int(a['seed'])):
                native=sig==SIG[0];q,ys,lat,digest=predict(E,inp,VI,pooled if native else None,full=native,prefix=native and ei==0)
                with np.load(r/'truth'/(name+'.npz')) as labels:truth=labels['v']
                rec=dict(**prefix,sigma=sig,hash=digest,n=len(hidden),nrec=128-off,missing=int((~q['line'][:,line]).sum()),falsecut=int(a['arm']!='trip' and not q['line'][:,0].all()),unique_line=int(q['line'][-1].sum()==1 and q['line'][-1,line]),intact=int(q['line'][-1,0]),candidates=int(q['line'][-1].sum()),early=int(np.any((q['off']>=0)&(np.arange(128)<off))),release=int(q['off'][-1]>=0),conflict=int(q['conflict'].sum()),msmax=max(lat),msmedian=float(np.median(lat)))
                eq=next((e for e in N.classes if line in e),np.array([line]));rec['eq_correct']=int(np.array_equal(np.flatnonzero(q['line'][-1]),eq))
                for k in [1,2,3,5]:
                    mask=q['source'][on+k-1];rec['unique'+str(k)]=int(mask.sum()==1 and mask[j]);rec['wrong'+str(k)]=int(mask.sum()==1 and not mask[j]);rec['contains'+str(k)]=int(mask[j]);rec['sources'+str(k)]=int(mask.sum())
                for key,v in ys.items():
                    e=(v[:,hidden]-truth[:,hidden])**2;rec[key]=float(e.sum());rec[key+'_rec']=float(e[off:].sum());rec[key+'_sag']=float(e[on:off].sum())
                    if key=='bb':
                        rec['valley4']=float(abs(v[on:on+4,hidden].min(0)-truth[on:on+4,hidden].min(0)).mean())
                        rec['worst']=float(np.sqrt(e.mean(0).max()))
                        if native:rec['bus_mse']=e.mean(0).tolist()
                if native:
                    stats=[]
                    for bus in [24,2605,6304]:
                        if bus not in bid[hidden]:continue
                        k=list(bid).index(bus)
                        for layer in ['','outer']:
                            l=q[layer+'lo'][:,k];h=q[layer+'hi'][:,k];actual=truth[:,k];w=h-l;fin=np.isfinite(w);miss=np.maximum(0,np.maximum(l-actual,actual-h))
                            stats.append([bus,layer or 'inner',int(fin.sum()),int((miss>0).sum()),float(w[fin].sum()),float((w[fin]+40*miss[fin]).sum())])
                    rec['interval']=stats
                    if a['kind']=='fault':
                        adj=np.flatnonzero(abs(E.p['Ybus'][j])>1e-10);adj=adj[adj!=j];f=int(adj[np.argmin(bid[adj])])
                        wrong,_,_,_=predict(E,inp,VI,forced=f)
                        error=wrong['point'][:,hidden]-truth[:,hidden];rec['forced_sse']=float((error**2).sum());rec['forced_peak']=float(abs(error).max())
                    if ei==0:
                        np.savez_compressed(dst/'example.npz',bus=bid,point=q['point'],truth=truth,source=q['source'],line=q['line'],obs=N.o,lo=q['lo'],hi=q['hi'])
                records.append(rec)
            tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(records,allow_nan=False),encoding='utf8');tmp.replace(dest)
        print(g,cohort,len(cases),flush=True)
if __name__=='__main__':main(sys.argv[1])
