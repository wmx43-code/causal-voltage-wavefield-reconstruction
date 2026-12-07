from build_banks import *
def run(g):
 net=load_public(g);files=sorted((dev_root(g)/'packets').glob('*.npz'));hist=[];checks={};ev=net['ends'][net['meter_edge'],net['meter_end']]
 for v in files:
    with np.load(v,allow_pickle=False) as p:
        if str(p['grid'])==g:hist.append((p['u']-p['pu'].mean(0),p['c']-p['pc'].mean(0),p['pu']-p['pu'].mean(0)))
 train=hist[::2];validation=hist[1::2];folds=prep_folds([(v,pre) for v,c,pre in validation])
 dst=ROOT/'banks'/g;meta=json.loads((dst/'calibration.json').read_text());theta=meta['theta'];keep={};Y=net['Ybus'];n=len(Y)
 base=objective(PortModel(net,theta).steps(obs=net['obs']),folds)[0]
 for o,j in enumerate(net['obs']):
    if not net['type'][j] or net['load_p'][j]!=0 or net['load_q'][j]!=0:continue
    ids=np.flatnonzero(ev==j);missing=Y[j].copy()
    for i in ids:
        e=net['meter_edge'][i];h=net['meter_end'][i];missing[net['ends'][e]]-=net['stamp'][e,h]
    missing[j]=0
    if np.max(abs(missing))>1e-9 or not len(ids):continue
    xx=[];yy=[]
    for v,c,_ in train:
        y=c[:,ids].sum(1);xx.append(np.stack([y[:-1],v[1:,o],1j*v[1:,o]],axis=-1));yy.append(y[1:])
    X=np.concatenate(xx);y=np.concatenate(yy);a,b,d=np.linalg.lstsq(np.r_[X.real,X.imag],np.r_[y.real,y.imag],rcond=None)[0]
    if not 0<a<1:checks[str(int(j))]='unstable';continue
    trial={**keep,int(j):(float(a),complex(b,d))}
    try:
        model=PortModel(net,theta,terminal=trial);stable=abs(np.linalg.eigvals(model.F)).max()<=1.000001
        score=objective(model.steps(obs=net['obs']),folds)[0] if stable else None
    except np.linalg.LinAlgError:score=None
    checks[str(int(j))]=[base,score]
    if score is not None and score<base:keep=trial;base=score
 if keep:
    model=PortModel(net,theta,terminal=keep);np.save(dst/'main_K.npy',model.steps());np.save(dst/'main_L.npy',model.openings(net['ends'],net['stamp']))
    meta['eta']=objective(model.steps(obs=net['obs']),folds)[1]
 meta.update(terminals={j:[a,b.real,b.imag] for j,(a,b) in keep.items()},terminal_checks=checks)
 (dst/'calibration.json').write_text(json.dumps(meta,indent=1),encoding='utf8')
 print(g,len(keep),flush=True)
if __name__=='__main__':
 for g in GRIDS:run(g)
