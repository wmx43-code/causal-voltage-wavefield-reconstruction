"""Privileged fixture producer, outside V8 calibration and inference. Only the named public fields cross the boundary."""
from pathlib import Path
import sys
V8=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V8.parent/'三步因果物理反演_独立研究'))
from env_local import OLD,GRIDS,Wiring,adapted_setup,np,pd
from research6 import previous
import make_packets
import json
ALL=(*GRIDS,'IBR30')
def export():
    dest=V8/'public';dest.mkdir(exist_ok=True)
    for g in ALL:
        w=Wiring(g);m,st,edges,_=adapted_setup(g,int(g=='WECC'));s=previous.raw(g,int(g=='WECC'))
        s.setup();s.PFlow.run();assert s.PFlow.converged
        ids=np.asarray(s.Bus.idx.v,int);pos={v:i for i,v in enumerate(ids)};assert np.array_equal(ids,m.ids)
        bus_types=np.zeros(len(ids),int);rating=np.zeros((len(ids),2))
        for name in ['GENROU','GENCLS','REGCP1','REGCV1','REGCA1']:
            device=getattr(s,name,None)
            if device is None:continue
            for bus,on,sn in zip(device.bus.v,device.u.v,device.Sn.v):
                if on:
                    j=pos[int(bus)];t=1 if name in ('GENROU','GENCLS') else 2
                    bus_types[j]|=t;rating[j,t-1]+=float(sn)/s.config.mva
        p=np.zeros(len(ids));q=p.copy()
        for b,on,pp,qq in zip(s.PQ.bus.v,s.PQ.u.v,s.PQ.p0.v,s.PQ.q0.v):
            if on:p[pos[int(b)]]+=pp;q[pos[int(b)]]+=qq
        ell=list(edges);ends=np.asarray([edges[k][0] for k in ell]);stamp=np.asarray([edges[k][1] for k in ell]);slot={k:i for i,k in enumerate(ell)}
        cells=np.array([slot[k] for k in w.line]);orient=(ends[cells,1]==w.local).astype(int)
        np.savez(dest/(g+'.npz'),Ybus=st['Ybus'],u0=s.Bus.v.v*np.exp(1j*s.Bus.a.v),bus_id=ids,obs=m.obs,edge_id=ell,ends=ends,stamp=stamp,meter_edge=cells,meter_end=orient,load_p=p,load_q=q,type=bus_types,rating=rating)
        print('export',g,np.bincount(bus_types),flush=True)
def queue():
    make_packets.GRIDS=ALL
    for name,seed,num in [('IBR开发',17574021,4),('新队列0',73018549,8),('新队列1',83018583,8),('新队列2',93018597,8)]:
        make_packets.GRIDS=('IBR30',) if name=='IBR开发' else ALL
        dest=V8/'evaluation'/name
        if (dest/'integrations.csv').exists():continue
        make_packets.main(str(dest),seed,num)
if __name__=='__main__':
    export()
    if '--queue' in sys.argv:queue()
