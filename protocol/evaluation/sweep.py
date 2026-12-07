"""Scorer-side generation of five matched voltage magnitude noise levels; no scale or seed reaches estimator."""
from simulator import previous,np
from functools import lru_cache
@lru_cache(maxsize=1)
def injector():return previous.rc.RealLBNLNoiseInjector()
SIG=(4.75e-5,1e-4,1e-3,5e-3,.01)
def signals(p,seed):
    y=np.vstack([p['pu'],p['u']]);n=len(p['pu']);c,pref=p['c'],p['pc']
    nv,_=injector().sample_real_noise(y.shape[1],len(y),np.random.default_rng(seed),native_scale=True)
    for sig in SIG:
        v=y if sig==SIG[0] else (abs(y)+(sig/SIG[0]-1)*nv)*np.exp(1j*np.angle(y))
        yield sig,(v[:n],pref,v[n:],c)
