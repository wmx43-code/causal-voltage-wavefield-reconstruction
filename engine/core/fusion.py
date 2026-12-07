"""Visible pre-anchor mismatch in squared pu. Conditional intervals and sensor bounds stay separate."""
import numpy as np
def fit_noise(pre_u,pre_i):
    if len(pre_u)!=48 or len(pre_i)!=48:raise ValueError('48 prefault frames required')
    d=pre_u-pre_u.mean(axis=0)
    return (abs(pre_u).std(axis=0,ddof=1),np.angle(pre_u/pre_u.mean(axis=0)).std(axis=0,ddof=1),
            pre_i.std(axis=0,ddof=1),np.linalg.norm(d,axis=1).max())

def blend(raw,reference,observed,change,H,noise,network_gain,relative_budget,active):
    residual=change-raw[observed]
    variance=np.mean(noise**2)
    excess=max(0.,np.mean(abs(residual)**2)-variance)
    denom=excess+network_gain*variance
    alpha=excess/denom if denom>0 else 0.
    if active:
        size=np.linalg.norm(residual)
        budget=relative_budget*np.linalg.norm(change)+3*np.sqrt(len(change)*variance)
        if size>budget:alpha=1-(1-alpha)*(budget/size)**2
    anchored=raw+H@residual
    return (1-alpha)*anchored+alpha*reference,alpha

def project(reference,inner_lo,inner_hi,outer_lo,outer_hi,observed,change):
    if np.any(outer_lo>outer_hi):raise ValueError('Empty physical outer range')
    lo=np.maximum(inner_lo,outer_lo);hi=np.minimum(inner_hi,outer_hi)
    conflict=lo>hi
    point=np.clip(reference,np.where(conflict,outer_lo,lo),np.where(conflict,outer_hi,hi))
    point[observed]=change
    return point,conflict
