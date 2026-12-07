"""Deduplicated passive equations. ZIP fractions can range over the full nonnegative simplex."""
import numpy as np
class RowTable:
 def __init__(self,N):
    self.N=N;p=N.p;Y=p['Ybus'];n=N.n;dim=len(N.nodes)
    keys={};lookup=[];own=[];bus=[];diag=[];known=[];usable=[];cols=[];values=[];starts=[0]
    for a,idx in enumerate(N.indices):
        indexed=np.full(n,dim,int);indexed[N.nodes[idx]]=idx
        ends=p['ends'][a-1] if a else np.array([],int)
        for j in range(n):
            row=Y[j].copy()
            if j in ends:row[ends]-=p['stamp'][a-1,int(ends[1]==j)]
            d=row[j];row[j]=0;ns=np.flatnonzero(abs(row)>1e-12);c=indexed[ns]
            key=(j,int(indexed[j]),d,tuple(c),tuple(row[ns]))
            if key not in keys:
                keys[key]=len(bus);bus.append(j);own.append(indexed[j]);diag.append(d);known.append(indexed[j]<dim)
                usable.append(p['type'][j]==0 and np.all(c<dim))
                cols.extend(c);values.extend(row[ns]);starts.append(len(cols))
            lookup.append(keys[key])
    self.arr=[np.ascontiguousarray(a,dtype=t) for a,t in [(cols,'i4'),(starts,'i4'),(values,'c16'),(own,'i4'),(bus,'i4'),(known,'u1'),(usable,'u1'),(diag,'c16')]]
    self.lookup=np.array(lookup,'i4').reshape(N.e,n)
class RowState:
 def __init__(self,T,pre,pre_v,pre_c,rows):
    self.T=T;N=T.N;p=N.p;self.rows=rows;self.mag=np.max(abs(pre_v-pre_v.mean(0)),axis=0)
    self.ri=np.max(abs(pre_c-pre_c.mean(0)),axis=0);v=pre_v.mean(0);self.err=np.r_[self.mag,(self.ri+abs(N.diag)*self.mag[N.local])/abs(N.mut)]
    self.rad=np.r_[self.err,0.]
    # Use the best nominal direct/remote disk when available. Unobserved prefault magnitudes remain unconstrained.
    l0=np.zeros(N.n);h0=np.full(N.n,np.inf);j=N.known;ix=N.probes
    l0[j]=np.maximum(0,abs(pre[ix])-self.err[ix]);h0[j]=abs(pre[ix])+self.err[ix]
    own,bus,known,valid,d=T.arr[3:];valid=valid.copy()
    # Warm-start only with passive rows explained at nominal voltage by reported loads and shunts.
    u=p['u0'];balance=abs(p['Ybus']@u+np.conj((p['load_p']+1j*p['load_q'])/u))
    guard=np.asarray(balance,dtype='d')+np.finfo(float).eps*np.linalg.norm(p['Ybus'],ord=np.inf)
    lo=np.zeros((len(bus),2,3));hi=lo.copy()
    for k,name in enumerate(('load_p','load_q')):
        # Independent component boxes overbound the simplex; voltage normalization uses the prefault outer disk.
        for col in range(3):
            den=np.maximum(l0[bus],np.finfo('f').eps)**col
            v=p[name][bus]/den;lo[:,k,col]=np.minimum(0,v);hi[:,k,col]=np.maximum(0,v)
    valid[(l0[bus]==0)&((p['load_p'][bus]!=0)|(p['load_q'][bus]!=0))]=0
    abc=np.hypot(np.maximum(abs(lo[:,0]),abs(hi[:,0])),np.maximum(abs(lo[:,1]),abs(hi[:,1])))
    self.parts=[own,bus,known,valid,d,l0,h0,lo,hi,abc,guard,T.lookup];self.tmp=[np.empty(len(bus)),np.empty(len(bus)),np.empty(len(bus),'u1')]
    self.total=np.zeros(len(pre),complex);self.k=0
 def one(self,probe,mask):
    N=self.T.N;keep=mask.copy();lo=np.empty(N.n);hi=np.empty(N.n)
    args=self.T.arr[:3]+[np.r_[probe,0j],self.rad]+self.parts+[mask,keep,lo,hi]+self.tmp
    self.rows(len(self.T.arr[4]),N.n,N.e,*args)
    if not keep.any():return mask.copy(),lo,hi,True
    return keep,lo,hi,False
 def frame(self,probe,mask):
    keep,lo,hi,conf=self.one(probe,mask)
    # Averaging linear zero-injection equalities is sound with unchanged topology.
    # Nonlinear ZIP current is not ZIP current evaluated at mean voltage.
    self.k+=1;self.total+=probe
    valid=self.parts[3];bus=self.parts[1];p=self.T.N.p
    self.parts[3]=valid*((p['load_p'][bus]==0)&(p['load_q'][bus]==0))
    avg,_,_,conf2=self.one(self.total/self.k,keep)
    self.parts[3]=valid
    return avg,lo,hi,conf or conf2
