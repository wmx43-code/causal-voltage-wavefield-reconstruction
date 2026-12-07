import numpy as np
from ac_kcl_cut import BoundarySolve,harmonic,eliminate

class Network:
    def __init__(self,p):
        self.p=p;u=self.u=p['u0'];Y=p['Ybus'];self.n=n=len(u);self.o=o=p['obs'];ends=p['ends'];D=p['stamp'];ell=p['meter_edge'];side=p['meter_end'];self.H=harmonic(Y,o)
        self.local=np.array([list(o).index(i) for i in ends[ell,side]])
        self.diag=D[ell,side,side];self.mut=D[ell,side,1-side]
        self.nodes=np.r_[o,ends[ell,1-side]];self.tag=np.r_[np.full(len(o),-1),ell];self.e=len(D)+1
        self.candidates=[];self.groups={};self.base=None
        priority=np.r_[np.zeros(len(o)),(1+abs(self.diag))/abs(self.mut)]
        order=np.argsort(priority,kind='stable')
        self.indices=[]
        for edge in range(-1,len(D)):
            available=order if edge<0 else order[self.tag[order]!=edge]
            nodes,first=np.unique(self.nodes[available],return_index=True);idx=available[first]
            key=tuple(idx);self.indices.append(idx)
            if key not in self.groups:
                solve=BoundarySolve(Y,u,nodes);F,_=solve.operator()
                self.groups[key]=[nodes,F,solve,[],[],[]]
            nodes,F,S,ids,qv,correct=self.groups[key];ids.append(edge+1)
            if edge<0:
                correct.append(np.zeros((n,2),complex));qv.append(np.array([0,0]));continue
            en=ends[edge];P=np.eye(n)[:,en];L=S.inverse@P[S.h]
            C=np.zeros((n,2),complex);C[S.h]=L
            C=C@np.linalg.solve(np.eye(2)-D[edge]@(u[en,None]*C[en]),D[edge])
            correct.append(u[:,None]*C);qv.append(en)
        for k,(nodes,F,S,ids,qv,corr) in list(self.groups.items()):
            self.groups[k]=(np.array(k),nodes,F,np.asarray(ids),np.asarray(qv),np.asarray(corr))
        self.zero=np.flatnonzero((p['type']==0)&(p['load_p']==0)&(p['load_q']==0))
        self.known,first=np.unique(self.nodes[order],return_index=True);self.probes=order[first]
        self.Q,self.E=eliminate(Y,self.zero,self.known);self.B=np.zeros((self.Q.shape[1],n),complex)
        self.B[:,self.zero]=self.Q.conj().T
        self.unit=self.B/np.maximum(np.linalg.norm(self.B,axis=0),np.finfo(float).eps)
        classes={}
        for k,(end,d) in enumerate(zip(ends,D)):
            order=np.argsort(end);m=d[np.ix_(order,order)]
            key=(tuple(end[order]),tuple(m.ravel()),tuple(np.flatnonzero(ell==k)))
            classes.setdefault(key,[]).append(k+1)
        self.classes=[np.array(v) for v in classes.values() if len(v)>1]
    def probes_at(self,v,c):return np.r_[v,(c-self.diag*v[self.local])/self.mut]
    def fields(self,probes,ids):
        wanted=np.zeros(self.e,bool);wanted[ids]=True;results=np.empty((len(ids),self.n))
        position=np.full(self.e,-1,int);position[ids]=np.arange(len(ids))
        for idx,nodes,F,group,ends,corr in self.groups.values():
            take=np.flatnonzero(wanted[group])
            if not len(take):continue
            base=self.u*(1+F@np.r_[probes[idx]/self.u[nodes]-1,1.])
            v=base+np.einsum('enk,ek->en',corr[take],base[ends[take]])
            results[position[group[take]]]=abs(v)-abs(self.u)
        return results
