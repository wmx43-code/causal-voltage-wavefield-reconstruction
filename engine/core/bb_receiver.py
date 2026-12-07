import numpy as np
from fusion import fit_noise,project
class BankView:
 def __init__(self,N,K,L,eta):
    self.N=N;self.K=K;self.L=L;self.eta=eta;self.u=N.u
    n=N.n;o=N.o
    D=np.ascontiguousarray(K[:128,:, :].reshape(128,n,2,n).transpose(0,3,1,2)[:,:,o,:].transpose(0,1,3,2))
    self.X=np.ascontiguousarray(-np.concatenate((D.real,D.imag),axis=-1),dtype='f')
    X=self.X
    def gram(x):
        a,b=x[:,:,0],x[:,:,1]
        return np.stack([np.einsum('tsv,tsv->ts',a,a),np.einsum('tsv,tsv->ts',a,b),np.einsum('tsv,tsv->ts',b,b)],axis=-1)
    self.G=np.ascontiguousarray(gram(X).cumsum(0,dtype=float))
    self.P=np.zeros((128,128,n,3),'f')
    for k in range(1,128):self.P[k,:128-k]=gram(X[k:]-X[:-k]).cumsum(0)
    self.response=K.reshape(129,n,2,n).transpose(0,3,1,2)
    self.kappa=float(np.mean(np.sum(N.H**2,axis=1)))
class Receiver:
 def __init__(self,B,physical,port_kernel,pre,pre_i,variant='main',forced=None):
    self.B=B;self.N=N=B.N;self.physical=physical;self.rank=port_kernel;self.variant=variant;self.forced=forced
    self.v0=pre.mean(0);self.rv=abs(pre).mean(0);self.c0=pre_i.mean(0);self.sv,self.sa,self.si,self.r=fit_noise(pre,pre_i)
    self.preprobe=N.probes_at(self.v0,self.c0);self.prev=self.v0;self.r=max(self.r,np.finfo(float).eps)
    self.pre_reference=N.fields(self.preprobe,np.array([0]))[0]
    self.t=-1;self.on=-1;self.off=-1;self.weakoff=-1;self.held=None
    self.source=np.ones(N.n,bool);self.phy=np.ones(N.e,bool);self.score=np.zeros(N.e)
    self.H=np.zeros((128,N.n,2));self.hist=np.zeros((128,128),'i4');self.out=np.zeros(11);self.rhs=np.zeros((N.n,2));self.energy=0.
    self.last_static=np.zeros(N.n);self.older=None;self.weak_energy=np.zeros(2)
    self.ablation=False
 def step(self,v,c):
    B=self.B;N=self.N;self.t+=1;t=self.t;n=N.n;o=N.o
    y=v-self.v0;dv=abs(v)-self.rv;d=v-self.prev;self.prev=v.copy()
    probe=N.probes_at(v,c);refV=N.H@dv
    yri=np.r_[y.real,y.imag];magvar=float(np.mean(self.sv**2))
    weak_signal=False;inconsistent=False;current=np.zeros(n);raw=current.copy()
    if self.on<0 and np.linalg.norm(y)>self.r and np.linalg.norm(d)>2*self.r and np.any(abs(y)**2>abs(self.v0)*self.physical.mag):
        self.on=t;self.first=y.copy()
    if self.on<0:
        dots=np.ascontiguousarray(B.X[:t+1].reshape(-1,len(yri))@yri.astype('f'))
        self.rank(n,t,128,dots,B.G,B.P,self.H,self.hist,self.out)
        hold,st,j,a,b,rel,rs,rj,end,pa,pb=self.out
        noise=self.r**2;st,j,rs,rj,end=map(int,(st,j,rs,rj,end))
        if hold>noise or rel>noise:
            weak_signal=True
            if self.held is None:self.held=(st,j,np.array([a,b]))
            h0,j0,b0=self.held
            if t>0 and end>h0 and rel-hold>noise and self.weakoff<0:
                held=-B.X[t-h0,j0].T@b0
                released=held+B.X[t-end,j0].T@b0
                # Use signs of the loading dictionary consistently; compare locked prefix predictions.
                held=-held;released=-released
                if np.linalg.norm(yri-released)+self.r<np.linalg.norm(yri-held):self.weakoff=t
            if self.weakoff>=0 and end>rs:
                raw=-(B.response[t-rs,rj]-B.response[t-end,rj])@np.array([pa,pb])
            else:raw=-B.response[t-st,j]@np.array([a,b])
            raw=abs(N.u+raw)-abs(N.u);err=dv-raw[o];s=max(0.,np.mean(err**2)-magvar)
            alpha=s/(s+B.kappa*magvar) if s+B.kappa*magvar else 0.
            f=(1-alpha)*(raw+N.H@err)+alpha*refV
        else:f=np.zeros(n)
        lo=f-B.eta*np.linalg.norm(dv);hi=f+B.eta*np.linalg.norm(dv)
        outerlo=np.full(n,-np.inf);outerhi=-outerlo;out=f.copy();mask=self.phy.copy();conf=np.zeros(n,bool)
        if self.variant=='network':out=refV
        if self.ablation:self.alternatives=dict(network=refV.copy(),fixed=out.copy(),dynamic=(raw+N.H@(dv-raw[o]) if weak_signal else out.copy()))
    else:
        age=t-self.on;D=-B.X[age]
        if self.off<0 and age:
            j=self.best;on=D[j].T@self.beta[j];clear=(D[j]+B.X[0,j]).T@self.beta[j]
            if np.vdot(self.first,d).real<0 and np.linalg.norm(d)>2*self.r and np.linalg.norm(yri-clear)+self.r<np.linalg.norm(yri-on):self.off=t
        if self.off<0:
            self.rhs+=D@yri;self.energy+=yri@yri
            a,b,dg=B.G[age].T;det=a*dg-b*b;valid=det>np.finfo(float).eps*a*dg
            den=np.where(valid,det,1)
            self.beta=np.c_[(dg*self.rhs[:,0]-b*self.rhs[:,1])/den,(a*self.rhs[:,1]-b*self.rhs[:,0])/den];self.beta[~valid]=0
            rss=np.sqrt(np.maximum(0,self.energy-(self.beta*self.rhs).sum(1)))
            sel=rss<=rss.min()+self.r*np.sqrt(age+1)
            if len(N.E):
                z=N.E@(probe[N.probes]-self.preprobe[N.probes])
                gap=np.sqrt(np.maximum(0,np.vdot(z,z).real-abs(N.unit.conj().T@z)**2))
                keep=sel&(gap<=np.linalg.norm(abs(N.E)@(2*self.physical.err[N.probes])))
                if keep.any():sel=keep
            self.source=sel;self.best=int(np.argmin(np.where(sel,rss,np.inf)))
        sites=np.flatnonzero(self.source) if self.forced is None else np.array([self.forced])
        raw=B.response[age,sites]
        if self.off>=0:raw=raw-B.response[t-self.off,sites]
        delta=np.einsum('sni,si->sn',raw,self.beta[sites])
        if self.off<0:
            ids=np.array([0]);mask=np.ones(N.e,bool)
            outerlo=np.full(n,-np.inf);outerhi=-outerlo
            outerlo[N.known]=np.maximum(0,abs(probe[N.probes])-self.physical.err[N.probes])-(abs(self.preprobe[N.probes])+self.physical.err[N.probes])
            outerhi[N.known]=abs(probe[N.probes])+self.physical.err[N.probes]-np.maximum(0,abs(self.preprobe[N.probes])-self.physical.err[N.probes])
        else:
            current_ok=np.ones(N.e,bool)
            current_ok[1+N.p['meter_edge'][abs(c)>self.physical.ri]]=False
            self.phy &= current_ok
            if not self.phy.any():
                inconsistent=True
                self.phy=current_ok
            mask,outerlo,outerhi,rejected=self.physical.frame(probe,self.phy);self.phy=mask.copy()
            inconsistent |= rejected
            empty=outerlo>outerhi
            if inconsistent or empty.any():
                inconsistent=True
                outerlo[:]=-np.inf
                outerhi[:]=np.inf
            ids=np.flatnonzero(mask)
            # Profile over retained source hypotheses, preserve equivalences.
            line=np.concatenate([np.zeros((1,len(o)),complex),B.L[t-self.off,:,o].reshape(len(o),-1).T])
            besterr=np.full(len(ids),np.inf)
            for s in delta[:,o]:
                rr=np.linalg.norm(y-s-line[ids],axis=1);besterr=np.minimum(besterr,rr)
            self.score[ids]+=besterr**2;cost=np.sqrt(self.score[ids]/(1+t-self.off))
            tol=self.r+B.eta*np.linalg.norm(y)
            ids=ids[cost<=cost.min()+tol];mask=np.zeros(N.e,bool);mask[ids]=True
            for eq in N.classes:
                if mask[eq].any():mask[eq]=True
            ids=np.flatnonzero(mask)
        base=N.fields(probe,ids if self.variant!='fixed' else np.array([0]))-self.pre_reference
        # Normalize the reference to this event's measured prefault boundary where available.
        if self.variant=='fixed':base=np.broadcast_to(base,(len(ids),n))
        if self.off<0:line=np.zeros((1,n),complex)
        else:
            line=B.L[t-self.off,np.maximum(0,ids-1)].copy();line[ids==0]=0
        lo=np.full(n,np.inf);hi=-lo;first=None;modelvar=np.zeros(n);aprev=self.r
        if self.ablation:
            fixedref=N.fields(probe,np.array([0]))-self.pre_reference
            dlo=np.full(n,np.inf);dhi=-dlo;flo=dlo.copy();fhi=dhi.copy()
        for s in delta:
            estimates=abs(N.u+s+line)-abs(N.u);err=dv-estimates[:,o]
            mse=np.mean(err**2,axis=1)
            var=np.maximum(0,mse-magvar);alpha=var/np.maximum(var+B.kappa*magvar,np.finfo(float).tiny)
            if self.off<0:
                norm=np.sqrt(mse*len(o));budget=B.eta*np.linalg.norm(dv)+3*np.sqrt(len(o)*magvar)
                alpha=1-(1-alpha)*np.minimum(1,budget/np.maximum(norm,np.finfo(float).tiny))**2
            f=estimates+err@N.H.T
            if self.ablation:
                dlo=np.minimum(dlo,f.min(0));dhi=np.maximum(dhi,f.max(0))
                fixed=(1-alpha[:,None])*f+alpha[:,None]*fixedref
                flo=np.minimum(flo,fixed.min(0));fhi=np.maximum(fhi,fixed.max(0))
            if self.variant=='network':f=base
            elif self.variant!='dynamic':f=(1-alpha[:,None])*f+alpha[:,None]*base
            lo=np.minimum(lo,f.min(0));hi=np.maximum(hi,f.max(0))
            if first is None:first=f[0]
        # Linear LS propagation for each source, conservative across surviving columns.
        a,b,dg=B.G[age if self.off<0 else self.off-self.on-1,sites].T
        tr=a+dg;lam=2*np.maximum(0,a*dg-b*b)/np.maximum(tr+np.hypot(a-dg,2*b),np.finfo(float).tiny)
        unc=np.max(np.linalg.norm(raw,axis=-1)*np.sqrt(magvar/np.maximum(lam,np.finfo(float).tiny))[:,None],axis=0)
        width=B.eta*np.sqrt(np.mean(dv**2))+unc
        reference=(lo+hi)*.5
        lo-=width;hi+=width
        out,conf=project(reference,lo,hi,outerlo,outerhi,o,dv)
        if inconsistent:conf[:]=True
        if self.ablation:
            self.alternatives={k:np.clip((l+h)*.5,outerlo,outerhi) for k,l,h in [('network',base.min(0),base.max(0)),('dynamic',dlo,dhi),('fixed',flo,fhi)]}
    out[o]=dv
    staticVI=N.H@(dv) if self.on<0 else None
    return dict(point=out,source=self.source.copy(),line=mask,phy=self.phy.copy(),on=self.on,off=max(self.off,self.weakoff),lo=lo,hi=hi,outerlo=outerlo,outerhi=outerhi,conflict=conf)
