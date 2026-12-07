"""Closed-loop surrogate assembled solely from public terminal data and fitted proxy coefficients."""
import numpy as np

def real_stack(z):return np.concatenate((z.real,z.imag),axis=0)
def complex_matrix(z):return np.block([[z.real,-z.imag],[z.imag,z.real]])

class PortModel:
    def __init__(self,net,theta,pooled=False,terminal=None):
        u=np.asarray(net['u0']);Y=net['Ybus'];n=len(u);self.n=n
        ratings=np.array(net['rating'],copy=True)
        if pooled:ratings[:,0]+=ratings[:,1];ratings[:,1]=0
        ys=Y.copy();ys[np.diag_indices(n)]+=np.conj(net['load_p']+1j*net['load_q'])/abs(u)**2
        terminal={} if terminal is None else terminal
        i0=ys@u
        for j in terminal:ratings[j]=0
        gen,types=np.nonzero(ratings>0)
        size=sum(3 if q==0 else 2 for q in types)+2*len(terminal);A=np.zeros((size,size));B=np.zeros((size,2*n))
        S=np.zeros((n,size),complex);row=0;directory=[]
        for j,t in zip(gen,types):
            sn=ratings[j,t];xx=theta[0 if t==0 else 5];g=sn/(1j*xx)
            curr=i0[j]*sn/ratings[j].sum();E=u[j]+curr/g
            width=3 if t==0 else 2
            sl=slice(row,row+width);ends=[row,row+width-1];S[j,ends]=[g*1j*E,g*E/abs(E)];ys[j,j]+=g
            directory.append((j,t,sn,g,curr,row,width));row+=width
        for j,t,sn,g,curr,r,width in directory:
            # dP=Re(conj(I0)*dU + U0*conj(dI)), dI=S*x-g*dU.
            p=np.real(u[j]*np.conj(S[j,r:r+width]))
            a=np.conj(curr)-np.conj(u[j])*g
            dp=np.array([a.real,-a.imag]);dv=np.array([u[j].real,u[j].imag])/abs(u[j])
            at=[j,n+j];ii=np.arange(r,r+width)
            if t==0:
                _,mh,dd,tau,kv=theta[:5]
                A[r,r+1]=2*np.pi*60;A[r+1,r+1]=-dd/mh
                A[r+1,ii]-=p/(mh*sn);B[r+1,at]=-dp/(mh*sn)
                A[r+2,r+2]=-1/tau;B[r+2,at]=kv*dv/tau
            else:
                _,tp,kp,tq,kq=theta[5:];A[r,r]=-1/tp;A[r,ii]-=kp*p/(tp*sn);B[r,at]=-kp*dp/(tp*sn)
                A[r+1,r+1]=-1/tq;B[r+1,at]=-kq*dv/tq
        for j,(pole,gain) in terminal.items():
            # Current ARX i[k]=pole*i[k-1]+gain*v[k], represented exactly at the BE step.
            rate=(1/pole-1)/.02
            A[row:row+2,row:row+2]=-rate*np.eye(2)
            B[np.ix_([row,row+1],[j,n+j])]=complex_matrix(np.array([[gain/(.02*pole)]]))
            S[j,row:row+2]=[1,1j];row+=2
        # Backward Euler. Input a nodal complex current increment.
        Z=np.linalg.inv(ys);K=real_stack(Z@S);Z=complex_matrix(Z)
        self.F=np.linalg.inv(np.eye(size)-.02*(A+B@K))
        self.G=.02*self.F@B@Z;self.C=K@self.F;self.D=Z+K@self.G
        self.u=u;self.pq=complex_matrix(np.diag(1/np.conj(u)))@np.diag(np.r_[np.ones(n),-np.ones(n)])
    def steps(self,frames=129,obs=None):
        n=self.n;rows=np.arange(n) if obs is None else np.asarray(obs);c=self.C[np.r_[rows,n+rows]]
        d=self.D[np.r_[rows,n+rows]]@self.pq;delta=self.G@self.pq;state=np.zeros_like(delta)
        out=np.empty((frames,len(rows),2*n),np.complex64)
        for t in range(frames):
            v=c@state+d;out[t]=v[:len(rows)]+1j*v[len(rows):];state=self.F@state+delta
        return out
    def openings(self,ends,stamp,frames=129):
        n=self.n;e=len(ends);x=np.zeros((e,len(self.F)));out=np.empty((frames,e,n),np.complex64)
        indexes=np.c_[ends,n+ends];block=np.stack([complex_matrix(s) for s in stamp])
        # (I-Dline*Dnet_ends)^-1 * Dline fixes the switched branch injection on every step.
        local=self.D[indexes[:,:,None],indexes[:,None,:]]
        gain=np.linalg.solve(np.eye(4)-block@local,block)
        base=real_stack(self.u)[indexes];C=self.C[indexes];B=self.G.T[indexes];D=self.D.T[indexes]
        for t in range(frames):
            z=np.einsum('eij,ej->ei',gain,base+np.einsum('eij,ej->ei',C,x))
            du=x@self.C.T+np.einsum('ei,eij->ej',z,D);out[t]=du[:,:n]+1j*du[:,n:]
            x=x@self.F.T+np.einsum('ei,eij->ej',z,B)
        return out
