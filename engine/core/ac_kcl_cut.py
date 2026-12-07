"""Network-only conditional reference at fixed boundary and specified residual injections."""
import numpy as np

def harmonic(Y, observed):
    weight=abs(Y).copy()
    np.fill_diagonal(weight,0)
    lap=np.diag(weight.sum(axis=1))-weight
    hidden=np.setdiff1d(np.arange(len(Y)),observed)
    H=np.zeros((len(Y),len(observed)))
    H[observed]=np.eye(len(observed))
    if len(hidden):H[hidden]=np.linalg.solve(lap[np.ix_(hidden,hidden)],-lap[np.ix_(hidden,observed)])
    return H

def voltage_disk(current,local_voltage,stamp,current_radius,voltage_radius):
    if abs(stamp[0,1])==0:raise ValueError('Unobservable remote voltage')
    return ((current-stamp[0,0]*local_voltage)/stamp[0,1],
            (current_radius+abs(stamp[0,0])*voltage_radius)/abs(stamp[0,1]))

def eliminate(Y,zero_rows,observed):
    hidden=np.setdiff1d(np.arange(len(Y)),observed)
    A=Y[zero_rows];U,s,_=np.linalg.svd(A[:,hidden],full_matrices=True)
    tol=(max(A.shape)*np.finfo(float).eps*s[0]) if len(s) else 0.
    Q=U[:,np.count_nonzero(s>tol):]
    return Q,Q.conj().T@A[:,observed]

class BoundarySolve:
    def __init__(self,Y,u0,observed):
        self.Y=Y;self.u0=u0;self.o=np.asarray(observed,int)
        self.h=np.setdiff1d(np.arange(len(Y)),self.o)
        self.A=Y*u0[None,:]-np.diag(Y@u0)
        self.inverse=np.linalg.inv(self.A[np.ix_(self.h,self.h)])
        self.cross=self.A[np.ix_(self.h,self.o)]

    def operator(self,ends=None,stamp=None):
        """Affine map for the current boundary. Rank update is two complex coordinates."""
        n=len(self.Y);h=self.h;o=self.o
        identity=np.eye(n,dtype=complex)
        rhs=np.c_[-self.cross,np.zeros(len(h))]
        if ends is not None:
            P=identity[:,ends];Ph=P[h];D=stamp
            Q=P.T*self.u0
            rhs[:,:-1]+=Ph@D@Q[:,o]
            rhs[:,-1]+=Ph@D@self.u0[ends]
            left=self.inverse@Ph
            inverse=self.inverse+left@np.linalg.solve(np.eye(2)-D@Q[:,h]@left,D@Q[:,h]@self.inverse)
        else:inverse=self.inverse
        F=np.zeros((n,len(o)+1),complex);F[o,:-1]=np.eye(len(o));F[h]=inverse@rhs
        return F,inverse

    def reconstruct(self,operator,observed_voltage,injection=None):
        F,inverse=operator
        z=F@np.r_[observed_voltage/self.u0[self.o]-1,1.]
        if injection is not None:z[self.h]+=inverse@injection
        return self.u0*(1+z)
