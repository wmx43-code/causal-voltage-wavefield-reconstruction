"""Algebra-preserving cache of recurrent topology masks for a separate timing experiment."""
from runtime import Engine as Registered,np
from network_ops import Network
class CachedNetwork(Network):
 def __init__(self,p):
  super().__init__(p);self.group_index=np.empty(self.e,int);self.slot=np.empty(self.e,int)
  self.blocks=list(self.groups.values())
  for i,(_,_,_,group,_,_) in enumerate(self.blocks):
   self.group_index[group]=i;self.slot[group]=np.arange(len(group))
  self._key=None;self._mapping=[]
 def fields(self,probes,ids):
  key=ids.tobytes()
  if key!=self._key:
   self._key=key;self._mapping=[]
   groups=self.group_index[ids]
   for i in np.unique(groups):
    dest=np.flatnonzero(groups==i);idx,nodes,F,_,en,c=self.blocks[i];slots=self.slot[ids[dest]]
    self._mapping.append((dest,idx,nodes,F,en[slots],c[slots]))
  result=np.empty((len(ids),self.n))
  for dest,idx,nodes,F,ends,c in self._mapping:
   base=self.u*(1+F@np.r_[probes[idx]/self.u[nodes]-1,1.])
   result[dest]=abs(base+np.einsum('enk,ek->en',c,base[ends]))-abs(self.u)
  return result
class Engine(Registered):
 def __init__(self,g):
  from build_banks import load_public,ROOT
  from bb_receiver import BankView
  from interval_rows import RowTable
  from native_bridge import bridge
  import json
  self.g=g;self.p=load_public(g);self.N=CachedNetwork(self.p);self.T=RowTable(self.N);d=ROOT/'banks'/g
  self.B=BankView(self.N,np.asarray(np.load(d/'main_K.npy')),np.asarray(np.load(d/'main_L.npy')),json.loads((d/'calibration.json').read_text())['eta'])
  self.row,self.port=bridge()
