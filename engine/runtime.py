from pathlib import Path
import sys,json
import numpy as np
from build_banks import ROOT,load_public
from native_bridge import bridge
from network_ops import Network
from interval_rows import RowTable,RowState
from bb_receiver import BankView,Receiver
class Engine:
 def __init__(self,g,label='main',bankpath=None):
    self.g=g;self.p=p=load_public(g);self.N=Network(p);self.T=RowTable(self.N)
    d=ROOT/'banks'/g;meta=json.loads((d/'calibration.json').read_text())
    if bankpath is not None:d=bankpath
    if not (d/(label+'_K.npy')).exists():label='main'
    self.B=BankView(self.N,np.load(d/(label+'_K.npy'),mmap_mode='r'),np.load(d/(label+'_L.npy'),mmap_mode='r'),meta['eta'])
    self.row,self.port=bridge()
 def open(self,pre,pc,variant='main',forced=None):
    probes=self.N.probes_at(pre.mean(0),pc.mean(0));r=RowState(self.T,probes,pre,pc,self.row)
    return Receiver(self.B,r,self.port,pre,pc,variant,forced)
