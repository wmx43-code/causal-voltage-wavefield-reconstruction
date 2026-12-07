"""Finite-horizon production entry point. Core estimation and model locks are unchanged."""
import numpy as np
from runtime import Engine
class OnlineWindow:
    def __init__(self,engine,prefault_voltage,prefault_current):
        self.nv=len(engine.N.o)
        self.ni=len(engine.p['meter_edge'])
        volt=self._array(prefault_voltage,(48,self.nv))
        curr=self._array(prefault_current,(48,self.ni))
        self.receiver=engine.open(volt,curr)
        self.frames=0
    @staticmethod
    def _array(value,shape):
        arr=np.asarray(value,dtype=np.complex128)
        if arr.shape!=shape or not np.isfinite(arr).all():
            raise ValueError(f'Expected finite complex phasors of shape {shape}')
        return arr
    def step(self,voltage,current):
        if self.frames>=128:
            raise ValueError('128-frame event window complete')
        v=self._array(voltage,(self.nv,))
        i=self._array(current,(self.ni,))
        result=self.receiver.step(v,i)
        self.frames+=1
        return result
