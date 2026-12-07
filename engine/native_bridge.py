"""Explicit ABI bridge. Only the two pinned local binaries can be loaded."""
from pathlib import Path
import ctypes
import hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
def pin(filename,expected):
 p=ROOT/'native'/filename
 if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError(filename)
 return ctypes.CDLL(str(p))
def bridge():
 from native_hashes import ROWS,PORT
 row=pin('rows_p123.dll',ROWS).row_interval;row.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*24;row.restype=None
 rank=pin('port_kernel.dll',PORT).rank_ports;rank.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6;rank.restype=None
 def rows(count,n,e,*arr):
    assert len(arr)==24 and all(x.flags.c_contiguous for x in arr)
    row(count,n,e,*[x.ctypes.data for x in arr])
 def ports(n,t,w,*arr):
    assert len(arr)==6 and all(x.flags.c_contiguous for x in arr)
    rank(n,t,w,*[x.ctypes.data for x in arr])
 return rows,ports
