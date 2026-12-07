"""Portable validation. Run from a repository with V8_data.zip extracted beside this file."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,argparse,csv,hashlib,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'engine'))
import numpy as np
from online import OnlineWindow,Engine
def main():
 a=argparse.ArgumentParser();a.add_argument('--grid',default='IEEE39');a.add_argument('--all',action='store_true');a.add_argument('--sweep',action='store_true');args=a.parse_args()
 with (R/'assets/cases.csv').open(encoding='utf-8-sig') as f:cases=[r for r in csv.DictReader(f) if r['grid']==args.grid]
 if not args.all:cases=cases[:1]
 E=Engine(args.grid);hidden=np.setdiff1d(np.arange(E.N.n),E.N.o)
 for case in cases:
  key=case['case'];cohort,stem=key.split('/');p=R/'assets'/cohort
  levels=[4.75e-5,1e-4,1e-3,5e-3,.01] if args.sweep and cohort!='confirm' else [4.75e-5]
  with np.load(p/'packets'/(stem+'.npz')) as z:pre,pc,vol,cur=[z[k] for k in ['pu','pc','u','c']]
  U=np.vstack((pre,vol));expected=json.loads(case['expected'])
  perturb=np.load(p/'noise'/(stem+'.npy')) if len(levels)>1 else None
  for i,sig in enumerate(levels):
   v=U if i==0 else (abs(U)+(sig/levels[0]-1)*perturb)*np.exp(1j*np.angle(U))
   stream=OnlineWindow(E,v[:48],pc);digest=hashlib.sha256();points=[]
   for u,c in zip(v[48:],cur):
    q=stream.step(u,c);points.append(q['point'].copy())
    for k in ('point','source','line'):digest.update(q[k].tobytes())
   with np.load(p/'truth'/(stem+'.npz')) as z:truth=z['v']
   sse=float(np.sum((np.stack(points)[:,hidden]-truth[:,hidden])**2));np.testing.assert_allclose(sse,expected[i][1],rtol=1e-5,atol=1e-12)
   print(key,sig,'SSE',sse,'digest match',digest.hexdigest()==expected[i][0])
if __name__=='__main__':main()
