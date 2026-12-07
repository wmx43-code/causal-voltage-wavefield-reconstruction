"""Separate post-registration engineering repeat; retain every run and compare output digests."""
from pathlib import Path
import sys
from audit_zero_dae import sha,freeze
import clock_v8 as base
import runtime,runtime_fast
R=Path(__file__).resolve().parent;D=R/'timing_followup'
def main():
 D.mkdir(exist_ok=True);(D/'evaluation').mkdir(exist_ok=True)
 src=R.parent/'三步因果物理反演_独立研究'/'clock_timer123.py';sys.path.insert(0,str(src.parent))
 from clock_timer123 import publish
 freeze(D/'pre.json',dict(optimization=sha(R/'runtime_fast.py'),driver=sha(Path(__file__)),publisher=sha(src),rule='all 20480 frames, one run, same digests; report compute and tick deadlines'))
 runtime.Engine=runtime_fast.Engine;base.send=publish
 # Keep the original reader paths while placing the new clock file in a separate folder.
 from unittest.mock import patch
 orig=Path.open
 def route(self,*a,**kw):
  if self==R/'evaluation'/'WECC时钟.csv':return orig(D/'evaluation'/self.name,*a,**kw)
  return orig(self,*a,**kw)
 with patch.object(Path,'open',route):base.main()
 import csv,numpy as np
 def read(p):
  with p.open() as f:return list(csv.DictReader(f))
 old=read(R/'evaluation'/'WECC时钟.csv');new=read(D/'evaluation'/'WECC时钟.csv');assert len(new)==len(old)==20480
 errors=sum((o['case'],o['t'],o['digest'])!=(n['case'],n['t'],n['digest']) for o,n in zip(old,new))
 import json
 stats={k:{'median':float(np.median(v)),'max':max(v),'late':sum(x>20 for x in v)} for k in ('compute_ms','end_ms') for v in [[float(r[k]) for r in new]]}
 (D/'summary.json').write_text(json.dumps(dict(digest_mismatch_rows=errors,statistics=stats),indent=2));assert errors==0
if __name__=='__main__':main()
