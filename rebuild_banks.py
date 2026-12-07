"""Fit a public-data-only bank in a fresh output directory of the paired release bundle."""
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'engine'))
import build_banks as b
from audit_zero_dae import sha,inspect_code
def main(g):
 if g not in b.GRIDS:raise ValueError(g)
 dev=R/'assets/development'/g
 model=R/'engine/banks'/g/'calibration.json';meta=json.loads(model.read_text())
 for name,expected in meta['dev'].items():
  if sha(dev/'packets'/name)!=expected:raise ValueError(name)
 for f in (R/'engine/core').glob('*.py'):inspect_code(f.read_text(encoding='utf8'))
 import shutil
 public=b.ROOT/'public'/(g+'.npz');b.dev_root=lambda _:dev;b.ROOT=R/'rebuilt';(b.ROOT/'public').mkdir(parents=True,exist_ok=True)
 shutil.copyfile(public,b.ROOT/'public'/public.name);b.build(g)
 trial=b.ROOT/'banks'/g/'calibration.json';cfg=json.loads(trial.read_text());print('Rebuilt',g,cfg['theta'],cfg['eta'])
if __name__=='__main__':main(sys.argv[1])
