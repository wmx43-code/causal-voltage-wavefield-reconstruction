from pathlib import Path
from audit_zero_dae import ROOT,sha,freeze,main
from build_banks import GRIDS
import json
def seal():
 main()
 sources=list((ROOT/'core').glob('*.py'))+[ROOT/f for f in ['audit_zero_dae.py','runtime.py','native_bridge.py','native_hashes.py','build_banks.py','terminal_selection.py','evaluation/simulator.py','evaluation/plan.txt']]
 sources+=list((ROOT/'native').glob('*.dll'))+list((ROOT/'banks').rglob('*.npy'))+list((ROOT/'banks').rglob('*.json'))+list((ROOT/'public').glob('*.npz'))
 for i in range(3):
    sources+=[ROOT/'evaluation'/('新队列'+str(i))/n for n in ['schedule.csv','queue.json']]
 for g in GRIDS:
    assert (ROOT/'banks'/g/'main_K.npy').is_file()
 sources += [ROOT/f for f in ['evaluate_v8.py','clock_v8.py','evaluation/sweep.py']]
 freeze(ROOT/'模型与计划冻结_r2.json',{str(p.relative_to(ROOT)):sha(p) for p in sources})
if __name__=='__main__':seal()
