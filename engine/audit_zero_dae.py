"""Freeze declared permissions before importing a model. A hash records identity, not provenance."""
import ast
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SPEC=ROOT.parent/'真黑箱因果电压波场重构_完整技术方案与实施规范.md'
RULE={
 'network_fields':['Ybus','u0','bus_id','obs','edge_id','ends','stamp','meter_edge','meter_end','load_p','load_q','type','rating'],
 'development_fields':['grid','pu','pc','u','c'],
 'stream_inputs':['48 prefault voltage and current snapshots','one arrived voltage and current snapshot'],
 'excluded':['dynamic internal parameters','Jacobian or simulator response bank','unmeasured bus truth','event labels','future samples'],
 'core_imports':['numpy','math','dataclasses','ac_kcl_cut','blackbox_bank','fusion','bb_receiver'],
 'forbidden_attributes':['TDS','dae','fx','fy','gx','gy','Tf','load','save','savez','memmap','fromfile','tofile','ctypeslib','lib','__dict__','__class__'],
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def freeze(path,value):
    payload=(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError(f'Freeze mismatch: {path}')
    else:
        with path.open('xb') as stream:stream.write(payload)
def inspect_code(source):
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[x.name for x in node.names] if isinstance(node,ast.Import) else [node.module or '']
            if any(n not in RULE['core_imports'] for n in names):raise ValueError(('unapproved module',names))
        if isinstance(node,ast.Attribute) and (node.attr in RULE['forbidden_attributes'] or node.attr.startswith('__')):raise ValueError(('unapproved attribute',node.attr))
        if isinstance(node,ast.Name) and node.id in {'open','eval','exec','compile','globals','locals','getattr','setattr','__import__','breakpoint'}:raise ValueError(('unapproved name',node.id))
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and any(s in node.value for s in ['物理响应/','补偿切线库/','/truth/']):raise ValueError('forbidden data reference')
def main():
    freeze(ROOT/'输入边界冻结.json',dict(spec=sha(SPEC),audit=sha(Path(__file__)),policy=RULE))
    for file in sorted((ROOT/'core').glob('*.py')):inspect_code(file.read_text(encoding='utf8'))
    for source in ('import andes','import numpy as np\nx=np.load("file")','x=s.dae.fx','x=open("truth")'):
        try:inspect_code(source)
        except ValueError:continue
        raise AssertionError(source)
    print('Policy verified. Inspected',len(list((ROOT/'core').glob('*.py'))),'core files.')
if __name__=='__main__':main()
