from multiprocessing import Pipe,Process
from time import perf_counter_ns,sleep
from pathlib import Path
import numpy as np,csv,struct,hashlib
ROOT=Path(__file__).resolve().parent
def send(tx,rx,r):
 for f in sorted((r/'packets').glob('*.npz')):
    with np.load(f) as p:
        if str(p['grid'])!='WECC':continue
        tx.send((f.stem,p['pu'],p['pc']));payload=[np.r_[v,c].astype('<c16').tobytes() for v,c in zip(p['u'],p['c'])]
    assert rx.recv()=='ready';start=perf_counter_ns()
    for t,b in enumerate(payload):
        tick=start+20_000_000*t;left=tick-perf_counter_ns()
        if left>600_000:sleep((left-500_000)/1e9)
        while perf_counter_ns()<tick:pass
        tx.send_bytes(struct.pack('<qq',tick,perf_counter_ns())+b)
    assert rx.recv()=='done'
 tx.send(None)
def main():
 from runtime import Engine
 E=Engine('WECC');directory=ROOT/'evaluation';dest=directory/'WECC时钟.csv'
 with dest.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['cohort','case','t','compute_ms','sender_ms','arrival_ms','end_ms','digest'])
    for i in (0,1):
        r=ROOT.parent/'三步因果物理反演_独立研究'/('队列'+str(i));rx,tx=Pipe(False);ack,out=Pipe(False);child=Process(target=send,args=(tx,ack,r));child.start();tx.close();ack.close()
        try:
         while True:
            m=rx.recv()
            if m is None:break
            name,pu,pc=m;n=pu.shape[1];s=E.open(pu,pc);out.send('ready');rows=[];hh=hashlib.sha256()
            for t in range(128):
                b=rx.recv_bytes();tick,pub=struct.unpack_from('<qq',b);obs=np.frombuffer(b,'<c16',offset=16);start=perf_counter_ns();v=s.step(obs[:n],obs[n:]);end=perf_counter_ns()
                for k in ['point','source','line']:hh.update(v[k].tobytes())
                rows.append([i,name,t,(end-start)/1e6,(pub-tick)/1e6,(start-pub)/1e6,(end-tick)/1e6])
            digest=hh.hexdigest();w.writerows([*row,digest] for row in rows);f.flush();out.send('done')
        finally:
            rx.close();out.close();child.join(3)
            if child.is_alive():child.terminate();child.join()
        assert child.exitcode==0
if __name__=='__main__':main()
