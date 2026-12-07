from runtime import *
import cProfile,pstats,csv,sys
def main():
 E=Engine('WECC');r=ROOT/'evaluation/新队列0'
 with (r/'schedule.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 prof=cProfile.Profile();tim=[]
 for arm in ['held','trip','pulse','clear']:
  a=next(z for z in rows if z['arm']==arm and z['grid']=='WECC' and (r/'packets'/(z['packet']+'.npz')).exists())
  with np.load(r/'packets'/(a['packet']+'.npz')) as z:
   s=E.open(z['pu'],z['pc']);u=z['u'];c=z['c']
  prof.enable()
  for v,i in zip(u,c):s.step(v,i)
  prof.disable()
 pstats.Stats(prof).strip_dirs().sort_stats('tottime').print_stats(18)
if __name__=='__main__':main()
