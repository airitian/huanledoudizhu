from __future__ import annotations
import csv
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import scripts.compare_hybrid_router as m
VARIANT=''
def init_worker(variant):
 global VARIANT; VARIANT=variant; m.setup(variant)
def worker(seed): return m.play((seed,VARIANT))
def main():
 seed=1020000; deals=300; by={}
 for variant in ('current','hybrid_wp'):
  with ProcessPoolExecutor(3,initializer=init_worker,initargs=(variant,)) as pool:
   for s,w,t in pool.map(worker,range(seed,seed+deals),chunksize=2): by.setdefault(s,{})[variant]=w
 with open('logs/hybrid_wp_router_paired.csv','w',newline='',encoding='utf8') as f:
  out=csv.writer(f); out.writerow(['seed','current','hybrid_wp'])
  for s in sorted(by): out.writerow([s,by[s]['current'],by[s]['hybrid_wp']])
 print(Counter((v['current'],v['hybrid_wp']) for v in by.values()))
 print('current',sum(v['current'] for v in by.values()),'hybrid',sum(v['hybrid_wp'] for v in by.values()),'games',len(by))
if __name__=='__main__':main()
