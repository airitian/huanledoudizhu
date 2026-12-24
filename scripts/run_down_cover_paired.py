import csv
from concurrent.futures import ProcessPoolExecutor
from scripts.test_down_cover import setup, run
from collections import Counter

def main():
 seed=980000; deals=300; modes=('current','cover4')
 with ProcessPoolExecutor(4,initializer=setup) as pool:
  rows=list(pool.map(run,[(seed+n,m) for n in range(deals) for m in modes],chunksize=2))
 by={}
 for s,m,w,o in rows: by.setdefault(s,{})[m]=(w,o)
 with open('logs/down_cover_paired.csv','w',newline='',encoding='utf8') as f:
  cc=csv.writer(f); cc.writerow(['seed','current','cover4','current_over','cover4_over'])
  for s in sorted(by): cc.writerow([s,by[s]['current'][0],by[s]['cover4'][0],by[s]['current'][1],by[s]['cover4'][1]])
 c=Counter((v['current'][0],v['cover4'][0]) for v in by.values()); print(c)
 print('current',sum(v['current'][0] for v in by.values()),'cover4',sum(v['cover4'][0] for v in by.values()),'n',len(by))
if __name__=='__main__': main()
