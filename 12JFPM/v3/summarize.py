"""Aggregate each person first and compare methods using paired participant means."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import numpy as np,json,csv
root=Path(__file__).resolve().parent
rows=defaultdict(list)
subject_pairs=np.array(list(product([-1,1],repeat=10)))
for name in ['original','rotated']:
    with (root/f'{name}.csv').open() as fp:
        for r in csv.DictReader(fp):
            f=int(r['fold'])
            s=int(r['subject'])
            b=int(r['block'])
            c=int(r['true_class'])
            d=int(r['donor'])
            k=r['method']
            assert 4<=b<=15 and (b-1)//3!=f and (s==d)==(k!='swap')
            rows[f,s,r['window'],k].append(int(r['predicted_class'])==c)
for (f,s,w,m),v in rows.items():
    assert len(v)==(144 if f==0 else 108)*(9 if m=='swap' else 1)
methods=['direct','FB-eTRCA','white','formula','residual','swap']
results={}
with (root/'summary.csv').open('w',newline='') as fp:
    wr=csv.writer(fp)
    wr.writerow(['calibration','window_s','method','mean_pct','sd_pp',*[f'S{s}_pct' for s in range(1,11)]])
    for name,folds in [('original',[0]),('rotation',[1,2,3,4])]+[(f'blocks_{3*i+1}_{3*i+3}',[i]) for i in range(1,5)]:
        results[name]={}
        for w in ['0.5','1','2']:
            tmp={}
            for m in methods:
                if m=='swap' and w!='1':continue
                x=np.array([100*np.mean([np.mean(rows[f,s,w,m]) for f in folds]) for s in range(1,11)])
                tmp[m]=dict(mean=x.mean(),sd=x.std(ddof=1),subjects=x.tolist())
                wr.writerow([name,w,m,x.mean(),x.std(ddof=1),*x])
            results[name][w]=tmp
            if len(folds)>1 or name=='original':
                print(name,w,{k:round(v['mean'],4) for k,v in tmp.items()})
                if w=='1':
                    for k in ('FB-eTRCA','swap','formula'):
                        a=np.array(tmp['direct']['subjects'])-tmp[k]['subjects']
                        p=np.mean(np.abs(subject_pairs@a)>=np.abs(a.sum())-1e-8)
                        print(k,'gain',a.mean(),'positive',np.sum(a>1e-6),'paired sign permutation p',p,'diff',a.round(2))
(root/'summary.json').write_text(json.dumps(results,indent=2))
