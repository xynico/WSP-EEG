"""All bijections for each donor matrix by splitting the recipients into two sets."""
from pathlib import Path
import itertools,csv
import numpy as np
from evaluate import OUT,write
def exact(a):
    n=len(a); k=n//2
    front=np.array(list(itertools.permutations(range(k))))
    back=np.array(list(itertools.permutations(range(n-k))))
    ids=np.arange(n)
    count=better=equal=0
    for sub in itertools.combinations(ids,k):
        subset=np.array(sub)
        remaining=np.setdiff1d(ids,subset)
        x=a[ids[:k],subset[front]].sum(1)
        y=np.sort(a[ids[k:],remaining[back]].sum(1))
        t=np.trace(a)-x
        lo=np.searchsorted(y,t-1e-8); hi=np.searchsorted(y,t+1e-8)
        count+=len(x)*len(y)
        better+=int((len(y)-hi).sum())
        equal+=int((hi-lo).sum())
    return dict(assignments=count,better=better,tied=equal,tail=(better+equal)/count)
def run():
    import math
    anchor=np.genfromtxt(OUT.parent/'anchor'/'matrix.csv',delimiter=',',skip_header=1)[:,1:]
    tables={'12JFPM':anchor}
    for path in sorted(OUT.glob('*_pair.csv')):
        with path.open() as f: rows=list(csv.DictReader(f))
        keys=sorted({r['recipient'] for r in rows})
        a=np.full((len(keys),len(keys)),np.nan)
        for r in rows:a[keys.index(r['recipient']),keys.index(r['donor'])]=float(r['ba'])
        assert np.isfinite(a).all()
        tables[path.stem[:-5]]=a
    out=[]
    for name,a in tables.items():
        r=exact(a);assert r['assignments']==math.factorial(len(a))
        if name=='12JFPM':assert r['better']==0 and r['tied']==2
        print(name,r)
        out.append(dict(dataset=name,**r))
    order=sorted(out,key=lambda d:d['tail']); high=0
    for j,r in enumerate(order):
        high=min(1,max(high,r['tail']*(len(order)-j)));r['holm']=high
    write(OUT/'assignments.csv',out)
if __name__=='__main__':run()
