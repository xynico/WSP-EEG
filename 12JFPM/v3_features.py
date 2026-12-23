"""Data-dependent activations for a fixed spatio-temporal template matcher."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from v2_model import refs,flat,center,SPATIAL
from v2_pilot import whiten
from filterbank import WEIGHTS
import numpy as np

def maps(cal):
    """cal: repeats x target x channel x time. Prewhiten with class residual covariance."""
    p=whiten(cal)
    t=cal.mean(0)
    u=p@t
    q=refs(t.shape[-1])
    proj=(u@q)@q.swapaxes(1,2)
    r=(proj@proj.swapaxes(-1,-2)).mean(0)
    h=r/np.trace(r)
    return p,u,proj,h

def mask(n):
    return np.interp(np.arange(n),[0,8,24,n-25,n-9,n-1],[.05,.58,1.,1.,.58,.05])

def developer_run():
    from decoder import trials
    from filterbank import bank
    from collections import defaultdict
    scores=defaultdict(list)
    for s in range(1,11):
        x,_=trials(s,256,'cal')
        bands=center(bank(x)).reshape(5,3,12,8,-1)
        for f in range(3):
            features=defaultdict(list)
            for idx,v in enumerate(bands):
                cal=v[np.arange(3)!=f]
                p,u,proj,h=maps(cal)
                a=p@v[f]
                eye=np.eye(8)
                for key,w in [('white',eye),('mild',eye+1.5*h),('med',eye+4*h),('hard',eye+12*h),('proj',h),('prior',eye+.05*SPATIAL[idx].T@SPATIAL[idx]/20+3*h)]:
                    for m,t in [('full',u),('mix',u+proj),('high',u+4*proj)]:
                        for gate in [0,1]:
                            d=1 if gate==0 else mask(256)
                            val=flat((w@a)*d)@flat((w@t)*d).T
                            features[key,m,gate].append(val)
            for k,mat in features.items():
                scores[k].append(mat)
    for k,mats in scores.items():
        vals=np.array(mats)
        def pct(w):
            return round(100*np.mean((w[None,:,None,None]*vals).sum(1).argmax(2)==np.arange(12)),2)
        print(k,pct(WEIGHTS),pct(np.array([1,.82,.6,.4,.25])),pct(np.ones(5)))
if __name__=='__main__':
    developer_run()
