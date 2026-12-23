"""Development on S1-S10 blocks 1-3 only. Leave one block out within development."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from decoder import ROOT,trials,FREQ
from filterbank import bank,WEIGHTS,train_ensemble,ensemble_scores
import numpy as np
from functools import lru_cache
folder=ROOT/'v2'
W=np.loadtxt(folder/'spatial.txt').reshape(5,8,8)
I=np.eye(8)
def whiten(x):
    d=x-x.mean(0)
    d=d-d.mean(axis=-1,keepdims=True)
    v=d.transpose(2,0,1,3).reshape(8,-1)
    q=v@v.T
    eig,u=np.linalg.eigh(q)
    return (u/np.sqrt(eig+0.01*eig.mean()))@u.T

@lru_cache(None)
def refs(n):
    t=np.arange(n)/256
    r=2*np.pi*FREQ[:,None,None]*np.arange(1,7)[None,:,None]*t
    h=np.concatenate((np.cos(r),np.sin(r)),axis=1)
    return np.linalg.qr(h.transpose(0,2,1))[0]

def cosine(x,y):
    def z(t):
        t=t.reshape(len(t),-1)
        t=t-t.mean(1,keepdims=True)
        return t/np.linalg.norm(t,axis=1,keepdims=True).clip(1e-12)
    return z(x)@z(y).T

def explore(bands,keep):
    scores={}
    for i,x in enumerate(bands):
        tr=x[keep]
        te=x[~keep].reshape(-1,8,x.shape[-1])
        for a in [tr,te]:
            a-=a.mean(axis=-1,keepdims=True)
        temp=tr.mean(0)
        r=refs(temp.shape[-1])
        proj=(temp@r)@r.transpose(0,2,1)
        p=whiten(tr)
        def add(k,v):
            scores[k]=scores.get(k,0.)+WEIGHTS[i]*v
        add('eTRCA',ensemble_scores(te,train_ensemble(tr.reshape(-1,8,x.shape[-1]),np.tile(np.arange(12),2))))
        for name,A in [('raw',I),('direct',W[i]),('white',p),('dwhite',W[i]@p),('car',I-.125)]:
            a=A@te
            for m,tmp in [('full',temp),('periodic',proj),('mix',temp+proj)]:
                add(name+'-'+m,cosine(a,A@tmp))
    return scores

if __name__=='__main__':
    counts={}
    for s in range(1,11):
        x,_=trials(s,256,'cal')
        bands=bank(x).reshape(5,3,12,8,-1)
        for fold in range(3):
            for name,val in explore(bands,np.arange(3)!=fold).items():
                counts[name]=counts.get(name,0)+int(np.sum(val.argmax(1)==np.arange(12)))
    print({k:round(v/3.6,2) for k,v in counts.items()})
