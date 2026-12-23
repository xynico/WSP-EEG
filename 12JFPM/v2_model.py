"""Fixed spatial layers with individual template memory. Inference needs no optimizer."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from decoder import ROOT,normalize,FREQ
from filterbank import bank, WEIGHTS

V2=ROOT/'v2'
SPATIAL=np.loadtxt(V2/'spatial.txt').reshape(5,8,8)
IDENTITY=np.tile(np.eye(8),(5,1,1))
def center(x):
    return x-x.mean(axis=-1,keepdims=True)
def flat(x):
    v=x.reshape(len(x),-1)
    v=center(v)
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-12)

@lru_cache(None)
def refs(n):
    phi=(2*np.pi/256)*FREQ[:,None,None]*np.arange(1,7)[None,:,None]*np.arange(n)
    h=np.concatenate((np.cos(phi),np.sin(phi)),axis=1)
    return np.linalg.qr(h.transpose(0,2,1))[0]

def make_memory(cal,periodic=True):
    """cal is (band, block, target, channel, time), with channels already centered."""
    t=cal.mean(1)
    if periodic:
        q=refs(t.shape[-1])
        t=t+(t@q)@q.swapaxes(1,2)
    return t

def response(test,mem,weights=SPATIAL):
    """One or more donors. test: (band, trial, ch, time), mem: (band, targets, ch, time)."""
    return sum(g*(flat(w@x)@flat(w@t).T)
               for g,x,t,w in zip(WEIGHTS,test,mem,weights,strict=True))

def transform(raw):
    x=np.asarray(raw,dtype=float)
    if x.ndim==2:
        x=x[None]
    if x.ndim!=3 or x.shape[1]!=8 or x.shape[2] not in (128,256,512):
        raise ValueError('Expected 8 x N or M x 8 x N, N in {128,256,512}')
    return center(bank(normalize(x)))

def calibrate(blocks):
    """Raw aligned blocks of shape (number of blocks,12,8,N), targets in file order."""
    x=np.asarray(blocks)
    if x.ndim!=4 or x.shape[1:3]!=(12,8) or len(x)<1:
        raise ValueError('Use at least one complete block, arranged by target.')
    return make_memory(transform(x.reshape(-1,8,x.shape[-1])).reshape(5,*x.shape))

def infer(raw,memory):
    return response(transform(raw),memory)

def main():
    import argparse,json
    from decoder import WINDOWS,START
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subject',type=int,default=1,choices=range(1,11))
    p.add_argument('--input',type=Path,help='NumPy file with cropped windows')
    p.add_argument('--memory',type=Path,help='Individual memory from calibrate()')
    p.add_argument('--window',choices=WINDOWS,default='1')
    p.add_argument('--block',type=int,default=4,choices=range(4,16))
    a=p.parse_args()
    if a.input:
        x=np.load(a.input,allow_pickle=False)
    else:
        from scipy.io import loadmat
        raw=loadmat(ROOT/'data'/f's{a.subject}.mat',variable_names=['eeg'])['eeg']
        x=raw[:,:,START:START+WINDOWS[a.window],a.block-1]
    if a.memory:
        m=np.load(a.memory,allow_pickle=False)
    else:
        with np.load(V2/'memory.npz') as models:
            m=models[f'S{a.subject}_{x.shape[-1]}']
    pred=infer(x,m).argmax(1)
    res=dict(predicted_class=(pred+1).tolist(),frequency_hz=FREQ[pred].tolist())
    if not a.input:
        res['demo_correct_out_of_12']=int((pred==np.arange(12)).sum())
    print(json.dumps(res))

if __name__=='__main__':
    main()
