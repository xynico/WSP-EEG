"""Calibration-only data to the model. The returned objects contain no test epochs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.signal import cheb1ord,cheby1,butter,sosfiltfilt
ROOT=Path(__file__).resolve().parent
def files():
    return sorted(ROOT.glob('*/prepared/*/*.npz'))
def center(x):return x-x.mean(-1,keepdims=True)
def gram(x):return x@x.swapaxes(-1,-2)
def unit(x):return x/np.linalg.norm(x).clip(1e-12)
def spatial(x):
    v,u=np.linalg.eigh(x)
    return (u/np.sqrt(v+.01*v.mean()))@u.T
def means(x,y):
    return np.array([x[y==i].mean(0) for i in range(y.max()+1)])
def norm(x):return x/np.mean(x*x,axis=(-1,-2),keepdims=True).clip(1e-20)**.5
def filterbank(kind,x):
    x=center(np.asarray(x,float))
    if kind=='ssvep':
        x=norm(x)
        for lo,st in zip([6,14,22,30,38],[4,10,16,24,32]):
            n,f=cheb1ord([lo,90],[st,100],3,40,fs=256)
            sos=cheby1(n,.5,f,btype='bandpass',fs=256,output='sos')
            yield center(sosfiltfilt(sos,x,padlen=6*n))
    else:
        for lo,hi in ([(8,12),(12,30)] if kind=='mi' else [(1,24)]):
            z=center(sosfiltfilt(butter(4,[lo,hi],fs=256,btype='bandpass',output='sos'),x))
            yield norm(z) if kind=='mi' else z
def bins(x):
    return x.reshape(*x.shape[:-1],12,16).mean(-1)
def card(kind,a,y,f=None):
    t=means(a,y)
    if kind=='mi':
        cov=gram(a)/a.shape[-1]
        p=spatial(cov.mean(0))
        l,r=means(cov,y)
        h=p@(l-r)@p.T
        return p,unit(h),None
    p=spatial(gram(a-t[y]).sum(0))
    u=p@t
    if kind=='ssvep':
        assert len(f)==len(t)
        phi=(2*np.pi/256)*f[:,None,None]*np.arange(1,7)[None,:,None]*np.arange(a.shape[-1])
        q=np.linalg.qr(np.concatenate([np.cos(phi),np.sin(phi)],axis=1).transpose(0,2,1))[0]
        harmonic=(u@q)@q.transpose(0,2,1)
        h=gram(harmonic).mean(0)
        mem=u+4*harmonic
    else:
        h=gram(bins(u[1]-u[0])[:,2:10])
        mem=bins(u)
    return p,h/np.trace(h),mem
def read(path,testing=False):
    kind=path.parents[2].name
    with np.load(path,allow_pickle=False) as z:
        take=z['cal']
        assert take.dtype==bool
        y=z['y'][take].astype(int)
        assert np.all(np.bincount(y)==3)
        c=z['channels'].tolist()
        x=z['x'][take]
        f=z['freqs'].astype(float) if kind=='ssvep' else None
        assert len(c)==x.shape[1] and np.isfinite(x).all()
        if testing:
            raw=z['x']; hold=~take
            known={v.tobytes() for v in x}
            dup=[i for i in np.flatnonzero(hold) if raw[i].tobytes() in known]
            expected={'Dong2023_S02':[143],'Dong2023_S03':[124,153]}
            assert dup==expected.get(key(path),[]),(path,dup)
            hold[dup]=False
            return kind,raw[hold],z['y'][hold].astype(int)
    b=list(filterbank(kind,x))
    params=[card(kind,a,y,f) for a in b]
    hs=[m[1] for m in params]
    groups=[hs[0],np.mean(hs[1:],axis=0)] if kind=='ssvep' else hs
    return kind,c,b,y,params,groups
def key(p):return p.parent.name+'_'+p.stem
def describe(path):
    kind,c,b,y,params,groups=read(path)
    text=key(path)+' '+' '.join(map(str,c))
    for h in groups:
        k=np.rint(100*h).astype(int)
        text+='\n'+' / '.join(' '.join(map(str,row[:i+1])) for i,row in enumerate(k))
    return text
if __name__=='__main__':
    import sys
    for k in sys.argv[1:] or ['erp','mi','ssvep']:
        cards=[describe(p) for p in files() if p.parents[2].name==k]
        if cards:
            (ROOT/(k+'_cards.txt')).write_text('\n'.join(cards)+'\n',encoding='utf8')
            print('\n'.join(cards))
