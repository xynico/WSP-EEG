"""Offline inference with folded weights. Only NumPy, SciPy and deployed.npz needed."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.signal import cheb1ord,cheby1,sosfiltfilt
ROOT=Path(__file__).resolve().parent
FREQ=np.array([9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75])

def design(lo,stop):
    order,wn=cheb1ord([lo,90],[stop,100],3,40,fs=256)
    return cheby1(order,.5,wn,btype='bandpass',fs=256,output='sos'),6*order
filters=[design(lo,stop) for lo,stop in zip([6,14,22,30,38],[4,10,16,24,32])]

@lru_cache(30)
def parameters(subject,n):
    key=f'S{subject}_{n}'
    with np.load(ROOT/'deployed.npz',allow_pickle=False) as f:
        return f[key+'_W'],f[key+'_T']

def predict(raw,subject):
    """Return array of 1-based class IDs and signed matching scores (not probabilities)."""
    x=np.asarray(raw,dtype=float)
    if x.ndim==2: x=x[None]
    if subject not in range(1,11) or x.ndim!=3 or x.shape[1]!=8 or x.shape[-1] not in (128,256,512):
        raise ValueError('Subject 1..10; EEG shape (8,N) or (M,8,N), N=128,256,512.')
    n=x.shape[-1]
    w,t=parameters(subject,n)
    x=x-x.mean(-1,keepdims=True)
    rms=np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True))
    if not np.all(np.isfinite(rms)) or np.any(rms<1e-14): raise ValueError('Invalid EEG window')
    x=x/rms
    taper=np.interp(np.arange(n),[0,8,24,n-25,n-9,n-1],[.05,.58,1.,1.,.58,.05])
    scores=np.zeros((len(x),12))
    for b,(f,pad) in enumerate(filters):
        a=sosfiltfilt(f,x,axis=-1,padtype='odd',padlen=pad)
        y=((w[b]@(a-a.mean(-1,keepdims=True)))*taper).reshape(len(x),-1)
        y-=y.mean(1,keepdims=True)
        z=y/np.linalg.norm(y,axis=1,keepdims=True).clip(1e-12)
        scores+=((b+1)**-1.25+.25)*(z@t[b].T)
    return scores.argmax(1)+1,scores

if __name__=='__main__':
    import argparse,json
    from scipy.io import loadmat
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subject',type=int,choices=range(1,11),default=1)
    p.add_argument('--input',type=Path)
    p.add_argument('--block',type=int,default=4,choices=range(4,16))
    p.add_argument('--window',type=float,default=1,choices=[.5,1,2])
    a=p.parse_args()
    if a.input: x=np.load(a.input,allow_pickle=False)
    else:
        d=loadmat(ROOT.parent/'data'/f's{a.subject}.mat',variable_names=['eeg'])['eeg']
        x=d[:,:,73:73+int(a.window*256),a.block-1]
    y,_=predict(x,a.subject)
    result=dict(subject=a.subject,predicted_class=y.tolist(),hz=FREQ[y-1].tolist())
    if not a.input: result['demo_correct_out_of_12']=int(np.sum(y==np.arange(1,13)))
    print(json.dumps(result))
