"""Local 12JFPM decoder. Inference requires only numpy and a frozen text file."""
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT = Path(__file__).resolve().parent
FREQ = np.array([9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75])
START = 38 + round(.135*256)
WINDOWS = {'1':256,'0.5':128,'2':512}

def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=-1,keepdims=True)
    rms = np.sqrt(np.mean(x*x,axis=(-2,-1),keepdims=True))
    if not np.isfinite(rms).all() or np.any(rms < 1e-14):
        raise ValueError('Expected finite, nonconstant windows')
    return x/rms

@lru_cache(None)
def basis(n):
    t=np.arange(n)/256.
    phi=2*np.pi*FREQ[:,None,None]*np.arange(1,4)[None,:,None]*t
    return np.stack([np.cos(phi),np.sin(phi)],axis=2)

def unit(x):
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm<1e-10):
        raise ValueError('Invalid weights')
    return x/norm

def load_weights(name):
    rows=[list(map(float,line.split())) for line in (ROOT/'weights'/f'{name}.txt').read_text().splitlines() if line.strip()]
    if [len(r) for r in rows] != [8]*3+[6]*12:
        raise ValueError(f'{name}: expected three rows of 8 and twelve rows of 6')
    return unit(np.array(rows[:3])),unit(np.array(rows[3:])).reshape(12,3,2)

def features(x):
    n=x.shape[-1]
    # trial x input channel x candidate x harmonic x (cos,sin)
    return ((x @ basis(n).reshape(72,n).T)*(2./n)).reshape(-1,8,12,3,2)

def score(z,w,a):
    return np.einsum('bichq,hi,chq->bc',z,w,a,optimize=False)

def predict(window,weights):
    """8 x N array starting ~135 ms after stimulus. Returns 1-based class and 12 scores."""
    if window.shape not in [(8,n) for n in WINDOWS.values()]:
        raise ValueError('Expected an 8 x 128, 8 x 256 or 8 x 512 array at 256 Hz')
    scores=score(features(normalize(window)[None]),*weights)[0]
    return int(np.argmax(scores))+1,scores

def trials(subject,n,split):
    from scipy.io import loadmat
    d=loadmat(ROOT/'data'/f's{subject}.mat',variable_names=['eeg'])['eeg']
    if d.shape!=(12,8,1114,15):
        raise ValueError(d.shape)
    sl={'cal':slice(0,3),'test':slice(3,15)}[split]
    x=d[:,:,START:START+n,sl].transpose(3,0,1,2).reshape(-1,8,n)
    return normalize(x),np.tile(np.arange(12),len(x)//12)

def sanity():
    assert START==73 and np.array_equal(np.argsort(FREQ),[0,3,6,9,1,4,7,10,2,5,8,11])
    t=np.arange(256)/256
    x=np.array([np.tile(np.sin(2*np.pi*f*t),(8,1)) for f in FREQ])
    w=np.ones((3,8))/np.sqrt(8.)
    a=np.zeros((12,3,2))
    a[:,0,1]=1
    scores=score(features(normalize(x)),w,a)
    np.testing.assert_array_equal(scores.argmax(axis=1),np.arange(12))
    a[:,0,:]=[1.,0.]
    x=np.tile(np.cos(2*np.pi*11.75*t),(8,1))
    assert predict(x,(w,a))[0]==5
    assert score(features(normalize(-x)[None]),w,a)[0,4]<0
    print('Synthetic class order, onset, sine/cosine and polarity checks passed.')

if __name__=='__main__':
    sanity()
