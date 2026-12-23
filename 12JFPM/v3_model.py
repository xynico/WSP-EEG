"""GPT-written 3 x 8 spatial heads on residual-whitened waveform templates."""
from v3_features import mask,maps
from v2_model import ROOT,transform,flat,WEIGHTS
import numpy as np
D=ROOT/'v3'
def load(fold=0):
    name='personal.txt' if not fold else f'personal_{fold}.txt'
    x=np.loadtxt(D/name).reshape(10,2,3,8)
    v=np.linalg.norm(x,axis=(2,3),keepdims=True)
    assert np.all(v>0) and np.isfinite(x).all()
    return x/v
def fit(bands):
    items=[]
    for x in bands:
        p,u,proj,h=maps(x)
        items.append((p,u+4*proj,h))
    return tuple(np.stack(a) for a in zip(*items))
def compile_model(state,head,mode='direct'):
    p,mem,h=state
    layers=[];templates=[]
    for i in range(5):
        a=head[int(i>0)]
        if mode=='residual': a=np.vstack([a,.2*np.eye(8)])
        elif mode=='white': a=np.eye(8)
        elif mode=='formula': a=np.eye(8)+4*h[i]
        elif mode!='direct': raise ValueError(mode)
        layers.append(a@p[i])
        templates.append(flat((a@mem[i])*mask(mem.shape[-1])))
    return np.stack(layers),np.stack(templates)
def score(x,model):
    layers,templates=model
    d=mask(x.shape[-1])
    return sum(g*flat((w@b)*d)@t.T for g,w,b,t in zip(WEIGHTS,layers,x,templates,strict=True))
def predict(x,subject):
    with np.load(D/'deployed.npz',allow_pickle=False) as f:
        k=f'S{subject}_{x.shape[-1]}'
        model=f[k+'_W'],f[k+'_T']
    return score(transform(x),model)
if __name__=='__main__':
    import argparse,json
    from decoder import WINDOWS,START,FREQ
    from scipy.io import loadmat
    parser=argparse.ArgumentParser()
    parser.add_argument('--subject',type=int,choices=range(1,11),default=1)
    parser.add_argument('--input',help='8 x N, or M x 8 x N cropped .npy')
    parser.add_argument('--window',choices=WINDOWS,default='1')
    parser.add_argument('--block',type=int,choices=range(4,16),default=4)
    a=parser.parse_args()
    if a.input:
        raw=np.load(a.input,allow_pickle=False)
    else:
        x=loadmat(ROOT/'data'/f's{a.subject}.mat',variable_names=['eeg'])['eeg']
        raw=x[:,:,START:START+WINDOWS[a.window],a.block-1]
    labels=predict(raw,a.subject).argmax(1)
    result=dict(subject=a.subject,predicted_class=(labels+1).tolist(),hz=FREQ[labels].tolist())
    if not a.input: result['correct_out_of_12']=int((labels==np.arange(12)).sum())
    print(json.dumps(result))
