"""Post hoc deterministic reader of exactly the rounded numbers seen by GPT."""
from evaluate import *
from features import card
from scipy.io import loadmat
def analytic(h):
    # retain three axes and scale each by magnitude of the corresponding eigenvalue
    r=np.rint(100*h)
    z=eig(r)*np.sqrt(3)
    return unit(z*np.abs(np.diag(z@r@z.T))[:,None])
def anchor(i):
    home=ROOT.parent/'12JFPM'
    x=loadmat(home/'data'/f's{i}.mat',variable_names=['eeg'])['eeg'][:,:,73:329,:].transpose(3,0,1,2).reshape(-1,8,256)
    y=np.tile(np.arange(12),3)
    freq=np.array([9.25,11.25,13.25,9.75,11.75,13.75,10.25,12.25,14.25,10.75,12.75,14.75])
    b=list(filterbank('ssvep',x[:36]))
    params=[card('ssvep',a,y,freq) for a in b]
    h=[params[0][1],np.mean([m[1] for m in params[1:]],axis=0)]
    w=[unit(v) for v in np.loadtxt(home/'v3'/'personal.txt').reshape(10,2,3,8)[i-1]]
    with (home/'v3'/'original.csv').open() as f:
        target=np.array([int(t['predicted_class'])-1 for t in csv.DictReader(f)
            if t['window']=='1' and t['method']=='direct' and int(t['subject'])==i])
    return 'ssvep',b,y,params,h,x[36:],np.tile(np.arange(12),12),w,target
def calc(dataset,who,kind,b,y,params,h,x,yt,w,target):
    test=list(filterbank(kind,x))
    def measure(weights,verify=False):
        pred=score(kind,b,y,test,params,weights).argmax(1)
        if verify:np.testing.assert_array_equal(pred,target)
        return 100*float(np.mean([np.mean(pred[yt==k]==k) for k in set(yt)]))
    z=[analytic(u) for u in h]
    def align(r,s):
        a=r.T@r; d=s.T@s
        return float((unit(a)*unit(d)).sum())
    return dict(dataset=dataset,subject=who,wsp=measure(w,True),scaled=measure(z),
                similarity=float(np.mean([align(r,s) for r,s in zip(w,z)])))
if __name__=='__main__':
    wt=weights()
    tab=[calc('12JFPM',f'S{i:02}',*anchor(i)) for i in range(1,11)]
    for path in files():
        kind,c,b,y,params,h=read(path)
        _,x,yt=read(path,True)
        with np.load(OUT/(path.parent.name+'_pred.npz')) as f:
            tab.append(calc(path.parent.name,key(path),kind,b,y,params,h,x,yt,wt[key(path)],f[key(path)+'_wsp']))
    write(OUT/'rounded.csv',tab)
    for d in sorted({r['dataset'] for r in tab}):
        print(d,{k:round(float(np.mean([t[k] for t in tab if t['dataset']==d])),3) for k in ['wsp','scaled','similarity']})
