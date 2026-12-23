"""CPU evaluation. Use one fixed collection of directly written weights."""
from features import (np,ROOT,files,key,unit,bins,center,means,read,filterbank)
import csv,sys,json,hashlib
from collections import defaultdict
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def weights():
    w={}
    for name in ['initial','extra_mi','extra_erp','extra_ssvep']:
        fn=ROOT/(name+'.txt')
        if not fn.exists():continue
        for line in fn.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip() or line.startswith('#'): continue
            who,*z=line.split()
            assert who not in w
            n=1 if who.startswith(('BNCI2014_008','BNCI2014_009')) else 2
            a=np.array(z,float).reshape(n,3,-1)
            assert a.shape[-1] in [3,4,8] and np.all(np.linalg.norm(a,axis=2)>0),who
            w[who]=np.array([unit(l) for l in a])
    return w
def flat(x):
    v=center(x.reshape(len(x),-1))
    return v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-15)
def eig(h,k=3):
    d,q=np.linalg.eigh(h)
    w=q[:,np.argsort(-abs(d))[:k]].T
    w*=np.sign(w[np.arange(len(w)),np.argmax(abs(w),axis=1)])[:,None]
    return unit(w)
def trca(x):
    c=x.shape[1]; a=center(x); v=a.sum(0)
    s=v@v.T-(a@a.transpose(0,2,1)).sum(0)
    z=center(x.transpose(1,0,2).reshape(c,-1))
    d,q=np.linalg.eigh(z@z.T)
    keep=d>np.finfo(float).eps*max(z.shape)*d[-1]
    if not np.any(keep):return np.zeros(c)
    p=q[:,keep]/np.sqrt(d[keep])
    w=p@eig(p.T@s@p,1)[0]
    return w*np.sign(w[np.argmax(abs(w))])
def lda(x,y,z):
    t=means(x,y)
    d=x-t[y]; c=d.T@d/(len(y)-2)
    a=np.linalg.solve(.5*c+.5*np.eye(len(c))*np.trace(c)/len(c),(t[1]-t[0]))
    v=(z-t.mean(0))@a
    return np.c_[-v,v]
def logvar(x):return np.log(np.maximum(x.var(-1),1e-18))
def baseline(kind,b,y,test,params):
    if kind=='ssvep':
        score=0
        for i,(a,z) in enumerate(zip(b,test)):
            w=np.array([trca(a[y==j]) for j in range(y.max()+1)])
            score=score+((i+1)**(-1.25)+.25)*flat(w@z)@flat(w@means(a,y)).T
        return score
    if kind=='erp':
        a,z=[bins(x).reshape(len(x),-1) for x in [b[0],test[0]]]
        return lda(a,y,z)
    xx=[];zz=[]
    for a,z,(p,h,_) in zip(b,test,params):
        _,q=np.linalg.eigh(h)
        w=q[:,[0,-1]].T@p
        xx.append(logvar(w@a));zz.append(logvar(w@z))
    return lda(np.hstack(xx),y,np.hstack(zz))
def score(kind,b,y,test,params,heads):
    value=0
    for i,(a,z,(p,h,mem)) in enumerate(zip(b,test,params)):
        w=heads[min(i,1)]
        if kind=='ssvep':
            n=z.shape[-1]
            e=np.interp(np.arange(n),[0,8,24,n-25,n-9,n-1],[.05,.58,1.,1.,.58,.05])
            value=value+((i+1)**(-1.25)+.25)*flat((w@p@z)*e)@flat((w@mem)*e).T
        elif kind=='mi':
            t=means(logvar(w@p@a),y)
            d=logvar(w@p@z)[:,None,:]-t
            value=value-(d*d)@(w*w).sum(1)
        else:
            d=(w@p@bins(z))[:,None]-(w@mem)
            value=-(d*d).sum(axis=(2,3))
    return value
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def run(dataset,paths,wt):
    rng=np.random.default_rng(2027)
    subset=[p for p in paths if p.parent.name==dataset]
    donors=[key(p) for p in subset]
    assert all(k in wt for k in donors),donors
    rec=[];pair=[];preds={}; hashes={}
    for path in subset:
        who=key(path)
        kind,c,b,y,params,groups=read(path)
        if path==subset[0]:ch=c
        assert ch==c
        assert wt[who].shape==(len(groups),3,len(c))
        _,x,yt=read(path,True); test=list(filterbank(kind,x))
        assert set(yt)<=set(y) and np.isfinite(x).all()
        preds[who+'_y']=yt
        hashes[who]=hashlib.sha256(path.read_bytes()).hexdigest()
        row=dict(dataset=dataset,kind=kind,subject=who,channels=len(c),classes=len(set(y)),cal=len(y),test=len(yt))
        def ba(name,val):
            assert np.isfinite(val).all()
            p=val.argmax(1);preds[who+'_'+name]=p
            return float(100*np.mean([np.mean(p[yt==k]==k) for k in np.unique(yt)]))
        def evaluate(name,w):
            return ba(name,score(kind,b,y,test,params,w))
        row['baseline']=ba('baseline',baseline(kind,b,y,test,params))
        row['identity']=evaluate('identity',[unit(np.eye(len(c)))]*len(groups))
        row['eig3']=evaluate('eig3',[eig(h) for h in groups])
        row['wsp']=evaluate('wsp',wt[who])
        swap=[]
        for d in donors:
            r=row['wsp'] if d==who else evaluate('swap_'+d,wt[d])
            if d!=who:swap.append(r)
            pair.append(dict(recipient=who,donor=d,ba=r))
        row['swap']=float(np.mean(swap))
        row['random']=float(np.mean([evaluate('rand'+str(j),[unit(rng.normal(size=w.shape)) for w in wt[who]]) for j in range(16)]))
        rec.append(row)
    write(OUT/(dataset+'_scores.csv'),rec)
    write(OUT/(dataset+'_pair.csv'),pair)
    np.savez_compressed(OUT/(dataset+'_pred.npz'),**preds)
    (OUT/(dataset+'_data.json')).write_text(json.dumps(hashes,indent=2))
    print(dataset,len(rec),sum(x['test'] for x in rec),{k:round(float(np.mean([x[k] for x in rec])),3) for k in list(rec[0])[7:]},flush=True)
if __name__=='__main__':
    w=weights()
    paths=files()
    for dataset in sys.argv[1:] or sorted({p.parent.name for p in paths}):
        run(dataset,paths,w)
