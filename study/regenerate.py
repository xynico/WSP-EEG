"""Additional 12JFPM tests at 1 s. SVD interventions and blind repeat writes."""
from reader import anchor
from evaluate import ROOT,OUT,np,write,score,filterbank,unit
def factor(w):
    u,d,v=np.linalg.svd(w,full_matrices=False)
    s=np.sign(v[np.arange(3),np.argmax(abs(v),axis=1)])
    assert d[-1]>1e-10
    return u*s,d,v*s[:,None]
def change(w,i,j,mode):
    ret=[]
    for wi,wj in zip(w[i],w[j]):
        u,d,v=factor(wi)
        _,e,b=factor(wj)
        np.testing.assert_allclose((u*d)@v,wi,atol=1e-12)
        if mode=='gain':z=(u*e)@v
        if mode=='axes':z=(u*d)@b
        if mode=='uniform':z=u@v/np.sqrt(3)
        ret.append(z)
    return ret
def evaluate():
    home=ROOT.parent/'12JFPM'/'v3'
    load=lambda f:np.array([[unit(z) for z in r] for r in np.loadtxt(f).reshape(10,2,3,8)])
    w=load(home/'personal.txt')
    reps={s:load(ROOT/f'repeat_{s}.txt') for s in 'ABC'}
    assert all(np.isfinite(q).all() for q in reps.values())
    out=[];table=[]
    for i in range(10):
        k,b,y,params,groups,x,yt,orig,target=anchor(i+1)
        test=list(filterbank(k,x))
        def predict(head):return score(k,b,y,test,params,head).argmax(1)
        def acc(head):return float(100*np.mean(predict(head)==yt))
        np.testing.assert_array_equal(predict(w[i]),target)
        row=dict(subject=i+1,original=acc(w[i]),uniform=acc(change(w,i,i,'uniform')))
        for j in range(10):
            if i==j:continue
            table.append(dict(recipient=i+1,donor=j,whole=acc(w[j]),gain=acc(change(w,i,j,'gain')),axes=acc(change(w,i,j,'axes'))))
        for key in ['whole','gain','axes']:row[key]=float(np.mean([r[key] for r in table if r['recipient']==i+1]))
        for s,rep in reps.items():
            h=rep[i]; p=predict(h)
            row[s]=float(100*np.mean(p==yt))
            row[s+'_agree']=float(100*np.mean(p==target))
            row[s+'_cos']=float(np.mean([(unit(v.T@v)*unit(r.T@r)).sum() for v,r in zip(orig,h)]))
            row[s+'_swap']=float(np.mean([acc(r) for j,r in enumerate(rep) if i!=j]))
            row[s+'_delta']=row[s]-row[s+'_swap']
        out.append(row)
    write(OUT/'regeneration.csv',out);write(OUT/'factor_swap.csv',table)
    print({k:round(float(np.mean([r[k] for r in out])),5) for k in out[0]})
if __name__=='__main__':evaluate()
