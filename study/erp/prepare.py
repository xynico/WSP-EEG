"""Two public P300 studies. Only the conventional matrix speller for 009."""
from pathlib import Path
import hashlib, subprocess, json
import numpy as np
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parent
RAW=ROOT.parents[1]/'work'/'erp'
RAW.mkdir(exist_ok=True,parents=True)
def build(d,s):
    url=f"https://lampx.tugraz.at/~bci/database/00{d}-2014/A{s:02}{'S' if d==9 else ''}.mat"
    src=RAW/f'{d}_{str(s) if s<=3 else str(s).zfill(2)}.mat'
    if not src.exists():
        subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(src)],check=True)
    data=loadmat(src,simplify_cells=True)['data']
    sessions=[data] if d==8 else data
    names=['Fz','Cz','Pz','Oz','P3','P4','PO7','PO8']
    xx=[]; yy=[]; cc=[]; ids=[]
    for sess,a in enumerate(sessions):
        assert list(a['channels'][:8])==names and list(a['classes'])==['NonTarget','Target']
        assert a.get('fs',256)==256
        lab=a['y']
        ix=np.flatnonzero((lab!=0)&(np.r_[0,lab[:-1]]==0))
        assert len(ix)==(4200 if d==8 else 576)
        assert ix[-1]+192<=len(lab)
        tr=np.searchsorted(a['trial']-1,ix,side='right')-1
        assert tr.min()==0
        # Greedy disjoint calibration epochs from the first character.
        counts=[0,0]; end=0
        for i,char in zip(ix,tr):
            y=int(lab[i])-1
            cal=(sess==0 and char==0)
            if cal:
                if i<end or counts[y]==3: continue
                end=i+192
                counts[y]+=1
            else:
                assert i>=end
            xx.append(a['X'][i:i+192,:8].T)
            yy.append(y); cc.append(cal); ids.append((sess,char,i))
        if sess==0: assert counts==[3,3]
    out=ROOT/'prepared'/f'BNCI2014_00{d}'
    out.mkdir(exist_ok=True,parents=True)
    x=np.asarray(xx,dtype=np.float32)/(10. if d==9 else 1.)
    y=np.array(yy); cal=np.array(cc,bool)
    assert np.isfinite(x).all()
    np.savez(out/f'S{s:02}.npz',x=x,y=y,channels=names,cal=cal,ids=ids,fs=256)
    return dict(source=url,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                calibration=np.bincount(y[cal]).tolist(),test=np.bincount(y[~cal]).tolist())
if __name__=='__main__':
    m=[build(d,s) for d in [8,9] for s in range(1,9 if d==8 else 11)]
    print(m)
    (ROOT/'manifest.json').write_text(json.dumps(m,indent=2))
