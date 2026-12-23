"""Run 12JFPM v3 directly populated spatial filters. Fold zero is the original protocol."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv,hashlib,sys
from datetime import datetime,timezone
from v3_model import D,load,fit,compile_model,score,predict
from v2_eval import arrays,seal
from v2_reference import ORDER
from decoder import ROOT,WINDOWS
import numpy as np

def lock(f):
    files=['v3/plan.md','v3_features.py','v3_eval.py','v3_model.py','v3/personal.txt','v3/cards.txt']
    if f:
        files+=['v3/personal_%s.txt'%f,'v3/cards_%s.txt'%f]
    sig={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files}
    file=D/f'lock_{f}.json'
    if not file.exists():
        with file.open('x') as fp: json.dump({'utc':datetime.now(timezone.utc).isoformat(),'sha256':sig},fp,indent=2)
    if json.loads(file.read_text())['sha256']!=sig: raise ValueError('changed files')

def run(folds):
    seal()
    for f in folds: lock(f)
    ref=np.load(ROOT/'v2'/'baseline.npz')['pred']
    out={}
    with (D/('original.csv' if folds==[0] else 'rotated.csv')).open('w',newline='') as fp:
        wr=csv.writer(fp)
        wr.writerow(['fold','window','subject','block','true_class','method','donor','predicted_class'])
        for wi,window in enumerate(ORDER):
            n=WINDOWS[window]
            data=arrays(n)
            for f in folds:
                coeff=load(f)
                cal=np.arange(f*3,f*3+3)
                test=np.setdiff1d(np.arange(3,15),cal)
                hits={}
                for s,(raw,b) in enumerate(data):
                    state=fit(b[:,cal])
                    te=b[:,test].reshape(5,-1,8,n)
                    y=np.tile(np.arange(12),len(test))
                    def record(m,d,p):
                        hits.setdefault(m,[]).append(float(np.mean(p==y)*100))
                        wr.writerows((f,window,s+1,test[i//12]+1,c+1,m,d+1,p[i]+1) for i,c in enumerate(y))
                    record('FB-eTRCA',s,ref[wi,s,f,-len(y):])
                    for mode in ['direct','residual','white','formula']:
                        model=compile_model(state,coeff[s],mode)
                        p=score(te,model).argmax(1)
                        record(mode,s,p)
                        if mode=='direct' and f==0:
                            k=f'S{s+1}_{n}'
                            out[k+'_W'],out[k+'_T']=model
                            out[k+'_labels']=p
                    if n==256:
                        for d in range(10):
                            if d!=s:
                                record('swap',d,score(te,compile_model(state,coeff[d])).argmax(1))
                print(window,f,{k:round(float(np.mean(v)),2) for k,v in hits.items()},flush=True)
            del data
    if out:
        labels={k:v for k,v in out.items() if k.endswith('_labels')}
        np.savez_compressed(D/'deployed.npz',**{k:v for k,v in out.items() if k not in labels})
        from scipy.io import loadmat
        from decoder import START
        for s in range(1,11):
            x=loadmat(ROOT/'data'/f's{s}.mat',variable_names=['eeg'])['eeg']
            for n in WINDOWS.values():
                te=x[:,:,START:START+n,3:].transpose(3,0,1,2).reshape(-1,8,n)
                np.testing.assert_array_equal(predict(te,s).argmax(1),labels[f'S{s}_{n}_labels'])
        print('All 4320 deployment predictions match.')
if __name__=='__main__':
    run([1,2,3,4] if '--rotate' in sys.argv else [0])
