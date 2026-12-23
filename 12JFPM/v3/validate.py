"""Compare the portable CPU implementation to the original split logs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from decode import ROOT,predict
from scipy.io import loadmat
import csv,numpy as np,json
from time import perf_counter_ns
with (ROOT/'original.csv').open() as f:
    labels={(int(s['subject']),s['window'],int(s['block']),int(s['true_class'])):int(s['predicted_class'])
            for s in csv.DictReader(f) if s['method']=='direct'}
assert len(labels)==4320
times=[]
for s in range(1,11):
    a=loadmat(ROOT.parent/'data'/f's{s}.mat',variable_names=['eeg'])['eeg']
    for win,n in [('0.5',128),('1',256),('2',512)]:
        x=np.stack([a[c,:,73:73+n,b] for b in range(3,15) for c in range(12)])
        target=[labels[s,win,b,c] for b in range(4,16) for c in range(1,13)]
        y,_=predict(x,s)
        np.testing.assert_array_equal(y,target)
        if n==256:
            predict(x[0],s)
            for raw,l in zip(x,y):
                t=perf_counter_ns()
                pred,_=predict(raw,s)
                times.append((perf_counter_ns()-t)/1e6)
                assert int(pred[0])==int(l)
stats=dict(matches=len(labels),calls=len(times),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))
(ROOT/'timing.json').write_text(json.dumps(stats,indent=2))
print(stats)
