"""Cross-check the retained epochs, model outputs and all numerical summary tables."""
from evaluate import *
from features import describe
from scipy.io import loadmat
def readcsv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def verify():
    weights_by_key=weights()
    tab=readcsv(OUT/'participants.csv');summaries=readcsv(OUT/'summary.csv')
    assert len(tab)==86 and len(summaries)==9
    assert set(map(key,files()))==set(weights_by_key) and len(files())==76
    assert sum(map(lambda t:int(t['test']),tab))==56901
    assert sum(map(lambda t:int(t['cal']),tab))==3195
    src=ROOT.parent/'12JFPM'
    for i in range(1,11):
        a=loadmat(src/'data'/f's{i}.mat',variable_names=['eeg'])['eeg'][:,:,73:329,:].transpose(3,0,1,2).reshape(-1,8,256)
        assert not {x.tobytes() for x in a[:36]} & {x.tobytes() for x in a[36:]}
    checks=0
    for row in summaries:
        dataset=row['dataset']
        rec=[s for s in tab if s['dataset']==dataset]
        assert len(rec)==int(row['n'])
        for m in ['wsp','identity','eig3','scaled','baseline','swap','random']:
            np.testing.assert_allclose(np.mean([float(a[m]) for a in rec]),float(row[m]),atol=1e-8)
        if dataset=='12JFPM':continue
        expected=json.loads((OUT/(dataset+'_data.json')).read_text())
        with np.load(OUT/(dataset+'_pred.npz')) as f:
            for path in sorted(p for p in files() if p.parent.name==dataset):
                who=key(path)
                assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[who]
                v=next(s for s in rec if s['subject']==who)
                _,_,yt=read(path,True)
                np.testing.assert_array_equal(yt,f[who+'_y'])
                assert len(yt)==int(v['test'])
                def ba(k):
                    p=f[k];assert p.shape==yt.shape
                    cm=np.zeros((int(v['classes']),)*2)
                    np.add.at(cm,(yt,p),1)
                    mask=cm.sum(1)>0
                    return float(100*np.mean(cm.diagonal()[mask]/cm.sum(1)[mask]))
                for m in ('baseline','identity','eig3','wsp','swap','random'):
                    if m in ['random','swap']:
                        prefix=who+('_rand' if m=='random' else '_swap_')
                        vals=[ba(k) for k in f.files if k.startswith(prefix)]
                        assert len(vals)==(16 if m=='random' else len(rec)-1)
                        x=np.mean(vals)
                    else:x=ba(who+'_'+m)
                    np.testing.assert_allclose(x,float(v[m]),atol=1e-8)
                    checks+=1
    for kind in ['mi','erp','ssvep']:
        cards='\n'.join(describe(p) for p in files() if p.parents[2].name==kind)
        assert cards.strip()==(ROOT/(kind+'_cards.txt')).read_text(encoding='utf8').strip()
    report=dict(datasets=9,participant_records=len(tab),calibration=3195,test=56901,
        matched_new_subject_metrics=checks,duplicate_test_epochs_removed={'Dong2023_S02':[24],'Dong2023_S03':[5,34]},
        inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted([*ROOT.glob('*.txt'),*ROOT.glob('*.py')])})
    print('PASS',checks,'participant-level scores independently verified from stored predictions')
    (OUT/'verified.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':verify()
