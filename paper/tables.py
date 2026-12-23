"""Regenerate data tables and the plotting data from participant records."""
import csv,json,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ST=HERE.parent/'study'
X=ST/'results'
D=HERE.parent/'12JFPM'/'v3'
def load(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
labels=['12JFPM','Benchmark','Dong','MAMEM III','IV-2a','IV-2b','EEGMMIDB','BNCI-008','BNCI-009']
names=['12JFPM','Wang2016','Dong2023','MAMEM3','BNCI2014_001','BNCI2014_004','PhysionetMI','BNCI2014_008','BNCI2014_009']
metrics=['baseline','identity','eig3','scaled','random','swap','wsp']
def mk():
    data=json.loads((D/'summary.json').read_text())
    ex=load(X/'rounded.csv'); summaries=[]; allrows=[]
    rows=[]
    for j,(n,label) in enumerate(zip(names,labels)):
        if j==0:
            a=data['original']['1']
            r=[dict(subject='S%02d'%(i+1),dataset=n,cal=36,test=144,classes=12,baseline=a['FB-eTRCA']['subjects'][i],
                    identity=z['white'],eig3=z['eig3'],random=z['random'],swap=a['swap']['subjects'][i],wsp=z['WSP']) for i,z in enumerate(load(ST/'anchor'/'subjects.csv'))]
        else:r=load(X/(n+'_scores.csv'))
        for v in r:
            z=next(t for t in ex if t['dataset']==n and t['subject']==v['subject'])
            assert np.isclose(float(z['wsp']),float(v['wsp']))
            v.update(scaled=z['scaled'],similarity=z['similarity'])
            allrows.append({k:v[k] for k in ['dataset','subject','classes','cal','test',*metrics,'similarity']})
        a={k:np.array([float(t[k]) for t in r]) for k in [*metrics,'similarity']}
        d=a['wsp']-a['swap']
        m=dict(dataset=n,name=label,n=len(r),classes=int(r[0]['classes']),test=sum(int(t['test']) for t in r))
        m.update({k:v.mean() for k,v in a.items()})
        m.update(sd=a['wsp'].std(ddof=1),delta=d.mean(),wins=sum(d>1e-9),gain=m['wsp']-m['baseline'])
        summaries.append(m)
        if j in (4,7):rows.append(r'\midrule')
        rows.append(f"{label} & {m['n']} & {m['classes']} & {m['test']:,} & "+
          ' & '.join(f"{m[k]:.2f}" for k in metrics[:-1])+r' & \textbf{'+f"{m['wsp']:.2f}"+r'} $\pm$ '+f"{m['sd']:.2f} & {m['delta']:+.2f}"+r' \\')
        print(label,m['test'],*[f'{m[k]:.2f}' for k in [*metrics,'delta','sd','similarity']],int(m['wins']))
    save(X/'summary.csv',summaries);save(X/'participants.csv',allrows)
    (HERE/'cohorts.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')
    rows=[]
    for label,k in [('FB-eTRCA','FB-eTRCA'),('Identity','white'),('$I+4H_b$','formula'),('WSP','direct')]:
        rows.append(label+' & '+' & '.join(f"{data[g][s][k]['mean']:.2f}" for g in ['original','rotation'] for s in ['0.5','1','2'])+r' \\')
    (HERE/'windows.tex').write_text('\n'.join(rows)+'\n')
    rows=[]
    for t in load(ST/'anchor'/'summary.csv'):
        label={'no_projection':'No harmonic boost','band1_only':'First band only','no_whitening':'No whitening','WSP_rows_1':'First row only','WSP_rows_2':'First two rows','spectral_rotation':'Rotated axes','WSP':'Full WSP'}.get(t['method'])
        if label:
            rows.append(label+' & '+f"{float(t['mean_pct']):.2f} & {float(t['WSP_minus_method_pp']):.2f} & {t['WSP_wins']}/{t['ties']}/{t['WSP_losses']}"+r' \\')
    (HERE/'ablations.tex').write_text('\n'.join(rows)+'\n')
    rep=load(X/'regeneration.csv')
    avg=lambda k:np.mean([float(t[k]) for t in rep])
    rows=[f"Original & {avg('original'):.2f} & {avg('whole'):.2f} & --- & ---"+r' \\']
    for z in 'ABC':
        rows.append(f"Session {z} & {avg(z):.2f} & {avg(z+'_swap'):.2f} & {avg(z+'_agree'):.2f} & {avg(z+'_cos'):.3f}"+r' \\')
    (HERE/'repeated.tex').write_text('\n'.join(rows)+'\n')
    d=np.subtract(*[data['original']['1'][k]['subjects'] for k in ['direct','FB-eTRCA']])
    print('sign flip',np.mean(abs(np.array(list(itertools.product((-1,1),repeat=10)))@d)>=abs(d.sum())-1e-8))
    print('total',len(allrows),sum(int(t['test']) for t in allrows),sum(int(t['cal']) for t in allrows))
if __name__=='__main__':mk()
