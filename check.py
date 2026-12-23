"""Standard-library audit of archived or recomputed results. Run without -O."""
from pathlib import Path
import csv,statistics,math,sys,hashlib,json
root=Path(__file__).resolve().parent
if not __debug__:raise SystemExit('Run Python without -O')
def read(p):
    with (root/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def close(x,y,key):
    if not math.isclose(float(x),float(y),abs_tol=1e-7,rel_tol=0):raise ValueError((key,x,y))
def records(path):
    r=read(path)
    d={(v['dataset'],v['subject']):v for v in r}
    assert len(d)==len(r)==86
    return d
a=records('reference/participants.csv')
b=records('study/results/participants.csv')
assert set(a)==set(b)
for k,v in a.items():
    for col in set(v)-{'dataset','subject'}:close(v[col],b[k][col],(k,col))
summ=read('reference/summary.csv')
assert len(summ)==len(set(v[0] for v in a))==9
assert sum(int(t['test']) for t in b.values())==56901
assert sum(int(t['cal']) for t in b.values())==3195
for row in summ:
    name=row['dataset']
    ds=[v for k,v in b.items() if k[0]==name]
    assert len(ds)==int(row['n'])
    assert sum(int(t['test']) for t in ds)==int(row['test'])
    assert all(int(t['cal'])==int(row['classes'])*3 for t in ds)
    for m in 'baseline identity eig3 scaled random swap wsp similarity'.split():
        close(statistics.mean(float(t[m]) for t in ds),row[m],(name,m))
    close(statistics.stdev(float(t['wsp']) for t in ds),row['sd'],name)
    close(float(row['wsp'])-float(row['swap']),row['delta'],name)
    print(f"{name:16s} {len(ds):2d} records   {float(row['wsp']):6.2f}%")
for p in (root/'12JFPM/v3').glob('lock*.json'):
    for name,h in json.loads(p.read_text())['sha256'].items():
        assert hashlib.sha256((root/'12JFPM'/name).read_bytes()).hexdigest()==h,name
if '--raw' in sys.argv:
    manifest=json.loads((root/'reference/ssvep.json').read_text())
    for file,h in manifest.items():
        assert hashlib.sha256((root/'work/ssvep'/file).read_bytes()).hexdigest()==h,file
    assert json.loads((root/'reference/erp.json').read_text())==json.loads((root/'study/erp/manifest.json').read_text())
print('PASS | 86 participant records | 3,195 calibration epochs | 56,901 test epochs')
