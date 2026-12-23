"""Convert public source records into common per-subject SSVEP windows. No decoding."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, subprocess, re
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parents[1]/'work'/'ssvep'
OUT=ROOT/'prepared'
Z={'Wang2016':('wang',14865172,'64-channels.loc'),'Dong2023':('dong',18847318,'8-channels.mat')}
M='MAMEM3'
PHYSIO='https://physionet.org/files/mssvepdb/1.0.0/'
CH8=['PO5','PO3','POz','PO4','PO6','O1','Oz','O2']
CH4=['P7','O1','O2','P8']
MFREQ=[6.66,7.5,8.57,10.,12.]

def hashfile(path,algo):
    with path.open('rb') as f:
        return hashlib.file_digest(f,algo).hexdigest()

def get(url,name,digest=None):
    path=CACHE/name
    def good(p):
        if not p.exists() or not p.stat().st_size: return False
        if digest is None: return True
        algo,wanted=digest.split(':')
        return hashfile(p,algo)==wanted
    if not good(path):
        part=path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl','-fsSL','--retry','3','--connect-timeout','30',
                        '--max-time','420','-o',str(part),url],check=True)
        if not good(part): raise ValueError('Checksum mismatch '+name)
        part.replace(path)
    return dict(source=url,local=name,upstream=digest,size=path.stat().st_size,sha256=hashfile(path,'sha256'))

def zdata(dataset,s):
    prefix,record,loc=Z[dataset]
    meta=get(f'https://zenodo.org/api/records/{record}',prefix+'.json')
    files={v['key']:v['checksum'] for v in json.loads((CACHE/meta['local']).read_text(encoding='utf8'))['files']}
    rows=[meta]
    def fetch(key,name):
        rows.append(get(f'https://zenodo.org/records/{record}/files/{key}?download=1',name,files[key]))
    fetch(loc,loc)
    dest=f'{prefix}{s}.mat'
    fetch(f'S{s}.mat',dest)
    if dataset=='Wang2016':
        lines=[p.split() for p in (CACHE/loc).read_text().splitlines() if p.strip()]
        channels={r[-1]:int(r[0])-1 for r in lines}
        freqs=[8 + i%8 + (i//8)/5 for i in range(40)]
        shape=(64,1500,40,6)
        var='data'
    else:
        chan=loadmat(CACHE/loc,simplify_cells=True)['chanlocs']
        channels={r['labels']:r['urchan']-1 for r in chan}
        freqs=[8 + i/5 for i in range(40)]
        shape=(8,1250,40,4)
        var='eegdata'
    indices=[channels[c] for c in CH8]
    v=loadmat(CACHE/dest,variable_names=[var])[var]
    assert v.shape==shape
    start=125+round(250*.135)
    x=v[indices,start:start+250,:,:].transpose(3,2,0,1).reshape(-1,8,250)
    y=np.tile(np.arange(40),shape[-1])
    origins=[f'{dest}/block{b+1}/target{k+1}' for b in range(shape[-1]) for k in range(40)]
    return x,y,freqs,CH8,origins,np.full(len(y),start),rows

def win_events(data):
    """WFDB MIT annotation format: 10-bit interval, SKIP, SUB and AUX payload."""
    pos=t=0
    events=[]
    while pos<len(data):
        v=int.from_bytes(data[pos:pos+2],'little')
        pos+=2
        code,dt=divmod(v,1024)
        if v==0: break
        if code==59:
            t+=(int.from_bytes(data[pos:pos+2],'little',signed=True)<<16)+int.from_bytes(data[pos+2:pos+4],'little')
            pos+=4
        elif code==63:
            events[-1][2]=data[pos:pos+dt].decode('ascii')
            pos+=dt+(dt%2)
        elif code not in (60,61,62):
            t+=dt
            events.append([code,t,None])
    assert events[0]==[22,0,'## time resolution: 128']
    assert events[1]==[0,0,None]  # end of WFDB annotation metadata
    pairs=events[2:]
    assert len(pairs)%2==0
    for (a,on,fa),(b,off,fb) in zip(pairs[::2],pairs[1::2],strict=True):
        assert (a,b)==(39,40) and fa==fb and off-on==640 and on>=0
        yield on, MFREQ.index(float(fa))

def mdata(s):
    rows=[get(PHYSIO+'SHA256SUMS.txt','SHA256SUMS.txt')]
    sums={name:'sha256:'+sha for sha,name in (line.split() for line in (CACHE/'SHA256SUMS.txt').read_text().splitlines())}
    names=[f'U{s:03d}{a}{h}' for a in 'abcde' for h in ('i','ii')]
    def fetch(n):return get(PHYSIO+'dataset3/'+n,n,sums['dataset3/'+n])
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows.extend(pool.map(fetch,[n+'.'+ext for n in names for ext in ('dat','hea','win')]))
    epochs=[]; labels=[]; ids=[]; starts=[]
    for name in names:
        hdr=[l.split() for l in (CACHE/(name+'.hea')).read_text().splitlines() if l and not l.startswith('#')]
        assert hdr[0][:3]==[name,'14','128']
        a=np.fromfile(CACHE/(name+'.dat'),dtype='<i2').reshape(int(hdr[0][3]),14)
        channels=[]
        for c in CH4:
            i,info=next((i,r) for i,r in enumerate(hdr[1:]) if r[-1]==c)
            assert info[1]=='16' and a[0,i]==int(info[5])
            assert int(a[:,i].sum())%65536==int(info[6])%65536
            gain,base=re.fullmatch(r'([\d.]+)\((-?\d+)\)/uV',info[2]).groups()
            channels.append((a[:,i].astype(float)-int(base))/float(gain))
        v=np.stack(channels)
        ev=list(win_events((CACHE/(name+'.win')).read_bytes()))
        assert len(ev)==(13 if name.endswith('ii') else 12)
        for onset,label in ev:
            start=onset+round(128*.135)
            epochs.append(v[:,start:start+128])
            labels.append(label)
            ids.append(name+'/'+str(onset))
            starts.append(start)
    return np.stack(epochs),np.array(labels),MFREQ,CH4,ids,np.array(starts),rows

def prepare(dataset,s):
    x,y,freqs,ch,source,starts,rows=mdata(s) if dataset==M else zdata(dataset,s)
    fs=x.shape[-1]
    cal=np.zeros(len(y),dtype=bool)
    for k in range(len(freqs)):
        idx=np.flatnonzero(y==k)
        assert len(idx)>=4
        cal[idx[:3]]=True
    assert np.all(np.bincount(y[cal])==3) and len(set(source))==len(y)
    assert x.shape==(len(y),len(ch),fs) and np.isfinite(x).all()
    # Never resample across a trial boundary. Remove DC for stable interpolation.
    x=x-x.mean(axis=-1,keepdims=True)
    x=resample_poly(x,256,fs,axis=-1,padtype='line')
    assert x.shape==(len(y),len(ch),256) and np.isfinite(x).all()
    assert np.all(x.std(axis=(1,2))>1e-15)
    path=OUT/dataset/f'S{s:02d}.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,x=x,y=y,freqs=freqs,cal=cal,channels=ch,
                        source_trial=source,source_start=starts,source_fs=fs,fs=256)
    with np.load(path,allow_pickle=False) as verify:
        np.testing.assert_array_equal(verify['x'],x)
        np.testing.assert_array_equal(verify['cal'],cal)
    info=dict(dataset=dataset,subject=s,npz=path.relative_to(ROOT).as_posix(),sha256=hashfile(path,'sha256'),
              shape=list(x.shape),freqs=freqs,channels=ch,n_cal=int(cal.sum()),n_test=int((~cal).sum()),
              trials_per_class=np.bincount(y).tolist(),source_fs=fs,files=rows)
    folder=ROOT/'manifest'
    folder.mkdir(exist_ok=True)
    (folder/f'{dataset}_S{s:02d}.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(dataset,s,x.shape,info['n_cal'],info['n_test'],info['trials_per_class'][:5],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset',choices=[*Z,M])
    ap.add_argument('subjects',nargs='+',type=int)
    args=ap.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    for s in args.subjects:
        prepare(args.dataset,s)
