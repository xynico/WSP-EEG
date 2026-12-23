"""Fetch pinned 12JFPM files and verify byte count, git object ID and SHA-256."""
import hashlib, json, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT/'source.json').read_text(encoding='utf-8-sig'))
ITEMS = {item['path']:item for item in SOURCE['tree'] if item['path'].endswith('.mat')}
assert set(ITEMS) == {f'data/s{i}.mat' for i in range(1,11)}

def verify(path, item):
    data=path.read_bytes()
    if len(data) != item['size'] or hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=item['sha']:
        raise ValueError(f"Incorrect file {path}")
    return hashlib.sha256(data).hexdigest()

def get(name):
    path=ROOT/name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        if '--check' in sys.argv:
            raise FileNotFoundError(name)
        temp=path.with_suffix('.part')
        url=f"https://raw.githubusercontent.com/mnakanishi/12JFPM_SSVEP/{SOURCE['sha']}/{name}"
        subprocess.run(['curl','-fLsS','--retry','4','--connect-timeout','18','--max-time','240','-o',str(temp),url],check=True)
        verify(temp,ITEMS[name])
        temp.replace(path)
    digest=verify(path,ITEMS[name])
    print(name,'verified',flush=True)
    return digest

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes=dict(zip(ITEMS,pool.map(get,ITEMS)))
    target=ROOT/'data'/'sha256.json'
    if target.exists():
        assert hashes==json.loads(target.read_text())
    else:
        target.write_text(json.dumps(hashes,indent=2)+'\n')
    print('OK',sum(t['size'] for t in ITEMS.values()),'bytes')
