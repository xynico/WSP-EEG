from decoder import ROOT
import hashlib,json
def check():
    for name,h in json.loads((ROOT/'data'/'sha256.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
