import numpy as np
from scipy.io import loadmat
from decoder import ROOT, START
from v2_model import transform
from freeze import check as seal

def arrays(n):
    ret=[]
    for s in range(10):
        a=loadmat(ROOT/'data'/f's{s+1}.mat',variable_names=['eeg'])['eeg']
        raw=a[:,:,START:START+n,:].transpose(3,0,1,2).copy()
        ret.append((raw,transform(raw.reshape(180,8,n)).reshape(5,15,12,8,n)))
    return ret

