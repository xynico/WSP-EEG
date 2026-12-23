"""Rebuild the study from prepared files, including the frozen 12JFPM experiment."""
from pathlib import Path
import subprocess,sys,os
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
PAPER=ROOT.parent/'paper'
def call(script,*args):
    subprocess.run([sys.executable,'-B',str(ROOT/script),*args],check=True,cwd=ROOT)
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1'
    if '--prepare' in sys.argv:
        call('mi/download.py');call('mi/prepare.py')
        for n,k in [('Wang2016',10),('Dong2023',10),('MAMEM3',11)]:
            call('ssvep/prepare.py',n,*map(str,range(1,k+1)))
        call('erp/prepare.py')
    if '--original' in sys.argv:
        call('../12JFPM/download.py')
        call('../12JFPM/v2_reference.py')
        call('../12JFPM/v3_eval.py')
        call('../12JFPM/v3_eval.py','--rotate')
        call('../12JFPM/v3/summarize.py')
    from features import files,key
    from evaluate import weights
    assert len(files())==76 and set(map(key,files()))==set(weights())
    call('features.py')
    with ThreadPoolExecutor(max_workers=3) as pool:
        work=[pool.submit(call,'evaluate.py',*group.split()) for group in
              ['Dong2023 Wang2016 MAMEM3','BNCI2014_001 BNCI2014_004 PhysionetMI','BNCI2014_008 BNCI2014_009']]
        for job in work:job.result()
    for script in ['anchor/ablate.py','anchor/matching.py','assign.py','reader.py','regenerate.py','../paper/tables.py','verify.py']:
        call(script)
    if '--figures' in sys.argv:call('../paper/figures.py')
