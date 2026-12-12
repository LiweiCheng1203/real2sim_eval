"""One independent engine per episode to avoid sharing native scene state."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import json,os,sys,time,subprocess
V=Path('/mnt/data/clw/scenes')
A=Path(__file__).resolve().parent
merged=json.loads((V/'POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json').read_text())
cases=[r['case'] for r in merged['cases'] if r['task']=='shiguan' and r['role']=='validation']
raw=Path('/mnt/data/clw/datasets/real2sim_5tasks/raw/shiguan/val')
assert len(cases)==20 and sorted(cases)==sorted(p.name for p in raw.glob('P*'))
logs=Path(os.environ.get('EVAL_LOG','/mnt/data/clw/inference/real2sim_eval_20261212/logs/v1_shiguan'))
logs.mkdir(parents=True,exist_ok=True)
def go(case):
    now=time.monotonic()
    logfile=logs/(case+'.log')
    with logfile.open('a') as f:
        p=subprocess.run(['bash',str(A/'run.sh'),'inspect_frozen.py',case],stdout=f,stderr=subprocess.STDOUT,cwd=A)
    print(case,'rc',p.returncode,'s',round(time.monotonic()-now,2),'log',logfile,flush=True)
    return p.returncode
if __name__=='__main__':
    with ThreadPoolExecutor(int(os.environ.get('WORKERS','5'))) as pool:
        jobs=[pool.submit(go,c) for c in (sys.argv[1:] or sorted(cases))]
        failed=[x.result() for x in as_completed(jobs) if x.result()]
    if failed:
        raise SystemExit('Failed '+str(len(failed))+' cases')
