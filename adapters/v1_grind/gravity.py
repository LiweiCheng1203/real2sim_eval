"""Launch a read-only native PhysX scene diagnostic from the frozen initial USDs."""
import argparse, csv, importlib.util, json, os
from pathlib import Path
from tempfile import TemporaryDirectory
from binding import HERE, ID_NAMES, TASK, manifest, prepare, digest, load

RUNTIME=Path('/dev/shm/arx2-real2sim-cache/3113604f7d890a48')
MOTION=Path('/mnt/workspace/zyc/real2sim_grind_motion_v2_20261104')
OSS=Path('/mnt/oss_data-yuyan-bj')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parents[1]/'results/physics/v1'/TASK)
    ap.add_argument('cases',nargs='*')
    opts=ap.parse_args()
    if opts.cases and opts.out.resolve()==HERE.parents[1]/'results/physics/v1'/TASK:
        ap.error('An explicit --out directory is required for a partial run')
    out=opts.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    ledger=manifest()
    records=[]
    for case in opts.cases or sorted(ledger):
        _,_,files,p=prepare(case,ledger[case])
        native=Path(p['native_run'])
        actions=native/'prepared_inputs/prepared'/case/'gt_actions.npz'
        verify=load(native/'replay/verified.json')
        assert digest(actions)==verify['actions_npz_sha256']
        assert verify['params_sha256']==p['parameter_sha256']
        assert digest(files['physical_scene'])==p['scene_sha256']
        records.append(dict(case=case,scene=str(files['physical_scene']),trace=str(files['trajectory']),
                            actions=str(actions),actions_sha256=digest(actions),metadata=p,ids={n:j for j,n in ID_NAMES.items()}))
    spec=importlib.util.spec_from_file_location('portable_isaac', OSS/'arx2/zyc/real2sim/real2sim.py')
    runtime=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    os.environ.update(CUDA_VISIBLE_DEVICES=os.getenv('GRIND_GPU','2'),REAL2SIM_CPU_THREADS='6')
    with TemporaryDirectory(prefix='r2se_grind_isaac_',dir='/dev/shm') as td:
        work=Path(td)
        os.environ['REAL2SIM_TMPDIR']=str(work)
        fn=work/'inputs.json'
        fn.write_text(json.dumps(records))
        finished=work/'finished.json'
        argv=['bash',str(MOTION/'launch.sh'),str(HERE/'gravity_guest.py'),str(fn),str(finished)]
        runtime.mapped_command(RUNTIME,work,None,None,OSS,argv)
        if not finished.exists():
            raise RuntimeError("Kit stopped without a complete physics report. Inspect the launcher logs.")
        data=load(finished)
        rows=[r for result in data['runs'] for r in result['rows']]
        assert len(rows)==4*len(records)
        assert len(set((r['case'],r['object']) for r in rows))==len(rows)
        assert set(r['case'] for r in rows)==set(r['case'] for r in records)
        data['diagnostic']='Independent gravity hold from frozen USD. PhysX first-step contact report plus FCL t0 overlap cross-check.'
        data['runtime']=str(RUNTIME)
        data['software_sha256']={f.name:digest(f) for f in [
            HERE/'gravity.py',HERE/'gravity_guest.py',HERE/'binding.py',RUNTIME/'rootfs'/MOTION.relative_to('/')/'physics_postsolve.py',
            RUNTIME/'rootfs'/MOTION.relative_to('/')/'physics_cpu_api.kit']}
        report=out/'evidence.partial'
        report.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
        report.replace(out/'evidence.json')
        table=out/'objects.partial'
        with table.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        table.replace(out/'objects.csv')
        print('Verified',len(rows),'object records at',out)

if __name__=='__main__': main()

