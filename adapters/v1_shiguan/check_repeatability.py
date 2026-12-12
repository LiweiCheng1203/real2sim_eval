"""Record P023 sensitivity without replacing any primary sample."""
from pathlib import Path
import argparse
from summarize_physics import ROOT, run, digest, difference, save_csv, verify_runner

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('replicates',nargs='+',type=Path)
    args=ap.parse_args()
    paths=[ROOT/'P023.json',*(path/'P023.json' for path in args.replicates)]
    inputs=run.load(paths[0])
    result=[]
    for i,path in enumerate(paths):
        sample=run.load(path)
        verify_runner(sample)
        for key in ('case','provenance','reaction_code_sha256','raw_action_sha256','dispatch_sha256','initial_liquid_count','liquid_t0_error_m','first2_native_ref_mm'):
            assert sample[key]==inputs[key]
        for r in sample['rows']:
            p,=[q for q in inputs['rows'] if q['object']==r['object']]
            assert all(p[k]==v for k,v in r.items() if k.startswith('initial_'))
            tilt=difference(r)
            result.append(dict(sample_index=i+1,primary=int(not i),case=r['case'],object=r['object'],
                displacement_m=r['displacement_m'],rotation_deg=r['rotation_deg'],local_z_tilt_deg=tilt,stable=r['stable'],
                penetration_m=r['penetration_m'],runner_sha256=sample['runner_sha256'],probe_path=str(path),probe_sha256=digest(path)))
            if r['object']=='tube_2':
                print(i+1, 'tube_2',r['displacement_m']*1000,r['rotation_deg'],tilt,r['stable'])
    print(save_csv('P023_repeatability.csv',result))

if __name__=='__main__':
    main()
