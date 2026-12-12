"""Reproduce the shiguan no-command probes from scratch or resume a partial output directory."""
import argparse
from pathlib import Path
import subprocess
import fcl_t0
from inspect_frozen import run
import summarize_physics as summary

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=summary.ROOT)
    ap.add_argument('--verify-only',action='store_true',help='Check stored evidence and rebuild summaries without running PhysX or FCL')
    args=ap.parse_args()
    summary.ROOT=args.out.resolve()
    fcl_t0.ROOT=summary.ROOT/'fcl'
    rows=sorted((row for row in run.read_selection('shiguan')[1] if row['role']=='validation'),key=lambda r:r['case'])
    assert len(rows)==20
    if not args.verify_only:
        fcl_t0.ROOT.mkdir(parents=True,exist_ok=True)
        for row in rows:
            if not (fcl_t0.ROOT/(row['case']+'.json')).exists():
                fcl_t0.probe(row)
        missing=[r['case'] for r in rows if not (summary.ROOT/(r['case']+'.json')).exists()]
        if missing:
            subprocess.run(['bash',str(summary.HERE/'run_physics.sh'),'--out',str(summary.ROOT),'--cases',*missing],check=True)
    summary.summarize()

if __name__=='__main__':
    main()
