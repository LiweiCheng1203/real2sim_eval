"""Strict paired audit and equal-episode aggregation. Only standard Python and NumPy."""
from pathlib import Path
import argparse,csv,gzip,json,hashlib,itertools
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import numpy as np
from eval_sink import DATA,CAMS,H,W,read_json,atomic
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
TASKS=('shiguan','grind_solid','align')
VER=('v1','mujoco')
KEYS=['psnr_db','ssim','lpips_alex','object_f1','depth_quality','position_quality','surface_f1_1cm','visible_voxel_iou_1cm']
EXTRA=['n_ref','n_sim','tp','surface_precision','surface_recall','ref_coverage','pred_on_ref','mean_match_iou','fp','fn']
STAGES=['full','first','last','timing_le_1ms']
NAMES=['task','case','view','engine']
def write_csv(name,rows):
    p=OUT/(name+'.csv')
    with p.open('w',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def valid_ids(task):
    rows=sorted(p.name for p in (DATA/'raw'/task/'val').glob('*') if p.is_dir())
    assert len(rows)==20
    return rows
def avg(values):
    a=np.asarray(values,float)
    return float(np.nanmean(a)) if np.any(np.isfinite(a)) else float('nan')
def checked(group):
    t,c,v=group
    folder=OUT/'streams'/t/c/v
    meta=read_json(folder/'verified.json')
    assert (meta['task'],meta['case'],meta['cam'])==group
    for filename,val in meta['result_sha256'].items():
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==val
    n=meta['n']
    columns={}
    for eng in VER:
        with gzip.open(folder/(eng+'.csv.gz'),'rt') as f:
            fields=next(csv.reader(f))
            table=np.loadtxt(f,delimiter=',',ndmin=2)
        assert table.shape==(n,len(fields))
        columns[eng]=dict(zip(fields,table.T))
    for field in ('frame','exposure_ms','valid_ref','voxels_ref','n_ref'):
        assert np.array_equal(columns['v1'][field],columns['mujoco'][field]),(group,field)
    keep=np.maximum(*(np.abs(r['sim_minus_rgb_ms']) for r in columns.values()))<=1
    assert keep.any()
    outputs=[]
    for eng,cols in columns.items():
        assert np.array_equal(cols['frame'],np.arange(n))
        assert np.all(np.diff(cols['exposure_ms'])>=0)
        assert cols['exposure_ms'][0]==meta['first_ms'] and cols['exposure_ms'][-1]==meta['last_ms']
        assert np.array_equal(cols['sim_minus_rgb_ms'],meta['sim'][eng]['sim_time_error_ms'])
        assert np.all((cols['valid_ref']>0)&(cols['valid_ref']<=H*W)&(cols['valid_pred_on_ref']<=cols['valid_ref']))
        assert np.all(np.isfinite(np.stack([cols[k] for k in ['psnr_db','ssim','lpips_alex','surface_f1_1cm','visible_voxel_iou_1cm']])))
        for field in KEYS[3:]:
            a=cols[field]
            assert np.all((a[np.isfinite(a)]>=0)&(a[np.isfinite(a)]<=1)),(group,eng,field)
        nr,ns,tp=(cols[k] for k in ('n_ref','n_sim','tp'))
        assert np.all((tp<=nr)&(tp<=ns))
        with np.load(folder/(eng+'_instances.npz')) as z: areas=z['areas']; pairs=z['pairs']
        assert areas.shape[0]==n and pairs.shape[1]==9
        assert np.all((areas[:,:256]>0).sum(1)==nr) and np.all((areas[:,256:]>0).sum(1)==ns)
        i,a,b=pairs[:,:3].astype(int).T
        assert len(set(zip(i,a)))==len(set(zip(i,b)))==len(i)
        assert np.all((pairs[:,3]>=.5)&(pairs[:,3]<=1))
        assert np.array_equal(np.bincount(i,minlength=n),tp)
        den=nr+ns-tp
        with np.errstate(invalid='ignore',divide='ignore'):
            np.testing.assert_allclose(cols['object_f1'],2*tp/(nr+ns),equal_nan=True)
            for key,k in [('depth_quality',6),('position_quality',7)]:
                np.testing.assert_allclose(cols[key],np.bincount(i,weights=pairs[:,k],minlength=n)/den,equal_nan=True)
            np.testing.assert_allclose(cols['visible_voxel_iou_1cm'],cols['voxels_common']/(cols['voxels_ref']+cols['voxels_pred']-cols['voxels_common']))
            pr=cols['precision_hits']/np.maximum(cols['valid_pred_on_ref'],1)
            re=cols['recall_hits']/cols['valid_ref']
            np.testing.assert_allclose(cols['surface_f1_1cm'],2*pr*re/np.maximum(pr+re,1.e-16))
            assert np.array_equal(cols['surface_precision'],pr) and np.array_equal(cols['surface_recall'],re)
            cols.update(ref_coverage=cols['valid_ref']/(H*W),pred_on_ref=cols['valid_pred_on_ref']/cols['valid_ref'],
                        mean_match_iou=np.bincount(i,weights=pairs[:,3],minlength=n)/tp,fp=ns-tp,fn=nr-tp)
        stages=[]
        ident=dict(task=t,case=c,view=v,engine=eng)
        for stage,idx in zip(STAGES,[slice(None),0,-1,keep]):
            stages.append(dict(**ident,stage=stage,**{key:avg(cols[key][idx]) for key in KEYS+EXTRA}))
        aux=dict(**ident,frames=n,empty_both=int(np.sum(den==0)),no_matches=int(np.sum(tp==0)),
                 abs_time_exceeds_ms=int(np.sum(np.abs(cols['sim_minus_rgb_ms'])>1)),max_abs_ms=float(np.max(np.abs(cols['sim_minus_rgb_ms']))),
                 exposure_gaps=meta['gaps_gt_1_5_period'],fps=meta['fps'],start_ms=meta['first_ms'],end_ms=meta['last_ms'],
                 hash=meta['sim'][eng]['sha256'],action_sha256=meta['sim']['mujoco']['provenance']['action_sha256'])
        curves=[]
        time_ms=cols['exposure_ms']
        bins=np.minimum(19,((time_ms-time_ms[0])*20/(time_ms[-1]-time_ms[0])).astype(int))
        for j in range(20):
            curves.append(dict(**ident,percent=2.5+5*j,**{key:avg(cols[key][bins==j]) for key in KEYS}))
        # Use SAM names only for post hoc reference-side error attribution.
        diag=[]
        for prompt in sorted(set(meta['sam_labels'].values())-{'robot arm'}):
            ids=[int(k) for k,x in meta['sam_labels'].items() if x==prompt]
            total=int((areas[:,ids]>0).sum())
            if not total:continue
            sub=pairs[np.isin(a,ids)]
            diag.append(dict(**ident,prompt=prompt,n_visible=total,n_matched=len(sub),match_recall=len(sub)/total,
                             matched_iou=avg(sub[:,3]),matched_depth=avg(sub[:,6]),matched_position=avg(sub[:,7])))
        outputs.append((stages,aux,curves,diag))
    return outputs
def multiview(rows,by,keys):
    groups=defaultdict(list)
    for x in rows: groups[tuple(x[k] for k in by)].append(x)
    out=[]
    for idx,rr in groups.items():
        assert len(rr)==3
        out.append(dict(**dict(zip(by,idx)),view='three_equal',**{k:avg([r[k] for r in rr]) for k in keys}))
    return out
def consolidate(rows,by,keys):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in by)].append(r)
    result=[]
    for idx,rr in groups.items():
        assert len(rr)==20,(idx,len(rr))
        result.append(dict(**dict(zip(by,idx)),episodes=len(rr),**{k:avg([x[k] for x in rr]) for k in keys}))
    return result
def summary():
    jobs=[(t,c,v) for t in TASKS for c in valid_ids(t) for v in CAMS]
    stages=[];audit=[];curves=[];prompts=[]
    with ThreadPoolExecutor(8) as pool:
        for pair in pool.map(checked,jobs):
            for items,x,y,z in pair:
                stages.extend(items);audit.append(x);curves.extend(y);prompts.extend(z)
    assert len(audit)==360 and sum(x['frames'] for x in audit)==328116
    assert len({x['action_sha256'] for x in audit})==60
    for t in TASKS:
        print(t,[(v,sum(x['frames'] for x in audit if x['engine']=='v1' and x['task']==t and x['view']==v)) for v in CAMS])
    print('Empty both / abs time error >1ms',sum(x['empty_both'] for x in audit),sum(x['abs_time_exceeds_ms'] for x in audit))
    stages+=multiview(stages,['task','case','engine','stage'],KEYS+EXTRA)
    curves+=multiview(curves,['task','case','engine','percent'],KEYS)
    rows=consolidate(stages,['task','view','engine','stage'],KEYS+EXTRA)
    main=[x for x in rows if x['stage']=='full']
    write_csv('metrics_by_view',main)
    write_csv('metrics_all_stages',rows)
    write_csv('metrics_by_episode',stages)
    write_csv('metrics_over_time',consolidate(curves,['task','view','engine','percent'],KEYS))
    write_csv('prompt_diagnostics',prompts)
    write_csv('stream_audit',audit)
    index={(r['task'],r['case'],r['view'],r['engine']):r for r in stages if r['stage']=='full'}
    rng=np.random.default_rng(20261212)
    delta=[]
    for t in TASKS:
        ids=valid_ids(t)
        resample=rng.integers(0,20,size=(10000,20))
        for v in (*CAMS,'three_equal'):
            for k in KEYS:
                x=np.array([index[t,c,v,'v1'][k]-index[t,c,v,'mujoco'][k] for c in ids])
                assert np.isfinite(x).all()
                lo,hi=np.percentile(x[resample].mean(1),[2.5,97.5])
                delta.append(dict(task=t,view=v,metric=k,delta_v1_minus_mujoco=x.mean(),p025=lo,p975=hi,
                   v1_wins=int(np.sum(x<0 if k=='lpips_alex' else x>0)),equal=int(np.sum(x==0))))
    write_csv('paired_bootstrap',delta)
    for row in main:
        if row['view'] in ('base_0','three_equal'):print(*(row[k] for k in ('task','view','engine')),*(round(row[k],5) for k in KEYS))
    print('Verified all paired frame ledgers and instance outputs.')
if __name__=='__main__':summary()
