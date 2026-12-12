"""Hold-only physics proxies. No support annotations or static bodies in these means."""
from aggregate import OUT, TASKS, VER, valid_ids, write_csv, read_json, np, csv, avg, Counter
import math

def measure(task,engine):
    path=OUT/'physics'/engine/task
    with (path/'objects.csv').open() as f:src=list(csv.DictReader(f))
    assert {r['case'] for r in src}==set(valid_ids(task))
    assert len(set((r['case'],r['object']) for r in src))==len(src)
    if task=='align' and engine=='v1':
        with (path/'initial_fcl.csv').open() as f:
            cross={(r['case'],r['object']):float(r['fcl_penetration_m']) for r in csv.DictReader(f)}
    rows=[]
    for r in src:
        c,n=r['case'],r['object']
        d,a,p=[float(r[k]) for k in ('displacement_m','rotation_deg','penetration_m')]
        assert all(math.isfinite(x) and x>=0 for x in (d,a,p))
        assert a<=180 and int(r['stable'])==int(d<.01 and a<5)
        if 'penetration_score' in r:assert abs(math.exp(-p/.001)-float(r['penetration_score']))<1.e-8
        fcl=None
        if engine=='v1':
            if task=='align': fcl=cross[c,n]
            else: fcl=float(r.get('fcl_t0_penetration_m',r.get('fcl_penetration_m')))
        # Shared sets are matched by function, no cross-engine object ID is inferred.
        if task=='align': shared=n in {'piece_left','piece_right','block0','block1'}
        elif task=='grind_solid': shared=True
        else: shared=n.startswith('tube') or n=='white_rack' or (n in ('cup','beaker') and c!='P090')
        rows.append(dict(task=task,case=c,engine=engine,object=n,shared=int(shared),stable=int(r['stable']),
          displacement_mm=1000*d,rotation_deg=a,initial_penetration_mm=p*1000,penetration_proxy=math.exp(-p/.001),
          fcl_check_mm='' if fcl is None else 1000*fcl,
          first_command_s=float(r.get('first_command_s',r.get('original_first_dispatch_s')))))
    return rows

def summarize_physics():
    raw=[];out=[];episodes=[]
    for t in TASKS:
        ids=valid_ids(t)
        pair={e:measure(t,e) for e in VER}
        for c in ids:
            sets=[[r for r in src if r['case']==c and r['shared']] for src in pair.values()]
            assert len(sets[0])==len(sets[1])>0
            assert abs(sets[0][0]['first_command_s']-sets[1][0]['first_command_s'])<.002,(t,c,sets[0][0],sets[1][0])
        for e,rows in pair.items():
            raw.extend(rows)
            for group in ('dynamic','shared'):
                sub=rows if group=='dynamic' else [r for r in rows if r['shared']]
                num_stable=sum(x['stable'] for x in sub)
                eprows=[]
                for c in ids:
                    a=[r for r in sub if r['case']==c]
                    eprows.append(dict(task=t,case=c,engine=e,group=group,n=len(a),stable=sum(x['stable'] for x in a),
                        stable_fraction=avg([x['stable'] for x in a]),penetration_proxy=avg([x['penetration_proxy'] for x in a]),
                        max_displacement_mm=max(x['displacement_mm'] for x in a),max_rotation_deg=max(x['rotation_deg'] for x in a),
                        max_penetration_mm=max(x['initial_penetration_mm'] for x in a)))
                episodes.extend(eprows)
                out.append(dict(task=t,engine=e,group=group,episodes=len(ids),n=len(sub),stable=num_stable,
                    stability=avg([x['stable_fraction'] for x in eprows]),penetration_proxy=avg([x['penetration_proxy'] for x in eprows]),
                    displacement_max_mm=max(x['displacement_mm'] for x in sub),rotation_max_deg=max(x['rotation_deg'] for x in sub),
                    penetration_max_mm=max(x['initial_penetration_mm'] for x in sub),
                    above_zero=sum(x['initial_penetration_mm']>0 for x in sub),
                    fcl_abs_gap_max_mm=max([abs(x['fcl_check_mm']-x['initial_penetration_mm']) for x in sub if x['fcl_check_mm']!=''],default='')))
                print(t,e,group,num_stable,len(sub),out[-1]['stability'],out[-1]['penetration_proxy'],
                      dict(Counter(x['object'] for x in sub if not x['stable'])))
    write_csv('physics_objects',raw)
    write_csv('physics_by_episode',episodes)
    write_csv('physics_summary',out)
    write_csv('physics_unstable',[r for r in raw if not r['stable']])
if __name__=='__main__':summarize_physics()
