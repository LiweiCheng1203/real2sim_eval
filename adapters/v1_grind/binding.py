"""Read-only validation of v1 merged traces and original action hashes."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SCENES=Path('/mnt/data/clw/scenes')
ROOT=SCENES/'policy_rollout_v1_20261211_whole_scene_native'
MERGED=SCENES/'POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json'
TASK='grind_solid'
sys.path[:0]=[str(HERE),str(HERE.parents[1]),str(ROOT)]
from build import RENDER, CUDA_SHA
sys.path.insert(0,str(RENDER))
from run import selected_case, digest, load, checked_json
from eval_sink import DATA
ID_NAMES=dict(enumerate(['platform','mortar','pestle','small_bowl','tray',
    'detail_rack','detail_tube_5','detail_tube_6','detail_cylinder',
    'detail_bottle_orange','detail_bottle_white','detail_blue_bottle'],1))

def manifest():
    current=load(SCENES/'POLICY_ROLLOUT_CURRENT.json')
    merged=load(MERGED)
    assert digest(ROOT/'RELEASE.json')==current['manifest_sha256']==merged['original_four_task_release_sha256']
    assert current['tasks'][TASK]['version']==merged['tasks'][TASK]['version']
    rows=[r for r in merged['cases'] if r['task']==TASK and r['role']=='validation']
    assert len(rows)==20
    assert set(r['case'] for r in rows)==set(x.name for x in (DATA/'raw'/TASK/'val').glob('G*'))
    assert set(r['case'] for r in rows if r['pose_changed'])=={'G148','G183'}
    return {r['case']:r for r in rows}

def prepare(case, ledger):
    sel,row,files=selected_case(TASK,case,formal=False)
    assert row['role']=='validation' and Path(sel['v0_render_package'])==RENDER.parent
    raw=DATA/'raw'/TASK/'val'/case
    assert raw.resolve()==Path(row['observations']['source_episode']).resolve()
    act=digest(raw/'action_traces.pkl')
    assert act==row['observations']['original_recorded_action_sha256']==ledger['source_action_sha256']
    if ledger['pose_changed']:
        assert ledger['score_source']=='confirmed_layout_replay'
        receipt=ledger['score_receipt']
        score=checked_json(Path(receipt['path']),receipt['sha256'])
        v=score['verified_replay']
        assert v['task']==TASK and v['case']==case and v['raw_action_sha256']==act
        assert v['frozen_parameters_sha256']==sel['parameter_sha256'] and v['physics_hz']==960
        assert score['after_stages']['state_sha256']==v['trace_sha256']
        row=dict(row,native_run=v['native_run'])
        files=dict(files,trajectory=Path(v['trace']),solver_t0=Path(v['solver_t0']),
            physical_scene=Path(v['physical_scene']),initial_scene_recipe=Path(v['initial_recipe']),
            completion=Path(v['completion']),input_plan=Path(v['native_input']))
        assert digest(files['trajectory'])==v['trace_sha256']
    else:
        assert ledger['score_source']=='frozen_v1_receipt'
    assert load(files['solver_t0'])['pass'] and load(files['completion'])['physics_hz']==960
    run=Path(row['native_run'])
    v=load(run/'replay/verified.json')
    assert v['state_sha256']==digest(files['trajectory']) and v['original_sent_action_sha256']==act
    p=dict(case=case,scope='offline diagnostic of completed merged VAL replay, no new scene admission',
        manifest=str(MERGED),manifest_sha256=digest(MERGED),version=sel['version'],
        original_review_status=row['recorded_visual_review_status'],initial_review=ledger['initial_review'],
        pose_changed=ledger['pose_changed'],source=ledger['score_source'],action_sha256=act,
        native_run=str(run),trajectory=str(files['trajectory']),trajectory_sha256=v['state_sha256'],
        scene_sha256=digest(files['physical_scene']),solver_t0_sha256=digest(files['solver_t0']),
        physics_hz=960,parameter_sha256=sel['parameter_sha256'],
        timing='native RGB exposure in milliseconds relative to action_start_ms, interpolation, endpoint holds as released',
        raster='render_v2 frontmost optical z in m, glass included, native distortion nearest, powder depth no rigid ID',
        renderer_cu_sha256=CUDA_SHA,capture_sha256=digest(HERE/'capture.cu'),build_sha256=digest(HERE/'build.py'),
        camera_sha256=row['observations']['camera_calibration_sha256'])
    return sel,row,files,p

