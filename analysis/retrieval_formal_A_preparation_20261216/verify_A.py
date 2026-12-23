"""Real opening functions with mock I/O; saved 26 attempts; no hardware imports."""
import ast, contextlib, csv, hashlib, io, json, math, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import yaml
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
SCRIPT=ROOT/'captures/thesis/manip_100test/script/formal75'
sys.dont_write_bytecode=True;sys.path.insert(0,str(SCRIPT))
import experiment_backlash as b
import experiment_opening as opening
import test_backlash as tests
import test_opening as mocks
assert b.BACKLASH_POLICY=='constant'
cfg=yaml.safe_load((ROOT/'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml').read_text())
g=cfg['pos']['gripper']
config=dict(gripper_id=cfg['id']['gripper'],close=g['close'],full_open=g['close']+g['range']+g['backlash'],
    velocity_threshold=cfg['thresh']['vel'],position_threshold=cfg['thresh']['pos'],
    calib_a=g['calib_width_a'],calib_b=g['calib_width_b'],theta_zero=g['theta_zero'],
    gear_ratio=g['gear_ratio'],rad_to_step=g['rad_to_step'],backlash=g['backlash'])
assert config==mocks.configuration(), 'Test fixture and live disk YAML differ'
source=ROOT/'Dynamixel_win_pro_hand_book/HandBook_Retrieval.py'
nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('calib_width','open_until_width')]
ns=dict(math=math,GRIPPER_CALIB_A=config['calib_a'],GRIPPER_CALIB_B=config['calib_b'],
    GRIPPER_THETA_0=config['theta_zero'],GRIPPER_GR=config['gear_ratio'],GRIPPER_R2S=config['rad_to_step'],
    GRIPPER_BL=config['backlash'],GRIPPER_CLOSE=config['close'],GRIPPER_FULL_OPEN=config['full_open'],GRIPPER_ID=config['gripper_id'],
    _cancel_grasp_hold=lambda:None,log_dynamixel_voltage=lambda *a,**kw:None,_dxl_retry=lambda label,fn,**kw:fn())
exec(compile(ast.Module(body=[ast.parse('from __future__ import annotations').body[0]]+nodes,type_ignores=[]),str(source),'exec'),ns)
prior=ROOT/'analysis/retrieval_gravity_threshold_20261216/all_attempts.csv'
with prior.open(encoding='utf-8-sig') as f:rows=[r for r in csv.DictReader(f) if r['opening_pre_counts']]
assert len(rows)==26
results=[]
for row in rows:
    op=ROOT/row['capture_dir']/'gripper_opening.json'; record=json.loads(op.read_text())
    journal=json.loads((ROOT/row['source_journal']).read_text())
    a=next(a for a in journal['attempts'] if int(a['row']['attempt'])==int(row['attempt']))
    d=a['details']['tcp_reaching_diagnostics']
    ctx=dict(raw_pca_roll_deg=float(row['raw_pca_roll_deg']),recognized_book_roll_deg=float(row['reaching_roll_deg']),
        tcp_pose_before_opening_mm_rad=d['actual_tcp_pose_after_motion'],reaching_diagnostics=d,side=d['approach_side'])
    meta=b.evaluate(config['backlash'],**ctx)
    normal=mocks.Motor([(1,0)],initial=record['position_before_command'])
    dedicated=mocks.Motor([(.1,300),(1,0)],initial=record['position_before_command'])
    with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
        ns['open_until_width'](normal,record['requested_width_mm'],False)
        result=opening.open_verified(dedicated,record['requested_width_mm'],config=config,
            monitor=SimpleNamespace(is_abnormal=lambda:False,get_status=lambda:(0,0,0)),
            log_path=Path(tmp)/'opening.json',clock=mocks.Clock(),
            effective_backlash_counts=meta['effective_backlash_counts'],backlash_metadata=meta)
    assert normal.goal==result['target_position']==record['target_position']
    assert result['backlash']['effective_backlash_counts']==800
    assert result['samples'][-1]['stable_samples']==3
    assert sum(e[0]=='command' for e in dedicated.events)==1
    results.append(dict(cohort=row['cohort'],trial_id=row['trial_id'],attempt=row['attempt'],
        theta_deg=meta['theta_deg'],requested_width_mm=record['requested_width_mm'],
        position_before_command=record['position_before_command'],recorded_goal=record['target_position'],
        current_normal_goal=normal.goal,formal_A_goal=result['target_position'],effective_backlash_counts=800,
        exact_match=True,source_opening=str(op.relative_to(ROOT)),source_sha256=hashlib.sha256(op.read_bytes()).hexdigest()))
with (OUT/'offline_26_attempts_A.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
# Validate every 0.01-degree step of the admitted angle range. Pose validation
# remains active; the schedule does not authorize unsupported mounting/poses.
angles=[i/100 for i in range(-8999,9000)]
assert all(b.schedule(t,800)['effective_backlash_counts']==800 for t in angles)
checked=[]
for p in SCRIPT.glob('*.py'):compile(p.read_text(),str(p),'exec');checked.append(p.name)
summary=dict(policy=b.settings(),yaml_configuration=config,recorded_attempts=26,
    current_common_dedicated_and_saved_goal_matches=26,angles_checked=len(angles),
    nominal_counts=800,syntax_checked=checked,common_hand_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    evidence_scope='offline AST function execution and synthetic motor; not physical jaw-width verification')
(OUT/'A_validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
