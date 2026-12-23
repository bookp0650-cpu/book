"""Counterfactual COMMANDS only; never predicts retrieval outcomes or imports hardware.
Absolute target is calculated only when the actual initial position/config is saved.
Older experiments without those data have null targets, not invented encoder counts.
"""
from pathlib import Path
import csv,json,math,statistics,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent;R=O.parents[1]
def readcsv(n):return list(csv.DictReader((O/n).open(encoding='utf-8-sig')))
def outcsv(n,rs):
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def dump(n,d):(O/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def num(v):return float(v) if v not in ('',None) else None
def avg(v):return statistics.mean(v) if v else None
def maxi(v):return max(v) if v else None
policies={'A':None,'B':(-14,-14),'C':(-5,-15),'D':(-10,-15),'E':(-5,-14),'F':(-10,-14),'G':(-12,-15)}
def compensation(theta,policy):
    if policy=='A':return 1.,800
    if policy=='B':return (0.,0) if theta<=-14 else (1.,800)
    upper,lower=policies[policy];k=max(0.,min(1.,(theta-lower)/(upper-lower)))
    return k,round(800*k)
def base_step(width,c):return int(c['gear_ratio']*math.asin(((width-c['calib_b'])/c['calib_a']+20)/80-c['theta_zero'])*c['rad_to_step']+c['backlash'])
def model_width(position,start,c):return c['calib_a']*(80*(math.sin((position-start-c['backlash'])/(c['gear_ratio']*c['rad_to_step']))+c['theta_zero'])-20)+c['calib_b']
def clip(p,c):return max(c['close'],min(p,c['full_open']))
rows=readcsv('all_attempts.csv');refrow=next(r for r in rows if r['cohort']=='manip_100test_75mm_formal_20261216' and r['trial_id']=='001')
refpath=R/refrow['capture_dir']/'gripper_opening.json';ref=json.loads(refpath.read_text())['configuration'];assert ref['backlash']==800
# No timestamp for the user's mechanism change has been supplied or found in saved logs.
regime_path=O/'mechanism_regimes.json'
regimes=json.loads(regime_path.read_text()) if regime_path.exists() else {'status':'change_time_unknown','source':'user reports packing added recently; no recorded transition time found','cohort_assignments':{}}
dump('mechanism_regimes.json',regimes)
result=[];sensitivity=[];hashes={};validations=[]
for r in rows:
    theta=num(r['book_tilt_deg']);width=num(r['opening_requested_mm'])
    if width is None:width=num(r['estimated_width_mm'])
    opath=R/r['capture_dir']/'gripper_opening.json';op={}
    if opath.is_file():
        b=opath.read_bytes();hashes[str(opath.relative_to(R))]=hashlib.sha256(b).hexdigest();op=json.loads(b)
    initial=op.get('position_before_command');actual=op.get('target_position');c=op.get('configuration') or ref
    saved=initial is not None and actual is not None and width is not None and bool(op.get('configuration'))
    base=base_step(width,c) if width is not None else None
    if saved:
        assert c['backlash']==800 and op['gravity'] is False
        assert clip(initial+base,c)==actual
        validations.append({'cohort':r['cohort'],'trial_id':r['trial_id'],'attempt':r['attempt'],'baseline_goal_exact':True})
    mechanism=regimes.get('cohort_assignments',{}).get(r['cohort'],'unknown_before_or_after_packing')
    for p in policies:
        k,e=compensation(theta,p) if theta is not None else (None,None)
        removal=800-e if e is not None else None
        q=clip(initial+base-removal,c) if saved and removal is not None else None
        # For unsaved starts, only an unclamped model sensitivity is possible.
        mm=model_width(actual,initial,c)-model_width(q,initial,c) if q is not None else model_width(base,0,c)-model_width(base-removal,0,c) if base is not None and removal is not None else None
        row=dict(cohort=r['cohort'],mechanism_regime=mechanism,experiment_uid=r['experiment_uid'],trial_id=r['trial_id'],attempt=int(r['attempt']),book_id=r['book_id'],book_title=r['book_title'],theta_deg=theta,policy=p,k=k,nominal_backlash_counts=800,effective_backlash_counts=e,backlash_removed_counts=removal,command_changed=int(removal>0) if removal is not None else None,historical_gravity=r['gravity'],opening_pre_counts=initial,recorded_goal_counts=actual,new_target_counts=q,actual_goal_reduction_counts=actual-q if q is not None else None,target_clipped=(q!=initial+base-removal) if q is not None else None,model_command_width_reduction_mm=mm,model_basis='saved_opening_config_with_clamp' if saved else 'formal75_reference_config_unclamped_sensitivity_only',physical_jaw_gap_change_mm=None,first_success=num(r['first_success']),current_exceeded=num(r['current_exceeded']),final_success=num(r['final_success']),width_error_mm=num(r['width_error_mm']))
        result.append(row)
        if theta is None:continue
        for error in [-2,-1,1,2]:
            kk,ee=compensation(theta+error,p);rr=800-ee;qq=clip(initial+base-rr,c) if saved else None
            mm_change=model_width(qq,initial,c)-model_width(q,initial,c) if saved else model_width(base-rr,0,c)-model_width(base-removal,0,c) if base is not None else None
            sensitivity.append(dict(cohort=r['cohort'],mechanism_regime=mechanism,experiment_uid=r['experiment_uid'],trial_id=r['trial_id'],attempt=int(r['attempt']),policy=p,theta_deg=theta,error_deg=error,effective_backlash_counts=ee,change_from_nominal_counts=ee-e,new_target_counts=qq,target_change_from_nominal_counts=qq-q if saved else None,model_command_width_change_mm=mm_change))
outcsv('policy_all_attempts.csv',result);outcsv('policy_angle_error_sensitivity.csv',sensitivity)
outcsv('formal_011_015_policy_comparison.csv',[r for r in result if r['cohort']=='manip_100test_75mm_formal_20261216' and 11<=int(r['trial_id'])<=15])
summary=[]
for cohort in sorted(set(r['cohort'] for r in result)):
    for mode in ['first_attempt','all_attempts_descriptive']:
        for p in policies:
            rs=[r for r in result if r['cohort']==cohort and r['policy']==p and (mode!='first_attempt' or r['attempt']==1)];known=[r for r in rs if r['theta_deg'] is not None];changed=[r for r in known if r['command_changed']==1]
            ok=[r for r in known if r['first_success']==1];fail=[r for r in known if r['current_exceeded']==1];oc=[r for r in ok if r['command_changed']==1];fc=[r for r in fail if r['command_changed']==1]
            d=dict(cohort=cohort,analysis=mode,policy=p,known_angle_attempts=len(known),known_angle_experiments=len({r['experiment_uid'] for r in known}),changed_attempts=len(changed),changed_experiments=len({r['experiment_uid'] for r in changed}),past_first_success_experiments=len({r['experiment_uid'] for r in ok}),changed_past_first_success_experiments=len({r['experiment_uid'] for r in oc}),past_current_exceeded_attempts=len(fail),changed_past_current_exceeded_attempts=len(fc),changed_past_current_exceeded_experiments=len({r['experiment_uid'] for r in fc}),absolute_target_available_n=sum(r['new_target_counts'] is not None for r in rs))
            for name,ss in [('past_success_all',ok),('past_success_changed',oc),('past_current_all',fail),('past_current_changed',fc)]:
                vv=[r['backlash_removed_counts'] for r in ss];mm=[r['model_command_width_reduction_mm'] for r in ss if r['model_command_width_reduction_mm'] is not None]
                d.update({name+'_n':len(ss),name+'_removed_counts_mean':avg(vv),name+'_removed_counts_max':maxi(vv),name+'_model_mm_n':len(mm),name+'_model_mm_mean':avg(mm),name+'_model_mm_max':maxi(mm)})
            for err in [1,2]:
                ss=[s for s in sensitivity if s['cohort']==cohort and s['policy']==p and abs(s['error_deg'])==err and (mode!='first_attempt' or s['attempt']==1)]
                d[f'error_pm{err}_max_deviation_counts']=maxi([abs(s['change_from_nominal_counts']) for s in ss]);d[f'error_pm{err}_max_model_deviation_mm']=maxi([abs(s['model_command_width_change_mm']) for s in ss if s['model_command_width_change_mm'] is not None])
            summary.append(d)
outcsv('policy_summary.csv',summary)
# Continuous-angle curves and worst-case sensitivity (integer commands create <=1 count quantization).
xx=np.linspace(-25,5,6001);grid=[]
for p in policies:
    for x in xx:
        k,e=compensation(x,p);grid.append(dict(policy=p,theta_deg=float(x),k=k,effective_backlash_counts=e))
outcsv('policy_curves.csv',grid)
plt.rcParams.update({'axes.grid':True,'grid.alpha':.25,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(13,5));colors=plt.cm.tab10.colors
for i,p in enumerate(policies):
    ee=[compensation(x,p)[1] for x in xx];axs[0].plot(xx,ee,label=p,color=colors[i]);axs[1].plot(xx,[800-e for e in ee],label=p,color=colors[i])
axs[0].set(xlabel='Book tilt (deg; left negative)',ylabel='Effective backlash (counts)',title='A-G command schedules');axs[1].set(xlabel='Book tilt (deg)',ylabel='Removed from baseline (counts)',title='Command reduction only; not outcome prediction')
for ax in axs:ax.legend();ax.set_ylim(-30,850)
fig.tight_layout();fig.savefig(O/'graphs/policy_backlash_curves.png',dpi=180);fig.savefig(O/'graphs/policy_backlash_curves.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13,5));worst=[]
for i,p in enumerate(policies):
    for err,ax in zip([1,2],axs):
        vv=[max(abs(compensation(x-err,p)[1]-compensation(x,p)[1]),abs(compensation(x+err,p)[1]-compensation(x,p)[1])) for x in xx]
        span=[abs(compensation(x+err,p)[1]-compensation(x-err,p)[1]) for x in xx]
        ax.plot(xx,vv,label=p,color=colors[i]);worst.append(dict(policy=p,angle_error_pm_deg=err,worst_deviation_counts=max(vv),worst_full_interval_span_counts=max(span)))
        ax.set(title=f'Angle error +/-{err} deg',xlabel='Nominal book tilt (deg)',ylabel='Max command deviation (counts)')
for ax in axs:ax.legend()
fig.tight_layout();fig.savefig(O/'graphs/policy_angle_error.png',dpi=180);fig.savefig(O/'graphs/policy_angle_error.pdf');plt.close(fig);outcsv('policy_worst_case_sensitivity.csv',worst)
fig,axs=plt.subplots(2,2,figsize=(13,9))
for ax,cohort in zip(axs.flat,['manip_100test','manip_100test_75mm_formal_20261216','manip_100test_75mm_pilot_v2_restart_20261216','ROC75_no_correction_final']):
    ss=[r for r in summary if r['cohort']==cohort and r['analysis']=='first_attempt'];x=np.arange(len(ss))
    for off,key,label,color in [(-.24,'changed_experiments','Changed experiments','#999999'),(0,'changed_past_first_success_experiments','Past first successes','#0072B2'),(.24,'changed_past_current_exceeded_experiments','Past current exceedances','#D55E00')]:
        ax.bar(x+off,[r[key] for r in ss],width=.24,label=label,color=color)
    ax.set_xticks(x,[r['policy'] for r in ss]);ax.set(title=cohort.replace('manip_100test','M'),ylabel='First-attempt experiments');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(O/'graphs/policy_affected_cases.png',dpi=180);fig.savefig(O/'graphs/policy_affected_cases.pdf');plt.close(fig)
checks=dict(rows=len(result),source_attempts=len(rows),baseline_goal_checks=len(validations),baseline_exact=all(v['baseline_goal_exact'] for v in validations),physical_gap_predictions_made=False,success_rate_predictions_made=False,mechanism_regime_status=regimes['status'],opening_inputs_unchanged=all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in hashes.items()))
assert checks['opening_inputs_unchanged'] and checks['baseline_exact']
for x,e in [(0,800),(-5,800),(-7,640),(-10,400),(-12,240),(-14,80),(-15,0),(-20,0)]:assert compensation(x,'C')[1]==e
dump('policy_verification.json',checks);dump('policy_opening_input_hashes.json',hashes)
print(json.dumps(checks,ensure_ascii=False,indent=2))
