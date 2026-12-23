"""Offline analysis only. Reads original records and frozen OS evidence; writes here."""
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import csv, json, hashlib, re
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / 'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
EV = OUT / 'evidence'
TZ = ZoneInfo('Asia/Tokyo')
METRICS = ['recognition_time_s', 'tracking_time_s', 'correction_calculation_time_s',
           'tracking_to_correction_time_s', 'correction_motion_time_s', 'retrieval_total_time_s']
LABELS = ['Recognition', 'Tracking (includes motion)', 'Correction calculation',
          'Tracking to correction', 'Correction motion', 'Retrieval per attempt']
COLORS = {'AC': '#0072B2', 'BATTERY': '#D55E00', 'TRANSITION_UNCERTAIN': '#CC79A7',
          'UNKNOWN_PRE': '#777777', 'UNKNOWN': '#777777', 'MIXED_CONFIRMED': '#990066'}
def dt(x): return datetime.fromisoformat(x)
def iso(x): return x.isoformat() if x is not None else ''
def readj(p): return json.loads(p.read_text())
def csvout(name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(OUT/name, index=False, encoding='utf-8-sig')
def stats(values):
    a = np.array([float(v) for v in values if pd.notna(v)], dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), mean=np.mean(a) if len(a) else None,
                median=np.median(a) if len(a) else None,
                std_population=np.std(a, ddof=0) if len(a) else None,
                min=np.min(a) if len(a) else None, max=np.max(a) if len(a) else None,
                p95=np.percentile(a, 95, method='linear') if len(a) else None)

# State labels come only from independent UPower records, never from processing times.
history = []
for f in sorted(EV.glob('history-*.dat')):
    for line_no, line in enumerate(f.read_text().splitlines(), 1):
        epoch, value, state = line.split()
        t = datetime.fromtimestamp(int(epoch), TZ)
        history.append(dict(time=t, timestamp=iso(t), epoch_s=int(epoch), value=float(value),
                            state=state, evidence_file=f.name, evidence_line=line_no))
csvout('upower_history.csv', [{k:v for k,v in r.items() if k!='time'} for r in history])
today = [r for r in history if r['time'].date().isoformat()=='2026-12-17']
BAT_START = min(r['time'] for r in today if r['state']=='discharging')
BAT_END = max(r['time'] for r in today if r['state']=='discharging')
AC_START = min(r['time'] for r in today if r['state']=='charging')
AC_END = max(r['time'] for r in today if r['state']=='charging')
PRIOR_AC = max(r['time'] for r in history if r['state'] in ('charging','fully-charged') and r['time']<BAT_START)

def classify(start, end):
    # Continuous-state interpolation ONLY between matching recorded states in this episode.
    # No forward extrapolation across the >1-day gap before the first discharge record.
    if start >= BAT_START and end <= BAT_END: return 'BATTERY'
    if start >= AC_START and end <= AC_END: return 'AC'
    if end < BAT_START: return 'UNKNOWN_PRE'
    if start <= BAT_END and end >= AC_START: return 'MIXED_CONFIRMED'
    if start < AC_START and end > BAT_END: return 'TRANSITION_UNCERTAIN'
    return 'UNKNOWN'

csvout('power_intervals.csv', [
    dict(start=iso(PRIOR_AC), end=iso(BAT_START), state='UNKNOWN_PRE',
         evidence='Last prior fully-charged sample to first discharging sample; unplug instant unobserved'),
    dict(start=iso(BAT_START), end=iso(BAT_END), state='BATTERY',
         evidence='UPower repeated discharging states; interpolation between samples, not continuous telemetry'),
    dict(start=iso(BAT_END), end=iso(AC_START), state='TRANSITION_UNCERTAIN',
         evidence='Recovery lies after last discharging and at/before first charging; exact AC event absent'),
    dict(start=iso(AC_START), end=iso(AC_END), state='AC',
         evidence='UPower repeated charging states; external power inferred from charging'),
])

attempts = pd.read_csv(DATA/'attempts.csv', dtype={'trial_id':str,'book_id':str})
results = pd.read_csv(DATA/'results.csv', dtype={'trial_id':str,'book_id':str})
assert len(results)==100 and results.trial_id.tolist()==[f'{i:03}' for i in range(1,101)]
assert len(attempts)==113 and not attempts.duplicated(['trial_id','attempt_id']).any()
assert (results.groupby('book_id').size()==5).all() and results.book_id.nunique()==20
manifest = readj(DATA/'experiment.json')
widths = {b['ISBN_number']:float(b['book_width']) for b in manifest['books']}
issues, interval_rows, quality, experiment_rows = [], [], [], []
def compare_value(a,b):
    if pd.isna(a): return b is None or b==''
    if isinstance(b,(int,float)): return np.isclose(float(a),float(b),rtol=1e-12,atol=1e-12)
    return str(a)==str(b)
for _, rr in results.iterrows():
    g = readj(Path(rr.capture_path)/'result.json')
    assert g['phase']=='recorded' and g['result'] is not None
    assert len(g['attempts'])==rr.attempt_count
    for m in METRICS:
        if not compare_value(rr[m],g['result'][m]):issues.append([rr.trial_id,'result',m])
    start=dt(g['timestamp']); end=start+timedelta(seconds=float(g['experiment_total_time_s']))
    experiment_rows.append(dict(trial_id=rr.trial_id,book_title=rr.book_title,attempt_count=rr.attempt_count,
        retry_count=rr.retry_count,manual_success=rr.manual_success,start_approx=iso(start),end_approx=iso(end),
        experiment_total_time_s=g['experiment_total_time_s'],power_state=classify(start,end),
        definitely_battery_exposed=(start<BAT_END and end>BAT_START)))
    for e in g['attempts']:
        a=attempts[(attempts.trial_id==rr.trial_id)&(attempts.attempt_id==e['row']['attempt_id'])].iloc[0]
        p=Path(a.capture_path); saved=readj(p/'attempt_result.json')
        for m in METRICS:
            if not compare_value(a[m],e['row'][m]) or not compare_value(a[m],saved['row'][m]):
                issues.append([rr.trial_id,int(a.attempt_id),m])
        d=saved['details']; cp=d['capture_provenance']; stages={s['stage']:dt(s['at']) for s in d['execution_stages']}
        rec_start,rec_end=dt(cp['requested_at']),dt(cp['returned_at'])
        post=readj(p/'tracking/post_reaching_capture.json'); post_time=dt(post['capture_timestamp'])
        insertion=stages['inserting']
        start=dt(a.timestamp); end=start+timedelta(seconds=float(a.retrieval_total_time_s))
        # Exact perf_counter boundaries were not persisted for tracking/calculation/motion.
        # These outer bounds contain the actual metric interval; do not fabricate boundaries.
        bounds={
            'recognition_time_s':(rec_start,rec_end,'capture requested_at/returned_at outer bounds'),
            'tracking_time_s':(rec_end,insertion,'outer bounds: recognition returned to inserting'),
            'tracking_to_correction_time_s':(rec_end,insertion,'outer bounds: recognition returned to inserting'),
            'correction_calculation_time_s':(post_time,insertion,'outer bounds: post-reaching frame to inserting'),
            'correction_motion_time_s':(post_time,insertion,'outer bounds: post-reaching frame to inserting'),
            'retrieval_total_time_s':(start,end,'approximate: reservation wall timestamp + perf_counter duration; reservation overhead unmeasured'),
        }
        for m in METRICS:
            s,t,method=bounds[m]; state=classify(s,t)
            # Exposed whole envelopes establish battery exposure for every enclosed metric.
            # Partial overlap is certain only for the recognition/total envelopes (outer errors small).
            exposed=(state=='BATTERY') or (m in ('recognition_time_s','retrieval_total_time_s') and s<BAT_END and t>BAT_START)
            interval_rows.append(dict(trial_id=a.trial_id,attempt_id=int(a.attempt_id),book_id=a.book_id,
                book_title=a.book_title,attempt_timestamp=a.timestamp,metric=m,value_s=a[m],
                interval_start_bound=iso(s),interval_end_bound=iso(t),boundary_method=method,
                power_state=state,definitely_battery_exposed=exposed,
                transition_window_overlap=(s<AC_START and t>BAT_END),
                actual_switch_crossing='confirmed' if state=='MIXED_CONFIRMED' else ('possible' if s<AC_START and t>BAT_END else 'not_identified'),
                causal_throttling_confirmed=False,missing_reason='correction skipped below minimum' if pd.isna(a[m]) else '',
                evidence=str(p/'attempt_result.json')))
        tr=readj(p/'tracking/tracking_summary.json'); inf=readj(p/'sam3_service_inference.json')['service_metadata']
        ocr=readj(p/'ocr_runtime_info.json')
        q={k:a[k] for k in ['trial_id','attempt_id','book_id','book_title','timestamp','program_status',
             'current_threshold_detected','empty_grasp_detected','correction_status','error_px',
             'commanded_delta_y_mm','actual_delta_y_mm','correction_deviation_mm','estimated_book_width_mm','estimated_book_roll_deg']}
        q.update(power_state=classify(start,end),experiment_manual_success=int(rr.manual_success),
            width_error_mm=float(a.estimated_book_width_mm)-widths[a.book_id],
            initial_matches=tr.get('initial_matches'),target_inliers=tr.get('target_inliers'),
            background_inliers=tr.get('background_inliers'),tracking_status=tr.get('status'),
            tracking_internal_duration_s=tr.get('duration_s'),
            sam3_inference_seconds=inf.get('inference_seconds'),
            sam3_model_predict_seconds=inf.get('model_predict_seconds'),
            ocr_inference_seconds=ocr.get('ocr_inference_seconds'),
            ocr_predict_sum_seconds=sum(ocr.get('predict_seconds',{}).values()),
            ocr_gpu_verified=ocr.get('device',{}).get('gpu_verified'),
            ocr_worker_pid=ocr.get('worker_pid'),ocr_cached_worker=ocr.get('cached_worker'),
            post_stop_frame_delay_s=(post['final_pair_read_monotonic_ns']-post['stop_requested_monotonic_ns'])/1e9,
            reference_measurement_valid=tr.get('reference_measurement',{}).get('mean_absolute_perpendicular_distance_mm') is not None)
        quality.append(q)
assert not issues,issues
intervals=pd.DataFrame(interval_rows); exps=pd.DataFrame(experiment_rows); qdf=pd.DataFrame(quality)
csvout('measurement_intervals.csv',intervals)
csvout('experiment_timing_and_power.csv',exps)
csvout('non_timing_attempts.csv',qdf)
joined=attempts.copy()
for m in METRICS:
    v=intervals[intervals.metric==m].set_index(['trial_id','attempt_id'])
    joined[m+'_power_state']=[v.loc[(a.trial_id,a.attempt_id),'power_state'] for _,a in joined.iterrows()]
csvout('attempt_power_mapping.csv',joined)
csvout('battery_and_transition_attempts.csv',joined[joined.retrieval_total_time_s_power_state.isin(['BATTERY','TRANSITION_UNCERTAIN','MIXED_CONFIRMED'])])

stat_rows=[]
for m in METRICS:
    sub=intervals[intervals.metric==m]
    groups={'A_all':sub,'AC':sub[sub.power_state=='AC'],'BATTERY':sub[sub.power_state=='BATTERY'],
            'TRANSITION_UNCERTAIN':sub[sub.power_state=='TRANSITION_UNCERTAIN'],
            'UNKNOWN_PRE':sub[sub.power_state=='UNKNOWN_PRE'],'MIXED_CONFIRMED':sub[sub.power_state=='MIXED_CONFIRMED'],
            'B_causal_confirmed_only':sub, # no independent performance-limit measurements
            'B_exposure_sensitivity':sub[~sub.definitely_battery_exposed]}
    for group,x in groups.items():
        stat_rows.append(dict(metric=m,condition=group,eligible_rows=len(x),missing=int(x.value_s.isna().sum()),**stats(x.value_s)))
st=pd.DataFrame(stat_rows);csvout('timing_statistics.csv',st)
csvout('experiment_timing_statistics.csv',[dict(condition=group,**stats(x.experiment_total_time_s)) for group,x in
       [('A_all',exps),('AC',exps[exps.power_state=='AC']),('BATTERY',exps[exps.power_state=='BATTERY']),
        ('TRANSITION_UNCERTAIN',exps[exps.power_state=='TRANSITION_UNCERTAIN']),('UNKNOWN_PRE',exps[exps.power_state=='UNKNOWN_PRE']),
        ('B_causal_confirmed_only',exps),('B_exposure_sensitivity',exps[~exps.definitely_battery_exposed])]])

outliers=[]; thresholds=[]
for m in METRICS:
    sub=intervals[intervals.metric==m].copy();vals=sub.value_s.dropna().to_numpy()
    q1,q3=np.percentile(vals,[25,75],method='linear'); fence=q3+1.5*(q3-q1)
    thresholds.append(dict(metric=m,q1=q1,q3=q3,iqr=q3-q1,upper_fence=fence,rule='value > Q3 + 1.5*IQR; descriptive flag only'))
    sub['rank_desc']=sub.value_s.rank(method='min',ascending=False)
    sub['upper_fence_s']=fence;sub['high_time_flag']=sub.value_s>fence
    outliers.extend(sub[(sub.high_time_flag)|(sub.rank_desc<=5)].to_dict('records'))
csvout('high_time_attempts.csv',outliers);csvout('high_time_thresholds.csv',thresholds)
candidates=intervals[intervals.definitely_battery_exposed|intervals.transition_window_overlap].copy()
candidates['exclude_from_primary']=False
candidates['exclude_from_B_causal_confirmed']=False
candidates['exclude_from_B_exposure_sensitivity']=candidates.definitely_battery_exposed
candidates['reason']=np.where(candidates.definitely_battery_exposed,
    'Independent UPower battery exposure; performance throttling causality unconfirmed; sensitivity only',
    'Recovery time uncertainty overlaps interval; no exclusion without confirmed battery exposure')
csvout('exclusion_candidates.csv',candidates)

nonstats=[]
for state,x in [('ALL',qdf)]+[(s,qdf[qdf.power_state==s]) for s in COLORS]:
    row=dict(power_state=state,attempts=len(x),program_success=int((x.program_status=='success').sum()),
             current_threshold_detected=int(x.current_threshold_detected.sum()),
             tracking_completed=int((x.tracking_status=='TRACKING').sum()),
             valid_reference_measurement=int(x.reference_measurement_valid.sum()))
    for m in ['commanded_delta_y_mm','actual_delta_y_mm','correction_deviation_mm','width_error_mm',
              'target_inliers','initial_matches','post_stop_frame_delay_s','sam3_inference_seconds','ocr_inference_seconds']:
        for k,v in stats(x[m]).items():row[m+'_'+k]=v
    nonstats.append(row)
csvout('non_timing_state_comparison.csv',nonstats)

# Same-title descriptive check. Recognition condition assigned at its own interval.
same=[]
for title in ['英語論文のミス100','人工知能概論']:
    for m in METRICS:
        sub=intervals[(intervals.book_title==title)&(intervals.metric==m)]
        for state in sub.power_state.unique():
            z=sub[sub.power_state==state];same.append(dict(book_title=title,metric=m,power_state=state,trial_attempts=';'.join(z.trial_id+'-A'+z.attempt_id.astype(str)),**stats(z.value_s)))
csvout('same_book_timing_comparison.csv',same)

events=[]; journal=[json.loads(l) for l in (EV/'journal_experiment.txt').read_text().splitlines()]
for r in journal:
    msg=str(r.get('MESSAGE',''))
    if re.search(r'power|battery|ACPI|thrott|thermal|suspend|shutdown|reboot|performance|clock.*(change|jump)',msg,re.I):
        events.append(dict(timestamp=iso(datetime.fromtimestamp(int(r['__REALTIME_TIMESTAMP'])/1e6,TZ)),
            boot_id=r.get('_BOOT_ID'),unit=r.get('_SYSTEMD_UNIT'),identifier=r.get('SYSLOG_IDENTIFIER'),message=msg))
csvout('os_power_related_events.csv',events)
clock_offsets=[(int(r['__REALTIME_TIMESTAMP'])-int(r['__MONOTONIC_TIMESTAMP']))/1e6 for r in journal]

# Six-panel export: all individual attempts retained; retries offset horizontally.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
for kind in ['experiment_order','chronological','recovery_zoom']:
    fig,axs=plt.subplots(6,1,figsize=(12,14),sharex=True,layout='constrained')
    for ax,m,label in zip(axs,METRICS,LABELS):
        z=intervals[intervals.metric==m].copy()
        z['plot_time']=[dt(s) for s in z.interval_start_bound]
        z['x']=[int(a)+0.17*(int(b)-1) for a,b in zip(z.trial_id,z.attempt_id)] if kind=='experiment_order' else z.plot_time
        factor=1000 if m=='correction_calculation_time_s' else 1
        if kind=='experiment_order':
            ax.plot(z.x,z.value_s*factor,color='#bbbbbb',lw=.65,zorder=1)
        else:
            # Do not visually interpolate across the documented pause after experiment 044.
            segments=z.plot_time.diff().dt.total_seconds().gt(300).cumsum()
            for _,segment in z.groupby(segments):
                ax.plot(segment.x,segment.value_s*factor,color='#bbbbbb',lw=.65,zorder=1)
        for state,color in COLORS.items():
            u=z[z.power_state==state]
            if len(u):ax.scatter(u.x,u.value_s*factor,s=21,c=color,label=state,zorder=3)
        if kind!='experiment_order':
            ax.axvspan(BAT_START,BAT_END,color=COLORS['BATTERY'],alpha=.12)
            ax.axvspan(BAT_END,AC_START,color=COLORS['TRANSITION_UNCERTAIN'],alpha=.18)
            ax.axvspan(AC_START,AC_END,color=COLORS['AC'],alpha=.045)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=TZ))
            if kind=='recovery_zoom': ax.set_xlim(dt('2026-12-17T22:44:30+09:00'),dt('2026-12-17T22:54:30+09:00'))
        else:ax.set_xlim(0,101);ax.set_xticks(range(0,101,5))
        if m in ['recognition_time_s','retrieval_total_time_s']:
            for _,a in z[z.trial_id.isin(['045','046','047'])].iterrows():
                ax.annotate(a.trial_id+'-A'+str(a.attempt_id),(a.x,a.value_s*factor),xytext=(4,5),textcoords='offset points',fontsize=8)
        ax.set_ylabel(label+'\n'+('ms' if factor==1000 else 's'));ax.grid(alpha=.2)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,fontsize=9)
    axs[-1].set_xlabel('Experiment number (retries offset +0.17)' if kind=='experiment_order' else '17 Dec 2026, Japan Standard Time (UTC+09:00)')
    for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/f'timing_{kind}.{ext}',dpi=190)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(12,3.8),layout='constrained')
c=[r for r in today if r['evidence_file'].startswith('history-charge')]
ax.plot([r['time'] for r in c],[r['value'] for r in c],'.-',color='#333333')
ax.axvspan(BAT_START,BAT_END,color=COLORS['BATTERY'],alpha=.15,label='Recorded discharging episode')
ax.axvspan(BAT_END,AC_START,color=COLORS['TRANSITION_UNCERTAIN'],alpha=.25,label='Recovery time uncertain')
ax.axvline(BAT_START,ls='--',color=COLORS['BATTERY']);ax.axvline(AC_START,ls='--',color=COLORS['AC'])
ax.set(ylabel='Battery charge (%)',xlabel='17 Dec 2026, JST',title='Independent UPower charge history (no processing-time inference)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=TZ));ax.legend();ax.grid(alpha=.2)
for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/f'power_history.{ext}',dpi=190)
plt.close(fig)

validation=dict(experiments=len(results),attempts=len(attempts),books=results.book_id.nunique(),
    success=int(results.manual_success.sum()),failure=int((results.manual_success==0).sum()),
    retries=int(results.retry_count.sum()),first_attempt_success=int(((results.attempt_count==1)&(results.manual_success==1)).sum()),
    retry_experiments=int((results.retry_count>0).sum()),csv_journal_disagreements=issues,
    battery_first_sample=iso(BAT_START),battery_last_sample=iso(BAT_END),charging_first_sample=iso(AC_START),
    prior_external_power_sample=iso(PRIOR_AC),
    attempt_power_counts=dict(Counter(qdf.power_state)),
    definite_actual_transition_crossing_intervals=int((intervals.actual_switch_crossing=='confirmed').sum()),
    recorded_boot_ids=sorted(set(r.get('_BOOT_ID','') for r in journal)),
    journal_realtime_minus_monotonic_range_s=max(clock_offsets)-min(clock_offsets),
    ddof=0,percentile_method='numpy linear',primary_exclusions=0)
(OUT/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2,default=int)+'\n')
print(json.dumps(validation,ensure_ascii=False,indent=2,default=int))
print(st[st.condition.isin(['A_all','AC','BATTERY','B_exposure_sensitivity'])].to_string(index=False))
