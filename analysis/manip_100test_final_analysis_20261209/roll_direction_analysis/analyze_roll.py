#!/usr/bin/env python3
"""Read saved records only; no experiment modules, hardware, capture or inference.
Outputs are restricted to this new subdirectory. Original analysis is immutable.
"""
from pathlib import Path
import csv, json, math, hashlib, fcntl, os, sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/manip100_roll_matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
PREV=OUT.parent
ROOT=OUT.parents[2]
DATA=ROOT/'captures/thesis/manip_100test'
def load(p): return json.loads(Path(p).read_text())
def readcsv(p): return list(csv.DictReader(Path(p).open()))
def number(v): return None if v is None or v=='' else float(v)
def dump(name,v): (OUT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(name,rows):
    rows=list(rows); keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def values(rr,k): return [r[k] for r in rr if r.get(k) is not None]
def stats(v):
    a=np.array(v,dtype=float)
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,median=float(np.median(a)) if len(a) else None,
      minimum=float(a.min()) if len(a) else None,maximum=float(a.max()) if len(a) else None,population_sd=float(a.std(ddof=0)) if len(a) else None)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return dict(size=p.stat().st_size,sha256=h.hexdigest())
def fmt(x):return '未計測' if x is None else f'{x:.3f}' if isinstance(x,float) else str(x)
def table(head,rows):return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+['|'+'|'.join(fmt(x).replace('|','／') for x in row)+'|' for row in rows])+'\n'
def counts(rr):
    valid=[r for r in rr if r['roll'] is not None]
    return dict(n=len(valid),success=sum(r['success']==1 for r in valid),failure=sum(r['success']==0 for r in valid),current_detected=sum(r['current']==1 for r in valid),
      success_rate_pct=100*sum(r['success']==1 for r in valid)/len(valid) if valid else None,
      current_rate_pct=100*sum(r['current']==1 for r in valid)/len(valid) if valid else None,
      distinct_experiments=len({r['trial_id'] for r in valid}),experiment_ids=sorted({r['trial_id'] for r in valid}))
def savefig(name):
    plt.tight_layout()
    for ext in ['png','pdf','svg']:plt.savefig(OUT/'figures'/f'{name}.{ext}',dpi=190,bbox_inches='tight')
    plt.close()

def main():
    lock=(DATA/'.experiment.lock').open('rb');fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    previous_manifest=load(PREV/'input_manifest.json')
    protected=[ROOT/p for p in previous_manifest]
    protected += [p for p in PREV.rglob('*') if p.is_file() and OUT not in p.parents]
    sources=['xarm7/control/xarm7.py','captures/thesis/manip_100test/script/retrieval_100test_worker.py',
      'captures/thesis/manip_100test/script/experiment_arm.py','captures/thesis/manip_100test/script/experiment_tracking.py',
      'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',
      'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',
      'detection/pro_handbook/sam_py_demo/modules/pca_vector.py','Dynamixel_win_pro_hand_book/HandBook_Retrieval.py',
      'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml']
    protected += [ROOT/p for p in sources]
    protected=sorted(set(protected))
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    assert all(before[p]==v for p,v in previous_manifest.items()),'Original inputs changed since preceding analysis'
    if (OUT/'input_manifest.json').exists():assert before==load(OUT/'input_manifest.json'),'Inputs changed since roll analysis'
    dump('input_manifest.json',before);print('Input snapshot verified',len(before),flush=True)
    originals=readcsv(PREV/'attempt_details.csv');ee=readcsv(DATA/'results.csv')
    aa=[];physical=[]
    for a in originals:
        tid=a['trial_id'];n=int(a['attempt_id']);j=load(a['journal_path']);d=j['attempts'][n-1]['details'];row=j['attempts'][n-1]['row']
        roll=d.get('tcp_reaching_target',{}).get('adjusted_roll_deg')
        assert roll==number(a['adjusted_roll_deg'])
        ins=d.get('insert_diagnostics',{});samples=ins.get('joint_samples',[])
        maximum=max([abs(z['currents_A'][0]) for z in samples],default=None)
        assert maximum==number(a['max_abs_j1_A'])
        r=dict(trial_id=tid,attempt_id=n,book_id=a['book_id'],book_index=int(a['book_index']),book_title=a['book_title'],
          roll=roll,abs_roll=abs(roll) if roll is not None else None,success=int(a['attempt_success']),
          experiment_success=int(a['experiment_success']),current=number(a['current_threshold_detected']),
          max_abs_j1_A=maximum,width_error_mm=number(a['width_error_mm']),abs_width_error_mm=number(a['abs_width_error_mm']),
          estimated_width_mm=number(a['estimated_book_width_mm']),master_width_mm=number(a['master_width_mm']),
          opening_argument_mm=number(a['commanded_gripper_opening_mm']),y_command_mm=number(a['commanded_delta_y_mm']),
          y_actual_mm=number(a['actual_delta_y_mm']),correction_status=a['correction_status'],raw_roll_deg=number(a['estimated_book_roll_deg']),
          retry_kind=a['retry_kind'] or None,is_final=a['is_final']=='True',capture_path=a['capture_path'],journal_path=a['journal_path'],
          outcome_basis=a['outcome_basis'],source_attempt_csv=str(PREV/'attempt_details.csv'))
        if roll is not None:
            assert math.isclose(roll,-(r['raw_roll_deg']-90) if r['raw_roll_deg']>90 else -(r['raw_roll_deg']+90) if r['raw_roll_deg']<-90 else 0,abs_tol=1e-10)
            saved=load(Path(a['capture_path'])/'adjusted_roll.json');assert math.isclose(saved['adjusted_roll_deg'],roll,abs_tol=1e-10)
            rec=load(Path(a['capture_path'])/'sam3_refined_sam2_width_result.json')
            ax=rec['width_info']['mask_pca_axis_uv'];image_tilt=math.degrees(math.atan2(ax[0]*np.sign(ax[1]),abs(ax[1])))
            r['stored_image_axis_tilt_deg']=image_tilt # Uses saved axis only, no image PCA/inference.
            r['image_direction']='upper_end_left' if image_tilt>0 else 'upper_end_right' if image_tilt<0 else 'vertical'
            r['image_axis_sign_matches_roll']=roll*image_tilt>0 or roll==image_tilt==0
            rd=d['tcp_reaching_diagnostics'];off=rd['approach_offsets_mm'];target=d['tcp_reaching_target']['xyz_mm'];rad=math.radians(roll)
            yterm=(4.1523*rad+0.3206)/math.cos(rad)
            r.update(target_x_mm=target[0],target_y_mm=target[1],target_z_mm=target[2],
              empirical_roll_y_offset_mm=off['right_roll_y_component'],empirical_total_y_offset_mm=off['right_translation_y_plus_roll'],
              empirical_x_offset_mm=off['right_translation_x'],initial_reach_pose=rd['approach_pose_before_motion'],
              commanded_tcp_pose=rd['commanded_tcp_pose'],actual_tcp_pose=rd['actual_tcp_pose_after_motion'],
              reach_error_mm=rd['command_minus_actual']['position_norm_mm'],side=d['tcp_reaching_target']['side'])
            assert math.isclose(yterm,off['right_roll_y_component'],abs_tol=1e-9)
            assert math.isclose(rd['commanded_tcp_pose'][3]-rd['approach_pose_before_motion'][3],rad,abs_tol=1e-9)
            assert math.isclose(r['estimated_width_mm'],rec['pred_book_width_mm'],abs_tol=1e-9)
            assert r['opening_argument_mm']==r['estimated_width_mm']
            assert r['side']=='right'
            physical.append({k:r.get(k) for k in ['trial_id','attempt_id','roll','raw_roll_deg','stored_image_axis_tilt_deg','image_direction','image_axis_sign_matches_roll','target_x_mm','target_y_mm','target_z_mm','empirical_roll_y_offset_mm','empirical_total_y_offset_mm','empirical_x_offset_mm','opening_argument_mm','initial_reach_pose','commanded_tcp_pose','actual_tcp_pose','reach_error_mm','side','capture_path']})
        aa.append(r)
    assert len(aa)==111 and len(physical)==110
    axis_mismatches=[p for p in physical if not p['image_axis_sign_matches_roll']]
    csvout('near_vertical_axis_sign_disagreements.csv',axis_mismatches)
    assert sum(r['success'] for r in aa)==97 and sum(r['current']==1 for r in aa)==13
    groups={e['trial_id']:[a for a in aa if a['trial_id']==e['trial_id']] for e in ee}
    experiments=[];views={'attempts':aa,'experiments_first_attempt_roll':[],'experiments_first_available_roll':[],'experiments_final_roll':[]}
    for e in ee:
        rr=groups[e['trial_id']];initial=rr[0];firstvalid=next((r for r in rr if r['roll'] is not None),None);final=rr[-1]
        ex=dict(trial_id=e['trial_id'],book_id=e['book_id'],book_title=e['book_title'],attempts=len(rr),retries=len(rr)-1,
          final_success=int(e['manual_success']),any_current=int(any(r['current']==1 for r in rr)),current_event_count=sum(r['current']==1 for r in rr),
          max_abs_j1_A=max(values(rr,'max_abs_j1_A'),default=None),initial_roll=initial['roll'],first_available_roll=firstvalid['roll'] if firstvalid else None,
          first_available_attempt=firstvalid['attempt_id'] if firstvalid else None,final_roll=final['roll'],all_rolls=[r['roll'] for r in rr],posthoc_association=e['trial_id']=='098')
        experiments.append(ex)
        for label,selected in [('experiments_first_attempt_roll',initial),('experiments_first_available_roll',firstvalid),('experiments_final_roll',final)]:
            if selected:
                v=dict(selected);v.update(success=ex['final_success'],current=ex['any_current'],max_abs_j1_A=ex['max_abs_j1_A'],selected_attempt=selected['attempt_id'],analysis_unit='experiment',current_definition='any attempt in experiment',initial_attempt_success=initial['success'])
                views[label].append(v)
    csvout('attempt_roll_details.csv',aa);csvout('experiment_roll_details.csv',experiments);csvout('physical_mapping_checks.csv',physical)
    distributions=[];signs=[];bins=[];covariates=[]
    for view,rr in views.items():
        for group,pred in [('all',lambda r:True),('success',lambda r:r['success']==1),('failure',lambda r:r['success']==0),('current_detected',lambda r:r['current']==1),('no_current',lambda r:r['current']==0)]:
            chosen=[r for r in rr if pred(r)]
            for field in ['roll','abs_roll']:distributions.append(dict(view=view,group=group,metric=field,unit='deg',**stats(values(chosen,field))))
        for sign,pred in [('negative',lambda x:x<0),('zero',lambda x:x==0),('positive',lambda x:x>0)]:
            selected=[r for r in rr if r['roll'] is not None and pred(r['roll'])]
            signs.append(dict(view=view,sign=sign,**counts(selected)))
        for lo in range(-25,20,5):
            selected=[r for r in rr if r['roll'] is not None and lo<=r['roll']<lo+5]
            bins.append(dict(view=view,lower_deg=lo,upper_deg=lo+5,interval=f'[{lo:+d},{lo+5:+d})',**counts(selected)))
        for group,pred in [('positive',lambda r:r['roll']>0),('negative',lambda r:r['roll']<0),('positive_10_to_20',lambda r:10<=r['roll']<20),('negative_20_to_10',lambda r:-20<=r['roll']<-10)]:
            for outcome in [0,1]:
                chosen=[r for r in rr if r['roll'] is not None and pred(r) and r['success']==outcome]
                for field in ['max_abs_j1_A','width_error_mm','abs_width_error_mm','y_command_mm','y_actual_mm','empirical_roll_y_offset_mm','target_y_mm']:
                    covariates.append(dict(view=view,group=group,outcome=outcome,metric=field,**stats(values(chosen,field))))
    csvout('roll_distribution_statistics.csv',distributions);csvout('roll_sign_summary.csv',signs);csvout('roll_5deg_bins.csv',bins);csvout('roll_covariates.csv',covariates)
    compare=[r for r in aa if r['book_index'] in [11,14,18]];csvout('same_book_roll_comparison.csv',compare)
    positive_success=[r for r in aa if r['roll'] is not None and 10<=r['roll']<20 and r['success']==1]
    csvout('positive_10_20_success_examples.csv',positive_success)
    bookstrata=[]
    for b in sorted({r['book_index'] for r in aa}):
        for view in ['attempts','experiments_first_attempt_roll']:
            for sign in [-1,1]:bookstrata.append(dict(book_index=b,view=view,sign='positive' if sign>0 else 'negative',**counts([r for r in views[view] if r['book_index']==b and r['roll'] is not None and r['roll']*sign>0])))
    csvout('book_sign_strata.csv',bookstrata)
    perexpbins=[]
    for lo in range(-25,20,5):
        for ex in experiments:
            rr=[r for r in groups[ex['trial_id']] if r['roll'] is not None and lo<=r['roll']<lo+5]
            if rr:perexpbins.append(dict(trial_id=ex['trial_id'],lower_deg=lo,upper_deg=lo+5,attempts_in_bin=len(rr),any_current_in_bin=int(any(r['current']==1 for r in rr)),final_success=ex['final_success']))
    csvout('experiment_bin_exposure.csv',perexpbins)
    source_extracts=[]
    ranges={sources[0]:[(180,197),(577,590),(663,722),(842,869)],sources[1]:[(458,520),(855,875),(941,963),(1130,1150)],sources[2]:[(455,490),(525,560)],sources[4]:[(462,468)],sources[6]:[(7,39)],sources[7]:[(1334,1347),(1388,1394),(1417,1440)]}
    for name,parts in ranges.items():
        lines=(ROOT/name).read_text().splitlines()
        for start,end in parts:source_extracts.append(dict(path=name,first_line=start,last_line=end,text='\n'.join(f'{i+1}: {lines[i]}' for i in range(start-1,min(end,len(lines))))))
    dump('source_evidence.json',source_extracts)
    (OUT/'figures').mkdir(exist_ok=True)
    for field,ylabel,name in [('max_abs_j1_A','Maximum |J1 current| (A)','roll_vs_j1'),('width_error_mm','Estimated width - master width (mm)','roll_vs_width_error'),('y_command_mm','Requested Y correction (mm)','roll_vs_y_command'),('y_actual_mm','Measured TCP Y displacement (mm)','roll_vs_y_actual')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.7))
        for ax,view,title in zip(axes,['attempts','experiments_first_attempt_roll'],['Attempts (retries included)','Experiments: initial roll (one per experiment)']):
            for current,outcome,color,marker,label in [(0,1,'tab:blue','o','Success, no current event'),(1,0,'tab:red','x','Failure, current event'),(1,1,'tab:orange','^','Final success, prior current event')]:
                rr=[r for r in views[view] if r['roll'] is not None and r.get(field) is not None and r['current']==current and r['success']==outcome]
                ax.scatter([r['roll'] for r in rr],[r[field] for r in rr],c=color,marker=marker,alpha=.8,label=f'{label} (n={len(rr)})',s=36)
            if field=='max_abs_j1_A':ax.axhline(2.8,color='black',ls='--',label='Detection threshold: 2.8 A')
            else:ax.axhline(0,color='gray',lw=.7)
            ax.axvline(0,color='gray',lw=.7);ax.set_xlabel('Adjusted roll (deg)');ax.set_ylabel(ylabel);ax.set_title(title);ax.legend(fontsize=7)
        savefig(name)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,view in zip(axes,['attempts','experiments_first_attempt_roll']):
        rows=[r for r in bins if r['view']==view]; x=np.arange(len(rows));rates=[r['success_rate_pct'] if r['n'] else np.nan for r in rows]
        ax.bar(x,rates,color='tab:blue',alpha=.75)
        for i,r in enumerate(rows):ax.text(i,(r['success_rate_pct'] or 0)+2,f"{r['success']}/{r['n']}" if r['n'] else 'no data',ha='center',fontsize=8)
        ax.set_xticks(x,[r['interval'] for r in rows],rotation=45);ax.set_ylim(0,115);ax.set_ylabel('Success (%)');ax.set_xlabel('Adjusted roll bin (deg), lower inclusive / upper exclusive');ax.set_title('Attempts' if view=='attempts' else 'Experiments: initial roll, final outcome')
    savefig('roll_bin_success_rate')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,field,edges in [(axes[0],'roll',np.arange(-25,21,5)),(axes[1],'abs_roll',np.arange(0,26,5))]:
        ax.hist([values([a for a in aa if a['success']==1],field),values([a for a in aa if a['success']==0],field)],bins=edges,stacked=True,color=['tab:blue','tab:red'],label=['Successful attempt','Failed attempt'])
        ax.set_xlabel('Signed roll (deg)' if field=='roll' else 'Absolute roll (deg)');ax.set_ylabel('Attempts');ax.legend()
    savefig('roll_distributions')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,b,tid in zip(axes,[11,14,18],['053','069','090']):
        rr=[a for a in compare if a['book_index']==b];xs=list(range(len(rr)))
        for i,r in zip(xs,rr):ax.scatter(i,r['roll'],color='tab:red' if r['current']==1 else 'tab:blue',marker='x' if not r['success'] else 'o',s=48)
        ax.set_xticks(xs,[f"{r['trial_id']}/{r['attempt_id']}" for r in rr],rotation=60);ax.axhline(0,color='gray',lw=.7);ax.set_ylim(-27,21);ax.set_title(f'Book {b}: failed experiment {tid}');ax.set_ylabel('Adjusted roll (deg)');ax.set_xlabel('Experiment / attempt; red x = current event')
    savefig('same_book_roll_comparison')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    theta=np.linspace(-25,20,300);rad=np.radians(theta)
    axes[0].plot(theta,(4.1523*rad+.3206)/np.cos(rad));axes[0].axhline(0,color='gray',lw=.7);axes[0].set_xlabel('Adjusted roll (deg)');axes[0].set_ylabel('Empirical Y offset term (mm)');axes[0].set_title('Current code formula; matches 110 saved records')
    for sign,slope in [('positive',1),('negative',-1)]:
        center=0 if sign=='positive' else 2
        axes[1].plot([center-slope*.35,center+slope*.35],[1,0],lw=12,alpha=.6,label=f'{sign}: upper end '+('left' if slope>0 else 'right'))
    axes[1].set_xlim(-1,3);axes[1].set_ylim(-.2,1.2);axes[1].set_xlabel('Original RGB image: right');axes[1].set_ylabel('Image upper side');axes[1].set_title('Image-view convention, not a claw contact model');axes[1].legend(fontsize=8)
    savefig('sign_convention_and_empirical_offset')
    image_refs=[]
    fig,axes=plt.subplots(4,2,figsize=(12,14))
    for ax,tid in zip(axes.flat,['055','053','070','069','089','090','078','099']):
        r=next(r for r in aa if r['trial_id']==tid and r['attempt_id']==1);p=Path(r['capture_path'])/'selected_mask_refined_overlay.png'
        ax.imshow(plt.imread(p));ax.axis('off');ax.set_title(f"{tid}/1: roll {r['roll']:+.2f} deg, |J1|max {r['max_abs_j1_A']:.3f} A\n{'Success' if r['success'] else 'Current event / failed'}")
        image_refs.append(dict(trial_id=tid,attempt_id=1,path=str(p),meaning='saved initial recognition overlay; original orientation'))
    savefig('saved_image_comparison');dump('image_sources.json',image_refs)
    summary=dict(attempts=111,valid_roll_attempts=110,missing_roll=[dict(trial_id=r['trial_id'],attempt_id=r['attempt_id'],reason='recognition_failed:no_valid_slices') for r in aa if r['roll'] is None],
      experiments=100,first_attempt_roll_experiments=99,image_axis_sign_match_count=sum(p['image_axis_sign_matches_roll'] for p in physical),image_axis_sign_disagreements=axis_mismatches,empirical_offset_checks=110,
      sign_summaries=signs,bin_summaries=bins,positive_10_20_success_ids=[r['trial_id'] for r in positive_success],
      negative_beyond_20_success_ids=[r['trial_id'] for r in aa if r['roll'] is not None and r['roll']<-20 and r['success']==1],
      unit_definitions={'attempts':'attempt outcome; current event during same attempt','experiments_first_attempt_roll':'first attempt roll; final manual outcome; current event in any attempt; 098 excluded for missing first roll','experiments_first_available_roll':'first nonmissing roll; includes 098 attempt 2 after posthoc association; sensitivity only','experiments_final_roll':'final roll; final manual outcome; any current event in experiment; outcome-conditioned sensitivity'},
      bin_rule='[lower,upper), 5 degrees; exact zero separately in sign summary',std_ddof=0)
    dump('summary.json',summary)
    write_report(summary,aa,experiments,signs,bins,distributions,positive_success,compare)
    after={str(p.relative_to(ROOT)):digest(p) for p in protected};assert before==after,'Protected originals changed'
    dump('verification.json',dict(all_protected_files_unchanged=True,file_count=len(before),bytes=sum(v['size'] for v in before.values()),previous_analysis_unchanged=True,previous_original_manifest_matches=True,
      roll_csv_journal_adjusted_json_match=True,current_max_from_samples_matches=True,roll_image_axis_sign_matches=sum(p['image_axis_sign_matches_roll'] for p in physical),current_source_roll_offsets_match_saved=110,no_hardware_or_inference_imports=True,
      runtime=dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__),script_sha256=digest(Path(__file__))['sha256']))
    fcntl.flock(lock,fcntl.LOCK_UN);lock.close();print('Analysis and original-integrity verification complete',flush=True)

def write_report(s,aa,ex,signs,bins,dist,positive,compare):
    text='# 書籍の傾き方向とJ1電流閾値検知の追加解析\n\n'
    text+='正roll側に異常電流検知が集中する関連は確認できる．ただし，正側の12検知は053・069・090の3実験の反復であり，12個の独立した失敗実験ではない．正方向+10～+20°の成功例も4実験存在するため，傾き方向だけを直接原因または決定的な失敗条件とは断定できない．\n\n'
    text+=table(['集計単位','roll符号','有効n','成功','失敗','成功率 %','電流検知数','電流検知率 %'],[[r['view'],r['sign'],r['n'],r['success'],r['failure'],r['success_rate_pct'],r['current_detected'],r['current_rate_pct']] for r in signs if r['sign']!='zero'])
    text+='''\n## 母集団と集計単位\n\n正式111試行のうちadjusted rollは110試行で得られた．欠損は098/1の認識失敗であり，0°や成功試行へ置き換えない．有効110試行は成功97，異常電流で中止13である．符号付き範囲は−23.575～+17.148°で，0°の試行はない．傾きの真値は測っておらず，保存された推定値の分析である．\n\n試行単位の成否は最終試行の操作者判定と途中試行の明示的な中止記録を使用する．実験単位の主解析は「初回試行のroll」で各実験を一度だけ分類し，成否は最終手動判定，電流検知は実験内のいずれかの試行での検知とした．この主解析は初回rollが欠損する098を除く99実験である．「初めて得られたroll」（098/2を含む100実験）と「最終試行のroll」（100実験）は感度確認として別表にした．最終rollは再試行後の値であり，最終成否に依存した選択を含むため主説明変数にしない．\n\n正rollは試行単位で成功22/34＝64.71%，電流検知12/34＝35.29%である．負rollは成功75/76＝98.68%，電流検知1/76＝1.32%である．初回rollによる実験単位では正25実験中22成功・3失敗（88.00%），負74実験は全て最終成功（100%）だが，052で1回の電流検知があった．正側の電流検知率は3/25＝12.00%，負側は1/74＝1.35%となる．主解析の初回試行だけの成功率は正22/25，負73/74であり，最終成功率とは別である．\n\n追加リトライを独立標本とする有意差検定は行わない．実験単位でも20冊を5回ずつ測定した構造と配架状態の違いが残るため，無作為化された傾き方向の効果とは解釈しない．\n\n## 5°区間別の比較\n\n区間は左端を含み右端を含まない `[下限,上限)` とした．空区間の成功率は未定義であり0%として描かない．\n\n'''
    for view in ['attempts','experiments_first_attempt_roll']:
        text+=f'### {view}\n\n'+table(['roll区間 °','n','成功','失敗','電流検知','成功率 %','異なる実験数'],[[r['interval'],r['n'],r['success'],r['failure'],r['current_detected'],r['success_rate_pct'],r['distinct_experiments']] for r in bins if r['view']==view])+'\n'
    text+='''+10～+15°は試行単位で3成功／8試行，+15～+20°は1成功／8試行だった．初回rollで実験を一度だけ数えると，それぞれ3成功／5実験，1成功／2実験である．+10～+20°全体では4成功／7実験（57.14%）であり，4成功／16試行（25.00%）と区別する．053と090はリトライ中に15°境界をまたぐため，単に各区間に現れた実験数を足すと重複する．`experiment_bin_exposure.csv` はこの区間内の出現実験を示す参考表であり，分母の加算に使用しない．\n\n### 正方向+10～+20°の成功例\n\n'''
    text+=table(['実験','書籍','roll °','最大|J1| A','幅誤差 mm','Y要求 mm','Y実測 mm'],[[r['trial_id'],r['book_title'],r['roll'],r['max_abs_j1_A'],r['width_error_mm'],r['y_command_mm'],r['y_actual_mm']] for r in positive])
    text+='\n085の2.790 Aは閾値2.8 Aに近いが，保存値・検知記録では非検知であり，失敗へ分類し直さない．負方向−20°を超える傾きで成功した実験は044，055，064，070，074，100の6件だった．対象3冊のうち055は−23.575°，070は−21.712°で成功した一方，090と同じ書籍の成功例の最大絶対傾きは089の19.250°であり，この書籍に20°超の成功例があったとは記載しない．\n\n## 符号付き・絶対rollの分布\n\n'
    text+=table(['単位','群','値','n','平均 °','中央値 °','最小 °','最大 °','母SD °'],[[r[k] for k in ['view','group','metric','n','mean','median','minimum','maximum','population_sd']] for r in dist if r['view'] in ['attempts','experiments_first_attempt_roll']])
    text+='\n## 同一書籍の全成功・失敗試行\n\n'
    text+=table(['実験/試行','書籍番号','roll °','成否','電流検知','最大|J1| A','幅誤差 mm','開口引数 mm','roll依存Y補正 mm','Y実測 mm'],[[f"{r['trial_id']}/{r['attempt_id']}",r['book_index'],r['roll'],'成功' if r['success'] else '失敗',r['current'],r['max_abs_j1_A'],r['width_error_mm'],r['opening_argument_mm'],r['empirical_roll_y_offset_mm'],r['y_actual_mm']] for r in compare])
    text+='''\n最終失敗12試行は全て+14.067～+17.148°で，J1閾値検知はそれぞれ4回ずつである．これ以外の検知は052/1の−18.002°・2.885 Aで，同実験の第2試行は−17.914°で成功した．従って「正方向だけで電流検知が起こる」という命題も成立しない．\n\n幅誤差は069で第3・第4試行が−0.060／−0.078 mmまで小さくなっても検知が続き，090では過小推定から過大推定に変化しても検知が続いた．正方向の成功例には045の−0.884 mm，078の−0.959 mmと比較的大きい過小推定もある．幅誤差の大小だけでは成否を分けられず，傾き方向を併記する意味がある．ただし，失敗3実験が同じ書籍の同じ方向・配架状態の繰返しであるため，幅誤差を統計的に調整すれば傾きの因果効果が確定するデータでもない．\n\n## 符号と物理的な向き\n\n保存した元RGB画像（`after_init_rgb.png`／初期認識overlay）の画像右を+u，下を+vとする．注目する10°以上の傾きでは，この見方で正adjusted rollは背表紙の上端が下端より左，負adjusted rollは上端が下端より右にある傾きに対応する．0°近傍の推定符号には後述の不一致がある．ここでの左右は元保存画像を正面から見た左右であり，ロボット座標の±Yや操作者の立ち位置の左右と同一視しない．追跡表示には180°回転した画像もあるため，符号説明の基準にしない．\n\nソースではPCAの第1軸のx成分を負へ固定し，raw rollを `atan2(pc1_y,pc1_x)` で計算する．raw角α>90°では r=90°−α，α<−90°では r=−90°−α，それ以外では0°に変換する．正側はrawが−90°より小さい群，負側はrawが+90°より大きい群となる．\n\n新規PCA・認識は実行せず，保存済み `width_info.mask_pca_axis_uv` の向きを読み取り，画像下向き軸に揃えた `atan2(axis_u,axis_v)` の符号とadjusted rollを比較した．有効110試行中107試行で符号が一致した．ほぼ鉛直の006/1（adjusted +0.862°，画像軸−1.127°），037/1（+0.178°，−0.219°），082/1（−0.568°，+0.791°）は符号が異なった．両者は異なる推定方法なので，0°近傍の物理的な左右方向をadjusted rollだけで断定しない．元の制御角度は再分類せず使用し，この不一致は別CSVに保存した．注目する+10～+20°と失敗12試行では一致する．この画像軸角と3次元推定rollは計算法が異なり，角度の完全一致や傾き推定精度を示すものではない．元画像の代表比較も `figures/saved_image_comparison.*` に示す．\n\n## 爪の挿入・姿勢・経験補正\n\n確認された実装と保存値は以下の通りである．\n\n1. 有効110試行の棚側指定は全て `right` である．これは棚に対する動作分岐名であり，「右の爪だけを挿入する」という意味ではない．\n2. リーチング姿勢は，移動前TCPのrollにadjusted rollを加算し，pitchとyawを保持する．目標位置は認識点へX固定−15 mmと経験的XY補正を加えた位置である．保存された指令・移動前姿勢で110件のroll加算を照合した．\n3. 挿入はロボットベース座標で `+X 87 mm`，Y/Z/姿勢はそのままの相対直線移動である．`moveL_relative` は現在のベース座標TCPへ成分ごとの差を加える実装であり，ツール座標の+Xへ変換する処理ではない．rollの正負によって挿入方向を逆転させる分岐はない．87 mmは指令距離であり，電流停止時の実到達距離ではない．\n4. roll依存の経験的Y補正は `c(r)=(4.1523*r+0.3206)/cos(r)` mm（rはrad）である．保存110件の `right_roll_y_component` と一致した．+15°で約+1.457 mm，−15°で約−0.794 mmとなり，定数項があるため単純な符号反転対称ではない．これは意図された校正項であり，非対称だから誤りだと結論しない．\n5. その他の補正は `c_y=0.0056*y+0.4879` mm，`c_x=7e-5*y²+0.0691*y+18.852` mmで，認識点Yが−300～−200 mmでは追加の二次補正がある．棚内位置の違いでも指令位置が変わる．\n6. その後の視覚Y補正は符号付き画像距離を `abs(cos(r))` で割る．cosによる倍率は±rで同じで，移動の符号は画像距離と手眼変換に基づく．先の経験的roll補正と重複した同一量ではない．実測Yは移動量であり，補正後の残留ずれではない．\n7. ハンド開口関数には保存推定幅がそのまま引数として渡されることを110件で確認した．現在のハンド内部では `calib_width(w)=(w-b)/a`（設定a=0.9284，b=−8.7664）から機構式で目標ステップへ変換する．この呼出しにrollの正負は渡されない．開口引数や内部換算幅は実測爪間隔ではない．\n\n式の根拠は `xarm7/control/xarm7.py:663`（目標姿勢），`:693`（経験補正），`:577`（相対移動），`:842`（挿入），実験workerの`:855`（roll変換），`:458`（視覚補正），`:957`（開口），`:1130`（挿入呼出し）である．行番号付き抜粋とハッシュを `source_evidence.json`／`input_manifest.json` に保存した．現行ソース値を示し，実験時点の全依存ファイルが完全に同一だったことを推測で補っていない．roll姿勢・経験補正については実行時の保存診断との一致も確認した．\n\n## 隣接書籍と干渉に関する考察\n\n確認できる事実：初期画像では対象の両側に隣接書籍があり，053・069・090の正roll例と同一書籍の負roll成功例では，対象だけでなく周辺書籍の傾き・配置も異なる．同一ISBNであっても左右を反転した同じ接触条件の比較ではない．リーチング終了画像は保存されているが，電流閾値検知と同期した爪先接触画像・挿入TCP軌跡・接触力を備えた記録ではない．画像の見かけの隙間を実際の爪挿入クリアランスへ換算することはできない．\n\n可能性として，回転した爪と隣接書籍との干渉，支持される側の違い，片側接触時の書籍の逃げやすさ，推定中心と実際の爪間中心とのずれが傾き方向で変わることが考えられる．また，非対称な経験補正の残差，棚内位置に伴う腕姿勢・関節負荷の違いも候補である．一方，固定+X挿入とroll加算それ自体は，理想的に対称な爪・配架・校正を仮定すれば必ず正側を不利にするとは限らない．\n\nJ1電流は接触力そのものではなく，腕姿勢や負荷の影響も含む．どちらの爪がどの隣接書籍へ接触したか，電流上昇の何mm手前で接触したか，正側で残留位置ずれが大きかったかは確認不能である．個別の爪形状や実開口の左右非対称性も今回のログだけでは検証できない．\n\n従って論文では「本データでは，正方向の約14～17°の傾き条件に最終失敗3実験の電流検知が集中した．ただし，同じ角度域の成功例と負方向の検知例も存在し，配架・隣接接触・位置校正の影響を分離していないため，傾き方向の因果効果は未確定である」と記述できる．左右方向を同じ書籍・棚位置・周辺隙間で対にした追加実験や同期接触記録は切り分けに役立つが，今回は実施していない．\n\n## 成果物と検証\n\n- `attempt_roll_details.csv`：111試行のroll，成否，電流，幅誤差，要求／実測Y，出典．\n- `experiment_roll_details.csv`：100実験の初回・初回有効・最終roll，最終成否，電流検知の有無．\n- `roll_sign_summary.csv`／`roll_5deg_bins.csv`：4種類の母集団を区別した符号別・5°区間別集計．\n- `roll_distribution_statistics.csv`／`roll_covariates.csv`：符号付き／絶対roll，電流・幅・Yの記述統計（母SD）．\n- `same_book_roll_comparison.csv`／`positive_10_20_success_examples.csv`／`book_sign_strata.csv`：同一書籍と反例の比較．\n- `physical_mapping_checks.csv`：保存画像軸，roll変換，経験補正，姿勢の照合．\n- `figures/`：電流・幅・要求Y・実測Yとの散布図，区間別成功率，分布，同一書籍比較，校正式・符号模式図，保存画像の比較．全てPNG・PDF・SVG．2.8 A線は電流図に示す．他の縦軸には単位が異なるため電流閾値線を描かない．\n\n図の実験単位パネルは初回rollと最終成否を使用し，J1は実験内最大値，幅・Yは初回値である．幅・Yの図中の電流マークも「実験内で検知あり」を意味し，必ずしもその初回計測時の電流ではない．初回roll欠損098は除外する．有効数はrollが110，要求Yが110，実測Yが105であり，微小補正省略5件は0補完しない．\n\n既存の正式データ・前回解析・参照コードと設定は読み取りのみで扱い，既存排他ロックへ共有ロックを取得した．対象ファイルのサイズ・SHA-256を処理前後で照合し，`verification.json` に結果を保存する．新規撮影・新規認識・実機動作は行わない．再現コマンドは `python -B analysis/manip_100test_final_analysis_20261209/roll_direction_analysis/analyze_roll.py` である．\n'''
    (OUT/'REPORT.md').write_text(text)

if __name__=='__main__':main()
