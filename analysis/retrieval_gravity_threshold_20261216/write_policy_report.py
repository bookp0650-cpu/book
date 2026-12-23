from pathlib import Path
import csv
O=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((O/n).open(encoding='utf-8-sig')))
def table(h,rs):return '| '+' | '.join(h)+' |\n| '+' | '.join(['---']*len(h))+' |\n'+''.join('| '+' | '.join(str(v) for v in r)+' |\n' for r in rs)
def f(v):return '—' if v in ('',None) else f'{float(v):.3f}'
summary=read('policy_summary.csv');focus=read('formal_011_015_policy_comparison.csv');sensitivity=read('policy_worst_case_sensitivity.csv')
text=(O/'continuous_notes.md').read_text()+'\n### A～G：初回試行の変更件数と指令減少量\n\n'
text+='成功例の平均/最大は「変更対象になった初回成功例」だけを分母とする。変更なしを含む全成功例平均もpolicy_summary.csvのpast_success_allへ保存。mmはモデル指令換算で物理予測ではない。\n\n'
for c,label in [('manip_100test','90 mm正式'),('manip_100test_75mm_formal_20261216','75 mm中止正式'),('manip_100test_75mm_pilot_v2_restart_20261216','75 mm pilot restart'),('ROC75_no_correction_final','ROC人工マスク・補正なし')]:
    text+='#### '+label+'\n\n';rs=[r for r in summary if r['cohort']==c and r['analysis']=='first_attempt']
    text+=table(['方式','指令変更n','うち初回成功n','うち電流超過n','変更成功例の減算平均/最大 counts','同モデル平均/最大 mm','超過例の減算平均/最大 counts'],[[r['policy'],r['changed_experiments'],r['changed_past_first_success_experiments'],r['changed_past_current_exceeded_experiments'],f(r['past_success_changed_removed_counts_mean'])+'/'+f(r['past_success_changed_removed_counts_max']),f(r['past_success_changed_model_mm_mean'])+'/'+f(r['past_success_changed_model_mm_max']),f(r['past_current_changed_removed_counts_mean'])+'/'+f(r['past_current_changed_removed_counts_max'])] for r in rs])+'\n'
text+='### 全角度範囲での指令感度（counts）\n\n'
text+='名目値からの最大偏差と、誤差区間の両端を比較した幅は別量。表は−25～5°を0.005°刻みで計算。各実試行の±誤差はpolicy_angle_error_sensitivity.csv。\n\n'
text+=table(['方式','角度誤差','名目から最大偏差','誤差区間両端の最大幅'],[[r['policy'],'±'+r['angle_error_pm_deg']+'°',r['worst_deviation_counts'],r['worst_full_interval_span_counts']] for r in sensitivity])
text+='\n### 正式011～015：各方式の仮想目標モータ位置\n\n'
text+='記録された開口前位置と当時の設定を使用。Aは実送信目標と一致。各セルはtarget counts。完了位置や実開口幅の予測ではない。\n\n'
keys=sorted(set((r['trial_id'],r['attempt']) for r in focus));rr=[]
for tid,a in keys:
    rs={r['policy']:r for r in focus if r['trial_id']==tid and r['attempt']==a};base=rs['A']
    rr.append([tid+'-A'+a,f(base['theta_deg']),base['opening_pre_counts']]+[rs[p]['new_target_counts'] for p in 'ABCDEFG'])
text+=table(['試行','theta °','開始位置']+list('ABCDEFG'),rr)
text+='\n015の実効バックラッシ補正量（counts）：\n\n';rr=[]
for tid,a in keys:
    if tid!='015':continue
    rs={r['policy']:r for r in focus if r['trial_id']==tid and r['attempt']==a};rr.append([tid+'-A'+a]+[rs[p]['effective_backlash_counts'] for p in 'ABCDEFG'])
text+=table(['試行']+list('ABCDEFG'),rr)
text+='\n### 主要系列の初回電流超過ケースごとの減算量\n\n'
allrows=read('policy_all_attempts.csv');rr=[]
for c in ['manip_100test','manip_100test_75mm_formal_20261216','manip_100test_75mm_pilot_v2_restart_20261216']:
    ids=sorted(set(r['trial_id'] for r in allrows if r['cohort']==c and r['attempt']=='1' and r['current_exceeded']=='1.0'))
    for tid in ids:
        rs={r['policy']:r for r in allrows if r['cohort']==c and r['trial_id']==tid and r['attempt']=='1'}
        rr.append([c.replace('manip_100test','M'),tid,f(rs['A']['theta_deg'])]+[rs[p]['backlash_removed_counts'] for p in 'ABCDEFG'])
text+=table(['系列','番号','theta °']+list('ABCDEFG'),rr)
(O/'CONTINUOUS_COMPARISON.md').write_text(text)
print('CONTINUOUS_COMPARISON.md generated')
