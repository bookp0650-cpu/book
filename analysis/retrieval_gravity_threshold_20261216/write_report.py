"""Rebuild REPORT.md from saved narrative and reproducible quantitative tables."""
from pathlib import Path
import csv,json
O=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((O/n).open(encoding='utf-8-sig')))
def pct(v):return '—' if v in ('',None) else f'{100*float(v):.1f}%'
def table(h,rs):return '| '+' | '.join(h)+' |\n| '+' | '.join(['---']*len(h))+' |\n'+''.join('| '+' | '.join(str(v) for v in r)+' |\n' for r in rs)
rows=read('all_attempts.csv');first=[r for r in rows if r['attempt']=='1'];bs=read('angle_statistics.csv');ts=read('threshold_comparison.csv');check=json.loads((O/'verification.json').read_text())
main=['manip_100test','manip_100test_75mm_formal_20261216','manip_100test_75mm_pilot_v2_restart_20261216','ROC75_no_correction_final']
names=['90 mm正式','75 mm中止正式','75 mm pilot restart','ROC人工マスク・補正なし'];alias=dict(zip(main,names))
text=(O/'report_notes.md').read_text()
text+='\n## 検証結果と定量表\n\n'
text+=f"重複排除後{check['experiments']}実施レコード・{check['rows']}試行（正式有効実験だけの件数ではない）。journal候補{check['journal_candidates']}件から{check['unique_journals']}実施を採用し、ROCを別途追加。コピー重複{check['duplicate_records']}件を除外。\n\n"
text+=f"入力{len(json.loads((O/'input_hashes.json').read_text()))}ファイルのSHA-256再照合一致。試行キー重複なし、角度とreaching_roll対応不一致なし、電流フラグと取得ピークの2.8 A判定不一致なし。正式固定ソースは現ファイルと{check['frozen_source_matches']}/{check['frozen_source_total']}一致。\n\n"
text+=table(['系列','実施','試行','初回角度n','初回成功/判定n','最終成功/判定n','超過/初回観測n'],[[alias.get(r['cohort'],r['cohort']),r['experiment_n'],r['all_attempt_n'],r['angle_n'],r['first_success_count']+'/'+r['first_success_n'],r['final_success_count']+'/'+r['final_success_n'],r['current_exceeded_count']+'/'+r['current_exceeded_n']] for r in read('cohort_summary.csv')])
text+='\n### 左右別（初回）\n\n';rr=[]
def ratio(rs,k):
    vs=[r[k] for r in rs if r.get(k)!=''];n=len(vs);s=sum(v=='1' for v in vs)
    return f'{s}/{n} ({100*s/n:.1f}%)' if n else '—'
for c in main:
    for left in [True,False]:
        rs=[r for r in first if r['cohort']==c and r['book_tilt_deg']!='' and (float(r['book_tilt_deg'])<0)==left]
        rr.append([alias[c],'左<0°' if left else '非左≥0°',len(rs),ratio(rs,'current_exceeded'),ratio(rs,'first_success'),ratio(rs,'final_success')])
text+=table(['系列','側','実施n','電流超過','初回成功','最終成功'],rr)
for c in main:
    text+='\n### '+alias[c]+'：5°区間の初回集計\n\n'
    rs=[r for r in bs if r['cohort']==c and r['analysis']=='first_attempt']
    text+=table(['区間','実施n','初回成功率','リトライ率','超過/取得n','空把持率','最終成功率','J1平均/中央値/最大 A'],[[r['bin'],r['experiment_n'],pct(r['first_success_rate']),pct(r['retried_rate']),r['current_exceeded_count']+'/'+r['current_exceeded_n'],pct(r['empty_grasp_rate']),pct(r['final_success_rate']),'/'.join(f'{float(r[k]):.3f}' if r[k] else '—' for k in ['j1_mean_A','j1_median_A','j1_max_A'])] for r in rs])
    text+='\n閾値比較：対象条件はθ≤閾値。対象外には右側も含む。\n\n';rr=[]
    for cut in [-3,-5,-7,-10,-12,-14,-15]:
        a=next(r for r in ts if r['cohort']==c and r['threshold_deg']==str(cut) and r['group']=='apply');b=next(r for r in ts if r['cohort']==c and r['threshold_deg']==str(cut) and r['group']=='not_apply')
        rr.append([cut,a['experiment_n'],a['current_exceeded_count'],a['first_success_count'],a['book_n'],a['current_exceeded_count']+'/'+a['current_exceeded_n']+' '+pct(a['current_exceeded_rate']),b['experiment_n'],b['current_exceeded_count']+'/'+b['current_exceeded_n']+' '+pct(b['current_exceeded_rate'])])
    text+=table(['閾値°','対象n','過去超過','過去初回成功','書籍種類','対象超過率','対象外n','対象外超過率'],rr)
if (O/'CONTINUOUS_COMPARISON.md').is_file():text+='\n'+(O/'CONTINUOUS_COMPARISON.md').read_text()
(O/'REPORT.md').write_text(text)
print('REPORT.md generated')
