"""Read saved experiment artifacts only; never import hardware or run inference.
Writes the requested report and machine-readable independent audit to --output.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np
from PIL import Image

TIMES = ['recognition_time_s', 'tracking_time_s', 'correction_calculation_time_s',
         'tracking_to_correction_time_s', 'correction_motion_time_s', 'retrieval_total_time_s']

def read_json(p): return json.loads(p.read_text())
def read_csv(p): return list(csv.DictReader(p.open(newline='', encoding='utf-8')))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def numeric(v): return None if v in (None, '') else float(v)
def norm(v): return '' if v is None else str(v)
def metrics(rows):
    def vals(k): return [float(r[k]) for r in rows if r.get(k) not in (None, '')]
    a, signed = vals('abs_actual_delta_y_mm'), vals('actual_delta_y_mm')
    return dict(row_count=len(rows), actual_correction_sample_count=len(a),
        mean_abs_actual_delta_y_mm=statistics.mean(a) if a else None,
        max_abs_actual_delta_y_mm=max(a) if a else None,
        std_abs_actual_delta_y_mm=statistics.pstdev(a) if a else None,
        std_actual_delta_y_mm=statistics.pstdev(signed) if signed else None, std_ddof=0,
        mean_times_s={k: statistics.mean(vals(k)) if vals(k) else None for k in TIMES},
        time_sample_counts={k: len(vals(k)) for k in TIMES})

def aggregate(groups):
    results=[g['result'] for g in groups if g['result'] is not None]
    attempts=[e['row'] for g in groups for e in g['attempts'] if e['phase'] in ('finished','recorded')]
    final=[g['attempts'][-1]['row'] for g in groups if g['result'] is not None]
    success=sum(r['manual_success']==1 for r in results)
    failures={}
    for r in results:
        if r['manual_success']==0:
            reason=(r['failure_reason'] or 'operator_reported_failure').split(':',1)[0]
            failures[reason]=failures.get(reason,0)+1
    total=[r['retrieval_total_time_s'] for r in results if r['retrieval_total_time_s'] is not None]
    return dict(target_book_count=20,repetitions_per_book=5,target_trials=100,
        completed_trials=len(results),success_count=success,failure_count=len(results)-success,
        success_rate=success/len(results) if results else None,
        total_attempt_count=len(attempts),total_retry_count=sum(r['attempt_id']>1 for r in attempts),
        first_attempt_success_count=sum(r['manual_success']==1 and r['attempt_count']==1 for r in results),
        after_retry_success_count=sum(r['manual_success']==1 and r['attempt_count']>1 for r in results),
        current_threshold_detection_count=sum(r['current_threshold_detected']==1 for r in attempts),
        empty_grasp_detection_count=sum(r['empty_grasp_detected']==1 for r in attempts),
        all_attempts=metrics(attempts),final_attempts=metrics(final),
        mean_experiment_total_time_s=statistics.mean(total) if total else None,
        failure_reason_counts=failures)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args();root=args.root;out=args.output
    groups=[read_json(p) for p in sorted((root/'trials').glob('*/result.json'))]
    meta=read_json(root/'experiment.json');results=read_csv(root/'results.csv');attempts=read_csv(root/'attempts.csv')
    issues=[];checks=[];rows=[]
    def check(label, ok):
        checks.append({'check':label,'passed':bool(ok)})
        if not ok: issues.append(label)
    def add(tid,label,file,value,status='正常',fix='無'):
        rows.append([tid,label,file,value,status,fix])
    def compare_row(label,csvrow,jsonrow):
        check(label,all(norm(jsonrow.get(k))==v for k,v in csvrow.items()))
    plan=read_csv(root/'experiment_plan.csv')
    check('計画100行・JSON登録順20冊×5回',len(plan)==100 and all(
        p['trial_id']==f'{i+1:03d}' and int(p['book_index'])==i//5+1 and int(p['repetition'])==i%5+1 and
        p['book_title']==meta['books'][i//5]['book_name'] and
        p['book_id']==str(meta['books'][i//5].get('book_id',meta['books'][i//5].get('ISBN_number')))
        for i,p in enumerate(plan)))
    check('CSV件数とジャーナル件数',len(results)==sum(g['result'] is not None for g in groups) and len(attempts)==sum(len(g['attempts']) for g in groups))
    paths=[];copy_files=0;source_files=0
    for g in groups:
        gd=root/'trials'/Path(g['trial_directory']).name;tid=g['trial_id']
        check(f'{tid}:ディレクトリ・実験ID一致',gd.name.startswith(tid+'_'))
        if g['result']:
            rr=next(r for r in results if r['trial_id']==tid);compare_row(f'{tid}:results.csv=result.json',rr,g['result'])
            check(f'{tid}:試行・リトライ回数',len(g['attempts'])==int(rr['attempt_count'])==int(rr['retry_count'])+1)
            compare_row(f'{tid}:計画との対応',plan[int(tid)-1],rr)
            latest=g['attempts'][-1]['row']
            for k in set(rr)&set(latest)-{'timestamp','capture_path','retrieval_total_time_s','failure_reason'}:
                check(f'{tid}:最終試行と結果 {k}',rr[k]==norm(latest[k]))
        add(tid,'操作者Y/N・内部成否','results.csv; result.json',{'manual_success':g['result']['manual_success'],'program_status':g['result']['program_status'],'failure_reason':g['result']['failure_reason']})
        add(tid,'実験状態・復元確認','result.json',{'phase':g['phase'],'restoration_confirmed':g['restoration_confirmed']})
        for entry in g['attempts']:
            r=entry['row']; aid=r['attempt_id'];d=gd/str(aid);prefix=f'trials/{gd.name}/{aid}/';key=f'{tid}/{aid}'
            paths.append(r['capture_path']);check(key+':独立した試行パス',Path(r['capture_path']).name==str(aid))
            cr=next(x for x in attempts if x['trial_id']==tid and int(x['attempt_id'])==aid)
            compare_row(key+':attempts.csv=result.json',cr,r)
            saved=read_json(d/'attempt_result.json');check(key+':attempt_result.json=row',saved['row']==r)
            check(key+':詳細JSON一致',saved['details']==entry['details'])
            manifest=read_json(gd/f'copy_manifest_{aid}.json')
            check(key+':コピー全ファイル目録',set(manifest)=={str(p.relative_to(d)) for p in d.rglob('*') if p.is_file()})
            for rel,sha in manifest.items():
                check(key+':copy SHA256 '+rel,digest(d/rel)==sha);copy_files+=1
                src=Path(r['original_capture_path'])/rel
                check(key+':original SHA256 '+rel,src.is_file() and digest(src)==sha);source_files+=1
            for name in ['after_init_rgb.png','depth_raw_visualization.png','selected_mask_raw.png','selected_mask_refined.png','original_prediction_mask.png']:
                with Image.open(d/name) as im:
                    im.load();a=np.asarray(im);value={'size':list(im.size),'mode':im.mode}
                    if 'mask' in name:value['nonzero_px']=int(np.count_nonzero(a));value['unique_values']=np.unique(a).tolist()
                add(key,name,prefix+name,value)
            for name in ['after_init_depth.npy','after_init_depth_raw.npy']:
                a=np.load(d/name,allow_pickle=False)
                add(key,name,prefix+name,{'shape':list(a.shape),'dtype':str(a.dtype),'min':float(a.min()),'max':float(a.max()),'nonzero':int(np.count_nonzero(a))})
                check(key+':finite '+name,bool(np.isfinite(a).all()))
            for name in ['ocr_result_0deg.json','ocr_result_p030.json','ocr_result_m030.json']:
                j=read_json(d/name);add(key,'OCR '+name,prefix+name,{'container':type(j).__name__,'entries':len(j)})
            score=read_json(d/'similarity_scores.json')['scores'][0]
            add(key,'角度別類似度・対象OCR文字列',prefix+'similarity_scores.json',score)
            with np.load(d/'sam3_service_masks.npz',allow_pickle=False) as z:
                add(key,'SAM3セグメンテーション',prefix+'sam3_service_masks.npz',{k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files})
            ply=(d/'pointcloud_sent_to_pca.ply').read_bytes().split(b'end_header')[0].decode();vertex=next(x for x in ply.splitlines() if x.startswith('element vertex'))
            add(key,'背表紙点群',prefix+'pointcloud_sent_to_pca.ply',vertex)
            recog=read_json(d/'sam3_refined_sam2_width_result.json')
            for name in ['pred_book_width_mm','roll_rad','target_uv','point_3d','target_longitudinal']:
                add(key,name,prefix+'sam3_refined_sam2_width_result.json',recog[name])
            add(key,'認識目標XYZ・補正roll',prefix+'experiment_tcp_target.json',read_json(d/'experiment_tcp_target.json'))
            add(key,'リーチングTCP指令の完全な位置姿勢',prefix+'experiment_tcp_target.json','認識XYZとrollのみ。座標補償後の指令6要素は未保存','欠損','有:既存diagnostic_callbackを接続しexperiment_tcp_reaching.jsonに保存')
            ts=read_json(d/'tracking/tracking_summary.json')
            add(key,'特徴点追跡結果',prefix+'tracking/tracking_summary.json',{k:ts[k] for k in ['status','initial_matches','target_inliers','background_inliers','duration_s','error']})
            imgs=sorted((d/'tracking').glob('*reaching.png'))
            for image_path in (d/'tracking').glob('*.png'):
                with Image.open(image_path) as im:im.verify()
            add(key,'追跡開始・中間・終了オーバーレイ',prefix+'tracking/{00_tracking_start,*_reaching,99_before_input}.png',{'intermediate_count':len(imgs),'files':[p.name for p in imgs]})
            for label in ['注釈なしの追跡開始RGB','追跡中の独立バイナリマスク・特徴点座標','注釈なしのリーチング終了RGBとDepth']:
                add(key,label,prefix+'tracking/','オーバーレイと集約情報のみ。raw/なし','欠損','有:experiment_tracking.pyでraw/に保存')
            ref=read_json(d/'tracking/reference_error_mm.json')
            for name in ['current_line_x_of_y','edge_refinement','tcp_projection','signed_mean_perpendicular_distance_px']:
                add(key,name,prefix+'tracking/reference_error_mm.json',ref[name])
            corr=read_json(d/'tracking/reprojection_y_correction.json')
            for name in ['pose_before_mm_rad','pose_after_mm_rad','commanded_delta_y_mm','tcp_y_before_mm','tcp_y_after_mm','actual_delta_y_mm','abs_actual_delta_y_mm','correction_deviation_mm','correction_status',*TIMES]:
                add(key,name,prefix+'tracking/reprojection_y_correction.json; attempts.csv',corr[name])
                check(key+':補正JSON/CSV '+name,name not in cr or norm(corr[name])==cr[name])
            actual=corr['pose_after_mm_rad'][1]-corr['pose_before_mm_rad'][1]
            check(key+':実測差分Y',actual==r['actual_delta_y_mm'] and abs(actual)==r['abs_actual_delta_y_mm'] and r['commanded_delta_y_mm']-actual==r['correction_deviation_mm'])
            check(key+':全6時間が有限正値',all(r[k] is not None and math.isfinite(r[k]) and r[k]>0 for k in TIMES))
            check(key+':追跡誤差px一致',r['error_px']==ref['signed_mean_perpendicular_distance_px'])
            p=next(d.glob('j1_current_log_*.csv'));data=list(csv.reader(p.open()));idx=data.index(['elapsed_sec','j1_current_raw','j1_current_abs']);samples=[[float(v) for v in line] for line in data[idx+1:] if line];threshold=float(data[3][0]);maximum=max(line[2] for line in samples)
            add(key,'J1電流時系列・最大値・閾値',prefix+p.name,{'samples':len(samples),'first':samples[0],'last':samples[-1],'max_abs_A':maximum,'threshold_A':threshold,'result':data[1][1]})
            check(key+':J1最大値一致',maximum==float(data[1][2])==entry['details']['insert_result']['max_j1_current_abs'])
            check(key+':電流未検知整合',r['current_threshold_detected']==0 and all(x[2]<=threshold for x in samples))
            add(key,'J2〜J7電流時系列',prefix+p.name,'J1のみ保存','欠損','有:同じSDKレポートから7関節をinsert_diagnosticsに保存（判定はJ1のまま）')
            add(key,'異常電流検知',prefix+'attempt_result.json',{'detected':r['current_threshold_detected'],'result':entry['details']['insert_result']})
            grasp=read_json(d/'experiment_grasp_result.json');add(key,'空把持モータ位置・判定',prefix+'experiment_grasp_result.json',grasp)
            check(key+':空把持結果一致',int(grasp['empty_grasp'])==r['empty_grasp_detected'])
            add(key,'停止・退避結果',prefix+'attempt_result.json','successは復帰関数終了後に設定。実TCP・退避誤差を構造化保存していない','欠損','有:recovery_eventsを追加。異常停止・退避は今回未発生')
            add(key,'リトライ理由・試行失敗理由',prefix+'attempt_result.json',{'program_status':r['program_status'],'failure_reason':r['failure_reason'],'attempt_id':aid},'正常')
    check('全試行保存先の重複なし',len(paths)==len(set(paths)))
    independent=aggregate(groups);stored=read_json(root/'summary.json');check('summary.json全項目と独立集計が一致',independent==stored)
    bookrows=read_csv(root/'book_summary.csv');check('book_summary.csv 20行',len(bookrows)==20)
    for i,br in enumerate(bookrows,1):
        sub=aggregate([g for g in groups if g['book_index']==i]);check(f'book {i}:名称・番号',br['book_title']==meta['books'][i-1]['book_name'] and int(br['book_index'])==i and br['book_id']==str(meta['books'][i-1].get('book_id',meta['books'][i-1].get('ISBN_number'))))
        for k,v in br.items():
            expected=None;known=True
            if k in sub:expected=sub[k]
            elif k=='planned_trials':expected=5
            elif k=='remaining_trials':expected=5-sub['completed_trials']
            elif k.startswith(('all_attempts_','final_attempts_')):
                scope='all_attempts' if k.startswith('all_attempts_') else 'final_attempts';field=k[len(scope)+1:]
                if field in sub[scope]:expected=sub[scope][field]
                elif field.startswith('mean_') and field[5:] in TIMES:expected=sub[scope]['mean_times_s'][field[5:]]
                elif field.endswith('_sample_count') and field[:-13] in TIMES:expected=sub[scope]['time_sample_counts'][field[:-13]]
                else:known=False
            else:known=False
            if known:check(f'book {i}: {k}',norm(expected)==v)
    evidence={'root':str(root),'independent_summary':independent,'checks':checks,'issues':issues,'items':rows,'verified_copy_files':copy_files,'verified_original_files':source_files}
    out.mkdir(parents=True,exist_ok=True);(out/'log_validation_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    def cell(v):return (json.dumps(v,ensure_ascii=False) if not isinstance(v,str) else v).replace('|','\\|').replace('\n','<br>')
    report=['# テストログ検証報告書','',f'対象: `{root}`','',
        '保存済みログのみを調査。認識再実行・値の推測補完・実機API接続は行っていない。以下の値は修正前テストの実測記録であり、追加したログの実機動作は未検証。',
        '',f'独立照合: {len(checks)}項目、失敗{len(issues)}項目。コピー{copy_files}ファイル、元ログ{source_files}ファイルをSHA-256で照合。詳細は `log_validation_evidence.json`。',
        '', '## 項目別確認','', '| 実験/試行 | ログ項目 | 保存先 | 実際の保存値 | 保存状況 | 修正の有無 |','|---|---|---|---|---|---|']
    report+=['| '+' | '.join(cell(v) for v in row)+' |' for row in rows]
    report+=['','## 独立再集計','', 'CSVを集計する本体関数を使わず、各実験のresult.jsonから独立再集計しsummary.jsonおよび20冊分のbook_summary.csvと照合した。','', '```json',json.dumps(independent,ensure_ascii=False,indent=2),'```','',
        '2実験とも初回成功のため全試行と最終試行の集合は同じ。実ログでリトライ群の差は未検証。モックでは100実験・120試行を用いて両群を区別する。異常電流と空把持は明示的な0/falseであり未取得nullとは異なる。',
        '', '## 計測区間と待機削除の影響','',
        '- recognition_time_s: 認識呼び出し直前から正常復帰直後。内部processing_secondsとは区間が異なる。',
        '- tracking_time_s: tracker.start直前からtracker.stopがスレッド終了を伴って戻った直後。カメラ起動・登録・リーチング・ハンド開放・最終取得・端推定・保存を含む。tracking_summary.duration_sはループ付近の区間であり、この値と置換しない。',
        '- correction_calculation_time_s: 計画用TCP取得直前から既存補正計画関数の正常復帰まで。',
        '- tracking_to_correction_time_s: tracker.start直前から補正計画の正常復帰まで。補正移動は含まない。',
        '- correction_motion_time_s: 同期_moveL呼び出し直前から正常復帰まで。TCP追加取得・保存は含まない。未実行・失敗・到達検証失敗はnull。',
        '- attempts.csv retrieval_total_time_s: 各試行予約直前から当該試行の最後の動作終了まで。results.csvは初回開始から最終動作終了まででリトライ間の保存を含む。Y/Nと再配架待機は含まない。',
        '- 修正前の実ログには挿入前Enter待機が含まれる。その待機時間は独立記録されていないため、過去の総時間から推測して引かない。修正後は同じ開始・終了地点で測定し、挿入前待機がなくなる。従来のsleepや新規保存の経過時間は含まれる。',
        '- 計測定義は作業前のimplementation_report.txtと照合して一致。過去チャットの指示原文は今回提示されておらず、原文との独立照合は未検証。今回6時間とも正の有限値。未取得null/空欄は0に変換しない。',
        '', '## 不足の原因と修正方針','',
        '- tracking.pyは可視化画像と集約JSONのみ保存していた。実験専用コピーexperiment_tracking.pyに、既存の同一フレームのRGB・Depth・バイナリマスク・特徴点座標保存だけを追加。アルゴリズムは変更しない。',
        '- record_targetは認識点とrollしか記録していなかった。既存のリーチングdiagnostic_callbackで補償後の完全な指令姿勢と実TCPを保存する。',
        '- 従来の監視付き挿入はJ1だけCSVに保存していた。experiment_arm.pyに該当メソッドを分離コピーし、同じcurrents取得値の7関節分、停止・退避の既存処理結果を追加保存。J1判定・閾値・動作列は変更しない。',
        '- 正常復帰の実TCP・目標誤差は表示のみだったため、既存取得値をrecovery_eventsに保存。空把持退避ではsafe_motion復帰を記録し、未実施の到達確認を成功と捏造しない。',
        '- 任意の瞬間の強制終了や電源断では最後の未書込データが失われ得る。未取得を未検知・成功・0秒として補完しない。',
        '', '## 未検証事項・記録の解釈','',
        '異常電流検知時の停止・退避、空把持時の退避、4試行上限、失敗・中断時の実機保存、左側書架、新しいraw保存の実機負荷は今回の2成功ログでは未検証。追加モックは実機証明ではない。',
        '', '画像のTCP投影は1280×720の撮像範囲外のy=833.707 pxだが、既存仕様は拡張可視化領域1280×960上の固定TCP投影と書籍端延長線を使用する。深度換算185 mmは実測Depthではなく固定仮定としてログに明示されている。式は変更していない。',
        '', '認識selected_mask_indexは1始まり、追跡selection.mask_indexは0始まり（001:9/8、002:14/13）。この差自体は不整合ではない。元ログの絶対パスをバックアップ内で書き換えず、保存時の証跡として保持する。',
        '', '結果002はY確定済みだがrestoration_confirmed=false。結果Pendingとは別の復元待ち状態であり、バックアップ対象に含める。',
        '', '## バックアップ・初期化・テスト','', '作業完了時の検証記録をこの節の末尾に追記する。']
    if issues:report+=['','## 不整合',*[f'- {x}' for x in issues]]
    (out/'log_validation_report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({'checks':len(checks),'issues':issues,'copy_files':copy_files,'source_files':source_files,'summary':independent},ensure_ascii=False,indent=2))
    return bool(issues)

if __name__=='__main__':raise SystemExit(main())
