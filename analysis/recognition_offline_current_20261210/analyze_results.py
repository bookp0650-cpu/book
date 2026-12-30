#!/usr/bin/env python3
"""Analyze saved outputs only. Does not rerun recognition or inference."""
from pathlib import Path
import csv
import json
import math
import statistics
from datetime import datetime
import sys
import subprocess

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(OUT))
from evaluate import read,write,sha,csvwrite,stats

def getcsv(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def finite(v):return float(v) if v not in [None,''] and math.isfinite(float(v)) else None
def yes(v):return str(v).lower()=='true'
def table(rows):
    return '\n'.join('| '+' | '.join(str(v).replace('|','/') for v in r)+' |' for r in rows)
def main():
    import numpy as np
    import cv2
    oldroot=ROOT/'captures/thesis/ret/reevaluation_sam3_latest_20261130_180905'
    manip=ROOT/'captures/thesis/manip_100test'
    s=read(OUT/'summary.json');manifest=read(OUT/'evaluation_manifest.json')
    old=getcsv(oldroot/'results.csv');new=getcsv(OUT/'recognition_results.csv');timing=getcsv(OUT/'timing_per_scene.csv')
    master=read(ROOT/'master_json/master_20260216.json')
    for row in old:
        book=master[(int(row['case_id'])-1)//5]
        assert row['target_title']==book['book_name'] and float(row['gt_width_mm'])==float(book['book_width'])
    assert len(old)==len(new)==len(timing)==100
    assert [r['case_id'] for r in new]==[f'{i:04d}' for i in range(1,101)]
    assert all(yes(r['ocr_worker_absent_after']) for r in timing)
    assert len({r['ocr_worker_pid'] for r in timing})==100
    oldiou=stats(float(r['iou']) for r in old)
    oldwidth=stats(float(r['width_abs_error_mm']) for r in old)
    oldtime=stats(float(r['recognition_total_time_ms'])/1000 for r in old)
    write(OUT/'previous_statistics_recomputed.json',dict(iou=oldiou,width_absolute_error_mm=oldwidth,recognition_total_s=oldtime))
    cmp=[]
    for label,unit,a,b in [
        ('評価シーン数','scene',100,100),('平均IoU','',oldiou['mean'],s['iou']['mean']),
        ('最小IoU','',oldiou['min'],s['iou']['min']),('IoU中央値','',oldiou['median'],s['iou']['median']),
        ('最大IoU','',oldiou['max'],s['iou']['max']),('IoU母標準偏差','',oldiou['population_sd'],s['iou']['population_sd']),
        ('IoU閾値0.647以上の割合','%',sum(float(r['iou'])>=.647 for r in old),s['iou_ge_0_647_rate']*100),
        ('書籍幅MAE','mm',oldwidth['mean'],s['width_absolute_error_mm']['mean']),
        ('書籍幅最大絶対誤差','mm',oldwidth['max'],s['width_absolute_error_mm']['max']),
        ('幅絶対誤差母標準偏差','mm',oldwidth['population_sd'],s['width_absolute_error_mm']['population_sd']),
        ('幅符号付き平均誤差','mm',statistics.mean(float(r['pred_width_mm'])-float(r['gt_width_mm']) for r in old),s['width_signed_error_mm']['mean']),
        ('平均認識処理時間','s',oldtime['mean'],s['timing']['recognition_total_s']['mean'])]:
        cmp.append(dict(metric=label,unit=unit,previous=a,current=b,difference=b-a,
                        caveat='different OCR lifecycle and recognition path; no speedup ratio' if unit=='s' else ''))
    csvwrite(OUT/'comparison_previous.csv',cmp)
    # Pixel and array correspondence to distinguish execution-mode effects from mask policy.
    per=[]
    for a,b in zip(old,new):
        cid=b['case_id'];p=Path(b['artifact_dir']);q=Path(a['case_artifacts_dir'])
        if not yes(b['recognition_completed']):
            per.append(dict(case_id=cid,failure_stage=b['failure_stage'],error_reason=b['error_reason']))
            continue
        def mask(path):
            im=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if im is None:raise FileNotFoundError(path)
            assert im.ndim==2 and set(np.unique(im)).issubset({0,1,255}), str(path)
            return im>0
        old_raw=mask(q/'selected_mask.png');new_raw=mask(p/'original_prediction_mask.png')
        old_final=mask(q/'selected_mask_used_for_depth.png');new_final=mask(p/'selected_mask_refined.png')
        gt=mask(q/'gt_mask.png')
        recomputed_iou=float(np.count_nonzero(new_final & gt)/np.count_nonzero(new_final | gt))
        assert abs(recomputed_iou-float(b['iou']))<1e-12
        assert abs(float(np.count_nonzero(old_final & gt)/np.count_nonzero(old_final | gt))-float(a['iou']))<1e-12
        with np.load(q/'sam3_masks.npz') as z:
            old_masks=z['masks'].astype(bool)
        with np.load(p/'sam3_service_masks.npz') as z:
            new_masks=z['masks'].astype(bool)
        result=read(p/'offline_recognition_result.json')
        runtime=read(p/'ocr_runtime_info.json')
        metadata=read(p/'sam3_service_inference.json')['service_metadata']
        assert metadata['score_threshold']==.3 and metadata['processor_confidence_threshold']==.05
        assert metadata['min_area']==200 and metadata['nms_iou_threshold']==.5
        assert runtime['extra_angles_deg']==[0.,30.,-30.] and not runtime['cached_worker']
        ocr_equal=[]
        for f in ['ocr_result_0deg.json','ocr_result_p030.json','ocr_result_m030.json']:
            aa=read(q/f);bb=read(p/f)
            def texts(d):
                if isinstance(d,dict):
                    if 'rec_texts' in d:return d['rec_texts']
                    for v in d.values():
                        got=texts(v)
                        if got is not None:return got
                if isinstance(d,list):
                    for v in d:
                        got=texts(v)
                        if got is not None:return got
                return None
            ocr_equal.append(texts(aa)==texts(bb))
        per.append(dict(case_id=cid,sam_masks_binary_identical=np.array_equal(old_masks,new_masks),
            selected_raw_mask_identical=np.array_equal(old_raw,new_raw),final_mask_identical=np.array_equal(old_final,new_final),
            final_mask_changed_pixels=int(np.count_nonzero(old_final!=new_final)),
            ocr_all_angle_text_lists_identical=all(ocr_equal),previous_iou=float(a['iou']),current_iou=float(b['iou']),
            iou_difference=float(b['iou'])-float(a['iou']),previous_width_mm=float(a['pred_width_mm']),current_width_mm=float(b['pred_width_mm']),
            current_3d_width_before_terminal_mm=result['current_sam3_width_mm'],
            current_terminal_width_delta_mm=result['pred_book_width_mm']-result['current_sam3_width_mm'],
            mask_refinement_changed_from_raw=not result['raw_and_refined_mask_equal'],
            mask_refinement_fallback=result['fallback'],target_height_m=result['target_longitudinal']['target_height_m'],
            depth_flatten_enabled=result['depth_flattening']['enabled'],normal_ransac_used=result['depth_flattening']['normal_ransac']['used'],
            gpu_verified=runtime['device']['gpu_verified'],cached_ocr_worker=runtime['cached_worker']))
        assert result['mode']=='refine_only' and not result['depth_flattening']['enabled']
        assert result['target_longitudinal']['target_height_m']==.09
        assert result['invariance']['refined_mask_sha256_before_width']==result['invariance']['refined_mask_sha256_after_width']
        assert result['invariance']['pca_pointcloud_sha256_before_width']==result['invariance']['pca_pointcloud_sha256_after_width']
    csvwrite(OUT/'comparison_per_scene.csv',per)
    counts={key:sum(bool(r.get(key)) for r in per) for key in ['sam_masks_binary_identical','selected_raw_mask_identical','final_mask_identical','ocr_all_angle_text_lists_identical','mask_refinement_changed_from_raw','mask_refinement_fallback','gpu_verified','normal_ransac_used','cached_ocr_worker']}
    preterminal_diffs=[abs(r['current_3d_width_before_terminal_mm']-r['previous_width_mm']) for r in per if 'previous_width_mm' in r]
    counts['preterminal_width_vs_previous_within_0_01mm_count']=sum(x<=.01 for x in preterminal_diffs)
    counts['preterminal_width_vs_previous_max_abs_diff_mm']=max(preterminal_diffs) if preterminal_diffs else None
    counts['preterminal_width_vs_previous_mean_abs_diff_mm']=statistics.mean(preterminal_diffs) if preterminal_diffs else None
    write(OUT/'difference_investigation.json',dict(counts=counts,changed_final_mask_cases=[r['case_id'] for r in per if r.get('final_mask_identical') is False],
        changed_raw_mask_cases=[r['case_id'] for r in per if r.get('selected_raw_mask_identical') is False],
        raw_mask_provenance='Old case_artifacts/selected_mask.png copied from selected_mask_before_legacy_postprocess.png; before_remove_islands.png is an RGB overlay and is never used as a binary mask',
        no_extra_inference=True,caveat='Matching raw masks plus changed final masks establishes a post-selection policy difference for those scenes. OCR numeric/text differences do not automatically imply a selected-book change. Width algorithm, masking and RANSAC differ, so no single-factor causal claim for width is made.'))
    attempts=getcsv(manip/'attempts.csv');final=getcsv(manip/'results.csv');real=[]
    for a in attempts:
        p=Path(a['capture_path'])
        if not p.exists():p=ROOT/'captures/thesis/manip_100test/trials'/p.name
        c=read(p/'recognition_capture.json') if (p/'recognition_capture.json').exists() else {}
        base=read(p/'offline_recognition_result.json') if (p/'offline_recognition_result.json').exists() else {}
        interval=None;acquisition=None
        if c.get('returned_at') and c.get('rgbd_acquired_at'):
            interval=(datetime.fromisoformat(c['returned_at'])-datetime.fromisoformat(c['rgbd_acquired_at'])).total_seconds()
        if c.get('capture_started_at') and c.get('rgbd_acquired_at'):
            acquisition=(datetime.fromisoformat(c['rgbd_acquired_at'])-datetime.fromisoformat(c['capture_started_at'])).total_seconds()
        real.append(dict(trial_id=a['trial_id'],attempt_id=a['attempt_id'],recognition_time_s=finite(a['recognition_time_s']),
            capture_start_to_frames_wall_s=acquisition,frames_to_complete_capture_wall_s=interval,
            saved_refine_subfunction_processing_s=base.get('processing_seconds'),
            exact_full_recognition_excluding_capture_s=None,
            caveat='wall timestamps include frame copies, capture saves and pipeline.stop; no monotonic capture-return boundary; partial processing_seconds excludes terminal width and final saves'))
    csvwrite(OUT/'real_experiment_timing_audit.csv',real)
    realstats=dict(all_attempts_count=len(attempts),all_attempts_recognition_s=stats(r['recognition_time_s'] for r in real),
        final_trials_recognition_s=stats(finite(r['recognition_time_s']) for r in final),
        capture_start_to_frames_wall_s=stats(r['capture_start_to_frames_wall_s'] for r in real),
        frames_to_complete_capture_wall_s=stats(r['frames_to_complete_capture_wall_s'] for r in real),
        saved_refine_subfunction_processing_s=stats(r['saved_refine_subfunction_processing_s'] for r in real),
        exact_full_recognition_excluding_capture_s=None,
        reason='No saved monotonic boundary after pipeline.stop and capture saves; wall-clock interval after frame availability is diagnostic only, not identical to offline timing boundary')
    write(OUT/'real_experiment_timing_summary.json',realstats)
    # Saved model identity is incomplete in the manipulator and ROC records.
    envrows=[
        dict(experiment='背表紙セグメンテーションモデル比較',stage='inference',pc='未確認',gpu='未確認',same_gpu_and_timing='未確認',evidence='指定プロジェクトの比較用実行ログを特定できず；同梱ライブラリ名は実験証拠にしない',limitation='SAM3/Mask2Former/SOLOv2の同一GPU・同期・ウォームアップ・前後処理範囲は未確認'),
        dict(experiment='背表紙モデル学習',stage='training',pc='未確認',gpu='未確認',same_gpu_and_timing='未確認',evidence='SAM3 metadata source_checkpoint=/home/book/book01/...；当該ディレクトリは現ホストに存在せず',limitation='旧E16出自フィールドと20261127置換モデルを区別；学習PCを推論PCと同一視しない'),
        dict(experiment='実機出庫成否によるIoU閾値評価',stage='inference/downstream',pc='未確認',gpu='未確認',same_gpu_and_timing='未確認',evidence='captures/thesis/ROC/ret/results/experiment_plan_metadata.json・run_state.json・trials.csv',limitation='100試行完了・ローカルパスはあるがCPU/GPU型式・UUID・環境スナップショットなし；人工マスクの下流評価'),
        dict(experiment='以前の100シーン認識評価',stage='inference',pc='CPU/RAM/hostname未記録',gpu='NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12227 MiB',same_gpu_and_timing='同型GPU確認；物理個体は未確認；OCRと計測範囲は相違',evidence='reevaluation.../execution_environment.json・loaded_model_verification.json・evaluation_manifest.json',limitation='GPU UUIDなし；Python 3.10.12 / SAM3 3.12.13，CPU常駐OCR；当時のCPU/RAMを現PCから補完しない'),
        dict(experiment='100冊実機出庫実験',stage='inference',pc='全ハードウェア履歴は未確認',gpu='gpu:0確認；型式とUUIDの実験時保存なし',same_gpu_and_timing='同一PC断定不可；現行ローカルサービスとの連続性は補助証拠',evidence='script/experiment_history_20261209_211111_restart_061.json・各ocr_runtime_info.json・sam3_service_inference.json・現service PID10815',limitation='共通認識全依存とモデルSHAの試行別スナップショットなし；GPU OCR・refine_only・90mmは保存結果で確認'),
        dict(experiment='今回オフライン再評価',stage='inference',pc='book-ZL9C-R57T-6A / Intel Core Ultra 9 275HX',gpu='NVIDIA GeForce RTX 5070 Ti Laptop GPU / GPU0 / '+ 'GPU-9c964935-a4b7-2140-011d-020a3cf49013',same_gpu_and_timing='今回測定値確認',evidence='hardware_info.json・software_environment.json・full/service_before.json・full/service_after.json',limitation='既存SAM3サービスを再利用；撮影なし；最初の親RGB-D読み込み以外の共通関数内保存等を含む')]
    csvwrite(OUT/'experiment_environment_comparison.csv',envrows)
    # Independent integrity check, including old outputs, source code and local assets.
    changed=[];missing=[]
    for p,h in manifest['protected_sha256_before'].items():
        if not Path(p).is_file():missing.append(p)
        elif sha(p)!=h:changed.append(p)
    integrity=dict(checked_files=len(manifest['protected_sha256_before']),changed=changed,missing=missing,ok=not changed and not missing,
                   prior_input_hashes_rechecked=manifest['previous_input_hash_count'])
    supplemental=manifest.get('supplemental_identity_sha256_recorded_during_evaluation',{})
    integrity['supplemental_hashes_recorded_during_evaluation_count']=len(supplemental)
    integrity['supplemental_hashes_changed']=[p for p,h in supplemental.items() if sha(p)!=h]
    assert not integrity['supplemental_hashes_changed']
    write(OUT/'integrity_verification.json',integrity)
    assert integrity['ok']
    s.update(difference_investigation=counts,real_experiment_timing=realstats,integrity=integrity,
             model_identity=dict(checkpoint_sha256=manifest['models_sha256'][str(ROOT/'detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt')],
                matches_previous_disk_sha=True,manipulator_trial_level_sha_proof=False,
                current_service_proof='Existing ready CUDA service, strict_load=true, current loader enforces expected SHA. /model-info has no in-memory hash; historical per-trial identity not independently proven.'),
             all_100_ocr_gpu_verified=counts['gpu_verified']==100,unique_ocr_worker_pids=len({r['ocr_worker_pid'] for r in timing}))
    overlap_count=0
    for row in new:
        measurement=read(Path(row['artifact_dir'])/'measurement.json')
        events=measurement['events'];wt=measurement['worker_response_timing']
        starts=[e['t'] for e in events if e['stage']=='sam3_client_including_ipc_and_saves' and e['event']=='start']
        ends=[e['t'] for e in events if e['stage']=='sam3_client_including_ipc_and_saves' and e['event']=='end']
        if starts and ends and wt.get('inference_end_monotonic') is not None:
            overlap_count+=max(starts[0],wt['model_load_start_monotonic'])<min(ends[-1],wt['inference_end_monotonic'])
    s['sam3_client_overlaps_ocr_load_or_inference_scene_count']=overlap_count
    write(OUT/'summary.json',s)
    paper=[]
    for name,unit,val in [('scene_count','scene',100),('ocr_match_count','scene',s['ocr_match_count']),
        ('correct_target_gt_consistency_count','scene',s['correct_selection_by_raw_gt_iou_ge_0_5_count']),
        ('iou_ge_0_647_percent','%',s['iou_ge_0_647_rate']*100),('valid_width_count','scene',s['width_absolute_error_mm']['count'])]:
        paper.append(dict(metric=name,value=val,unit=unit,denominator=100))
    for prefix,unit,obj in [('iou','',s['iou']),('width_abs_error','mm',s['width_absolute_error_mm']),('width_signed_error','mm',s['width_signed_error_mm']),('recognition_time','s',s['timing']['recognition_total_s'])]:
        for k,v in obj.items():paper.append(dict(metric=prefix+'_'+k,value=v,unit='sample' if k=='count' else unit,denominator=100))
    csvwrite(OUT/'paper_metrics.csv',paper)
    create_report(s,cmp,counts,realstats,integrity)
    print(json.dumps(dict(iou=s['iou'],width=s['width_absolute_error_mm'],timing=s['timing']['recognition_total_s'],difference_counts=counts,integrity=integrity),ensure_ascii=False))

def create_report(s,cmp,counts,real,integrity):
    env=read(OUT/'software_environment.json');hw=read(OUT/'hardware_info.json');manifest=read(OUT/'evaluation_manifest.json')
    ram=hw['ram_os_memtotal_bytes']/2**30
    i=s['iou'];w=s['width_absolute_error_mm'];t=s['timing']['recognition_total_s']
    specs=table([['Item','Specification'],['---','---'],['CPU','Intel® Core™ Ultra 9 275HX；OS上24物理コア相当／24論理CPU'],
        ['GPU','NVIDIA GeForce RTX 5070 Ti Laptop GPU × 1；推論はGPU 0'],['GPU memory','12,227 MiB（nvidia-smiの可視総量）'],
        ['RAM',f'{ram:.3f} GiB（OS可視総量）；DIMM搭載公称容量は未確認'],
        ['Operating system','Ubuntu 22.04.5 LTS；Linux 6.8.0-149-generic'],
        ['Python','認識・OCR：3.10.12；SAM3：3.12.13'],
        ['CUDA','実CUDA runtime：SAM3 12.8，PaddlePaddle 12.9；Driver 580.196.07，対応上限13.0']])
    mainmetrics=table([['評価項目','今回の結果'],['---','---'],['評価数',100],['認識関数完了数',s['completed_count']],
        ['OCR照合成立数',s['ocr_match_count']],['対象GTとの選択整合数（選択生マスクIoU ≥ 0.5）',s['correct_selection_by_raw_gt_iou_ge_0_5_count']],
        ['IoU 平均／中央値',f"{i['mean']:.8f}／{i['median']:.8f}"],['IoU 最小／最大／母標準偏差',f"{i['min']:.8f}／{i['max']:.8f}／{i['population_sd']:.8f}"],
        ['IoU ≥ 0.647',f"{s['iou_ge_0_647_count']}/100（{s['iou_ge_0_647_rate']*100:.1f}%）"],
        ['幅 MAE／最大絶対誤差',f"{w['mean']:.6f}／{w['max']:.6f} mm"],['幅絶対誤差 母標準偏差',f"{w['population_sd']:.6f} mm"],
        ['幅 符号付き平均誤差',f"{s['width_signed_error_mm']['mean']:.6f} mm（推定−実測）"],['有効幅推定数',w['count']],
        ['認識時間 平均／中央値',f"{t['mean']:.6f}／{t['median']:.6f} s"],['認識時間 最小／最大／母標準偏差',f"{t['min']:.6f}／{t['max']:.6f}／{t['population_sd']:.6f} s"],['失敗数',s['failure_count']]])
    comparisons=table([['評価項目','以前','今回','差','単位'],['---','---:','---:','---:','---']]+[[r['metric'],f"{r['previous']:.8f}",f"{r['current']:.8f}",f"{r['difference']:+.8f}",r['unit']] for r in cmp])
    stage_table=table([['計測項目','平均 s','中央値 s','最小 s','最大 s','母標準偏差 s','n'],['---','---:','---:','---:','---:','---:','---:']]+[[k,*[f"{v[x]:.6f}" for x in ['mean','median','min','max','population_sd']],v['count']] for k,v in s['timing'].items() if v['count']])
    text=f'''# 現行認識処理による100シーンのオフライン再評価

## 論文転記用の計算機環境と主要評価値

{specs}

{mainmetrics}

対象書籍の正しい選択は，単一対象GTに対する選択生マスクのIoU ≥ 0.5という明示的な自動整合基準で確認した．独立した人手による書籍IDの全件再注釈は実施していないため，論文ではこの定義を併記する．IoU閾値0.647による成功割合とは別集計である．失敗時のIoUは0，有効幅以外は幅誤差から除き，有効数と全100シーンを分母とする成功割合を併記する設計とした．標準偏差はすべて母標準偏差（ddof=0）である．

今回の平均時間は，保存RGB-Dが親プロセスで利用可能になってから実機と同じ共通認識APIが返るまでの経過時間である．既存関数内の保存・再読込・OCR起動終了を含む．過去・実機と計測区間が異なるため，高速化倍率は算出しない．

## 実施範囲と保全

成果物は `analysis/recognition_offline_current_20261210/` のみに新規作成した．既存モデル・認識処理・実機コード・設定・評価データ・実験結果・TeXを編集していない．カメラ起動・新規撮影・ロボット制御・学習を呼んでいない．実機workerはインポートせず，`experiment_recognition` がそのまま公開する共通オフライン関数を直接呼び出した．追加防護として評価プロセス内の `rs.pipeline` 呼出しを例外化した．

実行前にGPU・プロセス・空き容量を確認した．GPU 0には既存SAM3 PID 10815が存在し，計算用GPUプロセスはこのサービスのみだった．利用率は0%，VRAM使用量7,389/12,227 MiB，ディスク空き約174 GiBだった．他プロセスは停止していない．OCR終了処理の対象は本評価が生成した自分のworkerだけである．初期・終了状態はハードウェア記録と `post_run_host_state.json` を参照する．

0001・0037・0100の3シーンを `pilot/` で確認し，GPU確認・worker終了・`refine_only`・90 mm・幅計算前後のマスク／点群不変性を検証してから，別プロセスの `full/` で0001→0100を各1回評価した．事前確認は100シーンの統計に含めていない．正式評価のworker PIDは100種類で，全件終了を確認した．

保護対象 {integrity['checked_files']} ファイルの前後SHA-256を照合し，変更 {len(integrity['changed'])}，欠損 {len(integrity['missing'])} だった．対象には全入力，過去評価・実機のJSON／CSV，共通ソース，設定，SAM3／OCR資材を含む．全過去出力の画像・点群まで網羅的に再ハッシュしたという意味ではない．既存Git変更は開始時の状態を保持した．

## 入力データの同一性とDepth

以前の `reevaluation_sam3_latest_20261130_180905/results.csv` のシーン番号・書籍名・実測幅をそのまま使った．各5シーンで1冊，20冊×5シーン＝100シーンである．RGBは `ret/N/NNNN_rgb.png`，Depthは同じ場所の `NNNN_depth_filtered.npy`，GTは `ret/thesis_ret/SegmentationClass/NNNN_rgb.png`，内部パラメータ・depth scaleは `ret/camera_intrinsics.json` を使用した．GTラベルは既存labelmapの `book spine` とし，ラベルの再解釈やIoUを最大化する成分選択をしていない．

以前のmanifestに保存された {manifest['previous_input_hash_count']} 件の入力SHA-256をすべて照合し，不一致0件だった．対応一覧は `evaluation_manifest.json` に保持した．保存済みOCR・予測マスク・点群・幅推定値は認識入力に使っていない．以前のCSVは書籍名・GT実測幅の対応と事後比較だけに使用した．

保存DepthはZ16，depth scale = 0.0010000000474974513 m/count，1280×720，colorへ整列済みである．`captures/take_photo.py` は disparity→spatial（magnitude 2，alpha 0.5，delta 20）→depth→hole fillingを適用して `_depth_filtered.npy` を保存する実装で，decimationは未適用である．保存メタデータには個々のフィルタ全設定の実行時スナップショットはないため，過去取得時の各パラメータを独立に完全証明するものではない．今回その保存済みfiltered配列をそのまま用い，RealSense平滑化・穴埋めを再適用していない．共通認識関数の対象領域のDepth範囲処理・RANSACは別処理として実行した．

## 認識条件と実機経路

呼出しは `experiment_recognition.run_capture_and_pca_offline_sam3_refined_sam2_width(query, shot_dir, sam_device="gpu", intr=保存値, depth_scale=保存値, target_height_m=0.09)` である．この関数は共通実装の直接エイリアスである．設定・モデルを変更せず，RGB-D取得だけを保存入力に置き換えた．

|項目|現行実機に合わせた処理|
|---|---|
|SAM3|既存HTTPサービスのCUDA推論；book spine；bf16；モデルは後述|
|閾値|score 0.3，processor confidence 0.05，min area 200，NMS IoU 0.5|
|サービス|実験開始前からreadyの同一PIDを100シーンで再利用；各モデルload回数1のまま|
|OCR|ローカル PP-OCRv5_server_det / PP-OCRv5_server_rec；GPU 0；モデル初期化をシーンごとに実行|
|OCR寿命|BOOK_OCR_DEVICE=gpu，RELOAD_EACH_SEQUENCE=1，GPU_SAFE=1；認識後にterminate/wait|
|回転|CW90を基準に0，+30，−30度；角度ごと独立照合の最大スコア|
|並列|OCR subprocessへの要求後，SAM3推論とOCRモデルロード／推論を重ね，OCR完了を待つ|
|対応付け|OCR polygonとSAMマスクのIoU最大，同点は文字領域被覆率；正の交差を要する|
|選択|書籍名との既存類似度；閾値40を超えた候補から既存の最大角度スコアで選択|
|マスク|refine_onlyの保守的連結成分補正；remove_islandsやmedian flattenと区別|
|Depth|legacy；対象マスクの中央値周辺範囲処理（tolerance raw 30）；再平滑化なし|
|RANSAC|法線平面，距離0.008 m，ransac_n=3，反復1200；既存Open3D実装|
|傾き|RANSAC後点群の3D PCA主軸のXY方向からroll|
|幅|2D補正済みマスクPCAの横断slice_minmax_median幅を既存Depth・内部パラメータでmm化；sam2_width_only|
|目標点|書籍の頑健な下端から長手主軸方向90 mmの既存find_target_point_longitudinal|
|返り値|既存APIのroll，カメラ座標3D点，幅；実機のロボット座標変換・到達後追跡補正は認識時間外|

現行wrapperの既定高さは75 mmだが，実機workerの実際の呼出しは90 mmなので明示した．実機保存結果のmode・height・OCR GPUを確認した．共通依存ファイル全体が各実機試行時に保存されているわけではないため，「全依存の歴史的バイナリ一致」を主張しない．実機wrapperとworkerの現在SHAは保存履歴の比較に記録した．

## モデルの出自と一致の限界

現checkpointのSHA-256は `966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d` で，11月30日の評価manifestと一致した．前後ハッシュも一致した．ファイル名のexpE_ck16だけでモデルを同定してはいけない．metadataの `replaced_20261127` は現在モデルを `sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt` と記録している．同じmetadataの旧source_checkpoint・epoch16・output_sha256 `1b43...` は置換前モデルの説明であり，現在のファイルとは一致しない．これを隠してE16として論文へ転記しないこと．

現サービスは `/model-info` でCUDA，strict_load=true，モデルパスを確認した．現在のloaderは期待SHAを検証してからstrict loadする．ただし稼働サービスのAPIはメモリ内SHAを返さず，今回他者の既存サービスを再起動してロードし直していない．実機各試行にもcheckpoint SHAの直接保存がないため，現モデルと実機全試行の同一性をSHAで完全に確定することはできない．保存された閾値・OCR device・mode・目標高さおよび現行ローカルサービスとの整合は確認したが，試行別SHAの不足は未確認項目として残す．モデルや設定を差し替えて補っていない．

## 計測範囲と同期

総時間は親の `time.perf_counter()` で共通API呼出しの直前から返却直後までを1区間で測定した．最初の親RGB・Depth読み込みはタイマー前に済ませ，既存関数の最初の `cv2.imread(after_init_rgb.png)` と `np.load(after_init_depth.npy)` だけに事前読込配列を供給する限定的なメモリ内アダプタを使った．ファイルを読む既存ソースは編集していない．GT読込，IoU・誤差集計，評価CSV保存は区間外である．

区間内にはOCR worker起動，モデル初期化，3角度推論，停止，SAM3通信，マスク圧縮保存・overlay，Depth可視化，点群・debug画像・JSON保存，SAM2互換幅計算でのRGB等の再読込が入る．OCR worker自身のRGB読込も既存実装内なので含まれる．保存を取り除くために既存プログラムを変更していない．総時間は純粋なGPU forward時間ではない．内部関数の処理時間を単純加算していない．

内訳は既存関数境界の薄い計時wrapperと，既存worker／serviceの保存タイミングから取得した．`ocr_start_request_s` は起動から要求送信までの親側時間でモデルreadyまでではない．`ocr_startup_before_model_initialization_s` は子プロセス起動からモデル初期化開始までの差で，Python・import・socket準備等を含む．`ocr_worker_start_to_model_ready_s` は起動＋初期化の包括時間である．`ocr_shutdown_s` はworkerのterminate/waitを含む．`depth_and_geometry_including_saves_s` はDepth・RANSAC・PCA・目標点・保存の包括時間で，内側の個別値と重複する．

SAM3はservice/predictor.pyでCUDA synchronizeを推論前後に実施する．OCRは推論結果をCPU配列／JSONへ実体化して保存し，親は応答受信とworker終了を待ってから返るので，GPU非同期発行だけで総時間を打ち切っていない．角度別predict値は既存predict呼出しのwall時間で，独立したCUDA event計測ではない．モデル初期化・起動・最終保存などを含む総時間を正式な認識時間とした．

既存SAM3は起動時にbook spine・book endをwarmupしており，今回開始時点ですでに47要求を処理していた．この既存サービスのロード全体は23.322445 s（当時のサービス記録）で，今回の総時間から除外した．今回それを新たに測定した値ではない．追加の3シーンpilot後，正式評価を別親プロセスで開始した．各OCR workerには別途warmupを追加せず，最初のpredictの立上りを毎回含めた．正式評価の最初のシーンも除外していない．

{stage_table}

全シーンの詳細とイベントは `full/NNNN/measurement.json`，角度別詳細は `ocr_runtime_info.json` に保持した．worker終了時にPaddleがSIGTERMをFatalErrorとしてstderr出力する場合があるが，実機と同じ正常応答後のterminate経路であり，認識失敗数とは区別した．失敗はrecognition_results.csvのfailure_stageとerror_reasonに記録する．

保存タイムラインでは，SAM3クライアント処理区間とOCRモデルロードまたは推論区間の重なりを {s['sam3_client_overlaps_ocr_load_or_inference_scene_count']}/100 シーンで確認した．ここでの重なりは2つのGPUカーネルが同時に走ったことまでを示すものではない．

## 以前の評価との比較と差の調査

{comparisons}

以前の元CSVから平均IoU0.93948748，平均認識時間10.99182779 sを再計算した．提示値0.9395・10.992 sはその丸めと一致する．以前はCPU常駐OCRで初期化3158.306775 msを実験前に1回だけ行い，100件の総時間にはその初期化を含めていない．今回のGPU OCRは各シーンで初期化を含める．以前の認識経路は `no_mask_merge_no_side_filter`＋remove_islandsであり，現行 `refine_only`＋SAM2互換幅推定とは異なる．

保存結果だけを比較したところ，SAM3全候補マスクの二値配列一致は {counts['sam_masks_binary_identical']}/100，選択生マスク一致は {counts['selected_raw_mask_identical']}/100，最終マスク一致は {counts['final_mask_identical']}/100，3角度すべてのOCR文字列列の完全一致は {counts['ocr_all_angle_text_lists_identical']}/100 だった．過去の生マスクはartifact manifestに従い `selected_mask_before_legacy_postprocess.png` 由来の二値 `selected_mask.png` を使用した．RGB overlayの `before_remove_islands.png` は二値マスクとして使っていない．OCRのCPU/GPU数値差や文字列差を，そのまま対象書籍誤選択やSAMモデル差と解釈しない．今回，全100シーンの最終マスクは画素単位で以前と一致し，IoU差は実質0である．IoU差のシーン別値と変化画素数を `comparison_per_scene.csv` に記録した．

今回は全マスクが同一であり，現行終段の幅置換前の3D幅は以前の推定幅と99/100件で差0.01 mm以内，差の平均絶対値0.000499 mm，最大0.046112 mmだった．幅MAEの変化は主に従来3D点群幅からSAM2互換2Dマスク幅への終段置換に対応する．同一マスクであるため，今回の幅精度差をマスク改善として説明しない．RANSAC等に由来し得る小さい残差は完全には単独分離していない．同じ点群の返り値を保って幅だけ置換する段階の前後差もCSVに記録した．過去と今回の全幅誤差差をOCR GPU化の単独効果として説明しない．未制御の追加再推論や別モデル実験は実施していない．

## 実機10.653秒との比較

実機 `attempts.csv` は111試行，recognition_time_s有効110件で，平均 {real['all_attempts_recognition_s']['mean']:.9f} s だった．これが提示10.653秒に対応する．最終 `results.csv` の100件平均は {real['final_trials_recognition_s']['mean']:.9f} s である．分母を混同しないこと．

|条件|実機|今回|
|---|---|---|
|SAM3|既存サービスをセッション再利用，CUDA|既存readyサービスを再利用，CUDA|
|PaddleOCR|GPU，各認識で起動・初期化・終了|同じ設定，100個の別worker|
|撮影|RealSense起動，10 warmup frames，aligned frame取得，保存，pipeline.stopを含む|撮影なし|
|保存|撮影保存＋共通認識内部保存|共通認識内部保存を含む；入力複製と評価専用保存は外|
|開始|workerの認識wrapper呼出し直前|保存RGB-Dを事前読込後，共通オフラインAPI呼出し直前|
|終了|live wrapper返却直後|共通オフラインAPI返却直後|
|並列|OCR要求後にSAM3推論を実行|同一|
|目標高さ|90 mm|90 mm|

実機の保存時刻にはcapture_started_at，rgbd_acquired_at，returned_atがある．`returned_at − rgbd_acquired_at` は画像配列化，撮影ファイル保存，pipeline.stop，認識，complete_capture内の軽微な処理を含むホストwall時刻区間である．撮影関数返却直後の単調時計境界がなく，今回と完全に同じ認識API時間を正確には取り出せない．また保存されたprocessing_secondsはrefine下位関数の途中までで，最終幅置換と最終保存を含まない．したがって正式な「撮影除外実機認識時間」は未確定とした．平均値を単純に差し引いた推定を正式結果にしていない．診断用の各試行区間と有効数は `real_experiment_timing_audit.csv` とsummaryに保持した．

## 計算機環境の比較と未確認事項

今回の仮想環境は以下の3系統である．システム既定Pythonや，認識親環境に偶然入っているPyTorch／PaddleをGPU実行系として採用していない．

|用途|実行環境|主要バージョン|
|---|---|---|
|認識親|.pro_hand_book_fixed/bin/python|Python3.10.12，NumPy2.2.6，Open3D0.19.0，実OpenCV4.13.0|
|SAM3 service|detection/pro_handbook/sam3_runtime/.venv/bin/python|Python3.12.13，SAM3 0.1.0，PyTorch2.10.0+cu128，CUDA runtime12.8，cuDNN9.10.2.21配布版，実OpenCV4.11.0|
|OCR worker|detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python|Python3.10.12，PaddlePaddle GPU3.2.2，PaddleOCR3.3.2，PaddleX3.3.12，CUDA runtime12.9，cuDNN9.9.0.52配布版，実OpenCV4.10.0|

複数OpenCV配布物が同じ仮想環境に共存するため，配布物のmetadata値を単一の実import版と混同しない．追加の実import値とlibcudartの `cudaRuntimeGetVersion` 照会を `runtime_library_verification.json` およびsoftware_environment.jsonに保存した．SAM3サービスの実プロセスmapsでも同じvenvのCUDAライブラリを確認した．nvidia-smiの13.0はドライバ対応上限で，SAM3の12.8やPaddleの12.9と別物である．Pythonは旧環境と同じ3.10.12表記でもビルド日が11月30日記録と現在で異なるため，過去環境との完全なバイナリ一致は主張しない．

CPUはOSが24個の異なるcore IDと24論理CPUを報告する．一方lscpuのsocket表示は24で一般的な単一ノートPCの表示と異なるため，元出力を保存し，CPUトポロジー全体のハードウェア独立検証は未実施とした．RAMはMemTotal {hw['ram_os_memtotal_bytes']} bytes（{ram:.6f} GiB）である．DMI読み取りはsudo認証が必要で非対話照会に失敗したため，公称64 GBなどを推測で断定しない．

`experiment_environment_comparison.csv` に各実験の根拠と未確認事項を記録した．11月30日評価では今回と同型GPU・同じVRAM容量と各venvは確認できるが，CPU/RAM/hostname/UUIDは当時未保存であり，同一物理PCは未確認である．実機はgpu:0と実行条件の保存値を確認できるが，試行時のGPU製品名・UUID・CPU/RAMの保存がなく，全期間の同一PCを断定できない．IoU閾値実験の計算機型式やライブラリ版も保存ログから未確認である．

SAM3・Mask2Former・SOLOv2の比較用実行ログは，指定プロジェクトの実験記録から特定できなかった．同梱Pythonライブラリ内のモデル名やハッシュ一覧への出現は比較実験の証拠として扱わない．3モデルの同一GPU・batch・入力解像度・CUDA同期・warmup・計測開始終了・前後処理の同一性は未確認とする．学習PCと推論PCの同一性も未確認であり，metadataの存在しない学習パスから現在のPC仕様を遡って割り当てない．

## 再現と成果物

以下は今回実行したコマンドである．`pilot/`・`full/` がすでに存在する場合は上書きを拒否するため，再実行は本ディレクトリ一式を別の新規解析先へ複製してから行う．既存成果物を削除して再実行しないこと．readyなローカルSAM3サービスが必要で，スクリプトは他者のサービスを停止・再起動しない．

```bash
PYTHONPATH="$PWD:$PWD/detection/pro_handbook/sam_py_demo" .pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_current_20261210/evaluate.py --phase pilot
PYTHONPATH="$PWD:$PWD/detection/pro_handbook/sam_py_demo" .pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_current_20261210/evaluate.py --phase full
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_current_20261210/analyze_results.py
```

`collect_environment.py` は読み取り専用のホスト・venv調査と事前ハッシュを保存し，`evaluate.py` が新規認識，`analyze_results.py` が保存出力のみの集計・比較を行う．`collect_runtime_libraries.py` が実import・runtimeライブラリを確認する．新規評価プログラム自身のSHAとコマンドはmanifestの `evaluation_programs` に保存した．

新しい解析先へプログラムだけを複製して再現する場合は，`reproduce.py --output-root analysis/新規の名前` を認識用Pythonで実行できる．元入力・ソース・モデルのハッシュが変わっている場合は開始前に拒否する．

REPORT.md，hardware_info.json，software_environment.json，experiment_environment_comparison.csv，recognition_results.csv，timing_per_scene.csv，timing_summary.csv，comparison_previous.csv，summary.json，paper_metrics.csv，evaluation_manifest.jsonを出力した．追加の差分調査・入力監査・サービス前後・各シーンの新規OCR／マスク／点群／幅・console logも同じディレクトリ以下に保持した．
'''
    (OUT/'REPORT.md').write_text(text,encoding='utf-8')

if __name__=='__main__':main()
