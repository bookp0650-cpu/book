"""Read-only integrity audit and Japanese report generation."""
from pathlib import Path
import json,csv,subprocess,ast,math
from datetime import datetime
from zoneinfo import ZoneInfo
from prepare import sha,OUT,ROOT,OLD
from evaluate import read,write,csvwrite

def main():
 s=read(OUT/'recognition_summary.json');m=read(OUT/'evaluation_manifest.json')
 rows=list(csv.DictReader((OUT/'recognition_results.csv').open(encoding='utf-8-sig')))
 times=list(csv.DictReader((OUT/'timing_per_scene.csv').open(encoding='utf-8-sig')))
 inputs=read(OUT/'input_manifest.json')['sha256'];before=read(OUT/'protected_before.json')
 changes=[dict(path=p,before=h,after=sha(p) if Path(p).exists() else None) for p,h in before.items() if not Path(p).exists() or sha(p)!=h]
 worker=ROOT/'captures/thesis/manip_100test/script/retrieval_100test_worker.py'
 worker_changes=[r for r in changes if r['path']==str(worker)];other_changes=[r for r in changes if r not in worker_changes]
 # Record externally updated worker without importing any hardware program.
 (OUT/'live_worker_after.py.txt').write_text(worker.read_text())
 worker_snapshot=ROOT/'analysis/retrieval_100test_target_height_75mm_20261211/before/retrieval_100test_worker.py'
 diff=subprocess.run(['diff','-u',str(worker_snapshot),str(worker)],capture_output=True,text=True)
 (OUT/'live_worker_change.diff').write_text(diff.stdout)
 heights=[ast.literal_eval(k.value) for n in ast.walk(ast.parse(worker.read_text())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run_capture_and_pca_sam3_refined_sam2_width' for k in n.keywords if k.arg=='target_height_m']
 live_manifest=ROOT/'captures/thesis/manip_100test_75mm_20261211/experiment_conditions.json'
 live_comparison={}
 if live_manifest.exists():
  lm=read(live_manifest);write(OUT/'live_experiment_conditions_snapshot.json',lm)
  cond=lm.get('conditions',lm)
  common={p:v['actual'] for p,v in read(OUT/'source_comparison.json')['sources'].items() if 'sam_py_demo' in p or 'sam3_runtime' in p or p.endswith('experiment_recognition.py')}
  live_comparison=dict(path=str(live_manifest),sha256=sha(live_manifest),conditions=cond.get('recognition'),target_height_m=cond.get('target_height_m'),model=cond.get('model'),common_sources_compared=sum(str(Path(p).relative_to(ROOT)) in cond.get('source_sha256',{}) for p in common),source_mismatches=[p for p,h in common.items() if str(Path(p).relative_to(ROOT)) in cond.get('source_sha256',{}) and cond['source_sha256'][str(Path(p).relative_to(ROOT))]!=h])
 conditions=[('target_height_m',.09,.075,.075),('SAM3 checkpoint SHA256','966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d','966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d','966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d'),('OCR clockwise angles','60,90,120','60,90,120','60,90,120'),('mask mode','refine_only','refine_only','refine_only'),('depth mode','legacy','legacy','legacy'),('width mode','slice_minmax_median','slice_minmax_median','slice_minmax_median'),('RANSAC distance m',.008,.008,.008),('depth median band raw',30,30,30),('OCR threshold',40,40,40),('camera source','saved RGB-D','saved RGB-D','live filtered RGB-D'),('SAM3 service port',8765,18765,8765)]
 csvwrite(OUT/'conditions_comparison.csv',[dict(condition=k,offline_90mm=a,offline_75mm=b,live_75mm=c) for k,a,b,c in conditions])
 checks=[]
 for r in rows:
  d=OUT/'full'/r['case_id'];g=read(d/'sam3_refined_sam2_width_result.json');ocr=read(d/'ocr_runtime_info.json');svc=read(d/'sam3_service_inference.json')['service_metadata']
  checks.append(dict(case_id=r['case_id'],target_height_75mm=g['target_longitudinal']['target_height_m']==.075,refine_only=g['mode']=='refine_only',no_depth_flatten=not g['depth_flattening']['enabled'],ocr_gpu=ocr['device']['gpu_verified'],ocr_angles=ocr['extra_angles_deg']==[0.,30.,-30.] and ocr['base_rotation']=='CW90',ocr_uncached=not ocr['cached_worker'],sam_settings=all(svc[k]==v for k,v in dict(score_threshold=.3,processor_confidence_threshold=.05,min_area=200,nms_iou_threshold=.5).items()),rgb_copy_hash=sha(d/'after_init_rgb.png')==inputs[str(ROOT/f"captures/thesis/ret/{int(r['case_id'])}/{r['case_id']}_rgb.png")],depth_copy_hash=sha(d/'after_init_depth.npy')==inputs[str(ROOT/f"captures/thesis/ret/{int(r['case_id'])}/{r['case_id']}_depth_filtered.npy")],intrinsics_copy_hash=sha(d/'camera_intrinsics.json')==inputs[str(ROOT/'captures/thesis/ret/camera_intrinsics.json')]))
 csvwrite(OUT/'per_scene_validation.csv',checks)
 a=read(OUT/'full/service_before.json');b=read(OUT/'full/service_after.json')
 validation=dict(complete=len(rows)==100 and s['completed_count']==100,all_scene_checks_pass=all(all(v for k,v in r.items() if k!='case_id') for r in checks),
  scene_count=len(rows),unique_ocr_worker_pids=len({r['ocr_worker_pid'] for r in times}),ocr_workers_absent_after_all=all(r['ocr_worker_absent_after']=='True' for r in times),
  sam3_formal_request_delta=b['health']['request_counts']['single']-a['health']['request_counts']['single'],sam3_no_model_reload=a['health']['model_loads']==b['health']['model_loads'],
  protected_count=len(before),protected_changes=changes,unexpected_protected_changes=other_changes,external_worker_update=worker_changes,baseline_90mm_files_unchanged=not any(str(OLD) in r['path'] for r in changes),input_files_unchanged=not any(r['path'] in inputs for r in changes),live_worker_target_heights=heights,live_manifest_comparison=live_comparison)
 write(OUT/'final_validation.json',validation)
 assert not other_changes,other_changes
 assert validation['all_scene_checks_pass'] and validation['sam3_formal_request_delta']==100 and validation['unique_ocr_worker_pids']==100
 m.update(status='completed',finished_at_jst=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),live_worker_final_sha256=sha(worker),live_worker_final_target_heights=heights,
  live_consistency='Current live worker now passes 0.075; common recognition sources match baseline; concurrent external worker change recorded in live_worker_change.diff; static/offline verification only.',live_manifest_comparison=live_comparison,
  execution_difference_from_90mm='Same GPU/API/models; new private SAM3 process port18765 instead of pre-existing warmed port8765. SAM3 preinitialization/warmup excluded; 3-scene pilot precedes full.',
  evaluation_programs={p.name:sha(p) for p in OUT.glob('*.py')},service_launcher_executed_sha256=sha(OUT/'service_launcher_executed.py.txt') if (OUT/'service_launcher_executed.py.txt').exists() else sha(OUT/'start_isolated_service.py'),formal_service_requests=100)
 write(OUT/'evaluation_manifest.json',m)
 report(s,validation,m)
 print(json.dumps(validation,ensure_ascii=False,indent=2))

def report(s,v,m):
 fmt=lambda x:f'{x:.9f}' if x is not None else '未取得'
 stat=lambda x:f"n={x['count']}、平均{fmt(x['mean'])}、中央値{fmt(x['median'])}、最小{fmt(x['min'])}、最大{fmt(x['max'])}、母標準偏差{fmt(x['population_sd'])}"
 c=s['comparison'];b=s['baseline_90mm'];inc=s['inclination_signed_deg']
 initial=m.get('live_worker_explicit_target_heights',[m.get('live_worker_explicit_target_height_m')])
 initial_changes=read(OUT/'source_comparison.json')['changes']
 worker_note='調査開始時には実機workerが0.09を明示していたが、評価作業中に別作業で0.075へ更新された。' if initial==[.09] else f'調査開始時の実機worker明示値は{initial}。' 
 text=f'''# 目標高さ75 mmにおける書籍出庫認識の再評価

## 結論

保存RGB-D全100シーンを0001→0100の順に再推論し、{s['completed_count']}/100件を完了した。全{s['target_height_verified_count']}件で実際の幾何出力にtarget_height_m=0.075を確認。認識失敗{s['recognition_failure_count']}、幾何推定失敗{s['geometry_failure_count']}。失敗例の除外や選択的な再実行・置換は行っていない。pilot（0001、0037、0100）は本評価と別保存し、集計には含めていない。

OCR照合成立{s['ocr_match_count']}/100。対象GTと選択生マスクIoU≥0.5による対象書籍選択の確認は{s['identification_success_count']}/100（{100*s['identification_success_rate']:.1f}%）。失敗{s['identification_failure_count']}、該当シーン{s['misidentified_case_ids']}。これはOCR照合成立とは別の空間的確認であり、独立した書籍IDの意味的再注釈を100件行ったわけではない。GTが正解対象書籍に対応するという前回評価の対応付けを引き継いでいる。

## 入力・モデル・実装の同一性

基準はanalysis/recognition_offline_current_20261210のみ。11/30以前の旧評価結果は評価基準に使っていない。前回manifestのシーン順、book_index、target_title、実測幅を前回結果CSVとも全100件照合。RGB100、filtered Depth100、GT100、metadata100、カメラ内部パラメータ・labelmap・実測幅masterの計403ファイルについて前回記録とSHA-256一致。input_manifest.jsonに全入力と対応を保存した。

SAM3およびPP-OCRv5モデル関連30ファイルのSHA-256が前回manifestと一致。背表紙重みSHA-256は`966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d`。ファイル名のck16だけからepochを判断していない。専用SAM3プロセスを新規起動し、loaderが期待SHAを検証したディスク重みをロード。CUDA readinessを確認し、モデル再ロードなし、本評価のサービス要求増分100を確認した。

前回記録から認識関連141 Pythonファイルを照合した。開始時差分は{len(initial_changes)}件で、詳細はsource_comparison.jsonに記録。共通認識処理の差分は0件。共通認識コード・重み・既存評価結果は本作業で変更していない。

## 実機75 mm条件との整合性

実機経路はretrieval_100test_worker.py→experiment_recognition.pyの撮影wrapper→共通offline API。本評価はこの同じoffline APIに保存済みRGB-Dを供給し、target_height_m=0.075を明示した。refine_only、depth_processing_mode=legacy、depth_merge_tolerance_raw=30、OCR threshold=40、幅slice_minmax_median等の既定値を維持した。

{worker_note}最終AST確認の指定値は{v['live_worker_target_heights']}。差分全体をlive_worker_change.diffに保存した。高さ・表示・要求高さの記録に加え、実験条件の事前検証、保存先raw_captures、サービス状態記録が追加されている。共通認識アルゴリズムに変更はない。新実機manifestに含まれる共通認識関連{v['live_manifest_comparison'].get('common_sources_compared',0)}ファイルを照合し、差異{len(v['live_manifest_comparison'].get('source_mismatches',[]))}件。設定比較はconditions_comparison.csv。これらの実機管理処理はオフライン計測区間には含めない。

別作業の変更報告はanalysis/retrieval_100test_target_height_75mm_20261211/REPORT.md。75 mm実機実験は準備時0/100・未開始と記録されている。新規13テストは通過、全体115件中2件の既存失敗が残るとの報告があり、本オフライン認識成功によって実機管理・追跡を含む全テストが通過したとは扱わない。新しい実機条件manifestの照合はfinal_validation.json/live_manifest_comparisonおよびlive_experiment_conditions_snapshot.json（存在した場合）を参照。これはソースと保存条件の整合確認であり、新たな実機動作の証明ではない。既存90 mm実験を75 mm実験として扱っていない。

## 認識・幾何条件

SAM3→PP-OCRv5とマスク対応付け→書籍名類似度→孤立成分補正→Depth中央値周辺の±30 raw範囲処理→RANSAC（距離8 mm、n=3、1200反復）→PCA→下端・長手方向目標点→SAM2互換の幅のみ推定という同じ共通経路を実行した。OCRはCW90基準にOpenCVの0/+30/−30度を加えるため、原画像に対する時計回り90/60/120度の3画像に相当する。各シーンのGPU OCR、非キャッシュworker、回転を検証した。

Depth入力は保存済みfiltered配列をそのまま使用し、RealSenseフィルタの再適用を行わない。rs.pipelineとdepth_filter_like_viewerは評価プロセス内で例外を出す禁止関数に置換した。refine_onlyでDepth flattenは無効。カメラ・ハンド・マニピュレータ・ROSプログラムは起動していない。

下端はRANSAC後点群の長手方向射影0.5パーセンタイル。origin_m+bottom_longitudinal_m×book_up_vectorを下端基準点としてCSVへ保存した。これは実測した底面の単一点ではなく、推定した下端基準平面と長軸の交点である。長手方向はカメラ+Y向きに符号を統一。75 mm±3 mm帯内のカメラX最小点を選択し、候補なしの場合は±5/8 mm、さらに最近傍12 mm以内の既存フォールバックを使う。

## 75 mmの評価結果

- IoU：{stat(s['iou'])}。有効予測マスク{s['mask_valid_count']}/100。
- IoU≥{T_PLACEHOLDER}：{s['iou_threshold_count']}/100={100*s['iou_threshold_rate']:.1f}%。IoU≥0.90：{s['iou_ge_0_90_count']}/100={100*s['iou_ge_0_90_rate']:.1f}%。これらは実機出庫成功率ではない。
- 幅絶対誤差mm：{stat(s['width_absolute_error_mm'])}。
- 幅符号付き誤差（推定−実測）の平均：{fmt(s['width_signed_error_mm']['mean'])} mm。RMSE：{fmt(s['width_rmse_mm'])} mm。
- カメラXY推定傾き：{fmt(inc['min'])}〜{fmt(inc['max'])}度、有効{inc['count']}。絶対値：{stat(s['inclination_absolute_deg'])}度。実測傾きや傾き推定誤差ではない。
- 実選択高さ−75 mm：{stat(s['selected_height_minus_setting_mm'])} mm。絶対偏差：{stat(s['selected_height_absolute_deviation_mm'])} mm。
- 目標点成功{s['target_success_count']}/100、拡張帯・最近傍フォールバック{s['fallback_count']}件。
- 認識時間：{stat(s['recognition_time_s'])}秒。

設定と選択高さの差は推定下端・長手方向基準の離散点選択による偏差であり、実測把持点に対する位置誤差ではない。全件の下端、長手方向、選択高さ、3D/画像目標点、許容帯、フォールバックはrecognition_results.csvおよび各シーンのsam3_refined_sam2_width_result.jsonに保存した。

## 90 mmとの比較

{(OUT/'comparison_table.md').read_text()}

SAM3候補マスクの画素一致{c['same_sam_candidate_masks_count']}/100、選択生マスク一致{c['same_raw_mask_count']}/100、補正後マスク一致{c['same_prediction_mask_count']}/100、選択OCR文字列一致{c['same_ocr_text_count']}/100、PCA入力点群ファイル一致{c['same_pca_cloud_count']}/100。IoU変化{c['iou_change_count']}、幅変化{c['width_change_count']}、推定傾き変化{c['inclination_change_count']}件（IoU判定許容1e−12、幅mm・傾きdegは1e−9）。

- 3D目標点移動量：{stat(c['target_displacement_3d_mm'])} mm。
- 90 mm時長軸へ射影した符号付き変位（75−90）：{stat(c['target_longitudinal_displacement_mm'])} mm。
- それぞれの推定下端からの選択高さ差：{stat(c['selected_height_delta_mm'])} mm。
- 同じ新規点群とPCA方向で高さだけを変更した3D移動量：{stat(s['exact_saved_depth_controls']['height_only_newcloud_displacement_mm'])} mm。
- 新規点群の75 mm再選択と保存75 mm点の差：{stat(s['exact_saved_depth_controls']['saved75_vs_restored75_mm'])} mm。
- 新規点群で90 mmを再選択した点と前回90 mm保存点の差：{stat(s['exact_saved_depth_controls']['rerun90_vs_baseline90_mm'])} mm。

同一点群の追加解析は原因切り分け用であり、100シーンの再推論結果を置換していない。目標高さはマスク・幅・傾きの選択条件へ入力されず、幅互換処理でも目標点とrollは保存される。上記の固定点群比較から高さ変更の寄与と点群/PCAの再推論変動を区別する。設定差15 mmでも実点の選択帯・端点選択のため3D距離が一律15 mmにはならない。ASCII PLYはメートル値を小数6桁に丸めるため、単純なPLY再選択では0036だけ選択点が1.172793 mmずれた。これは75 mm本評価の誤差ではなく、追加解析での保存精度の影響である。そこで各PLY点の画素座標を復元し、保存Depthと内部パラメータから共通実装と同じ式で倍精度座標を再構成した。200点群の全点でPLYへの丸め往復一致と画素の一意性を検証し、保存されたinlier順・PCA方向を保持した。RANSACやPCAの再実行は行っていない。旧90 mm点と新75 mm点はすべて完全一致で再現でき、新点群で選んだ90 mm点も旧90 mm点に全件一致、旧点群で選んだ75 mm点も新75 mm点に全件一致した。したがってこの100件の目標点変化は高さ変更で説明できる。丸めPLYの診断はsame_cloud_height_controls.csv、正式な精度確認はexact_saved_depth_height_controls.csvとprecision_control_summary.jsonに分けて保存した。

傾き変化の2件は0018（+0.002772874度）と0034（+0.003486725度）。マスクと中央値範囲処理後Depthは同一だが、RANSAC採用点数がそれぞれ14787→14784、20690→20682へ変化した。PCAと傾きは高さ選択より前に計算されるため、高さ変更に起因する差ではなくRANSAC再実行のinlier変動である。これらの微小差は今回の75/90 mm目標点選択結果には影響しなかった。

## 時間と実行環境

前回と同じ境界でperf_counterを使用。保存RGB-D配列が親プロセスで利用可能になった後から共通認識API返却まで。OCR起動・モデル初期化・推論・終了、SAM3推論と通信、マスク補正、Depth/RANSAC/PCA/幅/目標点、共通処理中の保存を含む。SAM3の事前ロード、撮影、GT読込/IoU集計、評価画像・CSV保存は除外。OCRワーカー終了後の不在を100件確認した。ログ中のPaddle SIGTERMメッセージは評価側によるシーンごとのOCR終了に伴うもので、成功判定や例外は別記録した。

CPUはIntel Core Ultra 9 275HX（OS可視24 CPU）、GPUは前回と同じNVIDIA GeForce RTX 5070 Ti Laptop GPU（12227 MiB）、OS可視RAMは66846830592 bytes（約62.256 GiB）、Ubuntu 22.04.5 LTS。認識親Python 3.10.12、SAM3 Python 3.12.13/PyTorch 2.10.0+cu128、OCR Python 3.10.12/Paddle GPU 3.2.2/PaddleOCR 3.3.2/PaddleX 3.3.12。前回記録された全パッケージのバージョンは一致（environment_comparison.json）。OpenCVは複数distributionが登録されているが、親環境で実際にimportされる版は4.13.0（parent_runtime.json）。詳細なCPU/GPU/RAM/OS、Pythonとパッケージはenvironment.json。今回は既存SAM3サービスが停止していたため専用18765ポートで同じサービスを起動し、同じ固定画像warmupと3シーンpilot後に測定。前回は既存稼働サービス8765の再利用。初期化時間は両方で計測外だが、GPUの熱・クロックや先行処理の状態までは統制していない。時間差を目標高さ変更だけによる高速化・低速化とは解釈しない。

## 保存物・検証・再現

全100シーンはfull/、目標点比較100枚はtarget_comparisons/。橙が90 mm、水色が75 mm。全件コンタクトシートcontact_sheet_all_100.jpg、固定の代表抽出規則によるcontact_sheet_representative.jpgを保存。各シーンに入力RGB、GT、予測、GT比較、対象認識、幅推定、目標点画像を保存した。

recognition_results.csv、recognition_summary.json、comparison_90mm_75mm.csv、target_point_comparison.csv、book_inclination.csv、same_cloud_height_controls.csv、exact_saved_depth_height_controls.csv、paper_table.md/.tex、evaluation_manifest.json、input_manifest.json、評価スクリプト、実行ログを保存した。Table Vの元PDF p.7を確認し、Scenes→Title match→IoU統計→幅統計→閾値→到達率→時間の順と元の丸め桁を維持した。表の「認識成功率」は意味を明確にするためIoU閾値到達率と表記した。

final_validation.json：保護対象{v['protected_count']}ファイル。前回90 mm結果の変更なし={v['baseline_90mm_files_unchanged']}、入力変更なし={v['input_files_unchanged']}。開始後の実機worker外部更新は別記録し、「全ソース変更なし」とは記載していない。共通認識ソースの変更はない。結果保存後の追加検証はartifact_validation.jsonを参照。本作業で起動した専用SAM3は推論完了後に終了し、GPU計算プロセスの残留がないことをpost_run_process_state.jsonで確認した。

再現コマンド：

```bash
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_75mm_20261211/reproduce.py --output-root analysis/recognition_offline_75mm_REPRO_NEW
```

既存出力先への上書きを拒否。入力・重み・共通認識ソースのハッシュとGPU無使用を確認し、専用SAM3→pilot→全100件→集計→検証を実行する。再現時も実機や別GPU処理が動いている場合は実行しない。新規サービスは自分で開始したプロセスだけ終了する。
'''
 (OUT/'REPORT.md').write_text(text.replace(T_PLACEHOLDER,str(s['iou_threshold'])))
T_PLACEHOLDER='FULL_PRECISION_IOU_THRESHOLD'
if __name__=='__main__':main()
