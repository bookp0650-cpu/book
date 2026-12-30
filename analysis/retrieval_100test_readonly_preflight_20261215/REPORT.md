# 正式75 mm書籍出庫実験・開始前読取り監査

確認日：2026-12-15（JST）。プロジェクト：`/home/book/pro_book_SAM3/pro_hand_book_python`。
対象：`captures/thesis/manip_100test/script/retrieval_100test.py`、正式保存先：`captures/thesis/manip_100test_75mm_20261211/`。

## ① 正式実験の開始可否

**判定：修正が必要。現在のまま正式実験を開始しない。** 実験は0/100・0試行、Pendingなし、復元確認待ちなし、次回001「簡単実践ロボットシミュレーション」で保持されている。75 mm・最大4試行・成否管理の専用コードは固定時と一致するが、下記の開始阻害要因がある。

1. **固定条件との不一致により、現行の起動前検査が拒否する。** 固定158ソース中7変更、ソース収集対象5追加、master内容変更、環境収集項目追加を確認。ハードウェアをimportしない `validate_prepared()` 単体の読取り検査も `Frozen experiment conditions/source/model changed; refusing to mix results (do not edit the frozen manifest)` で停止した。通常起動自体は実行していない。根拠：`experiment_conditions.py:177–192`、`retrieval_100test.py:48–57`、[条件比較](evidence/condition_check.json)。
2. **把持動作が変更されている。** 共有 `HandBook_Retrieval.py` は把持後の即時Torque OFFから、現在位置を3秒間非同期保持してからOFFする実装へ変更されている。正式workerが直接使用する経路であり、単なるログ変更ではない。非同期エラーは標準出力に出るが元のgrasp呼出しには返らない。安全機能・物理条件が以前と全て同じとは判定できない（同ファイル:103、:205–246、:1749–1760）。
3. **保存先の完全分離は未達。** 正式CSV・journal・RGB-Dは指定rootに分離されるが、`captures/retrieval_log.ods` と `captures/j1_current_summary.csv` / `j1_current_summary_v2.csv` は共有ファイルへ追記する。新旧ログを一切混在させない要件には変更が必要（worker:276–405、`experiment_arm.py:138–185`）。今回追記はしていない。
4. **補正後RGBがない。** 補正前後画像による論文掲載を必要とする場合は、開始前に追加保存が必要。`99_final_rgb.png` はリーチング・開口後、Y補正前である。TCP移動量ログを画像の代替証拠としない。
5. **途中の正常終了専用操作がない。** `--pause` / `Q` / `--stop-after` は未実装。Ctrl+Cは緊急停止後 `os._exit(1)` でfinallyを飛ばす。worker残存・ロック保持が再発しない保証はなく、運用と必要な終了機能の見直しが必要。

**開始前に確認が必要：** 現在のSAM3は稼働しているが、12月11日のロード証跡PIDとは別PIDで `/load-proof` は404。現在のモデルパス・CUDA・strict loadは確認できたものの、そのPIDのロード時SHA証跡は未確認。全書架と左右ブックエンドを含む現場画角、追加6冊のID別実測幅、実接触0 mmの根拠も未確認。

調査では既存コード・設定・計画・ログを変更せず、新規の本analysisディレクトリだけに報告と読取り診断を保存した。カメラ、xArm、Dynamixel、推論、サービス起動停止、既存プロセスへのシグナル送信、ロック削除は実施していない。モックは/tmpで実行し、親テストプロセスには実機モジュールimport・ネットワーク・/tmp外書込みを拒否する監査を付けた。実機動作の証明ではない。

## ② 実験条件の確認結果一覧

以下の短縮名は `captures/thesis/manip_100test/script/` 配下を指す：W=`retrieval_100test_worker.py`、R=`experiment_runtime.py`、C=`experiment_conditions.py`、T=`experiment_tracking.py`、A=`experiment_arm.py`、E=`experiment_recognition.py`、J=`experiment_adjudication.py`。行番号は今回確認した現行コード。

| 確認項目 | 結果・実効条件 | 根拠 |
|---|---|---|
| 20種類×5回、100タスク | 一致。ISBN20種類、001–100連番、各5行、master順に同一書籍5回連続 | R:18–20、:91–104、固定plan、condition_check.json |
| 登録順・書名・ID・実測幅 | 現在のmasterも20冊で、この4項目は一致 | `master_json/master_20260216.json`、固定experiment.json |
| master全内容 | **不一致**。1冊目のbookshelf_IDが `1-1-1-1`→`1-1-2-1`。他19冊は一致。設定は20冊masterを参照 | `Retrieval_integration.yaml:8`、master:5、R:413–418 |
| 固定plan | SHA一致、変更なし。`2391c78b65cb3d7d2cc8d85219d50b3e2063c05dfcd023ad10f074389657a53c` | condition_check.json |
| 目標高さ | 初回・全再試行の同一ループ内で `target_height_m=0.075` を明示 | W:727、:768–775 |
| 下端・方向 | RANSAC後点群のPCA長軸をカメラ+Y方向に統一し、長軸射影0.5 percentileを下端基準とする | `modules/grip_point.py:6–62` |
| 実際の選択位置 | 75 mm±3 mm帯内でcamera X最小の実点。候補なしは±5/8 mm、最近傍12 mm以内のfallback。全点が厳密75.000 mmではない | grip_point.py:86–148 |
| ROCとの高さ一致 | ROCは `_depth_and_pca()` に高さを渡さず、現行既定0.075 mを使用 | `Retrieval_integration_ROC.py:454–466`、median-depth:329 |
| 最新75 mm認識実験との高さ一致 | `evaluation_manifest.json/settings/target_height_m=0.075` と一致 | `analysis/recognition_offline_75mm_20261211/` |
| SAM3モデル・ディスク重み | パス・SHA一致。認識評価manifestのSAM3/OCR関連30ファイル全件SHA一致 | condition_check.json |
| OCR計算 | book OCRの3角度・閾値40・照合方式は維持。worker差分はbarcodeモードの縮小1920→960。クライアントはprewarm再利用・終了補助が追加され、ファイル完全一致ではない | OCR/only_one_tilted.py:545–553、OCR/paddle_ocr_worker.py:435、ocr_worker_client.py:124–274 |
| OCR実効経路 | 正式workerはprewarmを呼ばず、book認識要求で通常起動。GPU・各認識後reloadを指定。旧版と同じ認識結果・時間を新規推論で実証したわけではない | W:37–45、median-depth:599–615、ocr_worker_client.py:281–285、:517–519 |
| マスク補正・Depth・幅・傾き | refine_only、legacy、±30 raw帯、RANSAC 8 mm/n=3/1200、SAM2互換slice_minmax_median幅。median-depth差分は末尾空白のみでAST一致 | common width:52–88、median-depth:329–478、保存diff |
| FB追跡誤差 | `<1.7 px` の特徴点を採用 | T:236 |
| 背景による連続予測 | 最大4フレーム。PREDICTEDでの終端補正は不可 | T:50、:255–263、W:468以降 |
| 補正基準距離 | 固定185 mm。RealSense実測距離ではない | T:24、reference_error_mm.json/fixed_depth_mm |
| 最小補正 | abs(ΔY)>=0.10 mmで動作、未満はskip | W:123、:1068、:1123 |
| 最大補正 | abs(要求ΔY)>=10 mmで補正・挿入を行わず再試行。10 mmでクリップしない | W:122、:522–523、:1017–1057 |
| 補正回数 | 1物理試行につき最大1回。1タスクには最大4試行があるため、タスク全体の最大1回ではない | W:727、:1068–1127 |
| J1異常電流 | 絶対電流>2.8 A、1サンプルで発火。呼出しは閾値引数を省略し専用Aの既定値を使用 | W:1150–1157、A:15–18、:547–568 |
| 空把持 | grasp戻り値positionが3200～3800（両端含む） | W:1271–1289 |
| その他停止・退避 | 専用worker/arm/retry_capture/monitorは固定SHA一致。共有graspの変更があるため全体不変は不可 | frozen_source_differences.json |

### 呼出し引数の追跡

`W:769(target_height_m=.075,sam_device='gpu')` → `E:156–164(target_height_mをそのまま渡す)` → `get_book_points_sam3_refined_sam2_width.py:77–88(mode='refine_only', target_height_m=.075, ocr_threshold=40, depth_merge_tolerance_raw=30)` → `get_book_points_sam3_refined_median_depth.py:724–738(_depth_and_pcaへ転送)` → 同:474–478 → `modules/grip_point.py:6`。

幅モードはwrapperの既定 `slice_minmax_median`。legacyではmeasured_only用引数を追加せず、共通下流のlegacy既定を使う。ライブ撮影は1280×720、6 fps、10フレーム破棄、depth-to-color alignと既存フィルタ後の配列。保存RGB-D認識評価は既にfilteredの配列を入力し、RealSenseフィルタを再適用しない。したがって下流の計算条件は対応するが、撮影の有無と認識時間の区間は同一ではない。

### 固定条件からの差分

| ファイル／項目 | 現在の差分と正式経路への影響 |
|---|---|
| `Dynamixel_win_pro_hand_book/HandBook_Retrieval.py` | 3秒非同期把持保持と予約キャンセル／失敗時OFF処理。正式graspに直接影響。非同期OFF失敗はprintのみでjournalへの通知なし |
| `detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_worker.py` | barcode OCRだけ最大幅1920→960。正式book OCRにはこの分岐を使用しない |
| `.../ocr_worker_client.py` | prewarm/reuse/cleanup/abort追加。book OCR経路も通る共通関数が変更。正式workerからprewarm呼出しなし |
| `.../get_book_points_sam3_refined_median_depth.py` | target_height_m行の末尾空白削除のみ。AST一致、計算変更なし |
| `xarm7/control/xarm7.py` | 一般用電流監視挿入にinsert_dx_mm引数とmoveL_relative呼出しを追加。正式実験はAのoverrideを使用し、従来moveL_to_insert_right/left→INSERT_DX=87 mmを維持。今回の比較テスト不一致の原因 |
| `xarm7/control/move_to_container_test.py` | BOOK_CAPTURE -210→-170、コンテナZ+40 mm、play_direct引数変更。正式workerではimportのみでクラスを使用しない |
| `xarm7/control/xarm_init_to_capture_integration.py` | 撮影／コンテナのIK・Z補正と到達検査追加。正式workerはWaypointPlayerNodeを生成しない（W:1648–1650） |
| ソース5追加 | Storage_SAM3_image_merge.py、Storage_SAM3_merge_geometry.py、get_book_points_sam3_refined_median_depth_storage.py、get_book_points_sam3_refined_sam2_width_storage.py、xarm7/control/capture_pose_ik.py。glob収集のため未使用ファイルも起動不一致になる |
| 環境収集 | BOOK_CAPTURE_IKという収集キーが追加（値は未設定）。既存値の変更とは異なるが辞書比較では不一致 |
| master | 上記1冊目棚IDの変更。登録側は全書籍辞書のcanonical JSONをhashするため、書名が同じでも拒否する |

7ファイルすべてについて**固定SHAと一致する旧コピー**を見つけ、[diff](evidence/)を保存した。古い日付のコピーでもSHA一致を確認してから比較した。現在の条件JSONそのものは固定時の `9f133d61f0312a78689c6dd31a548abc3dbd462360ed71155cff669365b77d12` と一致。

masterファイルの現在SHAは `656aa9594e08f9014f3c33cf8a18f29470c7d7dc8289cf596b2eeebe92270192`、固定条件のファイルSHAは `6af0f5aedfb82f5293c631b80191a1c7289d36375e444f2e8456a1e09c730dbe`。experiment.jsonのmaster_sha256は整形済みJSONの署名なので、ファイルSHAと直接比較しない。

**`--refreeze`で今回の差分をそのまま承認できるわけではない。** C:225–236は物理条件・master・環境の変化、および管理6ファイル以外のソース変更を拒否する。固定manifestを手編集して検査を回避しない。復元する版の選定、共有変更を隔離する方法、または新条件として検証・固定する方法は、別の実装作業として判断が必要。

### 成功・再試行・記録規則

| 規則 | 確認結果・根拠 |
|---|---|
| 1タスク＝指定1冊、初回+3再試行 | W:120、:727。3事象が同じinsert_attemptを消費し最大4回 |
| 電流・空把持・abs補正>=10 mmのみ自動再試行 | W:1017–1057、:1167–1259、:1284–1356。認識／終端追跡失敗は同じ自動retryには入らない |
| 停止・退避を完了して再撮影 | A:562–568の停止・退避、空把持の既存退避、補正上限のretreat_before_insertion→停止／到達確認。次試行冒頭W:748–755でreturn_to_initial_capture |
| 撮影姿勢の位置・姿勢検査 | retry_capture.py:118以降、位置5 mm・角度1°、monitor/stopped/SDK return検査。不成立なら撮影へ進まない |
| 新RGB-Dで認識から再開 | E:38–76で新pipeline/frames、W:761–775。request UUID・フレーム番号・取得時刻・hashで照合。前試行画像の再利用を拒否（R:871–909） |
| 認識・追跡失敗／上限で成功登録不可 | J:11–31、R:621–671。既知失敗はY拒否履歴を保存しNのみ、入力中断ならPending |
| 完全出庫・所定位置保持 | 操作者の実物観察によるY/N。プログラム正常終了だけでは成功確定しない。誤出庫・落下はN |
| 1タスク1件の最終成否 | results.csvはtrial_idで1件、attempts.csvはtrial_id+attempt_idで1件（R:510–528、:593–619） |
| 訂正履歴 | adjudications/event.json、証拠コピーSHA、before/after、original_decision・decision_history。最終試行だけ訂正、既知失敗のY化禁止（J:administrative_decision） |
| 事後手動再試行 | 確定済み番号は選ばず、管理操作は成否のみ。未完了を物理再実行する機能なし。外部での手動試験を自動retryへ転用しない |
| Pending／再開番号 | 最小未確定ID。Pendingまたは復元待ちが新動作を止める（R:265–284、:397–400）。unknownはawaiting_evidence |
| 欠損・重複対策 | 予約UUID、連番検証、journal-first、fsync/atomic replace、コピーSHA、重複ID拒否、途中CSV修復はlock下のみ。途中停止でも全ログが必ず完成する保証ではなく、未完了を検知して止める設計 |
| 外部中断 | 証拠でN確定する場合も分母に含む。原因不明をexternal_interruptionへ自動分類しない。Pendingがあれば100件完了としない |

正式規則原本と正式保存先コピーのSHAは一致：`ad720aad103a2e724e9385df511a108c76d02c6edc8b0cd2c7b1472f9a2032e4`。12月11日の初期preflight報告にあった「失敗時Y可能」は、その後のformal_managementで修正済みで、現行専用コードでも拒否を確認した。

## ③ 論文に必要なログの保存状況一覧

**この表は現行ソースの保存仕様であり、正式実験の生成済みログ一覧ではない。正式系列は未開始。** 各処理に到達し正常に保存できた場合の仕様で、撮影前の障害では画像なし、認識失敗では後段の幾何ログなし、強制終了ではメモリ中の電流や終端画像が未保存となり得る。

パス略記：F=`captures/thesis/manip_100test_75mm_20261211`、G=`F/trials/<trial_id>_<日時>_<UUID>`、S=`G/<attempt_id>`。試行実行中は `F/raw_captures/<trial_id>_A<attempt_id>_<日時>_<UUID>_live_sam3_refined_sam2_width` に保存し、終了時にSへコピーしてSHAを照合する。初回画像は `G/1/after_init_rgb.png`。G/result.jsonはタスクjournal、S/result.jsonは試行resultのalias。**「直接」は値・画像を保存、「算出」は保存値から事後計算、「なし／一部」は不足を表す。**

### 実験管理

| 項目 | 保存区分 | ファイル・項目名 | 単位 | 保存タイミング／根拠 |
|---|---|---|---|---|
| 実験番号・書籍名・ID | 直接 | F/experiment_plan.csv、G/result.json、F/results.csv / trial_id, book_title, book_id, book_index, repetition | 番号、ISBN、文字列 | 事前計画／予約／結果確定、R:91–104,470–507 |
| 試行番号 | 直接 | F/attempts.csv、S/attempt_result.json / attempt_id, attempt | 1–4 | 予約・試行終了、R:497–507,556–590 |
| 試行ごとの成否 | 一部直接 | S/attempt_result.json / row.program_status, details.failure_events、F/attempts.csv / program_status | 状態文字列 | 各試行終了。各試行に独立した操作者manual_success列はない。program successを物理成功と同一視しない |
| タスク最終成否 | 直接 | F/results.csv、G/result.json / result.manual_success | 1/0 | 停止確認後のY/N、R:621–671 |
| 試行数・再試行数 | 直接 | results.csv / attempt_count, retry_count、summary.json / total_attempt_count, total_retry_count | 回 | 最終結果／集計更新、R:121–140,593–598 |
| 再試行理由 | 直接 | 次試行S/retry_capture_return.json / retry_reason, source_attempt_id；S/recognition_capture.json / retry_reason；前試行program_status | 文字列 | retry帰還完了／撮影要求／試行保存、R:569–572,841–845,875–882 |
| 失敗原因 | 直接 | attempts/results.csv / failure_reason、G/result.json / details・attempts[].details.failure_events | 文字列 | 異常時・N入力。実際の物理原因の確定とは別 |
| 実験日時 | 直接 | G/result.json・CSV / timestamp、execution_stages[].at、capture provenance時刻、F/experiment_start.json、launches/*.json | ISO日時（ローカルTZ付き） | 予約・段階・起動。current JST環境。開始前manifestのexperiment_started_at=nullは正常 |
| 誤入力訂正 | 直接 | F/adjudications/<event_id>/event.json、証拠コピー、G/result.json / original_decision, decision_history | 日時・SHA・判定 | 証拠付き管理操作時。attempts.csvの元試行は変更しない |
| 中断・復元 | 直接 | G/result.json / phase, halt_reason, restoration_confirmed | 状態・bool | checkpoint・入力中断・復元確認 |

### 認識結果

| 項目 | 保存区分 | ファイル・項目名 | 単位 | 保存タイミング／根拠 |
|---|---|---|---|---|
| 初期RGB | 直接 | S/after_init_rgb.png | 1280×720、8 bit BGRをPNG保存 | 各試行の新規撮影、E:75。認識失敗前でも撮影成功なら残る |
| Depth配列・可視化 | 直接 | S/after_init_depth.npy、after_init_depth_raw.npy、depth_raw_visualization.png | uint16 counts、depth_scale m/count | E:76、共通median-depth:596–597。「raw」という名でもライブではalign・filter後入力のコピー |
| 内部パラメータ・取得証跡 | 直接 | camera_intrinsics.json、realsense_capture_metadata.json、recognition_capture.json / fx,fy,ppx,ppy,depth_scale,frame_number,rgbd_acquired_at | px、m/count、ms、日時 | 撮影後／認識返却後、E:78–124、R:885–909 |
| 対象背表紙マスク | 直接 | original_prediction_mask.png、selected_mask_refined.png、selected_mask_refined_overlay.png | 画素、二値 | SAM選択後／補正後、median-depth:627,693–710 |
| 対象外SAM3マスク | 直接 | sam3_service_masks.npz / masks, boxes, scores；sam3_all_masks_overlay.png | 二値、px、score | SAM応答時、service/client.py:83–98。検出された候補のみで全実在書籍を保証しない |
| OCR結果 | 直接 | ocr_result.json / rec_texts, rec_scores, dt_polys, rec_polys, per_angle_ocr | 文字列、score、px | book OCR終了時。対象以外の検出文字も含む |
| 書籍同定結果 | 直接 | similarity_scores.json / query, threshold, scores；sam3_refined_sam2_width_result.json / query, selected_mask_index, selected_ocr_text, selected_ocr_confidence | score、文字列、index | 照合／認識終了。対象名との類似度であり、全候補のISBN確定一覧ではない |
| 推定書籍幅 | 直接 | sam3_refined_sam2_width_result.json / pred_book_width_mm, width_info；attempts.csv / estimated_book_width_mm | mm | 幅計算終了・worker返却、common width:133–148、R:808–814 |
| 推定傾き（論文用） | 直接 | sam3_refined_sam2_width_result.json / target_longitudinal.book_tilt_camera_xy_deg | deg | PCA長軸 atan2(up_x,up_y)。カメラXYに対する推定で、重力鉛直からの実測角ではない。median-depth:164–170 |
| 認識raw roll | 直接 | 認識JSON / roll_rad；attempts.csv / estimated_book_roll_deg | rad／deg | workerでdeg変換、R:808–813。上記の傾きとは定義が違う |
| 動作用roll補正角 | 直接 | adjusted_roll.json / adjusted_roll_rad, adjusted_roll_deg；experiment_tcp_target.json / adjusted_roll_deg | rad／deg | W:866–888で補正後。±90°以内のraw rollは0にする既存規則 |
| ハンド開口指令幅 | 直接 | attempts.csv / commanded_gripper_opening_mm；S/attempt_result.json / details.gripper_opening.requested_width_mm, status | mm | open_until_width呼出し前／正常返却後、R:816–824。内部校正前の引数で実際の爪間隔ではない |
| 三次元目標点 | 直接 | 認識JSON / point_3d, target_longitudinal.target_xyz_m；experiment_tcp_target.json / xyz_mm | camera m／robot mm | 認識・座標変換後、W:898–925 |
| 要求高さ・選択高さ | 直接 | G/result.json / attempts[].details.requested_target_height_m；認識JSON / target_longitudinal.target_height_m, selected_height_from_bottom_m, fallback_method | m、文字列 | 認識要求時／PCA目標選択後 |
| 手先目標位置姿勢 | 直接 | experiment_tcp_reaching.json / final_grasp_target_pose, commanded_tcp_pose, approach_pose_before_motion, actual_tcp_pose_after_motion, approach_sdk_return | [mm,mm,mm,rad,rad,rad] | リーチングdiagnostic callback、W:959、R:826–832、xarm7.py:775–800 |

### 位置補正

| 項目 | 保存区分 | ファイル・項目名 | 単位 | 保存タイミング／根拠 |
|---|---|---|---|---|
| 特徴点追跡結果 | 一部直接 | tracking/raw/<name>.npz / target_points_xy, background_points_xy；同.json / status,target_inliers,background_inliers；tracking_summary.json | px、点数、状態 | 開始・中間・終端。全フレームの点ID別連続軌跡ではない。T:984–999 |
| 追跡開始画像 | 直接 | tracking/raw/00_start_rgb.png、00_start_mask.png、00_start.npz；tracking/00_tracking_start.png | px | 初期位置合わせ後、T:1040–1041 |
| リーチング中画像／動画 | 一部直接 | tracking/raw/01_reaching_rgb.png等、tracking/01_reaching.png等 | px | 0.7秒間隔・最大5中間枚。短い動作では少ない。動画・連続全フレームは保存しない（T:48–49,1143–1147） |
| リーチング終了画像 | 直接 | tracking/raw/99_final_rgb.png、tracking/99_before_input.png | px | 到達・開口後、stop要求後のRGB-D3組を取得した終端。**Y補正前**（T:1188–1202、W:975–994） |
| 更新後背表紙マスク | 直接 | tracking/raw/99_final_mask.png、各snapshot mask.png | 二値画素 | 対象／背景flowで更新された終端mask、T:990 |
| 推定書籍端 | 直接 | tracking/final_rectangle_fit.json / rectangle；reference_error_mm.json / current_line_x_of_y, edge_refinement | px・直線係数 | 終端mask矩形＋画像端補正、T:1203–1228 |
| TCP投影点 | 直接 | tracking/reference_error_mm.json / tcp_projection.uv_raw_px, uv_display_px, point_in_camera_mm；101_final_reference_error_mm.png | px／mm | 終端補正量算出時。撮像範囲外の投影点を拡張画像に描く場合あり |
| 画像上位置誤差 | 直接 | attempts.csv / error_px；reference_error_mm.json / signed_mean_perpendicular_distance_px, raw_signed_gap_px | px（符号付き） | 補正計算前、W:996–997。端補正前rawと採用値を区別 |
| 要求／指令補正量 | 直接 | attempts.csv / commanded_delta_y_mm；tracking/reprojection_y_correction.json / delta_robot_y_mm,requested_delta_y_mm | mm（robot Y） | 計算完了／上限判定時。上限時の「commanded」列は要求値で**動作未実行**（W:1012–1022） |
| 補正前後の実TCP | 直接 | tracking/reprojection_y_correction.json / pose_before_mm_rad, pose_after_mm_rad；CSV / tcp_y_before_mm,tcp_y_after_mm | mm／rad | 実コマンド直前・復帰後、R:922–943。未実行・取得失敗では欠測 |
| 実補正移動量 | 直接（保存時に算出） | CSV／補正JSON / actual_delta_y_mm,abs_actual_delta_y_mm,correction_deviation_mm | mm | afterY−beforeY、偏差=指令−実測（R:939–943）。スキップを自動的に0測定としない |
| 補正後RGB | **なし** | 該当なし | — | trackerは補正前に停止しpipeline終了。補正後はTCPのみ取得（W:979,1097–1100、T:1278–1285） |
| 補正後画像誤差 | **なし** | 該当なし | px | 前後TCPからの移動量は得られるが、補正後の見かけの残差・接触・書籍移動は検証できない |

### 動作・異常検知

| 項目 | 保存区分 | ファイル・項目名 | 単位 | 保存タイミング／根拠 |
|---|---|---|---|---|
| J1電流時系列 | 一部直接 | S/j1_current_log_<日時>.csv / elapsed_sec,j1_current_raw,j1_current_abs；experiment_insert_diagnostics.json / joint_samples[].elapsed_s,currents_A[0] | s、A | **挿入監視区間のみ**、既定sleep 0.02 s。全出庫動作の連続電流ではない。正常／閾値／timeout終了時、A:103–130,298–300 |
| 最大絶対電流 | 直接 | 上記CSV冒頭 / max_j1_current_abs；診断JSON / max_abs_currents_A[0]；details.insert_result.max_j1_current_abs | A | 挿入終了／試行保存、R:573–579 |
| 異常電流検知 | 直接 | attempts.csv / current_threshold_detected；診断JSON / current_threshold_detected,j1_threshold_A,required_count；insert_result.reason | 1/0/null、A | 異常時／返却時。未監視を0としない |
| 空把持判定 | 直接 | experiment_grasp_result.json / empty_grasp；attempts.csv / empty_grasp_detected | bool／1/0/null | grasp返却直後、W:1275–1278、R:911–919 |
| 把持時モータ位置 | 直接 | experiment_grasp_result.json / position,reason（grasp戻り値） | encoder count | 把持停止検出後の位置read。モータ位置の全時系列ではない |
| 停止／退避結果 | 一部直接 | experiment_insert_diagnostics.json / events[].operation,status,sdk_return；S/attempt_result.json / details.correction_limit_retreat,insert_result,failure_events | SDK値、mm/rad、状態 | 電流／補正上限の停止退避時。一般SIGINT・全停止経路の完了を一律に永続化する記録はない |
| 撮影姿勢へ復帰結果（retry） | 直接 | retry_capture_return.json / status,motion_called,motion_completed,sdk_return,pose_before_mm_rad,pose_after_mm_rad,position_error_mm,orientation_error_deg | bool、mm、deg | retry帰還のfinallyで記録。失敗もstatus=failed、retry_capture.py:118–183 |
| 撮影姿勢へ復帰結果（通常終了） | 一部直接 | S/attempt_result.json / details.recovery_events[].reason,target_pose_mm_rad,actual_pose_mm_rad,position_error_mm,status | mm／rad | W:602–608、R:834–839。返却後に位置誤差5 mmを検査、独立時間・一般例外時の完了証跡は不足 |
| 新3秒保持の終了／OFF確認 | **なし（永続ログ）** | printのGRASP HOLD / ERRORのみ | s、状態 | 非同期timer。通常の標準出力は自動teeされないため、成功返却後のOFF失敗を正式CSVから判定できない |

### 処理時間

| 項目 | 保存区分 | ファイル・項目名 | 単位 | 測定区間・保存タイミング |
|---|---|---|---|---|
| ライブ認識処理時間 | 直接 | attempts.csv / recognition_time_s；recognition_capture.json / recognition_time_s | s | W:765→777。撮影開始・warmup・保存・OCR起動/認識/終了・SAM/幾何を含むwrapper返却まで。チェックポイント後の時刻とは区別 |
| 保存RGB-D認識処理時間 | 一部直接 | offline_recognition_result.json / processing_seconds（最終width JSONにも継承） | s | median-depth:581→764。幅互換再計算前までの値で、75 mm評価のAPI全体perf_counterと同一ではない |
| 特徴点追跡時間 | 直接 | attempts.csv / tracking_time_s；tracking_summary.json / duration_s | s | worker版はtracker.start前→stop返却後。初期化・追跡・開口待ち・終端撮影保存を含み、純粋flow計算時間ではない。内部duration_sとも区間差あり |
| 補正量算出時間 | 直接 | attempts.csv / correction_calculation_time_s | s | W:999→1009。計画用実TCP取得を含む |
| 追跡開始→補正量算出 | 直接 | attempts.csv / tracking_to_correction_time_s | s | tracking_started→calculation_completed。補正動作時間を含まない |
| 位置補正動作時間 | 直接 | attempts.csv / correction_motion_time_s | s | W:1076→1083、同期_moveL呼出し。前TCP保存・後TCP読出しを除外。失敗／非実行はnull |
| retry時撮影姿勢復帰時間 | 直接 | retry_capture_return.json / capture_return_time_s, started_at,finished_at | s、日時 | retry_captureの前後TCP・停止確認を含む。元の退避とrecord callbackは除外 |
| 補正上限退避＋閉口時間 | 直接 | attempt_result.json / details.correction_limit_retreat.retreat_and_close_time_s | s | retreat_before_insertionの開始→finally、元のretry帰還とは別 |
| 通常終了時の撮影姿勢復帰時間 | **なし** | recovery_eventsに開始/終了時刻・elapsedなし | s | タスク全時間に含まれるが、その復帰だけの時間は厳密に分離不可 |
| 1試行の出庫所要時間 | 直接 | attempts.csv / retrieval_total_time_s | s | 試行予約直前→end_motion。認識・retry帰還・動作等を含む。最終保存、Y/N、再配架待ちは除外（R:735,783–787） |
| 再試行込みタスク所要時間 | 直接 | G/result.json / experiment_total_time_s；results.csv / retrieval_total_time_s | s | 初回予約直前→最終end_motion。試行間の保存・コピー・retry準備も含む。単なるattempt時間の和とは違う（R:593–598） |
| 入力・再配架・翌日再開を含む全拘束時間 | **厳密値なし** | timestamp・部分的なイベント時刻から一部区間は算出可 | s | 最終Y/N確定／復元の専用時刻が揃わず、日跨ぎ中断を含む統一定義の全時間は確定不可。中断試行ではtask時間もnullになり得る（R:684–698） |

表の情報は主に `S/attempt_result.json` の `row` と `details`、G/result.jsonの各attemptに残る。CSVに列がないことだけで未保存と判断しない。一方、計算可能であっても、強制終了で前後値の一方が欠けた試行を0補完しない。

## ④ 不足ログ・問題点と必要な変更案（今回は未実装）

| 問題 | 影響 | 必要な対応案 |
|---|---|---|
| 固定ソース・master不一致 | 実験開始拒否。設定上75 mmであるだけでは開始できない | 固定版との差分を採否判断し、正式経路を隔離／復元するか、承認済み新条件として別途検証・固定する。単なるhash置換は禁止 |
| 新非同期把持保持 | 出庫・退避中のハンド状態、時間、Torque OFF失敗の通知が旧条件と変わる | 採用の是非を決め、実機前の静的／モック検証と状態ログ・エラー伝達を検討。閾値一致だけで安全不変としない |
| 補正後画像なし | 補正前後の画像比較、補正後の画素残差を論文で示せない | 補正動作・到達確認後、挿入前に新規RGB（必要ならDepth/intrinsics）を取得し、例えばafter_correction_rgb.pngと時刻・frame ID・前後TCP・取得失敗状態を保存。カメラ所有権、追加撮影の時間計測境界、失敗時の規則を決める |
| 中間画像が最大5枚 | 連続軌跡や全リーチング動画は再構成不能 | 必要なら動画／連続保存とframe時刻を追加。既存5枚を全フレーム記録と表現しない |
| 通常復帰の単独時間なし | 復帰時間だけの比較表が作れない | return_to_capture_poseの前後perf_counterと返却状態をrecovery_eventsへ保存 |
| 共有ODS／電流サマリ | 新旧データが共有ファイル内で混在 | 正式系列のみにroot配下へ出力する実験専用保存先引数を設ける、または共有追記を専用経路で無効化。既存共有ログを移動・削除しない |
| 全stdout/stderrの自動保存なし | 強制終了時のtraceback、非同期保持エラー等が永続化されない場合 | supervisorで専用console logへ保存するなどを検討。teeだけでは標準化された完了判定を代替しない |
| 停止・退避の完了ログが経路で不均一 | SDK受理と物理停止／退避到達を混同しやすい | request/SDK return/実停止/実到達の各段階を分けて記録。一般SIGINT中にも保存が完了するとは保証しない |
| 途中正常終了コマンドなし | Ctrl+Cではcleanupが省略され、worker終了待ちも無期限 | タスク境界で次予約を行わず終了する操作、worker終了／FD解放の確認と記録を追加する案。動作中の強制終了を「正常終了」としない |
| 26冊幅管理表・画角が未確定 | シーン別冊数・幅合計を100件確定できる保証がない | 追加6冊を含むID・別名・実測幅・測定根拠の台帳を用意。シーン識別は実験後に行い、操作者入力は増やさない |

補正前画像 `tracking/raw/99_final_rgb.png` と補正量・前後実TCPは論文に使用可能。ただし、それで示せるのは**補正前の画像計測と指令に対するTCP変位**であり、補正後RGBによる視覚的な整列改善ではない。描画済み画像は既定180°反転、rawは非反転なので座標系を揃える。新規画像を追加する場合、保存済み補正前画像へ推定移動を描いただけの図を「補正後撮影画像」としない。

### 密配架の事後解析

| 確認項目 | 判定 |
|---|---|
| 初回RGBを100枚取得できるか | 各タスク1試行目の撮影が成功すればG/1に1枚ずつ保存される設計。現在0枚。撮影前障害／失敗時まで100枚を保証しない。rawとコピーを二重カウントしない |
| 再試行画像 | 各A2～A4も別保存。request UUID・時刻・frame番号から対応可能 |
| 全書架・左右ブックエンドの画角 | **現在の正式条件では未確認**。カメラを起動していない。1280×720指定だけでは450 mm全幅を保証しない。参考に旧001/1を見たが、左右構造物・画面端で切れた本があり、今後100シーンの全域可視性を証明しない |
| 対象以外のマスク・OCR | 全検出候補のSAM3 NPZと全OCR結果を保存。ただし未検出・遮蔽・重複・候補分割があるので候補数＝冊数ではない |
| 実測幅照合 | 対象20冊は登録ISBN・book_widthで照合可能。20冊合計314.2 mm。追加6冊の確定対応は未確認 |
| シーン冊数 | RGBを人手で確認し、ISBN／書名台帳に結び付ければ事後算出可能。見えない・識別不能は不明として残す |
| シーン幅合計 | 在架書籍IDと全幅台帳が確定した場合にΣwidthを事後算出可能 |
| 公称クリアランス | 450−Σwidth [mm]。提示された全26冊423.0 mmが全て存在する場合は**27.0 mm**。幅占有率は94.0%。これらはユーザー提供実測条件に基づく計算で、今回再実測していない |
| 対象の傾き×成否 | trial_idとattempt_idで認識JSONと結果を結合可能。初期配架の説明変数にはA1のbook_tilt_camera_xy_degを使い、最終試行角度と混在させない。認識不成功で幾何がない場合は欠測 |
| shelf_density_master_20261211.json相当 | 指定名およびdensity master名のファイルはプロジェクト検索で見つからなかった。master_json内には20冊314.2 mm、30冊456.0 mm等の幅リストがあるが、指定26冊423.0 mmの確定台帳とは一致しない。追加6冊のID・幅の組を特定する根拠なし |

**OCRで検出されなかった本を「抜かれた本」としない。** 非検出は画像・元台帳との照合を要し、冊数／幅を勝手に減らさない。27 mmという書架全体の公称余裕があっても、一部が接触0 mmで他部分に空間が集中することはあり得る。逆に公称余裕だけで実接触を証明できない。

各爪0.6 mmという条件は対象左右の挿入位置・奥行きの隙間と比較する量であり、全体27 mmを26冊で割った値、あるいは27−1.2 mmで代用できない。傾き・前後差・遮蔽・Depth穴埋めがあるため、実測幅の和は書架方向の見かけ投影幅そのものではない。「隣接が少なくとも1箇所接触」という定義を使う場合、どの接触を画像で認定できるか／実物観察の根拠を別に固定する必要がある。今回接触0 mmを画像から測定したとは報告しない。

## ⑤ 過去90 mm版から変更された内容

12月11日の3報告と保存before/after、および現行ソースを照合した。

- 高さ90→75 mmをworkerの共通認識呼出しで明示し、要求値と選択値を分離記録した。ROCの75 mmと整合。
- 正式rootを `manip_100test_75mm_20261211` にし、raw_capturesもその配下へ移した。旧90 mmツリーへの通常開始を拒否するガードを追加。正式CSV・画像・journalは独立。
- 条件・ソース・モデル・計画の固定と起動前照合、起動／サービス状態の記録を追加。
- 失敗時Y拒否、未知中断のPending保持、証拠付き訂正・解決・トランザクション復旧、正式規則v1を追加。正常なY/N/再配架Enterの回数は増えていない。
- 専用追跡・認識・電流監視・補正・再試行処理は12月11日の管理変更では保持されている。今回見つけた共有ハンド等7ファイル・追加5ファイル・master変更は**その固定後の別差分**であり、75 mm化の一部として黙って扱わない。

共有ODS／電流サマリへの追記は旧版から残る動作で、正式rootを変えただけでは分離されていない。旧90 mm結果の再集計・訂正・再解釈は本調査の対象外。

## ⑥ 実験中の操作フロー

### 通常フローと入力回数

1. 条件一致を確認後、正式rootを明示して起動する。
2. **コードは起動直後にSAM3確認、ROS、xArm、Dynamixel初期化、撮影姿勢への移動とZ補正を行い、その後でEnterを求める。** 「Enterを押すまで動かない」実装ではない。W:1631–1690がinput:1772より前で、表示文との順序に不一致がある。
3. Enterで最初の認識・自動動作へ進む。対象書籍はplanから決まり、書名を入力しない。
4. 自動retry中は追加入力なし。最大4試行後または通常動作終了後に、停止確認を通してY/Nを1回入力。成功Y、失敗Nの場合は理由入力（空欄なら既存理由）。既知失敗のYは拒否される。
5. 次タスク前に再配架・環境復元を実施してEnter。100件目確定後は復元Enterを求めず終了する（R:674）。

なお、正常経路では取出し関数から戻った後に自動開放・閉口・撮影姿勢復帰があり、その後にY/Nを求める（W:1381–1397）。所定位置まで保持できたかは動作中の観察に基づいて判定し、Y/N入力時点にまだ本を保持しているとは想定しない。

正常成功タスクはYと再配架Enter（100件目を除く）、失敗はN・理由・再配架Enter。旧90 mmとの比較で通常入力の増加なし。配架冊数・クリアランス・追加書名の入力はない。異常後のSTOP／証拠付き管理操作は通常入力とは別で、省略してよいものではない。

### 途中終了・翌日再開

**途中でexit code 0の正常終了を行う専用機能はない。** 100件完了時にはExperimentCompleteを経てmainのfinallyでgripper torque off、ポートclose、ROS node破棄・shutdownへ進む（W:1823–1851）。

現行コードでタスク確定後に中断するなら、**Y/Nと理由の保存が終わり、「書籍の再配架…Enter」待ちになった停止状態で、Enterを押さずCtrl+D**を入力する経路がある。R:1004–1005がEOFを検知してSession.halt→既存emergency_stop→ExperimentHalt、Wのfinallyを通って終了コード2となる。これは**正常完了ではなく、結果を保持する境界での中断**である。実機では今回未検証。追加の/tmpモックでは、確定1件・Pending0・復元待ち001・次回002とemergency_stop要求を確認した（evidence/boundary_interrupt_mock.json）。mainの装置cleanupは静的確認のみ。動作中やY/N未確定時のCtrl+Dを同じ操作として推奨しない。

この中断後は結果が確定済みでもrestoration_confirmed=falseが残る。翌日の起動はまずアームSDKへ接続して停止状態を読み取り、STOPと再配架Enterを求め、復元確認だけ保存して終了する。**さらに同じ通常起動コマンドをもう一度実行して次番号の動作へ進む**（entry:149–156）。復元確認済みでPendingなしなら同じ通常起動で最小未確定番号から開始する。専用`--resume`引数はない。

### Pendingと訂正

- `--status`は保存状態だけを読む。Pendingが残れば物理再試行せず、記録を確認する。
- `--review-pending`は**アームへSDK接続して停止状態を読む**（entry:17–28,32–44）。機器非接続のコマンドではない。STOP確認後に未完了試行をarchiveし、正常完了または既知失敗なら同じ番号のY/Nへ進む。未知の状態はawaiting_evidenceのまま終了する。
- archive済み未知Pendingを証拠で解決するのが `--resolve-pending`。装置非接続の管理操作だが、書込みを伴い、全試行archive済み・排他lockが必要。取出し関数復帰前の不明状態はYにできない。
- 誤入力訂正は `--correct-result`。同じtrialの最終attemptを指定し、理由と実在する証拠ファイルが必須。成功禁止状態のY化、別番号への割当変更、再試行の創作は拒否する。
- Pendingを削除・resetして先へ進まない。CSVだけの手編集はjournal不整合になる。

管理用構文例（番号・試行・証拠は実際の記録に合わせて指定する。**現在0件のため実行しない**）：

```bash
python -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root captures/thesis/manip_100test_75mm_20261211 \
  --correct-result 001 --attempt-id 1 --decision N \
  --reason '観察記録と成否入力の不一致を訂正' \
  --evidence /absolute/path/to/actual_evidence.txt
```

Pending解決は同じ引数構成で `--correct-result 001` を `--resolve-pending 001` に置き換える。`--category external_interruption` はその根拠があり、同じタスクに既知失敗がない場合だけ。証拠の存在・SHAは内容の正しさの自動証明ではない。

### Ctrl+C後のworker残存・BlockingIOError

親はworkerへlock FDをpass_fdsで渡す（entry:53–57）。親だけ終了してworkerが残れば、**意図的にlockが保持される**。ロックファイルが存在するだけでは占有を意味せず、削除は二重制御防止を壊すので対策にしない。

親のCtrl+C処理はworkerへSIGINTを送り`worker.wait()`するが期限がなく、workerのhandlerはarm.emergency_stopとservice cleanupの後にos._exitする（entry:61–66、W:438–452）。stop呼出し等で停止しなければworker／FDが残り得る。`os._exit`は通常finally・atexitを飛ばす。端末や親だけの終了も同様に残存し得る。過去の実際の残存原因・当時のPID/スタックは今回の資料からは未確認で、修復済みとは言えない。

現在の正式lockには/proc/locks上の保持者と開いているFDはない。通常・専用実験workerも観測なし。今後BlockingIOErrorが出た場合は別起動を重ねず、worker PID・親子関係・lock inode/FD・物理停止状態を確認する。今回プロセス停止やlockの削除は実施していない。

## ⑦ 実際に使用するコマンド

引数はentry:73–90で確認した。`--results-root`は全て正式75 mm rootを明示する。**開始・再開コマンドは問題解消後に使用するための構文であり、現在の開始可の承認ではない。今回は実行していない。** 固定不一致を消すために`--prepare`や`--refreeze`を安易に追加しない。

### 仮想環境の有効化

既存のsetupファイルの存在を確認した。ROSノード起動は含まない。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source /home/book/pro_book_SAM3/pro_hand_book_python/ros2_ws/install/setup.bash
source /home/book/pro_book_SAM3/pro_hand_book_python/.pro_hand_book_fixed/bin/activate
```

### 実験進捗の確認（装置非接続・読取りのみ）

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211 \
  --status
```

`--status`分岐はwith Sessionより前で、Session.load(repair=False)→printのみ。既存planは同一byte比較だけを行い、planが存在しない場合もこのloadは生成しない。worker／stopped_probe／preflight／recover_decisionsには進まないことを確認してから今回実行した（entry:103–121、R:336–384、:187–196）。ロック取得・修復・実験開始記録の生成もない。

### 正式実験の開始（問題解消後）

上記のROS・仮想環境を有効化した端末で使用する。**Enter待ち以前に実機初期化・撮影姿勢移動がある。**

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211
```

### 終了後の再開

上と同じコマンドで続きから再開する。100件正常完了後は「finished」で終わり、最初からやり直さない。途中終了後にPending／復元待ちがあれば、まずレビュー／復元確認だけで終了するので、その後に同じコマンドを再実行する。`--resume`は存在しない。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211
```

Pendingの停止確認レビューだけを明示する場合（**アーム接続あり。今回は未実行**）：

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211 \
  --review-pending
```

### 実験終了後の結果確認（読取りのみ）

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211 \
  --status
.pro_hand_book_fixed/bin/python -B -m json.tool \
  captures/thesis/manip_100test_75mm_20261211/summary.json
```

100件確定・Pendingなしを確認し、results.csv=タスク最終成否、attempts.csv=全試行、book_summary.csv=書籍別集計、adjudications=訂正履歴を用いる。現在は未開始なのでresults.csv/attempts.csv/summary.jsonは未作成で、json.toolは実験記録生成後に使う。成功率の分母は途中では確定件数、100件完了時のみ100。初回成功数・最終成功数と総試行数を区別する。

## 実行環境・実験開始前状態

観測時刻：2026-12-15 17:54:37 JST、lock追加確認17:57:50 JST。動的状態なので将来の開始時にも再確認が必要。

| 項目 | 観測結果・限界 |
|---|---|
| Python親環境 | `.pro_hand_book_fixed/bin/python`、Python3.10.12。entryはsys.executableでworkerを起動するので、この明示パスを使う |
| 固定対象package | numpy2.2.6、opencv-python distribution5.0.0.93、scipy1.15.3、PyYAML6.0.2は固定値と一致。distribution版とimport cv2版を混同しない |
| SAM3環境 | `detection/pro_handbook/sam3_runtime/.venv/bin/python`、Python3.12.13、torch2.10.0+cu128。サービス報告device=cuda |
| OCR環境 | `detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python`（綴りそのまま）、Python3.10.12、paddlepaddle-gpu3.2.2、paddleocr3.3.2、paddlex3.3.12。今回OCR推論／CUDA初期化はしておらず、将来の起動成功は未検証 |
| GPU | NVIDIA GeForce RTX5070 Ti Laptop系、12227 MiB、driver580.196.07、使用7417 MiB、SAM3計算PID7390が7258 MiB。nvidia-smiのCUDA13.0表示はdriver対応上限、torchのcu128と別 |
| SAM3状態 | PID7390、12/15 14:50:55起動、127.0.0.1:8765 ready=true、book_spine/book_end各1ロード、strict_load=true、single要求16/storage11。今回GETだけ実行し要求数を増やす推論なし |
| SAM3ロード証跡 | 12/11のPID805749とは別。/load-proofは404。model-infoは設定パスを返すがロード時SHAやメモリhashを返さない。現PIDへの独立したロード証跡は未確認 |
| 評価用SAM3 | 18765は接続拒否。正式worker既定は8765 |
| 停止時の自動起動 | あり。Sam3ServiceSession.ensure_readyはready既存を再利用、到達不能ならstart_service.shを起動しready待ち（integration_service_manager.py:84–139）。通常終了はserviceを残す（:148–185）。今回は起動停止していない |
| モデルSHA | 下記のディスク実測値が正式条件・75 mm評価manifestと一致。OCR等も含む30ファイル一致 |
| 既存実験worker | ホスト側のPythonプロセスを観測し該当なし。観測スクリプト自身は除外して判断 |
| 排他lock | `.experiment.lock` は存在。inode `41168026`、device103:02に対応する/proc/locks行・open FD保持者なし。取得／削除せず観測 |
| 空き容量 | 178,903,433,216 bytes（約166.61 GiB）、df概算167G。100×最大4試行＋rawとcopyの必要容量を厳密見積りしたものではない |
| 書込み権限 | root directory mode0775、uid1000、os.access(W_OK\|X_OK)=true。実験rootへの書込みprobeは禁止に従い未実施。共有ODSと電流サマリ2ファイルも存在しos.access(W_OK)=true（shared_log_access.json）。実際の追記は未実施 |
| 保存先分離 | 旧manip_100testと兄弟ディレクトリ。正式root内にsymlinkなし。主要結果は分離、共有ODS/電流サマリは未分離 |
| 進捗 | 0件、0成功、0失敗、0試行、0再試行。成功率N/A（0%ではない） |
| Pending・復元待ち | どちらもなし |
| 次回 | 001 / book_index1 / repetition1 / 簡単実践ロボットシミュレーション / ISBN9784627846913 |
| 条件・ソース一致 | **不一致**。manifestとplan自体は無変更。158固定ファイル中151一致・7変更、現在163対象へ増加。master棚IDと環境キー追加も不一致 |

使用背表紙重み：

```text
detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt
SHA-256: 966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d
```

ローダーはmodel_loader.py:47–75でロード前SHA照合、:85でCUDA選択を行う。現在readyとstrict_loadの観測はモデルロード成功を支持するが、ディスクのSHA再計算だけで稼働プロセスの入力ファイルを再証明したとはしない。サービスログには過去のエラーも混在し、現PIDの失敗と無条件に結び付けていない。

初回のsandbox内ps/nvidia-smiではホストが見えずGPU照会も失敗した。これを「サービス停止」「GPU利用不可」の根拠にはせず、許可されたホスト側の読取り観測で上表を確認した。[host_observation.json](evidence/host_observation.json)、[lock_service_detail.json](evidence/lock_service_detail.json)、[python_environments.json](evidence/python_environments.json)。

## テスト再確認：従来の129/131とは異なる

現在の既存test_*.py全体を、検査済みAST抽出／fake hardware／一時journalだけで実行した。既存テストを変更していない。131テストメソッド中**127成功、3失敗、1テストがエラー**。unittest出力は後者の5サブケースをそれぞれ数えるため **`FAILED (failures=3, errors=5)`**。実行20.419秒。[全出力](evidence/tests.txt)、[実行用診断](run_offline_tests.py)。

| テスト | 現在の結果・影響 |
|---|---|
| `test_tracker_all_original_code_identical_except_save_calls` | 既知の失敗を再現。一般版は有効RGB-D4組を期限内で再試行、専用版は3000 ms待ち4回で最初のRuntimeErrorで失敗。専用Tは固定SHA一致。初期撮影timeoutへの頑健性差があり、実機失敗率への影響量は未測定 |
| `test_capture_and_recognition_operations_unchanged` | 既知の失敗を再現。一般wrapperのdepth_processing_mode/depth_quality_config/ocr_threshold等追加と専用wrapperとの差。legacy・40・75 mmの下流引数は上記追跡のとおり。ただしOCR共通クライアントは固定後変更されており、認識全体の完全一致とは言わない |
| `test_insertion_motion_and_safety_ast_unchanged` | **新たな失敗**。一般xarm7のinsert_dx_mmとmoveL_relative追加によりAST不一致。専用Aのoverrideは固定SHA一致で旧87 mm経路を保持。失敗だけから専用電流監視が壊れたとは断定しないが、一般版との同一性検査は成立しない |
| `test_current_sampling_stop_and_retreat_use_same_motion_calls` | **新たなエラー**。一般版をAST抽出した関数の既定引数INSERT_DXがモックnamespaceにないためNameError。completed/current_threshold/threshold_stop_failure/timeout/bad_currentの5サブケース。実機側ではmodule定数INSERT_DX=87.0が存在するため、実機のNameErrorと同一視しない。現在の比較検証は未成立 |
| 正式管理16件／高さ13件 | 全成功（今回全体実行に含む）。既知失敗Y拒否、訂正、Pending、共通4回上限・再撮影等のモック証拠 |

追加のテスト対処案は、一般版の変更と正式専用版を混同せず、固定した基準との比較に見直し、ASTモックに必要な定数・呼出し先を明示すること。**テストを通すだけのために実機側の停止・挿入処理を変更しない。** 新しい非同期graspの実機挙動はこの専用モックsuiteでは証明されない。

## 保存した資料と保全範囲

- REPORT.md：本報告（指定①～⑦、全ログ表、密配架、実行環境、テスト）。
- evidence/status.txt：安全性をソース確認後に実行した正式rootの--status。
- evidence/condition_check.json、current_conditions.json：現在値・固定値差分、モデル30ファイルhash。
- evidence/frozen_source_differences.json、*.py.diff、ast_comparison.json：固定SHA一致コピーを基準にした変更箇所。
- evidence/tests.txt：131件の現行モック結果。
- evidence/host_observation.json、lock_service_detail.json、python_environments.json：ホスト読取りと環境。
- evidence/before_files.json、preservation.json：専用script・正式準備ファイル・固定ソースの調査前後照合。
- log_catalog.csv：③の保存項目一覧（表から抽出）。registered_book_plan.csv：保存済み計画からの20冊・順序・幅一覧。

参照した過去報告：`analysis/retrieval_100test_target_height_75mm_20261211/REPORT.md`、`analysis/retrieval_100test_75mm_final_preflight_20261211/REPORT.md`、`analysis/retrieval_100test_formal_management_20261211/REPORT.md`、`analysis/recognition_offline_75mm_20261211/REPORT.md`。判断はこれらの記載だけで行わず、今回の現行ソース・hash・ホスト状態・モック結果で更新した。

調査終了時の保全照合：列挙した200ファイルはサイズ・SHA-256全件一致、正式保存先のファイル追加なし、最終--statusも開始時と同一。Git status表示も同一。旧90 mmツリー全24 GB余の全ファイルhash再照合は今回実施していないため、その範囲までhash一致と主張しない。正式RGBは0枚、results.csv/attempts.csv/summary.jsonは未作成のまま。
