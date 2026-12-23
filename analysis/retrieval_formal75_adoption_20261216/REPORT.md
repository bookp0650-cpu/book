# 正式75 mm・100タスク実験の新規準備（2026-12-16）

正式保存先 `captures/thesis/manip_100test_75mm_formal_20261216/` を既存 `--prepare` で作成した。実機接続・初期化・動作・正式実験開始は実施していない。プログラム、共通設定、既存manifest、既存実験結果は変更していない。

ソフトウェアと記録の準備は完了。pilot004が復元確認待ちであり、操作者による物理的な再配架・停止状態の確認と既存レビュー操作を済ませてから正式001を開始する。今回の新規正式側の「復元確認待ちなし」は実機の復元済みを意味しない。

## 1. pilotの最終確認

4実験・7試行、成功3・失敗1、総リトライ3、Pendingなし、復元確認待ち004、次回005。4実験はいずれも第1書籍「簡単実践ロボットシミュレーション」であり、20種類全部の物理検証ではない。

001は全4試行で挿入時J1電流閾値2.8 Aを超えた。1～3試行後に自動再試行し、4試行目で打切り、N確定。最終試行へのY入力を1回拒否した記録もあり、既知の失敗を成功にしない既存規則が働いている。電流上昇の物理的原因は保存記録から特定できない。002～004は内部正常終了と操作者Yが記録されている。保持の物理的証明をモータ値だけから追加推定していない。

全7試行で開口指令1回、16サンプルを保存。末尾3サンプルは目標誤差150 counts未満・速度絶対値20 raw counts未満を連続して満たし、動作観測済み。目標は実送信値であり、表の位置はエンコーダcounts、実測開口幅ではない。

| 実験/試行 | 開口目標→完了位置 | 最終速度 | 開口秒 | Y指令 mm | 実TCP Y変位 mm | J1最大 A | 結果 |
|---|---:|---:|---:|---:|---:|---:|---|
| 001/1 | 8532→8532 | 0 | 1.248535 | -1.749078 | -1.748230 | 3.327500 | 電流検知・再試行 |
| 001/2 | 8565→8565 | 0 | 1.248671 | -3.108207 | -3.107361 | 3.082500 | 電流検知・再試行 |
| 001/3 | 8530→8530 | 0 | 1.251183 | -1.512959 | -1.512085 | 3.327500 | 電流検知・再試行 |
| 001/4 | 8506→8506 | 0 | 1.246809 | -0.676297 | -0.675415 | 2.985000 | 電流検知・最終失敗 |
| 002/1 | 8461→8460 | 0 | 1.249268 | +4.014872 | +4.013977 | 1.662500 | 成功 |
| 003/1 | 8531→8531 | 0 | 1.248122 | -0.739969 | -0.739929 | 1.187500 | 成功 |
| 004/1 | 8570→8570 | 0 | 1.248340 | -1.720462 | -1.720337 | 1.287500 | 成功 |

全7試行で補正completed、前後実TCPから再計算したY変位が保存値と一致。3回の再試行で撮影姿勢復帰completed、SDK戻り0、位置誤差約0.000194 mm、姿勢誤差0 degが保存されている。これはSDK報告値の比較であり独立測量ではない。復帰終了時刻が次の撮影要求時刻より前であること、異なるcapture_request_id・独立保存先・新しいRGB-Dハッシュ・認識完了を確認。

004のq終了は00:57:56 JST。pauseにはrestoration_confirmed=false、next_trial_reserved=false。main終了処理のトルクOFF、ポートclose、ROS解放、およびOCR終了処理はすべてsuccess=true。これはAPI成功の証跡であり、実機の現在状態の確認ではない。OCR所有記録stopped。終了コードの独立保存は確認していないため、コード0の実測とは表現しない。

保存物の855検査が通過。raw→trialsの741ファイルのSHA-256一致を確認し、JSON265、PNG385、NPY21、NPZ56を読み込めた。必要な保存記録の欠損や、安全機能の不作動を示す記録は見つからなかった。

- [全試行検証](evidence/pilot_audit.json)
- [pilot進捗](evidence/pilot_status.txt)
- [保全対象全ファイル](evidence/pilot_inventory_before.json)

## 2. 正式条件・評価規則

pilotの固定conditionsと正式conditionsは全項目一致。prepared_at等の新規登録メタデータは新しく作成した。計画CSVはバイト一致。旧manifestの編集・refreezeは実施していない。

| 条件 | 固定値・扱い |
|---|---|
| 書籍・順序 | master_20260216.jsonのJSON登録順20種類、各5回連続、計100タスク。棚ID維持 |
| 目標 | 推定下端からPCA長手方向0.075 m。実選択点高さは別記録 |
| 把持 | 速度停止・最終位置読取り後の同期トルクOFF。非同期3秒保持なし |
| 開口 | 実送信目標、位置差<150 countsかつabs速度<20を3回連続、動作観測を確認。既存距離依存期限・異常停止を維持 |
| 追加撮影 | 補正後RGBなし、disabled_by_protocol。撮影失敗や実測0秒にしない |
| 補正 | 下限0.10 mm、上限10 mm（要求絶対値>=10で補正せず再試行）、基準185 mm |
| 挿入・監視 | 87 mm、既存挿入前1秒待機、J1 abs電流>2.8 A・1回検知、既存停止確認・退避 |
| 空把持 | 把持後位置3200～3800、両端含む |
| 再試行 | 初回込み最大4、異常電流・空把持・補正上限で上限共有。撮影姿勢復帰→新規RGB-D→再認識 |
| OCR | Dec11条件。RELOAD_EACH_SEQUENCE=1、GPU_SAFE=1、DEVICE=gpu。pilot全7回は非cached worker・gpu:0、CW90と±30°、独立PID |
| 認識 | SAM3 gpu、refine_only、slice_minmax_median、legacy Depth、OCR類似度閾値40、1280×720/6fps。アルゴリズム変更なし |
| 管理 | q終了、Pending規則、証拠付き訂正履歴、専用ログ保存、追加入力なし |

依頼された評価規則8項目は既存規則と整合。既存文書を同一SHAで正式保存先 `preflight_20261216/FORMAL_EVALUATION_RULES.md` にコピーし、項目別照合を `evaluation_rules_acceptance.json` に保存した。未確定の中断はPending、確定Nは除外・再実施・置換せず100タスクの分母に残す。

プログラム・設定181ファイル、SAM3/OCR・辞書等30資材、master、計画、評価規則のSHA-256は正式manifestおよび `preflight_20261216/sha256.json` に記録。

| 資材 | SHA-256 |
|---|---|
| 正式manifest | 41892e201f8faaaaba8c6cb10701a4e2660ecd0c46a8925e616bbb6b08ff4654 |
| 計画 | 2391c78b65cb3d7d2cc8d85219d50b3e2063c05dfcd023ad10f074389657a53c |
| 評価規則 | ad720aad103a2e724e9385df511a108c76d02c6edc8b0cd2c7b1472f9a2032e4 |
| master | 656aa9594e08f9014f3c33cf8a18f29470c7d7dc8289cf596b2eeebe92270192 |
| SAM3 book_spine | 966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d |

## 3. 論文用保存記録

同一ソース・条件であることとpilotの実保存から確認。未開始の正式保存先には実験結果・撮影画像がまだないことが正常であり、将来のディスク障害まで保証するものではない。

| 項目 | 保存先（各試行のraw_captures、確定後trialsの試行番号配下） |
|---|---|
| 初期RGB・Depth | after_init_rgb.png、after_init_depth.npy、after_init_depth_raw.npy、realsense_capture_metadata.json |
| SAM3 | sam3_service_masks.npz、sam3_service_inference.json、sam3_all_masks_overlay.png |
| OCR・照合 | ocr_result.json、3角度別JSON、ocr_runtime_info.json、similarity_scores.json、text_mask_iou_debug.json |
| 最終マスク | selected_mask_refined.png、sam2_width_debug/geometry_input_mask.png、関連overlay |
| 幅・傾き・選択点 | offline_recognition_result.json、sam2_width_debug/sam2_geometry_result.json、attempt_result.json |
| 目標姿勢・実到達姿勢 | experiment_tcp_target.json、experiment_tcp_reaching.json、試行journal details |
| 特徴点追跡・補正前最終画像 | tracking/*.png、tracking/raw/99_final_rgb.png、99_final.npz、tracking_summary.json |
| 画像位置誤差・Y指令・実変位 | tracking/reference_error_mm.json、reprojection_y_correction.json、attempts.csv、journal correction |
| 開口 | gripper_opening.json（全7試行） |
| 関節電流 | experiment_insert_diagnostics.json内7関節joint_samples、j1_current_log_*.csv |
| 把持 | experiment_grasp_result.json、journal grasp_result。001の4試行は挿入電流検知で把持未到達のため未作成で正常 |
| 時間・再試行・最終成否 | attempts.csv、results.csv、summary.json、book_summary.csv、各result.json、capture_provenance、retry_capture_return |
| 終了・OCR | logs/shutdown/*.json、logs/ocr_lifecycle.jsonl、ocr_worker_owner.json、pauses/*.json |
| 訂正 | 既存experiment_adjudicationによるadjudications履歴・証拠SHA・元結果退避。今回訂正操作なし、未実施時に履歴がないのは正常 |

配架冊数・クリアランスの追加入力は設けていない。補正後追加RGBは仕様どおり保存しない。

## 4. 最終検証・保全

- 既存モック202件、失敗0・エラー0、22.613秒。実機SDK import・ネット接続・既存結果への書込みを禁止して実施。[ログ](evidence/tests.log)
- 専用直下Python37ファイルをメモリ内構文チェック。正式条件検査通過。20×5計画、master、全条件、ディスク上モデル/辞書のSHA一致。
- pilot全1,513ファイル・857,107,500 bytesについてSHA・サイズ・mtime・inodeを準備前後で比較、一致。全専用ソースおよび固定181ソースのSHA一致。旧系列の管理ファイル・試行journalも一致。
- 準備スクリプトの書込みを今回の新規analysisと新規正式保存先に限定し、装置アクセス・SDK/model import・ネット接続を禁止。既存データ・コードへの変更なし。
- 01:17:32 JST：実験/OCR workerなし、対象全実験のlock保持者なし。既存lockを削除・交換していない。
- SAM3 PID7390、ready=true、error=null、cuda、book_spine/book_endそれぞれロード1回、strict_load=true、設定パス一致。GET /health、GET /model-infoだけを実施、推論・サービス起動停止なし。サービスがRAM重みSHAを公開しないため、独立したメモリ上ハッシュ検証は未実施。ディスクSHAとサービスのロード証跡は区別する。
- GPU RTX5070 Ti Laptop、総量12227 MiB、使用7417 MiB、空き4356 MiB、使用率0%。計算プロセスSAM3のみ。
- 空き175,459,594,240 bytes（約163.4 GiB）、保存先への書込みは準備・証跡保存で実際に成功。資源値は確認時点。
- 新正式は実施0・成功0・失敗0・試行0・リトライ0、Pendingなし、復元待ちなし、次001「簡単実践ロボットシミュレーション」、experiment_start未作成。

[準備と保全検証](evidence/verification.json) / [正式進捗](evidence/formal_status.txt) / [ホスト証跡](evidence/host_audit.json)

## 5. コピー用コマンド

保存先の省略は禁止。既定値は旧pilot_v2のままであり、今回変更していない。①で有効化した端末を使用する。

① 環境

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
```

② pilot004の復元確認。実際の再配架・アーム/ハンド停止を確認してから実行する。xArmへ接続し停止状態を読むが初期化・移動はしない。確認できた場合のみSTOP、再配架後Enter。レビュー保存だけで終了する。今回は未実行。

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --review-pending --results-root captures/thesis/manip_100test_75mm_pilot_v2_restart_20261216
```

③ 正式進捗（実機非接続）

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_formal_20261216
```

④ 正式開始。実機の初期化・移動を伴う。今回未実行。

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_formal_20261216
```

⑤ 途中正常終了：成否を確定後、「書籍を再配架してください / Enter：次の実験へ / q：保存して正常終了」で `q` とEnter。シェルコマンドではなく実行中プログラムへの入力。復元は未確認のまま保存。通常終了にはCtrl+Cを使わない。

⑥ 翌日再開：①→③で状態を確認し、実際の停止・復元を確認後、以下を実行する。Pendingがある場合は証拠に基づく既存レビューに従う。レビューだけで終了した場合に限り、その後に④を実行する。確定済み失敗の再実施や初期化はしない。

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --review-pending --results-root captures/thesis/manip_100test_75mm_formal_20261216
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_formal_20261216
```

⑦ 終了後のログ確認（実機非接続）。inspectは全体件数と直近結果・開口・終了記録を表示し、全100件の独立整合性監査を代替しない。

```bash
python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root captures/thesis/manip_100test_75mm_formal_20261216
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_formal_20261216
```
