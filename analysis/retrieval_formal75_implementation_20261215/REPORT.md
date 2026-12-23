# 正式75 mm出庫実験専用修正・モック検証報告

2026-12-15。対象プロジェクト `/home/book/pro_book_SAM3/pro_hand_book_python`。

**専用実装とオフライン検証を完了した。167テストが成功し、既存115,975ファイル（59,869,877,011 bytes）のサイズ・SHA-256はすべて作業前と一致した。実機接続・初期化・実験開始・正式条件の再固定は行っていない。** 物理的な保持性能・追加撮影時の実機安全性をモックだけで保証したとは判断しない。

元のscriptは旧実験の管理にも使われるため、`captures/thesis/manip_100test/script/formal75/` を新設した。**今回の入口はこの配下の `retrieval_100test.py`**。親scriptの入口・共有プログラムは従来のまま。現在の正式manifestでは新コードの起動を拒否することも確認した。

参照した前回資料：
- `analysis/retrieval_100test_readonly_preflight_20261215/REPORT.md`
- `analysis/retrieval_75mm_hand_ocr_audit_20261215/REPORT.md`
- `analysis/recognition_offline_75mm_20261211/REPORT.md`、manifest、保存ソース・実行情報

## 1. 修正内容一覧

| 項目 | 専用実装の動作 |
|---|---|
| 把持 | 現行の把持検知・速度／位置取得を維持し、検知後の同期トルクOFF成功を待って返す。保持タイマーを作らない |
| OCR | 正常時の認識条件を維持。自身のworkerの終了確認に失敗したら参照・所有記録を保持し、次の起動を拒否 |
| 補正後画像 | 到達・監視・停止確認後、挿入前に新しいRGBを取得。保存失敗も停止対象。過去画像を代用しない |
| 途中正常終了 | 成否保存後の再配架入力でq。再配架は未確認のまま、次番号を予約せず既存終了処理へ |
| ログ | 出庫CSV、J1集計、OCR履歴、ROSログ、GPUイベントの出力をresults-root内へ |
| 比較テスト | 更新される共通コードとの比較を、固定SHA一致の保存済み基準との比較へ修正 |
| 再固定準備 | 既存準備15ファイルの検証付きコピー、候補条件、差分と適用手順案を保存。適用しない |

20×5、登録順、75 mm、初回込み最大4試行、J1絶対値>2.8 A、|補正Y|>=10 mmで再試行、下限0.10 mm、185 mm換算、空把持3200..3800、87 mm挿入、1試行1補正、既存の撮影姿勢復帰・再認識・判定・訂正管理は維持した。追加撮影失敗を新しい自動再試行理由にはしていない。

## 2. 変更・追加ファイル

既存ファイルの編集は0件。専用ディレクトリに39ファイルを追加した。全パス・SHA・コピー元・コピー元SHAは [added_files.json](evidence/added_files.json)。親scriptからの変更箇所は [diffs](evidence/diffs/)。新規analysisの検証用プログラム・ログ・保全コピーは別途本ディレクトリに保存した。

| ファイル（formal75配下） | 役割 |
|---|---|
| `experiment_hand.py` | 専用同期OFF把持 |
| `experiment_ocr_client.py` | 履歴版を基礎にした専用OCR所有・終了管理 |
| `experiment_ocr_bridge.py` | OCR呼出しだけを専用clientへ明示的に接続 |
| `experiment_median.py`, `experiment_width.py` | 計算内容を変えず、専用OCR依存へ分離した認識層 |
| `post_correction_capture.py` | 補正後RGB・姿勢・時刻記録 |
| `experiment_logs.py` | 指定root内だけのログ出力 |
| `experiment_recognition.py` | 専用認識層へ接続。前回追加のfinally終了処理を維持 |
| `experiment_tracking.py` | 補正前最終フレームの撮影日時・内部パラメータ記録だけを追加 |
| `experiment_arm.py` | 挿入監視の2集計ファイルの出力先だけを変更 |
| `experiment_runtime.py`, `retrieval_100test.py` | qによる正常終了とsupervisor終了 |
| `retrieval_100test_worker.py` | 上記の接続、共有ODS追記の専用CSV化、終了時OCR cleanup |
| `experiment_conditions.py` | 専用ソース・検証基準と追加条件を候補に含める。検査は維持 |
| `baseline/`（5ソース＋manifest） | 固定条件に記録されたSHAと一致する比較基準 |
| `test_formal75_features.py`、既存テストの専用コピー | 追加機能・異常系と既存動作の検証 |
| その他管理・解析スクリプト、規則、README | 専用入口を自己完結させるためのコピー。必要なルート階層参照を調整 |

## 3. ROC実験との把持制御比較

ROC参照：`backups/roc_full_code_20261116_formal/Dynamixel_win_pro_hand_book/HandBook_Retrieval.py`。
SHA `1dd26b01bbe52e82b443d7e7261b4b81df4c018258e1607061b47c4f1c6d9d52` を照合した。

| 項目 | ROC保存版 | 現行通常出庫 | 今回の正式75専用 |
|---|---|---|---|
| 把持検知 | 速度停止 | 同じ | 同じ |
| 最終値 | 速度・位置取得 | 同じ＋診断限界値 | 現行の取得・診断値を維持 |
| 検知後の閉指令 | 追加なし | 検知位置へ保持目標を書込む | 追加なし |
| トルクOFF | `_dxl_retry(...retries=1)`で同期実行 | 3秒後の非同期callback | ROCと同じ同期実行 |
| タイマー | なし | 3秒Timer | なし |
| OFF失敗 | 同期例外 | callback内printのみ | 上位へ例外、現行の例外時OFF再試行を維持 |
| 検知中の例外・割込み | 当時の処理 | BaseException時のOFF cleanup | 現行のcleanupを維持 |
| 空把持 | 呼出し側が位置で判定 | 3200..3800 | 同じ |

現行 `GRASP_HOLD_SEC=0` は、保持目標を書かず、その場でOFFし例外を返すため物理指令の並びはROCに近い。ただしOFFは直接呼出しで、ROCの `_dxl_retry` 経由と同一ではない。また設定は共有モジュールのグローバル値であり、インスタンス別設定APIがない。今回はグローバルを書き換えず、現行graspの必要部分だけを専用実装にした。ROCファイル全体へ巻き戻していない。

正常系：torque ON → 閉位置指令 → 50 ms待機 → 速度監視 → 停止検知 → 最終位置read → 同期OFF → 結果返却 → 既存の空把持判定／引抜き。graspのtimeout_sec=3は**検知待ちの上限**であり、検知後3秒保持ではない。

異常系：通信・検知・OFF失敗 → 可能な限り同期OFF → 元例外を上位へ → 既存の停止・Pending処理。電流異常／空把持／補正上限時の退避・閉鎖・撮影復帰・再試行の順序は既存テストで維持を確認。専用経路では前回把持のOFFタイマー自体がなく、後続開口・把持との予約競合を作らない。

正常終了は既存mainのfinallyでOFF、ポートclose、ROS node破棄・shutdown。その後OCR終了確認。SIGINTは既存arm緊急停止を最初に維持し、専用ハンドOFFと自身のOCR停止要求を追加して、既存の終了へ進む。緊急停止でOS終了する場合、OCRの終了未確認記録は次回起動を遮断するために残る。

**即時OFF後に実物を保持・引抜きできるかは未検証。ROC方式と同じ指令であることと、物理的な安全性・保持成功は別である。** 既存mainの最終OFF/close例外を握りつぶす処理も今回は変更していないため、全終了経路で物理OFF完了を保証する主張はしない。

## 4. 通常出庫プログラムとの独立性

共有HandBook_Retrieval、Dynamixelドライバ・YAML、共通OCR、認識、xArm、通常出庫・入庫・統合コードを変更していない。通常出庫のGRASP_HOLD_SEC=3.0は実ソースSHAと偽Timer実行の両方で確認した。共有関数のmonkey patch、共有設定値の代入は行っていない。

専用workerは新しいPythonプロセスとして起動し、専用モジュール名をimportする。認識層のコピーではimport先とPROJECT_ROOTだけを変更し、全計算文・関数・定数のAST一致を検査した。ハンドの初期化・開口、Dynamixelの通信排他・エラー検出は現行共通実装を使用する。専用graspは共通hold処理を呼ばない。

ROS_LOG_DIRとBOOK_GPU_PHASE_LOGは専用worker内だけでresults-rootへ設定する。他の既存プロセスの環境は変更しない。共通の電圧診断ログは現行条件 `ENABLE_DXL_VOLTAGE_DIAGNOSTICS=False` により生成されない。将来この共通条件が変われば固定SHA検査で止まる。

## 5. OCR処理の一致確認

12月11日の保存ソースSHAと一致する履歴client `ocr_worker_client.py.bak.20261212_180051`（SHA `7d47cd36667b03729ced2af6a0fa557ba4af71e7582b844997ce96586ad34134`）を専用clientの基礎にした。現在のデフォルトから当時の条件を推測していない。履歴workerのSHAも保存source_comparisonと照合し、現行workerのbook関数が同じASTであることを検査した。

| 条件 | 12/11認識実験 | 修正前の正式経路 | 修正後の正式75専用 |
|---|---|---|---|
| BOOK_OCR_RELOAD_EACH_SEQUENCE | 1 | 1 | 1 |
| BOOK_OCR_GPU_SAFE / DEVICE | 1 / gpu | 同じ | 同じ |
| GPU | GPU使用、CUDA_VISIBLE_DEVICES=0 | 同じ | 同じ。生成環境辞書を丸ごと比較 |
| Python | OCR/.paadle_ocr/bin/python | 同じ | 同じパス・worker・cwd |
| resident / worker再利用 | 非常駐、シーン毎終了 | 同じ | 同じ。初回＋3再試行の全要求で確認 |
| prewarm / initialize | 呼出しなし | 呼出しなし | 呼出しなし。reload=1でinitializeは拒否 |
| overlap / SAM順序 | OCR要求→SAM3→OCR待機→終了→照合 | 同じ | 同じ |
| 入力・角度 | 1280×720、extra [0,+30,-30]、CW [90,60,120] | 同じ | 同じ |
| 文字列照合 | 類似度>40、角度ごとの最大値・既存同点順 | 同じ | 同じ |
| モデル・辞書 | PP-OCRv5 server det/rec、保存辞書資材 | 同じ | 同じ。モデル関連30ファイルを保全対象に含む |
| OCRとマスク対応・補正・幅 | 保存された既存アルゴリズム | 同じ実効条件 | 計算ASTを維持、変更なし |
| 正常shutdown | 各認識後 | 同じ | 同じ。終了確認と所有記録を追加 |
| 認識例外cleanup | 評価器finally | 前回専用wrapper finally追加済み | 維持 |
| 停止要求失敗 | 生存参照を消し重複起動し得た | 同じ問題 | 終了未確認として記録、参照保持、後続起動拒否 |

停止処理は自身のPopen childだけにterminate→wait（3秒）、timeoutならkill→wait（3秒）を行い、pollで終了を確認する。失敗・終了未確認では `OCRWorkerShutdownError` を上位へ返す。OSエラー時には無条件に別workerを作らない。実際に終了したことを確認できれば、その後の要求は新しく開始できる。

所有journalにはPID、Linux process start ticks、親PID、socket、状態を保存する。親workerが終了しても、同じrootの次回起動で以前のOCRが生存していれば拒否する。journalから見つけたプロセスはkillしない。PID再利用はstart ticksで区別する。SIGINT時は自身のchildだけに停止要求し、未確認状態を残す。

正常時の認識値を変える変更はないが、追加journal/終了確認I/Oによる処理時間差はあり得る。認識時間が厳密に同じとは主張しない。今回はユーザー指定どおりモックのみ。GPU推論を再実行していない。前回の保存画像0001/0037/0100での一致結果は前回報告の証拠であり、今回の新規実測としては数えない。

## 6. 補正後画像の保存仕様

| 項目 | 保存・処理 |
|---|---|
| 補正前画像 | `tracking/raw/99_final_rgb.png`を維持 |
| 補正前来歴 | `tracking/post_reaching_capture.json`へ撮影日時・color内部パラメータを追記。既存フレーム番号・RS時刻は維持 |
| 補正後画像 | `post_correction/rgb_after_correction.png` |
| 補正後来歴 | `post_correction/capture.json` |
| 取得位置 | 補正完了／微小量スキップ→既存安全ゲート→停止確認→新規RGB→停止確認→既存挿入処理 |
| フレーム | 新しいcolor pipeline、1280×720 BGR8 15 fps、3個の単調増加したフレームの3個目。新規取得のみ |
| 撮影情報 | host日時・monotonic時刻、frame ID、RS時刻・domain、カメラserial、全intrinsics、stream設定 |
| TCP | 既存の**指令直前実測pose**、追加撮影前／後実測poseと日時、実TCP差分（mm/rad） |
| 指令量 | planned_delta_y_mm、commanded_delta_y_mm。微小量スキップ時の実行指令量は0 |
| 所要時間・成否 | additional_capture_time_s、開始／終了日時、success/status/error |

撮影前後のTCP差が並進各軸1.5 mmまたは姿勢各軸1度を超えたら失敗とする。これは記録の静止性確認であり、位置補正指令や補正限界を変更するものではない。補正前画像と指令直前TCPは厳密な同時刻測定ではなく、それぞれの取得位置に対応する記録である。

追跡camera threadが終了していなければ開始しない。取得中は監視状態を確認し、frame waitを最大100 msずつ繰り返す。frame取得の待ち予算は5秒。SDKのネイティブ `pipeline.start()` / `stop()` 自体に厳密な実時間上限を保証するものではない。既存の安全監視threadは継続し、補正後画像で再認識・再補正は行わない。

画像・取得・監視・静止確認の失敗はcapture.jsonへ保存して例外を上位へ返し、画像を有効な成果として残さず、挿入を開始しない。既存の停止／Pending確認へ進み、自動再試行は追加しない。残存画像や以前のフレームへの代替はない。正常撮影にかかる分だけ挿入開始は遅れるため、実機での追加時間と監視の確認は開始前の残作業。

既存 `recognition_time_s` は撮影開始前から認識API完了までの区間を維持した。追加RGBはこの区間外で、出庫総時間には含まれる。12/11の平均5.652765秒は事前読込み済みRGB-Dに対するオフラインAPI区間であり、カメラ起動・RGB-D取得・初回保存を含む実機時間と直接同じではない。既存値を上書きしていない。

## 7. 途中正常終了・再開

入力は指定された次の形式。通常のEnter継続では入力回数を増やさない。

```text
書籍を再配架してください．
Enter：次の実験へ / q：保存して正常終了
```

成否・attempt・resultの保存が済んだ後にqを処理する。停止を確認し、pause記録を保存し、ExperimentPausedでmainの既存finallyへ抜ける。再配架未確認を維持し、次番号のディレクトリを予約しない。workerは正常終了、supervisorはwaitで回収して正常終了し、SessionのFDを閉じる。`.experiment.lock`は削除しない。

020後のq→20結果保存→020のrestoration_confirmed=false→021未予約→復元確認→021を次番号として開始、をモック検証した。別の実OS子プロセス（SDK等をimportしない）で継承lock FD、wait、終了コード0、inode保持、終了後の再ロック成功も確認した。

再固定後の運用入口は `formal75/README.md` を参照。同じ通常コマンドで再開すると、最初は既存のSTOP・再配架確認だけを行って終了する。**さらに同じコマンドを再実行して021へ進む。** `--resume`引数はない。未知の物理状態・EOF・緊急停止は従来どおりPendingを残し、勝手に成功や復元済みにしない。

## 8. ログ保存先

以下のrootはすべて `--results-root`。

| 相対パス | 内容 |
|---|---|
| `logs/retrieval_log.csv` | 旧ODSへの追記に代わる18列の出庫診断CSV |
| `logs/j1_current_summary.csv`, `logs/j1_current_summary_v2.csv` | 挿入電流の集計 |
| `logs/ocr_lifecycle.jsonl`, `logs/ocr_worker_owner.json` | OCR起動終了・異常・所有状態 |
| `logs/gpu_phases.jsonl`, `logs/ros/` | このworkerが生成するGPUイベント・ROSログ |
| `raw_captures/<試行>/...` | 認識RGB-D・OCR・マスク・点群・電流・追跡・補正前後RGBの元記録 |
| `trials/<実験>/<試行>/...` | 従来の保全コピー、attempt_result、診断JSON |
| `results.csv`, `attempts.csv`, `book_summary.csv`, `summary.json` | 従来の確定結果・集計 |
| `pauses/<uuid>.json` | q時点のtrial番号・日時・未確認再配架状態 |

共有 `captures/retrieval_log.ods`、`captures/j1_current_summary.csv`、`captures/j1_current_summary_v2.csv`への書込み経路を専用workerから取り除いた。既存共有ファイルは移動・削除・変更していない。既存SAM3サービス自身のログは本実験が生成・移動・制御するものではなく、その設定も変更しない。

## 9. テスト結果

実行：`PYTHONDONTWRITEBYTECODE=1 python3 -B analysis/retrieval_formal75_implementation_20261215/run_offline_tests.py`。

runnerはハードウェアSDK import、socket接続・bind、/tmp以外のテスト書込みを拒否する。実モータ・カメラ・アームを使用せず、AST抽出した本体関数を偽motor/process/camera/SDKで実行した。子プロセスのロック検証だけはSDKを使わない実OSプロセスを使用。

| 検証 | 結果 |
|---|---|
| 構文compile（実行なし、pycacheなし） | 36 Pythonファイル成功 |
| 修正後の既存テスト | 138/138成功 |
| 追加分を含む最終suite | **167/167成功、failure 0、error 0、20.199秒** |
| ROC正常指令順／OFF失敗／read・write異常 | 同期OFF、例外伝達、cleanup確認 |
| 通常出庫3秒維持 | 共有SHA一致、fake Timerで3秒設定を確認 |
| OCR初回＋3再試行 | 全要求で同じ引数・GPU条件、worker終了・再生成を確認 |
| OCR終了失敗 | terminate失敗・kill timeoutで参照保持、重複起動拒否、異常journal確認 |
| OCR正常条件 | 履歴版と全worker環境・Python/worker/cwd・要求／終了traceが一致 |
| 画像 | 新規3フレーム、保存、時刻・姿勢、重複ID・timeout・監視異常・保存失敗・動作検出で失敗 |
| 画像失敗と実験経路 | 挿入なし、再撮影の無断再試行なし、Pending保持 |
| q・再開・lock | 020→q→復元→021、正常子終了、lock inode保持・再取得成功 |
| 既存最大4試行／再撮影／安全処理 | 既存回帰テスト成功 |

[最終ログ](evidence/tests_verified.log)、[構文検査](evidence/syntax.json)。suiteにはOCR lifecycleの6テストを追加障害クラスでも継承実行した分が含まれる。

前回未解決4テストは削除せず、次の基準に修正した。

| テスト | 比較基準と許容差分 |
|---|---|
| tracker AST | 固定SHA一致のexperiment_tracking.py全文。今回の日時・intrinsics記録だけを正規化 |
| capture/recognition AST | 固定SHA一致のexperiment_recognition.py。capture全文・実効引数を比較、前回のfinally shutdownだけを分離検査 |
| insertion AST | 固定SHA一致のexperiment_arm.py。ログ出力2パスだけを正規化。監視・退避・挿入は比較対象のまま |
| current sampling | 固定SHA一致のxarm7.pyの関数を実行し、正常／電流閾値／停止失敗／timeout／不正電流のSDK呼出しを比較 |

追加中に見つかったテスト側の相対import正規化不足と、PendingでCSV未確定なのにCSVを読んだ検査も修正し、最終suiteで確認した。都合の悪い安全条件を除去したものではない。

## 10. 既存コード・データの保全

[保全結果](evidence/preservation.json)：**115,975ファイル、59,869,877,011 bytes、差分0件**。作業前の全一覧は [protected_before.json](evidence/protected_before.json)。Gitの既存tracked変更表示も作業前後で一致した。

対象は旧manip_100test配下（今回新設formal75を除く）、既存backups、75 mm認識実験ディレクトリ、正式75保存先、既存Git追跡ファイル、共通Python群、共有ログ、master、manifestで列挙された30モデル関連ファイル。既存のdirty変更もそのまま保持した。

正式保存先は0/100・0試行のまま、準備15ファイルも原本と保全コピーが一致。実験worker/OCR workerの動作なし、lock保持なし、既存SAM3 PID7390は動作中のまま。[終了時プロセス確認](evidence/host_after.json)。本作業でサービスの起動・停止や他者プロセスへのsignal送信はしていない。socketファイルも実物ではなくモックで検証した。

## 11. 正式条件の再固定方法

[再固定準備案](REFREEZE_PROPOSAL.md) と [候補条件・差分](evidence/refreeze_proposal.json) を作成した。現在の起動前検査は `Frozen experiment conditions/source/model changed; refusing to mix results` を返す。これは検査が維持されているためであり、今回解除していない。

| 以前の差分 | 今回の確認・扱い |
|---|---|
| HandBook_Retrieval.py | 3秒保持追加。正式graspは専用同期OFFへ。共通init/openと現行安全処理は維持 |
| paddle_ocr_worker.py | barcode幅1920→960。正式book関数は履歴AST一致 |
| ocr_worker_client.py | prewarm等の追加。正常book条件は同じ、正式では履歴を基礎にした専用clientを使用 |
| median_depth.py | 空白差分。計算ASTは一致 |
| xarm7.py | 一般挿入の距離引数化。正式の挿入監視overrideは87 mmの固定基準を維持 |
| move_to_container_test.py | 撮影・コンテナ姿勢変更。正式workerから該当クラスを実行しない |
| xarm_init_to_capture_integration.py | IK・Z・到達検査追加。正式workerからWaypointPlayerNodeを生成しない |
| 追加5ファイル | Storage_SAM3_image_merge.py、Storage_SAM3_merge_geometry.py、median_depth_storage.py、sam2_width_storage.py、capture_pose_ik.py。正式経路未使用だが収集対象に含まれる |
| master | 先頭書籍棚IDのみ1-1-1-1→1-1-2-1。意図的変更として現在値を保持 |
| 環境 | BOOK_CAPTURE_IKという未設定キーの追加。既存設定値の変更ではないが固定辞書は不一致 |

今回の再調査では、前回追加した親scriptの `experiment_recognition.py` の例外cleanupも固定時との差分に含まれるため、**既存パスの差分は従来7件＋前回の専用wrapper 1件＝8件**。それに今回の新専用ソース群が加わる。この区別を候補JSONに残した。

既存 `--refreeze` は管理変更だけを許すため今回の差分には使えない。提案は、承認候補のSHA・旧準備全SHA・不変条件を完全照合し、旧準備を保全して管理APIから新条件とmaster登録を論理的に一括更新する専用トランザクション。途中更新は起動拒否し復旧検証を必須にする。**適用用の追加機構は未実装・未実行**であり、今回の成果は具体的な候補・保全記録・必要条件・手順案まで。JSON直接編集、検査無効化、旧結果の初期化は方法に含めない。

## 12. 正式実験開始までの残作業

1. 本報告の専用条件と再固定候補をレビューし、再固定の対象版を確定する。
2. 上記の検証付き再固定トランザクションを専用コードへ実装し、一時ディレクトリで中断・復旧を含めて検証する。別途許可後に正式rootへ適用し、条件検査・master署名・plan・0/100を再確認する。
3. 実機を許可した別工程で、即時OFFの実物保持・引抜き、追加RGB起動停止時間と監視、q時のOFF・ポート・worker終了を確認する。今回のモック成功を物理安全性の保証に置き換えない。
4. 正式入口を `script/formal75/retrieval_100test.py` に変更し、既定のROS／`.pro_hand_book_fixed`環境を使用する。旧入口を起動すると今回の専用修正は適用されない。

実機実験は開始していない。
