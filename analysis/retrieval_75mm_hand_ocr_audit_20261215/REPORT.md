# 正式75 mm出庫実験：把持保持の安全性調査とOCR条件統一

対象日：2026-12-15。ルート：`/home/book/pro_book_SAM3/pro_hand_book_python`。

**結論：3秒保持の正常な開口・次把持に対する旧タイマー遮断は確認できたが、非同期OFF失敗の通知と終了・緊急停止に未解決点があり、現状のまま正式実験へ採用可とは判断しない。ハンドは変更していない。OCRの通常認識条件は12月11日と実効一致していたため維持し、実験専用wrapperに認識例外時のOCR終了処理だけを追加した。**

保存画像3件では、OCR文字列・領域・信頼度・類似度・選択結果・最終マスク・幅が当時の結果と完全一致した。既存SAM3サービスには推論要求も起動停止要求も送っていない。実機操作、xArm/Dynamixel/RealSense接続、実験開始・初期化、manifest編集・再固定は実施していない。正式データは0/100のままである。

参照略号：

- H：`Dynamixel_win_pro_hand_book/HandBook_Retrieval.py`
- D：`Dynamixel_win_pro_hand_book/dynamixel_cross_platform.py`
- W：`captures/thesis/manip_100test/script/retrieval_100test_worker.py`
- E：`captures/thesis/manip_100test/script/experiment_recognition.py`
- C：`detection/pro_handbook/sam_py_demo/ocr_worker_client.py`
- M：`detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py`
- B：`detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py`
- A：`analysis/recognition_offline_75mm_20261211/`

## 1. 3秒間の把持保持に問題があるか

**正常なAPI呼出し間の旧タイマー競合は防止されている。異常系と終了系には問題がある。** 3秒という保持時間自体の機械的妥当性は、コード・モックだけでは判断できない。

### 把持検知からOFFまで

1. `grasp()` は前の予約をキャンセルする（H:1658）。Torque ON、全閉目標送信、50 ms待機を行う。
2. 速度を50 ms間隔で読み、`abs(velocity) < VELOCITY_THRESHOLD` で停止検出する。これはモータ速度停止の検出であり、書籍存在センサによる検知ではない。最後に位置を1回読む。
3. `_start_grasp_hold()` が同じRLock内で旧予約を無効化し、全閉目標を検出位置へ書き換え、`threading.Timer(3.0, release)` をdaemonとして登録する（H:205–246）。`grasp()` は3秒待たず戻る。
4. workerは空把持判定の後、引き抜きを開始する。モータは保持目標のままTorque ONである。
5. 約3秒後、callbackがRLockを取得し、現在登録中のtimerとの**オブジェクト同一性**を確認する。さらにGoal Position(116)が保持位置と同じ場合だけTorque OFFを送る。
6. callbackは予約を消す。3秒はリアルタイム保証ではなく、スケジューラやロック待ちで遅れ得る。OFF後のTorque Enableレジスタ読戻しは行わない。

### 予約登録・キャンセル条件

登録は通常の把持成功後だけ。`GRASP_HOLD_SEC=0`なら即時OFFだが、現在値3.0は変更していない。

キャンセルされる入口は、`grasp`、`open_until_width`、`open_until_full`、`open_servo_key`、`init_dynamixels`、`_recover_dynamixel_object_with_ping`、単体用`_cleanup_dynamixel`。`grasp`の同期例外処理もキャンセルする。キャンセルは予約を消す操作であり、それ自体はTorque OFFしない。

- callbackがロック待ち中に新操作がキャンセルを済ませた場合、古いcallbackを強制的に実行しても同一性チェックで終了する。
- callbackが先にロックを取得済みの場合、新操作はキャンセル位置で待つ。callbackのOFFが終わってから、新操作がTorque ONと新目標送信を行う。
- 次の把持が**同じ保持位置**になってもtimerの同一性で区別され、古い予約は新しい把持を解除しない。
- Goal Positionが外部処理で変わっていた場合はOFFを見送る。ただし保持を解除せず予約だけ消すので、その後のトルク状態は新指令側の責任になる。

### 正常系・異常系の時系列

| 場面 | 時系列 | 評価 |
|---|---|---|
| 通常引き抜き | 停止検出→現在位置保持・timer登録→grasp返却→引き抜き→約3秒でOFF | 引き抜き完了とtimerは連動しない。引き抜き中に3秒を迎える可能性はコード上ある。完了まで保持する保証ではない |
| ハンド開放 | 引き抜き返却→1秒待機→全開入口でtimerキャンセル→Torque ON→全開目標 | 古い予約による開口途中のOFFは、調査対象API経路では防止 |
| 次の把持 | 開放後1秒→grasp入口でキャンセル→新しい全閉・停止検出→新timer | 同じ位置でも古いtimerは無効 |
| 空把持 | 停止位置3200～3800→空把持記録→アーム退避→再撮影姿勢→再認識→幅開口→次把持 | 退避・再撮影中に元の3秒OFFは起こり得る。次の幅開口入口ではキャンセル済みになる。通常の再試行条件・最大4回は不変 |
| J1異常電流 | 挿入中閾値超過→既存アーム停止・退避→graspでハンド閉鎖→1秒待機→再撮影・再認識 | 挿入前の幅開口で前の予約を消している。退避後の閉鎖が新しい3秒timerを作る。次の幅開口・把持は同じキャンセル経路 |
| 同期通信失敗 | graspの速度read等が失敗→`except BaseException`→予約キャンセル→OFFを試みる→元例外を再送出 | OFF再試行も失敗し得る。OFF失敗はprintだが、元の把持例外自体は上位へ伝わる |
| 非同期通信失敗 | graspは成功返却済み→3秒後のGoal読取又はOFFが失敗→print→予約消去 | **失敗がworkerへ伝わらず、停止要求・試行失敗記録に連結されない。Torque ONが残る可能性** |
| 通常終了 | Wのfinallyで直接OFF→close_port | **timerをキャンセルしない**。OFFとcloseが正常なら危険な新目標は出さないが、後からcallbackが閉じたポートへ読取を試み、エラーをprintする可能性 |
| fatal error | W:1545で直接OFFとcloseを同じtryで実行→SIGINT | OFF失敗時は同じtry内のcloseも実行されない。予約キャンセルもない |
| Ctrl+C | W:438 `arm.emergency_stop()`→サービス所有権の後始末→`os._exit(1)` | **ハンドOFF・timerキャンセル・通常finallyを保証しない**。3秒前にプロセス終了するとdaemon timerも消滅するため、予約OFFに依存できない |

### Dynamixel通信の競合

Hの`_dxl_retry`とtimerは`_DXL_IO_LOCK`を使用する。Dの`_read4`、`_write1`、`_write4`、`close_port`、`reopen_port`等にも同一接続オブジェクトの`_io_lock`があり、同じ接続のパケット通信は直列化される。実験workerはHandBook_Storageをimportするが、当該シーケンス中の同モジュール呼出しはない。

ただし、これは全操作を一つの不可分な処理にする保証ではない。timerの「Goal確認→OFF」の間に、Hの共通ロックを通らない直接の目標書込みが入る経路を将来追加すれば、Dの通信単位のロックだけでは意味的競合を防げない。別Dynamixelオブジェクト・別プロセス間にも同じロックは効かない。今回確認した通常の開口・把持APIではこの迂回はしていない。

**根拠**：[ハンドモック結果](evidence/hand_tests.txt)、[再現用モック](hand_mocks.py)。14テストは異常を再現するテストも含むため、「14通過＝安全認証」ではない。

## 2. 現在の把持制御を採用してよいか

**現時点では正式実験への採用判断を保留すべき。3秒保持方式は維持したまま、次の修正案を検討する。今回は実装していない。**

1. 非同期OFFの成功・失敗・キャンセル理由を、予約IDとともに共有状態／イベントと実験ログへ伝える。失敗をworkerの既存停止処理へ通知し、成功試行として続行しない。
2. 終了時に「予約無効化→進行中callbackとの同期→OFF→必要な読戻し確認→ポートclose」の順序を保証する。ロック保持中の無条件joinによるデッドロックは避ける。
3. Ctrl+Cの即時終了前に、期限を設けたハンド停止を既存安全設計と整合させる。通信が回復しない場合も停止不成立を隠さない。
4. 後日許可された実機検証で、保持開始・実OFF・引き抜き終了の実時刻と書籍の保持状態を記録し、3秒が妥当か判断する。今回この確認は行っていない。

指示どおりH、D、電流監視、位置補正、安全処理、最大試行数を変更していない。

## 3. ROC実験当時との把持制御の違い

比較した保存資料は`backups/roc_full_code_20261116_formal/`内のROC実装とHである。同ROCは`HandBook_Retrieval`をimportして`hand_api.grasp()`を呼ぶ。保存HのSHA-256は`1dd26b01bbe52e82b443d7e7261b4b81df4c018258e1607061b47c4f1c6d9d52`、現在Hは`65449354048e533192ee5eb922936d68ea6e2e3ccb936b851d6353bccb9f1600`。

| 項目 | ROC保存コード | 現在 |
|---|---|---|
| 検知 | 速度停止、最終位置1回読取 | 同じ |
| 把持後 | `_dxl_retry(...disable_torque..., retries=1)`で即時OFFしてから返却 | 検知位置へ目標を書換え、3秒timerを登録して先に返却 |
| 引き抜き開始時 | 正常経路ならOFF指令完了後 | 通常はTorque ONで開始 |
| OFFの失敗 | grasp呼出し中の例外として上位に伝わる | 非同期callbackのprintだけで元呼出しには戻らない |
| 把持途中の例外 | `except Exception: raise` | `except BaseException`で予約キャンセルとOFFを試行後、再送出 |
| 次操作・終了 | 非同期予約なし | 各API入口にキャンセルを追加。ただし正式worker終了経路には未接続 |
| 戻り値 | position、velocity、reason | 診断用close/full_open/位置・速度閾値を追加 |

[全差分](evidence/hand_roc.diff)。これは**保存ソース間の差分**であり、ROC全試行がそのSHAのコードをメモリにロードしていたことを試行別実行記録で証明したものではない。未確認の実行履歴や物理的保持力を推測していない。

## 4. OCR処理の変更前比較表

### 当時の処理を確定した根拠

Aの`REPORT.md`、`REPRODUCE.md`、`reproduce.py`、`evaluate.py`、`evaluation_manifest.json`、`source_comparison.json`、`environment.json`、`parent_runtime.json`、`full_run.log`、各シーンの`console.log`・`measurement.json`・OCR JSONを確認した。

当時の主要コマンドは`.pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_75mm_20261211/evaluate.py --phase full`。pilotは別実行・別保存。`reproduce.py`は新しい出力先に再現するためのプログラムであり、今回実行していない。当時の評価用Python 10ファイルはmanifest記載SHAと一致する。認識関連141ソースを照合し、差異は認識専用wrapper/worker、OCR client、OCR worker、barcode 2ファイル、median-depthの7ファイル。関連差分を追跡し、書籍OCR関数自体が変わっていないことを確認した。

履歴OCR clientは`ocr_worker_client.py.bak.20261212_180051`が当時SHA `7d47cd36667b03729ced2af6a0fa557ba4af71e7582b844997ce96586ad34134`と一致。履歴workerは`OCR/paddle_ocr_worker.py.bak.20261212_174535`が当時SHA `1bfa540d7a004bde9edfa33fdef84af9dbfb0525cffe592f7f7eca105683aef4`と一致する。ファイル名だけで履歴を認定していない。これらを変更前比較・モックの基準に使い、共通ファイルの差替えはしていない。

全100件の保存runtimeで、角度[0,30,-30]、GPU検証済み、100個の異なるworker PID、全件処理後worker不在を確認した。イベント列はOCR要求→SAM3→OCR待機／終了→文字照合である。[来歴検証](evidence/provenance.json)、[実効引数](evidence/effective_arguments.json)、[環境比較](evidence/python_environment_comparison.json)。

| 比較項目 | 12月11日75 mm認識実験の実際 | 正式実機経路・今回変更前 | 判定 |
|---|---|---|---|
| `ocr_worker_client.py` | 上記SHAの履歴版 | prewarm関連機能が追加された現行版 | ソース差あり。正式経路はprewarmを呼ばず、book要求の実効挙動は同じ |
| `paddle_ocr_worker.py` | 上記SHAの履歴版 | barcode OCR幅だけ1920→960 | `run_book_ocr`等はAST同一。対象書籍OCRには影響なし |
| `only_one_tilted.py` | SHA `d008949767e7e5d14545c6c73b1211b021fe7ee17a0874d8bf5e632474a07cbd` | 同じSHA | 一致 |
| `only_one_tilted_gpu.py`、dual-angle、モデル生成関数 | 当時保存SHA | 同じSHA | 一致 |
| `BOOK_OCR_RELOAD_EACH_SEQUENCE` | evaluate.pyで`1`を明示、100件別PID | W:37で`1`を明示 | 一致 |
| `BOOK_OCR_DEVICE` | `gpu`、runtimeでgpu:0を実証 | W:42で`gpu`。今回保存画像3件でもgpu:0を実証 | 一致 |
| `BOOK_OCR_GPU_SAFE` | `1` | W:45で`1` | 環境値一致。ただしこのM経路はこの変数で直列化しない |
| `ocr_resident` | 当該APIにその引数なし。実効として非常駐 | 同じ | 他の実験CLIの同名スイッチと混同しない |
| `ocr_overlap` | 当該APIにその引数なし。非同期要求とSAMが重なり得る | 同じ | 実効overlapあり |
| prewarm | 呼出しなし | 新関数は存在するが正式経路から呼出しなし | 一致 |
| worker再利用 | シーン毎に生成、モデルはそのworker内で1回生成、処理後終了 | 認識試行毎に同じ | 一致 |
| `initialize_ocr_worker` | 呼出しなし | 呼出しなし。reload=1で呼ぶと例外 | 一致 |
| 正常時`shutdown_ocr_worker` | waitのfinallyで終了。評価側finallyでも呼ぶ | waitのfinallyで終了 | 正常時は一致。二度目はworkerなしで即return |
| SAM失敗など、OCR開始後wait到達前のcleanup | evaluate.pyのシーンfinallyで終了 | Eにfinallyなし。通常終了ならatexitに依存 | **差異あり：今回修正** |
| `cleanup_book_ocr` | 関数なし。評価finallyがshutdownを呼ぶ | 関数あり、正式経路から呼ばない | 新関数へ変更する必要なし |
| `abort_ocr_worker_now` | 関数なし | 関数あり、正式経路から呼ばない | 強制abort方式へ変更していない |
| Ctrl+C／強制終了 | 通常のKeyboardInterruptなら評価finallyを通る | 専用SIGINT handlerがos._exit。finally／atexitを通らない | 安全処理の差。今回変更禁止のため維持し残課題に記載 |
| workerの親死亡対策 | Linux `PR_SET_PDEATHSIG=SIGTERM`を設定 | 同じworker関数 | 設定失敗はprint継続。親終了との競合や強制終了全般に対する絶対保証ではない |
| OCRモデル | PP-OCRv5_server_det / PP-OCRv5_server_recのローカル資材 | 同じパス・SHA | SAM3関連を含む30モデル関連ファイル全一致 |
| 辞書 | recモデルの`inference.yml`／`config.json`内`character_dict` | 同一資材 | yml SHA `2c719dba044c4e2228aef8ff92f5f575394d75d24c16de096a33b7cfd902f66d`、config SHA `6a780e213d7a830058ae1b6899c62cc13ca9c1f0f04ae39a27ebb2610fae7c51` |
| OCR用Python | `detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python`、3.10.12 | 同じ | paddlepaddle-gpu3.2.2、paddleocr3.3.2、paddlex3.3.12も一致 |
| 認識親Python | `.pro_hand_book_fixed/bin/python` 3.10.12 | 起動した親Pythonをworkerに継承 | 今回比較は同じ環境を使用。正式起動時もこの環境を選ぶ必要がある |
| 子環境・GPU制約 | LD_LIBRARY_PATH除去、CUDA_VISIBLE_DEVICES=0、GPU fallback禁止、local model/font | 同じ`_build_worker_env` | 一致。親環境内の別Paddle版をOCRに使っていない |
| SAM3との順番 | OCR要求→SAM3推論→OCR待機・終了→照合 | 同じM:599–618 | 一致。GPU_SAFEという名前から直列と推定しない |
| SAM3起動 | 専用18765で事前ロード、時間外 | 正式service sessionが事前準備、通常8765 | サービスの準備状態・warmupは異なり得る。OCR変更対象外 |
| 角度 | 明示BOOK_OCR_ANGLES=`0,30,-30`。CW90を基準に追加回転 | 環境未設定、SHA一致するdual-angleの既定`0,30,-30` | 実効同じ。時計回り換算90,60,120度。環境変更は既存manifest検査対象 |
| 入力サイズ | 保存BGR 1280×720、CW90後720×1280 | カメラ設定1280×720、同じ回転 | ±30度は欠けない拡張canvas（幅1264×高さ1469）。別リサイズ追加なし |
| 検出器条件 | 保存JSONでlimit_side_len64/min、max_side_limit4000、thresh0.3、box_thresh0.6、unclip1.5、text_rec_score_thresh0 | 同じモデル生成・predict、今回出力も同条件 | 一致。文字信頼度閾値と書名類似度閾値を区別 |
| 文字列類似度 | partial_ratio、角度別に計算した最大、**strictly >40** | 同じ | 同点時は0→+30→−30度優先 |
| OCRとマスク対応 | polygonをCW90座標へ逆変換、forced_angle=90、マスクとの重なりで対応、各角度独立、GPU版／既存CPU fallback | 同じ関数 | 一致。アルゴリズム変更なし |
| 初回／全自動再試行 | 独立シーン毎に同条件 | Wの共通loopで全4試行が同じEを呼ぶ | 一致。再試行理由によるOCR設定分岐なし |

## 5. OCR処理の修正内容

**本番動作に関わる変更はEだけ。** offline認識API呼出しを`try/finally`で包み、finallyから既存`ocr_worker_client.shutdown_ocr_worker()`を呼ぶ。12月11日のevaluate.pyがシーンfinallyで行っていた後始末と同じである。

- 成功時：`wait_book_ocr`ですでに終了済みなので追加shutdownは即return。
- SAMが例外を出してOCR待機へ到達しなかった場合：自身のOCR workerを終了し、元の例外を維持する。
- OCR待機の例外・通常のKeyboardInterrupt：同じfinallyを通る。失敗を再試行へ変換しない。
- 正式workerの`os._exit`はfinallyを実行しないため、この修正でCtrl+C経路を修復したとは主張しない。

[修正差分](evidence/experiment_recognition.py.diff)。prewarm、resident化、OCR client複製、履歴worker複製、角度の追加overrideは行わなかった。正常時の実効処理が同じであり、不要なforkや変更を避けるためである。共通shutdownの「停止失敗をprintし参照を消す」既存挙動も当時と同じである。追加の障害注入では、terminateがOSエラーで失敗した場合、履歴版・現行版とも生存workerの参照を消し、次の要求で2個目を起動することを再現した。今回のwrapper追加だけではこの異常系を防げない。[障害注入の証拠](evidence/ocr_shutdown_failure.json)。共通コードの変更禁止範囲のため修正は保留した。

## 6. OCR処理の変更後比較表

| 項目群 | 12月11日認識実験 | 変更後の正式実機経路 | 結果 |
|---|---|---|---|
| 起動／モデル初期化／GPU | 各シーン新規worker、GPU0、同じPython・ローカルモデル | 各試行新規worker、同じ条件 | 一致 |
| resident／overlap／prewarm | 非常駐、OCR要求後SAM、prewarmなし | 同じ | 一致 |
| 角度・サイズ・閾値・対応付け | 上表の保存値・保存ソース | すべて維持 | 一致 |
| 正常終了 | wait finally + 評価finallyのshutdown | wait finally + E finallyのshutdown | 一致 |
| 認識例外／通常KeyboardInterrupt | 評価finallyでshutdown後に結果記録／例外処理 | E finallyでshutdown後に既存例外処理 | OCR終了処理を統一。実験全体の失敗処理は既存のまま |
| 初回・補正上限・異常電流・空把持による再認識 | 各呼出しが同条件 | 共通Eを全試行で使用 | 同一のOCR条件・cleanup適用 |
| SIGINT handlerの強制exit | 評価プログラムの終了方式 | 既存workerのos._exitを維持 | 安全機能の変更禁止範囲として未変更・残課題 |
| 論文の過去結果 | 既存100件 | 上書きなし | 保持 |

## 7. 認識時間の計測区間の違い

A/evaluate.pyは、RGBとDepthを事前に読み込み、その**最初の2回の読取だけ**をメモリから返すcontext内で、`started=time.perf_counter()`→Bのoffline API呼出し→`finally: elapsed=...`を計測する（evaluate.py:176–183付近）。平均は100件の`recognition_total_s`の平均**5.652765380秒**である。

正式workerはW:765で開始し、Eのlive wrapper（ディレクトリ作成、カメラ起動、撮影・保存、offline API、返却値整形）全体を呼び、W:777で終了時刻を取得する。`complete_capture`の追記処理と、その後のロール調整・ロボット座標変換は外側である。`recognition_time_s`の開始・終了位置も値の保存方法も変更していない。追加した正常時shutdownのno-op呼出しは従来の区間内に入る。

| 処理 | 75 mm offlineのrecognition_total_s | 実機recognition_time_s |
|---|---|---|
| カメラ起動・warmup・停止 | 含まない | 含む |
| RGB-D撮影・align・RealSense depth filter | 含まない。保存filtered depthを使用 | 含む |
| 元RGB-Dの初回保存 | 入力コピーは時間外 | 時間内 |
| 親の最初のRGB／Depth読取 | 事前メモリ読込に差替え、ファイルI/Oを除外 | 保存したファイルからの再読込を含む |
| 共通処理内の画像・JSON・点群保存 | 含む | 含む |
| OCR workerによる画像読込、B終端幅での再読込 | 含む | 含む |
| SAM3モデル初期化・ロード | サービスの事前準備で時間外 | サービス準備は認識より前。通常は時間外 |
| SAM3クライアント／runner取得、推論、IPC、マスク保存 | 含む | 含む |
| OCR process起動・初期化 | 含む | 含む |
| OCR推論・終了・wait | 含む | 含む |
| 文字列照合／OCRとマスク対応 | 含む | 含む |
| マスク補正 | 含む | 含む |
| 点群化・depth選別・RANSAC・PCA | 含む | 含む |
| 初期幅推定・最終SAM2互換幅推定 | 両方含む | 両方含む |
| 書籍傾き推定 | 含む | 含む |
| カメラ座標の75 mm目標点・認識roll | 含む | 含む |
| 実機ロール調整・camera→robot変換・最終TCP目標 | 含まない | W:866以降で実行し、recognition_time_s外 |
| GT比較、IoU、評価CSV集計 | 含まない | 対象外 |
| experiment captureログ追記 | 対象外 | W:778以降は時間外 |

Mの`processing_seconds`はBの最終幅推定前に確定する内側の時間なので、5.652765秒とも実機recognition_time_sとも同一ではない。またOCRとSAMが重なり得るため、内訳秒数を単純加算して総時間を復元してはいけない。

今回は新しい時間項目を追加していない。単に撮影後から測るだけでは、offline側が除いた最初のファイルI/Oやrunner準備状態まで一致せず、「同じ計測」と誤認させるためである。厳密な時間比較が必要になれば、撮影後の入力メモリを両方で同じAPIへ渡し、同じSAM準備状態・計測境界で別指標を設計する。既存recognition_time_sを置換・差引き補正しない。

## 8. テストおよびオフライン比較結果

| 検証 | 結果 | 証拠・限界 |
|---|---|---|
| 構文チェック | 30 Pythonファイルでエラー0 | [syntax.json](evidence/syntax.json)。pyc生成なし |
| ハンドモック | 14/14通過 | [hand_tests.txt](evidence/hand_tests.txt)。旧timer競合、実行順、通信失敗、終了・SIGINT、同一接続の通信直列化を検証 |
| OCR新規モック | 7/7通過 | [ocr_lifecycle_tests.txt](evidence/ocr_lifecycle_tests.txt)。現行とSHA一致履歴client、4回の独立起動、同一引数、二重起動なし、正常／応答失敗／timeout／通常interrupt／接続失敗の終了、terminate timeout→kill→wait、resident初期化拒否、wrapper例外cleanup |
| 既存を含む全suite | 138テスト、failure3、error5（同じ1テストの5subtest） | [final_tests.txt](evidence/final_tests.txt)。成功テスト134。既存の不成功4テストは前回調査と同じ |
| 初回・全自動再試行 | 高さ・引数転送、全理由で最大4回、既存入力回数のモック通過 | 既存HeightPaths・RetrySequenceと新OCR client 4回テスト。実機開始はしていない |
| 履歴・モデル | 履歴client/workerのSHA一致、評価プログラム10/10一致、モデル30/30一致 | [provenance.json](evidence/provenance.json) |
| 実OCR・保存画像 | 固定3件を各1回、成功3・失敗0 | 下表。失敗置換・選択的再実行なし |
| OCR停止要求のOSエラー注入 | 履歴版・現行版とも参照喪失と次要求時の重複起動を再現 | [ocr_shutdown_failure.json](evidence/ocr_shutdown_failure.json)。実workerではなくfake processによる異常系検証 |
| 自分が起動したOCRの残存 | 3 PIDともwait後に`/proc/PID`なし | [owned_workers_after.json](evidence/owned_workers_after.json) |
| 条件検査 | 既存の不一致拒否を確認 | [condition_check.json](evidence/condition_check.json)。無効化・再固定なし |

既存不成功は、共通コードとの差異を見るAST比較3件（挿入、tracker、capture/recognition）と、`INSERT_DX`が抽出モック環境にない電流監視テスト1件・5subtestである。前回131テストのfailure3/error5と同じ状態。今回のfinally依存追加で一時的に発生した高さ転送テストのmock不足は、そのテストにshutdownのダミーを渡して解消した。既存の未解決テストを成功扱いにはしていない。

### 保存画像比較

新規`offline_comparison/`に保存。3件は比較前に0001、0037、0100と固定した。撮影だけを保存RGB-Dのコピーに置き換え、変更後E→現在の共通OCR・照合・マスク補正・点群・幅推定を実行した。**SAM3は12月11日の全候補マスク・scoreを再利用**し、再推論しない。したがってOCR変更の影響確認であり、SAM3再現性能や処理速度の新ベンチマークではない。

| scene | 文字列／文字領域／信頼度 | 類似度・対象選択 | 最終マスク差分 | 当時の幅 mm | 今回の幅 mm |
|---|---|---|---:|---:|---:|
| 0001 | 統合結果・3角度とも完全一致 | 完全一致 | 0 pixel | 14.64935169178699 | 14.64935169178699 |
| 0037 | 統合結果・3角度とも完全一致 | 完全一致 | 0 pixel | 12.13718923442917 | 12.13718923442917 |
| 0100 | 統合結果・3角度とも完全一致 | 完全一致 | 0 pixel | 11.008757869993223 | 11.008757869993223 |

全polygon座標・confidenceの最大絶対差0、類似度JSON一致、選択index/score/text/confidenceも一致、選択生マスクも差分0、幅差0 mm。全件OCR runtimeがgpu:0を検証。各件PIDは49534、57158、64706で別々、残存なし。対象選択は同じ候補群に対する同一選択を意味し、新しい独立した書籍ID正解付けは行っていない。[比較詳細](offline_comparison/comparison.json)、[実行スクリプト](offline_compare.py)、[ログ](evidence/offline_compare.log)。

## 9. 変更ファイル一覧

実験専用コード：

1. `captures/thesis/manip_100test/script/experiment_recognition.py`：既存OCR clientのimportと、offline認識呼出しのfinally終了処理。
2. `captures/thesis/manip_100test/script/test_target_height_75mm.py`：AST抽出テストにOCR終了ダミーを追加。
3. `captures/thesis/manip_100test/script/test_ocr_lifecycle.py`：新規のOCR・wrapperモック7件。

調査成果物はこの`analysis/retrieval_75mm_hand_ocr_audit_20261215/`配下のみ。`hand_mocks.py`、`ocr_failure_mocks.py`、`provenance.py`、`offline_compare.py`、読み取り用`check_conditions.py`、REPORTとevidence、保存画像比較結果を追加した。

共通プログラム、ハンド制御、worker本体、SAM3/OCRモデル、既存認識実験、正式実験データ、固定manifest、master.jsonは変更していない。意図的な棚ID `1-1-2-1`を保持した。開始前26,438ファイルのSHA記録と作業後の比較は[preservation.json](evidence/preservation.json)を参照。

## 10. 正式実験開始までの残作業

1. **ハンド異常・終了系とOCR強制終了失敗の採用判断**。3秒保持を維持しつつ、非同期エラー通知とtimerの終了処理について上記修正案を判断する。今回のハンド変更保留を維持する。OCRのOS終了要求失敗時も、生存プロセスの参照保持・再確認・次worker起動拒否などが別途必要。これは履歴版から共通の問題であり、今回の認識アルゴリズム差ではない。
2. **固定条件との不一致の整理**。`validate_prepared`は引き続き`Frozen experiment conditions/source/model changed; refusing to mix results (do not edit the frozen manifest)`で拒否する。既存の共通ソース差分、今回Eの変更、環境キー差分、意図したmaster棚ID変更を、正式条件の管理手順で扱う必要がある。棚IDを元に戻したりmanifestを直接書換えたりして通過させない。今回は再固定していない。
3. **既存テストの不成功を解消・説明する**。今回対象外の共通挿入・tracker等の差異とモック不足について、別途適切な範囲で対応する。
4. **前回preflightの残課題を継続する**。共有ログ混在、補正後画像の保存、通常終了操作等は今回のOCR修正で解消したとはしていない。前回REPORTの開始阻害要因を個別に閉じる必要がある。
5. **許可後の実機確認**。ハンドOFF確認、引き抜きと保持時間、停止時の実機状態は静的・モック・保存画像から証明できない。安全面と正式条件を整えた後、別途許可のもとで確認する。

今回の到達点は、OCRの実効一致確認・限定的cleanup修正・保存画像比較と、ハンドを変更しない安全性調査である。正式実験は開始していない。
