# 正式A 実験039・第1試行 停止原因調査

2026-12-17 JST。動作中のsupervisorに対し入力・シグナル・ロック取得/解放・実機接続・サービス照会を行わず、保存ファイルとソース、/procのメタデータだけを読み取った。今回の書込みは新規analysisの本報告のみ。既存実験・コード・設定・Pendingは変更していない。

## 結論

- 直接原因: 特徴点追跡の最終状態がLOSTで、補正に必要な書籍とTCPの位置誤差を測定できず、`[TRACK MEASURE] measurement failed; insertion cancelled: Cannot measure: tracking fit is not valid (LOST/PREDICTED)` を送出した。
- 段階: リーチング・ハンド開口完了後、位置誤差計測時。Y補正、爪挿入、把持、引き抜きには進んでいない。
- 再試行しない理由: 固定規則の自動再試行は異常電流・空把持・補正上限到達だけ。終端的追跡失敗は失敗確定対象で、追加試行を設けない。
- Y/N: 本件は `failure_only` に該当し、操作者がNで記録する扱い。Yはコード上も拒否される。試行削除・039を初回からやり直す・外部中断への付け替えはしない。こちらは代理入力しない。

## 実際の対象パス

依頼文の時刻サフィックスなしの保存先・runtimeは存在しない。稼働中supervisorのコマンド行と保存記録が示す対象は下記。

`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452/`

runtime:
`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452_runtime/launch.py`

以下の略記を使用する。

- ROOT = 上記保存先
- RAW = ROOT/raw_captures/039_A1_20261217_194018_217109_0edebce386d6_live_sam3_refined_sam2_width
- TRIAL = ROOT/trials/039_20261217_194018_217109_285aa4a8db4c
- CODE = /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75

独立したjournal.jsonlは見つからず、`TRIAL/result.json` が実装上のdurable journal。試行保存先 `TRIAL/1/` と `copy_manifest_1.json` も存在する。

## 時系列と到達段階

時刻はJST。JSON内の明示時刻、画像の注記、ファイルmtimeを区別する。

|時刻|処理・確認結果|証拠|
|---|---|---|
|19:39:43頃|隔離ラッパーとsupervisor起動|/proc開始時刻（推定）|
|19:39:46.634529|worker起動要求を記録|launches/749f5d3bc461471fbf42d5889c41cf23.json|
|19:40:17頃|今回書籍開始時の撮影姿勢復帰。位置誤差0.00 mmを出力|logs/ros/python_1274997_1797503994998.log|
|19:40:18.217109|039・第1試行予約/開始|TRIAL/result.json timestamp|
|19:40:18.749829|RGB-D撮影開始|capture_provenance|
|19:40:21.821786|RGB-D取得|capture_provenance.rgbd_acquired_at|
|19:40:28台まで|OCR完了・worker終了を記録|logs/ocr_lifecycle.jsonl。通知の受信時刻と内部処理時刻を混同しない|
|19:40:30.844079|認識呼出し正常復帰、12.615445秒|recognition_capture.json|
|リーチング前|SAM3 28候補、対象書籍同定、幅・傾き・目標姿勢算出完了|sam3_service_inference.json、sam3_refined_sam2_width_result.json、experiment_tcp_target.json|
|19:40:32.567頃|追跡開始画像保存。TRACKING、対象159点・背景850点|tracking/raw/00_start.*。時刻はmtime|
|19:40:32.568411|リーチング段階開始|execution_stages|
|開始約0.70秒後（19:40:33.346頃保存）|最初の中間記録ですでにLOST、対象/背景inlierとも0|tracking/01_reaching.png、tracking/raw/01_reaching.*|
|19:40:35.186頃まで|リーチングAPI return=0、実TCPが目標に一致|experiment_tcp_reaching.json。時刻は保存mtime|
|19:40:35.244367|開口指令1回送信|gripper_opening.json command_called_at|
|19:40:36.413335|開口完了|同completed_at、status=completed|
|19:40:36.668709|リーチング後の新規RGB/Depth 3組取得完了|tracking/post_reaching_capture.json。補正後追加撮影ではなく既存の追跡終端撮影|
|19:40:37.437846|位置誤差測定失敗をtracking_failedとして記録|failure_events|
|19:40:37.447076|同じ例外を外側でfatal_errorイベントとして記録|failure_events。主program_statusはtracking_failedを保持|
|上記例外後|コード上は停止・worker終了処理へ移行|worker.py 1472～1514、sigint_handler。停止API完了の時刻付き実績ログはない|
|19:41:34.874～.997頃|停止レビューによる試行保存、コピー、awaiting_manualへ移行|補正JSON・試行JSON・TRIAL/result.jsonのmtime。STOP入力の正確な時刻そのものではない|
|調査時|supervisorで同じ039のY/N判定待ち|依頼画面、awaiting_manual、結果null、稼働プロセス|

認識の詳細: success=true、OCR選択文字列「演習機械振動学」、選択OCR confidence=0.907431、類似度100（閾値40）。推定幅11.722508 mm、master実測幅11.5 mm、誤差+0.222508 mm。raw roll=107.979553°、reaching用=-17.979553°。各角度の定義は別であり、raw PCA角度をそのまま鉛直からの傾きとは扱わない。

リーチング目標XYZ=[504.229504, -322.189709, -118.959721] mm。API取得実TCPとの差ノルム約0.0000207 mm。これはSDK報告値であり外部計測精度の証明ではない。

開口: 要求11.722508 mm、校正後22.069053 mm、開始3448、目標7855、完了7839 counts、差16 counts、最終速度0、3回連続判定成立、送信1回、約1.169秒。物理爪間隔を実測した値ではない。A案800 counts。

Y補正: 未計算・未指令。爪挿入、把持、引き抜き: 到達前に例外で中止。停止後の自動退避・撮影姿勢復帰: 完了記録なし。この例外経路自体は非常停止であり、退避動作を実施する経路ではない。開始時の撮影姿勢復帰を停止後の退避と混同しない。

## 追跡喪失の詳細と限界

`tracking_summary.json` は status=LOST、initial_matches=1088、target_inliers=0、background_inliers=0、error=null。初期ORB位置合わせは成立している。初期inlier表示0は初期状態の値であり、特徴点が初めから0だった意味ではない。保存npzには対象159点・背景850点がある。

最初の0.7秒後の保存画像から最終画像までLOST、保存点数も0。`experiment_tracking.py:243` は一度LOSTになると以降のstepをreturnするため、この試行内で再獲得しない。`final_rectangle_fit.json` に輪郭座標や深度が残っていてもvalid=false。見かけ上の矩形があることを有効な追跡結果とは扱えない。

`_reference_comparison()`（同674行）がvalid=falseを拒否し、worker.py:936～940が必須測定値の欠損を検出して例外化する。計測失敗を無視して挿入しない、既存の安全側の挙動である。

保存画像を確認すると開始フレームは非常に暗く、次フレーム群は明るい。raw RGBから算出した8bitグレースケール平均は開始17.78、最初の中間112.25、最終103.53。画像構成・カメラ姿勢も変わるため、この比率を露出倍率とは解釈しない。明るさの大きな変化、移動・ブレが特徴点対応の喪失に関係した可能性がある。

初期化直後のウォームアップは4フレーム（experiment_tracking.py:1029）。ただし、露光時間・gain・全連続フレーム・各フレームのLK/RANSAC棄却理由が未保存であり、自動露出が根本原因とまでは断定できない。今回の停止を直接説明する追跡LOSTは確定、LOSTに至った撮像/対応付けの根本要因は未確定。

## 異常の切り分け

|項目|今回の根拠と判定|
|---|---|
|認識失敗|認識success=true、対象一致。直接原因ではない|
|特徴点追跡失敗|LOST、終端fit valid=false。直接原因|
|追跡タイムアウト|今回の送出例外はタイムアウトではない。スレッド終了後の測定拒否。総tracking_time_s=6.577197、summaryの追跡区間duration_s=4.187は計測区間が異なる|
|RealSense取得異常|初期RGB-D取得・終端3組取得済み、capture_error=null、depth_available=true。終端取得失敗の証拠なし。ループ内の一時的wait_for_frames RuntimeErrorは継続され保存されないため、全期間ゼロとは断定しない|
|開口タイムアウト|completed、約1.169秒、deadline約15.205秒。該当しない|
|Dynamixel通信異常|開口の送信・位置/速度読取りは完了。通信例外記録なし。全通信の正常性や停止後OFF成功を保証するログではない|
|補正上限超過|補正値算出前に中止。該当イベントなし|
|電流閾値超過|039の検出イベントなし、挿入診断なし、フラグnull。全体の検出5件は既存試行分。nullを測定済み正常電流と解釈しない|
|xArmエラー・警告|リーチングSDK return=0。CSVのmotion_errorと「xArm7 error」は広いexceptの分類で、機器固有エラーコードの証拠ではない。今回の機器エラー/警告コードの保存証拠なし|
|非常停止処理|コード上のfatal例外→自プロセスSIGINT→arm.emergency_stop、hand torque OFF、os._exit(1)の経路と整合。実際の各API応答や物理停止完了時刻は保存されていない|
|CUDA|SAM3/OCR推論完了。CUDAエラーの保存証拠なし|
|隔離環境|workerが起動し実機動作・認識まで到達、固有のmount/権限/ソース検査エラー記録なし。隔離がLOSTの原因という証拠なし。ただし撮像タイミングなどへの間接影響を未比較のまま完全否定はしない|

fatal時の `disable_torque()/close_port()` とsigint_handlerは例外を一部捕捉しており、今回は正常cleanup_main/ocrのshutdown記録がない。保存されているshutdown JSONは前日23:20のものなので、今回の正常終了証拠としては使えない。

## N/Aの理由

`experiment_runtime.py:639` 付近の表示は値がNoneならN/Aを出す。

- Commanded correction: worker.py:964付近で補正計算成功後に設定する。今回は936～940行で例外、未設定。
- Actual correction: Y移動後の実TCP差から設定する。Y移動自体が未実行なので未設定。
- Tracking to correction: 961行で「追跡開始から補正計算終了」までを設定する。計算終了へ到達しないため未設定。追跡そのものは6.577197秒記録されており、N/Aは追跡未実施を意味しない。

計測欠損を0 mmや0秒に補完してはならない。記録の消失ではなく、当該段階に到達していないことに対応するnull。

## 再試行せず現在の画面になった経路

固定 `FORMAL_EVALUATION_RULES.md` は終端追跡失敗に追加試行を認めない。最大4試行は全エラーに対する無条件リトライではなく、3種類の規定事象だけの上限。

worker内でtracking_failedを記録→外側でfatal_errorを追記→fatal経路で自分自身へSIGINTを送り終了する設計。表示上の「Ctrl+C detected」はこの自己SIGINTでも出るため、操作者がCtrl+Cを押したと断定できない。今回調査からシグナルは一切送っていない。

supervisorの `retrieval_100test.py:165` は終了codeが0/2/130以外でPendingがあれば `review_pending()` に入る。そこで停止確認、STOP、`prepare_stopped_review()`、Y/Nという順序となる。`Worker interrupted; no motion replay` は停止レビューで付加する定型文であり、追跡失敗を外部中断へ変える分類ではない。

調査時のプロセスはbwrap PID1274993、supervisor PID1274994（開始19:39:43頃）。実機worker PID1274997とOCR workerは既に終了。対象lockのinode41188258に対するFLOCKをsupervisor1274994が保持していることを/proc/locksの読取りで確認した。こちらからロック取得・解除を試していない。

launch記録は19:39:46の1回のみ。以前の準備時には38確定・039未予約だったため、今回の再開で039を新しく予約し物理試行を1回実施した。その途中失敗後、同じsupervisorがSTOPレビュー・Y/N待ちへ進んでいる。停止レビューのために039を再実行した形跡はない。

STOP入力前から039は結果未確定のPendingだった。予約直後から結果が確定するまでPendingであり、STOPで新たな物理試行を開始したわけではない。STOP入力そのものの監査時刻は保存されていない。`awaiting_manual` と定型文、19:41:34頃の保存mtimeはSTOP受理後のコード経路に整合するが、正確な入力時刻や実際の物理退避を独立に証明しない。

## Y/Nと集計

`experiment_adjudication.py:11,18～30` のKNOWN_FAILURESにtracking_failedが含まれ、今回のoutcome gateはfailure_only。`experiment_runtime.py:651` 付近はYを拒否する。固定規則どおり、操作者がNでこの039を失敗として記録する扱い。

理由欄には例として「特徴点追跡LOSTにより位置誤差を計測できず、Y補正・挿入前に停止」。既存理由が保存されているため、空欄でも現在理由が維持される。これは提案であり入力は一切行っていない。実際の停止/退避が確認できていない場合に確認済みと回答してはならない。

現在: 確定38、成功38、失敗0、総試行44、リトライ5、039 awaiting_manual・result=null。039は未確定なので成功率の分母にまだ入っていない。復元未確認フラグfalseを持つPendingであり、完了済み実験に対する「復元確認待ち」とは区別する。039のY/N確定前に040を開始しない。

本調査では原因特定と既存評価規則への照合のみを行い、039の確定、再試行、復元、終了、再開は実行していない。
