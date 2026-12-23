① 環境有効化（同じ端末で順番に実行）

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
PILOT_D_ENTRY=captures/thesis/manip_100test/script/formal75/retrieval_100test.py
PILOT_D_ROOT=captures/thesis/manip_100test_75mm_pilot_linear_D_20261216
```

② 新pilot進捗確認（読取りのみ）

```bash
python -B "$PILOT_D_ENTRY" --status --results-root "$PILOT_D_ROOT"
```

③ 旧実験の復元確認待ちの確認（読取りのみ）

```bash
python -B "$PILOT_D_ENTRY" --status --results-root captures/thesis/manip_100test_75mm_formal_20261216
python -B "$PILOT_D_ENTRY" --status --results-root captures/thesis/manip_100test_75mm_pilot_v2_restart_20261216
python -B "$PILOT_D_ENTRY" --status --results-root captures/thesis/manip_100test_75mm_pilot_20261215
```

新pilotは未開始で復元確認待ちなし。現在のアームの停止・退避、ハンド停止、書籍の再配架を操作者が実機で確認する。物理状態は保存記録から判定できない。非常停止解除は今回実施していない。
旧正式015・旧restart004の復元未確認と旧pilot002のPendingを、新pilot開始のために完了扱いへ書き換える必要はない。新pilotは別管理であり、旧記録を保全する指定に従って旧系列の`--review-pending`は今回使用しない。新保存先が旧系列の物理復元を確認してくれるわけではない。

④ pilot開始（操作者が実機確認後に実行。接続・初期化・動作を伴う）

```bash
python -B "$PILOT_D_ENTRY" --results-root "$PILOT_D_ROOT"
```

通常時は既存どおり開始時Enter、成否Y/N、失敗時の理由、再配架後Enter。角度・幅・配架数などの追加入力なし。全100タスクの既存入口で実行し、5件自動停止は追加していない。

⑤ 正常終了

005のY/N確定後に表示される「Enter：次の実験へ / q：保存して正常終了」で次を入力する。

```text
q
```

qはシェルコマンドではない。005の成否・各試行が保存された状態で終了し、006を予約しない。005の復元確認は未確認のまま残る仕様。終了処理の完了表示まで待つ。Ctrl+Cはこの正常終了操作とは異なり、停止とPending確認が必要になりうる。

⑥ 終了後ログ確認（worker終了後、保存ファイルのみを読む）

```bash
python -B "$PILOT_D_ENTRY" --status --results-root "$PILOT_D_ROOT"
python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root "$PILOT_D_ROOT"
python -B analysis/retrieval_pilot_linear_D_preflight_20261216/inspect_pilot_logs.py --results-root "$PILOT_D_ROOT"
```

最後のコマンドは全試行をCSV形式で表示する。`theta_deg_left_negative`＝左負の実認識角、`requested_width_mm`＝要求幅、`effective_backlash_counts`＝実効BL、`baseline_A_goal_counts`＝Aの仮想目標、`D_sent_goal_counts`＝D送信目標、`arrived_counts`＝ログの最終モータ位置（`opening_status=completed`と併せて到達を判断）、`max_abs_J1_A`＝保存されたJ1絶対電流最大、`entered_retry_reason`/`next_retry_reason`＝再試行理由、`attempt_program_status`＝試行結果、`task_final_success`＝タスク最終成否（1成功/0失敗、未確定は空欄）。欠損値を0で補わない。raw/確定コピーを重複試行として数えない。
これはログ閲覧専用スクリプトであり、実機用単体テストプログラムではない。制御・SDKをimportせず、ファイルを変更しない。終了処理・OCR所有ログ等は既存`inspect_saved_run.py`で確認する。

⑦ 中断後・翌日以降の再開

新しい端末では①から環境を有効化する。まず②のstatusを実行し、Pending/復元確認待ちがある場合だけ、実機の停止・退避と物理復元を確認したうえで次を実行する。

```bash
python -B "$PILOT_D_ENTRY" --review-pending --results-root "$PILOT_D_ROOT"
```

これは必要時にxArmへ読取り接続する操作者用コマンド。アーム停止をSDKで確認し、ハンド停止・復元は操作者にも確認する。機器を動かしたり非常停止を解除したりする処理ではない。STOPは実際に確認できた場合のみ入力し、再配架後のEnterも物理復元後に入力する。Pendingでは成否の確認が追加され、記録だけで成否不明ならPendingを維持する。証拠なしにY/Nを確定しない。確認処理だけで終了し、自動で実験を開始しない。

その後、状態を確認して通常入口を再実行する。

```bash
python -B "$PILOT_D_ENTRY" --status --results-root "$PILOT_D_ROOT"
python -B "$PILOT_D_ENTRY" --results-root "$PILOT_D_ROOT"
```

5件確定してq終了した場合は006から再開。既存失敗をやり直すために番号を戻さない。未開始の現在は001から開始する。
