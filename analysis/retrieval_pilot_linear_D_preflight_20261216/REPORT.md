# D案pilot準備・起動前確認報告

新規保存先: `captures/thesis/manip_100test_75mm_pilot_linear_D_20261216/`

**オフライン準備完了。操作者による実機状態の確認後、新pilotの001から開始できるソフトウェア状態。実機接続・初期化・動作、カメラ起動、サービス操作、非常停止解除、実験開始は実施していない。新しい正式実験保存先も作成していない。**

## 条件・初期状態

既存`retrieval_100test.py --prepare --results-root ...`を使用した。[prepare.log](prepare.log)。準備後の`validate_prepared()`は合格し、D案実装報告の承認済み条件スナップショットと現在の固定条件が完全一致。専用コード・共通コードは今回変更なし。実機用単体プログラム、新しいモックテストは作成していない。

| 項目 | 確認結果 |
|---|---|
| 高さ | 75 mm（書籍長手方向） |
| 補正 | linear_D、開始−10°、終了−15°、通常800 counts |
| 電流/試行数 | J1絶対値2.8 A、初回込み最大4試行 |
| 開口待機 | 位置誤差150 counts未満・速度絶対値20未満・3連続。安全監視を維持 |
| 追加撮影/把持 | 補正後RGB追加撮影なし、3秒保持なし、同期トルクOFF |
| 実験計画 | master登録順20冊×各5回、100タスク |
| 実施/成功/失敗 | 0 / 0 / 0 |
| 総試行/総リトライ | 0 / 0 |
| Pending / 復元確認待ち | なし / なし |
| 次回 | 001「簡単実践ロボットシミュレーション」 |
| 開始証跡 | trials・raw_captures・launches・experiment_start.jsonなし |

001～005はいずれも同じ最初の書籍。計画は旧75 mm 12/11・旧正式12/16・pilot_v2_restartとバイト単位で一致。master JSON内容・SHA、SAM3モデルSHA、OCRを含む30モデル/辞書ファイルのSHAも照合済み。モデルをロードする推論は実行していない。SAM3常駐プロセス内の重みは今回直接検証していない。

旧正式/旧restart条件との違いは`source_sha256`と`formal75_private`のD案に関する記録のみ。認識・動作・評価規則・終了処理・入力回数等の他条件は同一。[verification.json](verification.json)、[status.log](status.log)。

初回と全自動再試行で新しい認識結果から補正量を再計算することを、既存の電流/空把持/補正上限の4試行モックで再確認。221件すべて合格、専用39 Pythonファイル構文合格。[tests.log](tests.log)。

## 配架予定（操作者の予定。プログラムへ角度は設定しない）

| 実験 | 操作者が作る配架状態 | 実認識値が予定範囲だった場合のBL |
|---|---|---|
| 001 | 直立 | 800 counts |
| 002 | 右傾斜 | 800 counts |
| 003 | 左10～12° | 800～480 counts |
| 004 | 左13～15° | 320～0 counts |
| 005 | 左15°以上 | 0 counts（検証された姿勢条件内） |

実際のtheta=`-recognized_book_roll_deg`から決まり、予定値を強制しない。目視配架角と認識角が異なる場合も予定番号で補正を上書きしない。005終了後は既存q操作で終了する。

## ホスト・保存先

worker/OCR worker残存なし。準備前19・準備後20の実験ロックファイルについて保持なし。新ロックファイルは既存管理機能が作成・解放したもので、削除していない。

保存先空き容量: 170,717,261,824 bytes（約159.0 GiB）。新pilot内で一時ファイルの書込み・fsync・削除を確認。実験の開始記録は作成していない。

15:46 JSTのGPU: RTX 5070 Ti Laptop、使用7353 MiB、空き4421 MiB、使用率0%。既存SAM3 PID7390が7258 MiBを使用。サービスの起動停止なし。利用状況は時点値で、将来のOCR/SAM3同時使用時の余裕を保証しない。[host_state.json](host_state.json)。

## 旧記録の保全と復元待ち

- 旧正式12/16: 15件（14成功/1失敗）、18試行、Pendingなし、復元確認待ち015。
- 旧pilot_v2_restart: 4件（3成功/1失敗）、7試行、Pendingなし、復元確認待ち004。
- 旧pilot12/15: 001成功、002がrunningのPending。変更なし。
- 旧pilot_v2は001失敗で、現在の保存記録では復元確認待ちなし。過去の会話時点の状態で上書きしていない。

新pilotは独立保存先なので旧結果・Pendingを集計へ取り込まない。旧記録を復元済みと偽装していない。新pilotの準備は現在の物理状態の証明ではないため、操作者による停止・退避・ハンド停止・書籍の復元確認が必要。

旧データ等268,526ファイルについてサイズ/mtimeの変化なし。そのうちコード・設定・管理記録・テキストログ等80,803ファイルはSHA-256も一致。追加/欠落/変更はいずれも0。画像等の全バイナリを再ハッシュした検査ではない。新pilotと本analysisは保全比較から除外。[preservation_after_summary.json](preservation_after_summary.json)。

## 操作コマンド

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


## 成果物

- 新pilotの既存準備機能が作成したexperiment_conditions.json、experiment.json、experiment_plan.csv、book_summary.csv、解放済みロック。
- 本analysis: 検証結果、モックログ、SHA/状態記録、操作手順、保存ログ閲覧スクリプト。既存実験結果の書換えなし。
- ログ閲覧スクリプトは既存正式18試行で重複なし、015/A4最大J1=3.60249996 A、4試行の再試行理由/失敗結果を確認し、新pilotでは「試行記録なし」を確認した。

実開口幅、詰め物の機構状態、D案の改善効果は今回実測していない。今回のpilotで確認する対象として残る。現在のコードには機構状態「詰め物追加の申告あり、時点/寸法未確認」が記録される設定をそのまま採用した。
