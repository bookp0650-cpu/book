# 75 mm専用コード修正・pilot_v2準備結果（2026-12-16）

修正とオフライン検証を完了し、新しいpilot_v2を準備した。実機接続・動作、非常停止解除、実験開始、サービス操作、他プロセスの停止は行っていない。旧pilot001成功・002第1試行Pendingと、正式0/100を保全した。

## 1. 修正内容・フロー

補正後RGB撮影はworkerのimportと呼出しを削除した。`post_correction_capture.py`は過去処理の参照用として残しているが実行経路に入らない。撮影未実施は `enabled=false / status=disabled_by_protocol` として固定条件と、当該地点まで到達した試行journalへ記録する。追加撮影時間はnullであり、撮影失敗にも0秒の実測にも扱わない。

| 修正前 | 修正後 |
|---|---|
| リーチング→開口指令→関数復帰 | リーチング→開口指令を1回送信→位置と速度で開口完了を確認→既存停止確認 |
| tracker.stop→最終RGB-D・追跡計測 | 開口完了後にtracker.stop→同じ最終RGB-D・追跡計測 |
| Y補正→撮影前停止確認→追加RGB撮影→撮影後停止確認 | Y補正→既存監視・停止確認（カメラなし） |
| 既存1秒待機→挿入 | 同じ既存1秒待機→挿入 |

開口待機はtracking/raw/99_final_rgb.png取得前に置いた。認識、追跡、位置補正アルゴリズムを変えず、開口完了後の最終画像・計測へ進む。トラッキングスレッド終了確認も独立して残す。待機によりtracking_time_sには開口完了待機時間が含まれるが、既存の計測開始・終了位置や保存項目を上書き・変更していない。開口時間を別ログに追加した。

## 2. 開口完了判定

`experiment_opening.py`はSDKをimportしない専用モジュール。専用handから既存YAML由来の値を渡す。幅校正 `(requested_width - calib_b) / calib_a`、asin、ギア比、backlash、相対目標の計算と上限・下限clampは元処理と一致することをAST抽出モックで確認した。要求幅と校正幅は指令計算の入力であり、実物の開口幅の測定ではない。

- 送信に使う同じgoal値を保存し、位置指令を1回だけ送る。成功応答不明も含め通信失敗時に再送・再接続しない。同じ試行のログが既に存在すれば再呼出しも拒否する。
- `abs(goal - present_position) < 150 counts` と `abs(present_velocity) < 20 raw counts` を両方満たすサンプルを3回連続確認する。閾値は既存値を維持し、等号は成功にしない。
- 非ゼロ距離の指令では、速度絶対値20以上、または位置変化が `min(150, abs(goal-start))` 以上という動作の観測があるまで、直後の速度0を完了扱いにしない。指令距離が0の場合も3回の安定確認は必要。
- サンプル間の待機は既存相当50 ms。通信・保存処理の時間は別途かかる。固定時間の経過では完了にしない。
- 動作を観測した後、目標手前で停止条件を3回満たす場合は `stopped_before_target` として停止する。これは閾値に基づく判定であり、機械故障の断定ではない。
- 開始位置～送信目標位置の範囲を既存位置閾値150を超えて逸脱した場合も停止する。通信／監視異常、非有限値、期限超過も失敗とする。
- 失敗時は既存のトルクOFF APIを試み、成功・失敗を記録する。続いて既存の `Session.halt → arm.emergency_stop → main cleanup` へ進み、挿入・試行の自動再実行はしない。既存の退避・非常停止・main cleanup実装は変更しない。

待機期限は以下の距離依存ポリシーとした。

```text
(|goal-start| + 2×150) / (20×0.229×4096/60) + 3×0.05 秒
```

X-seriesの速度単位と4096 counts/revolutionにより、既存の速度停止閾値に相当する速度を基準として、指令距離と位置許容幅・安定確認時間を加えた保守的な失敗期限である。実機速度や所要時間の予測ではなく、期限超過は失敗にする。今回の300が正常動作だったとは仮定しない。

SDK呼出し自体を割り込んで打ち切る仕組みではなく、ループ入口と読取り終了後にdeadlineを検査する。通信タイムアウトは既存SDKに従い、別スレッドの既存安全監視は待機中も継続する。実機での所要時間・安定確認の妥当性はpilot_v2で確認する。

## 3. 安全監視・維持仕様

既存の `require_stopped()` とその閾値を変更していない。開口後とY補正後に同じ停止確認を実行する。待機中はモータread前後にmonitor異常・state/errorを確認する。xArm異常監視と挿入中のJ1電流監視は従来どおり。

把持grasp、補正量計算関数、SIGINT handler、mainのASTが修正前と一致。OCR各専用モジュール、認識・追跡計算、arm、retry_capture、experiment_shutdownのファイルも変更していない。

75 mm、ROC同期OFF、OCR条件、SAM3/認識、補正0.10～10 mm、基準185 mm、J1 2.8 A、87 mm挿入、空把持3200～3800、最大4試行、再撮影姿勢復帰、既存1秒待機、q、ログ分離、通常の操作者入力回数を維持。開口失敗は新しい自動リトライ理由にはしない。

## 4. 新しいログ・既存ログ

`raw_captures/<shot>/gripper_opening.json` を各試行に保存する。確定時は既存の試行コピーに含まれ、`trials/<trial>/<attempt>/gripper_opening.json` にも保存する。中断/Pending時はraw側の記録を参照する。

| 内容 | フィールド |
|---|---|
| 要求／校正後開口幅 | requested_width_mm / calibrated_width_mm |
| 指令前位置／送信目標 | position_before_command / target_position |
| 指令回数・応答 | command_count / command_returned |
| 送信意図保存時刻／SDK呼出し直前／復帰 | command_requested_at / command_called_at / command_returned_at |
| 位置・速度の時系列 | samples：時刻、相対秒、position、velocity、位置差、安定回数、動作観測有無 |
| 完了時位置・速度 | final_position / final_velocity |
| 完了時刻／所要時間 | completed_at / opening_time_s |
| 結果／異常理由 | success / status / reason |
| 期限・条件 | timeout_s / timeout_policy / configuration |
| 異常時トルクOFF | failure_torque_off.success / error |

時系列は都度atomic保存する。失敗時は取得済みの部分サンプルも残す。ログ保存自体の障害も呼出し元へ伝播し、正常完了として扱わない。

初期RGB-D、認識結果・書籍幅/傾き、特徴点追跡、99_final_rgb.png、リーチング実TCP・誤差、Y補正指令・補正前後TCP・実変位、従来時間、電流・再試行履歴を維持。`inspect_saved_run.py`は固定された撮影無効条件と、Pendingを含むraw側の開口記録を表示する。

## 5. 検証結果

全モック **202件、failure 0、error 0**。所要22.813秒。[全ログ](evidence/tests.log)

前回準備時の176件（従来167件＋準備/終了検証9件）を基礎に、廃止撮影のテストを非実行・安全ゲート確認へ置換し、開口・統合検証26件を追加した。

- pilot002と同じ速度300→目標到達→安定停止、初期速度0、位置許容内の初期0、安定途中の再加速。
- 目標手前停止、動作未開始、目標付近で動き続ける、速度/位置閾値境界、逆方向/過大移動。
- 通信例外、書込み応答不明/異常戻り値、監視異常、読取り中の期限超過、ログ保存障害、OFF失敗。
- 指令は1回、同一ログへの再呼出し拒否、開口未完了で補正/挿入しない、Pending保持。
- 新規撮影関数が呼ばれない、撮影ディレクトリ/画像を作らない、撮影無効を失敗としない。
- 実際の開口待機ロジックを含めた初回・電流/空把持再試行、既存の補正上限再試行、最大4試行、q・終了失敗・worker/lock解放。

構文チェック42ファイル成功。実機SDK import・ネット接続を禁止するガード下で実施。テストの書込みは/tmpだけに制限した。実機の物理性能を証明する検証ではない。

## 6. 保全・変更ファイル

**116,286ファイル、60,037,293,385 bytesについてSHA-256とサイズの差分0件**。[保全結果](evidence/preservation.json)

対象は旧pilot全記録、正式準備、旧12/11、旧90 mmツリー（今回の専用コードを除く）、認識実験、backups、Git tracked既存ファイル、共通Python、master、共有ログ、モデル資材等。既存のdirty変更も維持した。SAM3/OCRモデル・辞書30資材のSHAを検証した。

専用コードの変更は12ファイル。[一覧](evidence/changes.json) / [差分](evidence/diffs/) / [SHA](evidence/source_sha256.json)

- 追加：`experiment_opening.py`、`test_opening.py`
- 更新：`experiment_hand.py`、`retrieval_100test_worker.py`、`experiment_runtime.py`、`experiment_conditions.py`、`inspect_saved_run.py`、`README.md`
- テスト更新：`test_book_geometry.py`、`test_formal75_features.py`、`test_retrieval_100test.py`、`test_shutdown.py`

今回の新規保存先と、このanalysis報告ディレクトリも新設した。共通プログラムは変更していない。

## 7. pilot_v2の準備・既存状態

既存の `--prepare` を使用し、新規保存先だけを登録した。ハードウェア/モデル初期化は行っていない。[準備ログ](evidence/prepare.log) / [読取り検証](evidence/verification.json)

| 項目 | 旧pilot | 新pilot_v2 | 正式 |
|---|---|---|---|
| 確定 | 001成功、1/100 | 0/100 | 0/100 |
| Pending | 002第1試行、復元未確認 | なし | なし |
| 確定済み試行／retry | 1／0（別に002中断あり） | 0／0 | 0／0 |
| 次番号 | 未確定002 | 001 | 001 |
| 固定条件 | 変更なし | 修正版で新規固定 | 変更なし |
| 修正版による起動条件検査 | 不一致として拒否 | 通過 | 不一致として拒否 |

旧pilotの`needs_restoration`表示は確定済み結果だけが対象であり、002が物理復元済みという意味ではない。002のrestoration_confirmed=falseをそのまま保存している。

3保存先の計画はバイト単位で一致（20種類×各5回・同じ順序）。master整合性、棚ID維持を確認。変更条件は専用の開口確認・追加撮影無効と使用ソースで、それ以外の条件項目は旧pilotと一致。

新manifest SHA-256：`5fa1f7d2133136a4c100ce3cc19bdd7398a47249d266a01366238c6545d2e248`

計画SHA-256：`2391c78b65cb3d7d2cc8d85219d50b3e2063c05dfcd023ad10f074389657a53c`

新条件には181ソースのSHAを保存。デフォルト保存先もpilot_v2へ変更した。旧正式用条件を修正版で起動できないのは、条件混在を防ぐ検査が働いた結果であり、無効化していない。

00:29:48 JSTに実験/OCR worker残存なし、旧pilot・正式・新pilotのlock保持者なしを確認した。lockファイルは削除していない。[プロセス・ロック証跡](evidence/worker_locks.json)

## 8. ユーザーが後で実行するコマンド

開始コマンドは実機初期化・移動を伴う。今回はこちらでは実行していない。非常停止中の実機と書籍の状態は読取り接続もしておらず、開始可能な物理状態であるとの判断はしていない。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
```

進捗（実機非接続）：

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_pilot_v2_20261216
```

pilot_v2開始：

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_pilot_v2_20261216
```

終了後のログ確認（実機非接続）：

```bash
python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root captures/thesis/manip_100test_75mm_pilot_v2_20261216
```

1～3件で終える場合は再配架プロンプトにqとEnter。3件での自動停止ではない。

## 9. 正式実験までの残作業

1. ユーザーが実機・書籍・棚の状態を確認し、必要な安全な復元を行う。今回の作業は非常停止を解除しない。
2. pilot_v2で開口の位置・速度ログ、完了までの時間、最終追跡画像、補正、保持・引抜き、再試行、q終了とlock/worker解放を確認する。
3. 結果を踏まえて修正版を採用した後、正式用条件を別途固定する。現正式manifestは今回更新しない。
4. 旧pilot002は証拠付きの判断対象として保全する。新pilot_v2の結果で上書き・成功扱いにしない。

ソフトウェアの修正・オフライン検証・pilot_v2準備は完了した。開口の実機所要時間、機械的状態、即時OFF後の実物保持等は未検証であり、pilot_v2で確認する。
