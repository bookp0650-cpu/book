# 75 mm専用コード：pilot_v2

共通制御・親script・既存pilot・正式manifestは変更しない。入口はこのディレクトリの `retrieval_100test.py`。

- 把持は速度停止→位置取得→ROC方式の同期トルクOFF。3秒保持なし。
- OCRは12/11認識実験と同じ条件。自身のworker終了を確認してから次を起動。
- 補正後RGBの追加撮影は廃止。workerから撮影モジュールをimport/callしない。旧モジュールは履歴参照用として残る。
- 初期RGB-D・認識・tracking/raw/99_final_rgb.png・補正前後TCP・時間・電流・再試行ログは維持。
- 開口：元の校正式・相対目標計算を維持し、位置指令を1回だけ送信。通信失敗時は再送・再接続せず停止。
- 開口完了：目標位置との差が150 counts未満、速度絶対値20未満を3回連続確認。50 ms周期で確認する。非ゼロ移動では速度または位置の変化を観測するまで完了にしない。
- 開口完了後にtracker.stop→Y補正→既存停止確認→既存1秒待機→挿入。トラッキングスレッド終了確認も維持。
- 開口失敗時は既存トルクOFF APIを試み、既存emergency_stop・Pending保持・main cleanupへ進む。再試行条件には追加しない。
- 目標手前の連続停止、移動範囲逸脱、通信／監視異常、期限超過を停止理由として保存。
- q・終了cleanup・最大4試行・J1 2.8 A・空把持・補正閾値・通常の入力回数は維持。

待機期限は `(|goal-start| + 2×150)/(20×0.229×4096/60) + 3×0.05` 秒。速度閾値に相当するエンコーダ速度を基準にした保守的な失敗期限であり、実機の所要時間予測ではない。期限到達を成功とせず、位置・速度を実測する。SDK呼出しの途中を割り込んで打ち切る機構ではなく、各読取り後にも期限を確認する。既存の別スレッド監視は継続する。

各試行の `raw_captures/<shot>/gripper_opening.json` に要求／校正幅、指令直前位置、送信目標、指令・完了時刻、位置と速度の全サンプル、完了所要時間、失敗理由、異常時トルクOFF結果を保存。確定時は既存のコピー処理で `trials/<trial>/<attempt>/` に保存。Pendingはraw側を参照する。
要求幅・校正幅・エンコーダ到達確認は物理的に実測した開口幅ではない。`command_requested_at`は送信意図を保存する時刻、`command_called_at`はSDK呼出し直前、`command_returned_at`は正常復帰時刻。

新しい保存先：`captures/thesis/manip_100test_75mm_pilot_v2_20261216/`（デフォルトも同じ）。旧pilotと同じ20冊×5回の計画。1～3件後に再配架プロンプトでqを入力する。自動3件停止はない。

旧pilotは001成功・002 Pendingのまま保全。旧正式保存先も0/100のまま保全する。今回のソースとは条件が異なるため、旧固定条件での起動検査は不一致として拒否する。旧manifestを編集して回避しない。正式用条件はpilot_v2の動作確認後に別途固定する。

開始コマンドは実機初期化・移動を伴う。今回の準備では実行しない。非常停止解除や物理復元は自動で行わない。既存Pendingの取扱いとは別に、ユーザーが安全な開始状態を確認してからpilot_v2を実施する。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_pilot_v2_20261216
# 下記はユーザーによる実機確認開始時のみ実行
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_pilot_v2_20261216
```

保存ログのみの確認：

```bash
python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root captures/thesis/manip_100test_75mm_pilot_v2_20261216
```

オフライン検証・準備報告：`analysis/retrieval_formal75_pilot_v2_20261216/REPORT.md`。

### 2026-12-16: D案の試験用バックラッシ補正

`experiment_backlash.py` の `BACKLASH_POLICY='linear_D'`、開始角 `-10.0`、終了角 `-15.0` を使用する。
左負の書籍角 `theta_deg=-recognized_book_roll_deg` に対し、
`k=clip((theta_deg-end)/(start-end),0,1)`、`effective=round(GRIPPER_BL*k)`。
共有YAML由来の名目補正量と実効値の差を、従来の相対増分から位置制限前に一度だけ引く。
`BACKLASH_POLICY='constant'` へ実験前に変更すると旧方式Aの目標位置計算に戻る。
いずれもソース変更として固定条件検査の対象になる。既存manifestを編集して再開しない。

適用姿勢は右棚、左可動爪・右固定爪、保存26試行の基準RPYに限定する。
PCA軸と認識roll、基準姿勢、指令と開口直前実TCP姿勢の整合性を検査する。
姿勢誤差許容は既存の撮影姿勢復帰と同じ1°。未対応姿勢・欠損・非有限値は停止対象。
PCA軸向きが変わり既存リーチング分岐と食い違う場合も補正を適用しない。
`MECHANISM_STATE` は詰め物追加の申告と未確認事項を記録する設定であり、実測・取付検証を代替しない。

各 `gripper_opening.json` の `backlash` に方式・角度・実姿勢・係数・counts・機構状態を追加。
既存の目標位置・位置速度時系列に加え、従来仮想目標、補正後目標、clamp前後を保存する。
開口中は補正量を再計算せず単一指令の完了を待つ。自動再試行では新しい認識結果で再計算する。

この変更はオフライン・モック検証段階。実開口幅や出庫成功率への効果は未検証。
新規pilot保存先、条件固定、実機起動は別途指示後に行う。上記の旧保存先への起動例を
変更後ソースで実行しても固定条件の不一致により停止することが期待される。
