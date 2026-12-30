# 正式75 mm条件固定・事前確認準備 完了報告

2026-12-15。プロジェクト `/home/book/pro_book_SAM3/pro_hand_book_python`。

**ソフトウェア準備上、ユーザーによる事前動作確認を開始可能。** 終了処理修正を含む176モックテスト、40ファイルの構文検査、両保存先の正式条件検査が成功した。実機接続・初期化・事前確認・正式実験は一度も開始していない。

## 新規固定の結果

複雑な再固定機構は追加せず、既存の `retrieval_100test.py --prepare --results-root ...` を使った。今回の専用コード修正・モック検証完了後に実行した。SDK/model importとsocket接続、指定新規保存先以外への書込みを禁止した準備用guardの下でも成功。

| 用途 | 保存先 | 固定日時 JST |
|---|---|---|
| 正式100件 | `captures/thesis/manip_100test_75mm_formal_20261215/` | 2026-12-15 19:25:52 |
| 事前確認 | `captures/thesis/manip_100test_75mm_pilot_20261215/` | 2026-12-15 19:26:09 |

両者のconditionsオブジェクトは完全一致。準備日時だけが異なるため外側のmanifest SHAは異なる。

- 正式manifest SHA-256: `d92ade3389639460a8e34858c6c49b373bc9002af9ddec345e4ed53460d4d0cb`
- pilot manifest SHA-256: `075c169b4381fcfa849d09730a35a9ab65afb60a63057877eb2a6f1707b28fff`
- 共通plan SHA-256: `2391c78b65cb3d7d2cc8d85219d50b3e2063c05dfcd023ad10f074389657a53c`

**planは12月11日の100行CSVとバイト単位で一致。** 現在のmasterを新規登録し、先頭書籍の意図的な棚ID `1-1-2-1` を維持。書名・ISBN・幅・登録順は旧計画に一致し、masterのcanonical署名、実ファイルSHA、登録内容を確認した。

既存 `captures/thesis/manip_100test_75mm_20261211/` の固定条件・準備履歴・ロックは変更・削除していない。既存manifestの直接編集、検査の無効化、既存データの初期化は行っていない。

[正式準備ログ](evidence/prepare_formal.log) / [pilot準備ログ](evidence/prepare_pilot.log) / [固定前条件](evidence/manip_100test_75mm_formal_20261215_conditions_before.json) / [固定後検証](evidence/verification.json)。

## 固定前後の条件照合

| 項目 | 固定内容・確認結果 |
|---|---|
| 対象・順序 | 20冊×5回、100タスク。旧planと同一 |
| 目標高さ | PCA長軸方向の下端基準75 mm。既存の選択点許容・fallbackは維持 |
| 把持 | 3秒保持なし。速度停止→位置read→ROC方式の同期トルクOFF。専用graspにタイマー生成なし |
| 試行上限 | 初回込み4試行 |
| 電流 | 挿入J1の絶対値>2.8 A、required_count=1 |
| 挿入 | 87 mm |
| 位置補正 | 下限0.10 mm、上限10 mm（|Y|>=10 mmは補正せず再試行）、基準距離185 mm |
| 空把持 | 最終位置3200～3800を含む |
| 再試行 | 電流異常・空把持・補正上限超過の共通枠。退避・閉鎖・撮影姿勢復帰・新規撮影・再認識 |
| OCR | reload=1、GPU_SAFE=1、DEVICE=gpu、非resident、prewarmなし、OCR開始→SAM3→OCR待機／終了→照合 |
| OCR入力 | 1280×720、extra [0,+30,-30]、既存類似度>40・対応付け・マスク・幅アルゴリズム |
| モデル／辞書 | 12/11保存SHAの30資材を照合。新manifestに全SHAを固定し、起動前も再検査 |
| 補正後RGB | 到達・停止確認後、挿入前の新規RGBと撮影情報。失敗時は挿入を止める |
| q | 成否保存後に正常終了へ。未確認再配架を確認済みにしない |
| ログ | 指定root内。共有ODS/J1集計への追記なし |
| 評価・訂正 | 正式評価規則のSHA、Pending、証拠付き訂正履歴、保存・復旧処理を維持 |

認識モデルSHAは各rootの `experiment_conditions.json / conditions.recognition_model_sha256`、使用ソース180件は `conditions.source_sha256`。専用ファイル全体のSHAは [source_sha256.json](evidence/source_sha256.json) にも保存した。

OCR用Pythonは既存 `OCR/.paadle_ocr/bin/python` 3.10.12、paddlepaddle-gpu 3.2.2、paddleocr 3.3.2、paddlex 3.3.12。モデルをimportせずpackage metadataから確認。[環境記録](evidence/ocr_python.json)。

## 終了処理の修正

専用 `experiment_shutdown.py` を追加。main終了時は既存順序のトルクOFF→ポートclose→TargetPublisher破棄→main node破棄→ROS shutdownをすべて試みる。一つのAPI例外が後続cleanupを省略しない。例外や異常戻り値をstderrへ通知し、`logs/shutdown/main_<uuid>.json` に各操作の成功／失敗を記録する。記録保存自体の失敗も正常扱いにしない。

OCR cleanupも `logs/shutdown/ocr_<uuid>.json` に記録。q／100件完了の表示はmain cleanup・SAM3所有context終了・OCR終了確認の後だけに出す。cleanup失敗は `ShutdownError` を上位へ通知し、worker終了コード2、supervisorも非ゼロで終了する。通常終了を表示しない。KeyboardInterruptやmain_sequence失敗の後に正常コードへ落ちる経路も抑止した。

正常時の動作指令、監視、退避、再試行、入力回数は変更していない。SIGINTの既存緊急停止・強制終了経路も維持。プロセス強制終了は通常cleanup記録が必ず残ることを保証する経路ではない。SDKが例外なく返った記録は、物理状態を別センサで独立確認した証拠とは区別する。

今回の専用変更／追加は9ファイル：README、experiment_conditions、retrieval_100test_worker、test_formal75_featuresの更新、experiment_shutdown、test_shutdown、inspect_saved_run、test_formal_pilot、baseline/recognition_models.jsonの追加。[全差分・SHA](evidence/changed_files.json) / [diffs](evidence/diffs/)。共通コードは変更していない。

## pilotと正式結果の分離

同じ専用プログラム・認識・動作・ログ・100枠計画を、別々のrootで使用する。pilotは1～3タスク終了時の再配架入力でqを選ぶ。3件で自動停止する新条件は加えていない。既存順序なのでpilot001～003は先頭書籍の繰り返しとなる。

各rootのSessionは自分のtrials/resultsだけを読み、他rootを集計しない。モックで「pilotに1結果を保存→q→pilot次回002、正式は001・0結果・0試行のまま、正式全ファイルSHA不変」を確認した。両実験の同時起動は行わない。

qは再配架完了の確認ではない。**正式001へ移る前にpilotで使用した書籍を元の条件へ戻すことが必要。** pilotの `--review-pending` で停止／再配架確認だけを保存できる。この操作はユーザーが実機確認時に行うもので、今回は実行していない。

## 検証・保全・現在状態

- 全モック **176/176成功**、failure/error 0（20.820秒）。[ログ](evidence/tests.log)
- 構文40ファイル成功。両rootの `validate_prepared()` 成功。master・plan・固定前後条件が一致。
- 通常／失敗／複数cleanup失敗／ログ保存失敗／OCR終了失敗／割込み、正常表示抑止を検証。
- 前回からの把持・OCR・画像・最大4試行・再撮影・q020→021・worker待ち／ロック解放のモックをすべて再実行。
- 旧コード・データ等 **115,975ファイル、59,869,877,011 bytesのサイズ・SHA差分0件**。旧12/11、旧90 mm、75 mm認識結果、backups、共有ログ、共通コード・YAML・master・モデルを保全。[保全結果](evidence/preservation.json)
- 作業前から存在するGit tracked変更表示も同一。既存の共通コード・実験データへの変更なし。照会した既存サービス自身のアクセスログにはGETが記録され得る。

両保存先とも次の状態。[正式status](evidence/formal_status.txt) / [pilot status](evidence/pilot_status.txt)

| 項目 | 正式 | pilot |
|---|---:|---:|
| 実施済み | 0 | 0 |
| 成功／失敗 | 0／0 | 0／0 |
| 総試行／リトライ | 0／0 | 0／0 |
| Pending | なし | なし |
| 復元確認待ち | なし | なし |
| 次回 | 001 | 001 |
| 実験開始記録 | 未作成 | 未作成 |

2026-12-15 19:28 JSTの読み取り確認：[host_audit.json](evidence/host_audit.json)。

- 実験worker・OCR workerなし。旧／正式／pilotのロック保持者なし。lockファイルは残し、削除していない。
- SAM3既存PID7390のまま、ready=true、errorなし、device=cuda。
- `/model-info`はbook_spine/book_endともstrict_load=true、load_count各1、合計ロード時間19.015秒を報告。設定モデルパスは固定対象と一致。
- SAM3のディスク上checkpoint SHAは検証済み。ただしサービスはRAM上の重みのSHAを公開しないため、**ロード済み重みの独立したハッシュ証明ではない**。ロード証跡の範囲はパス・strict load・ロード回数・起動中PIDまで。
- GPU: RTX5070 Ti Laptop、メモリ総量12227 MiB／使用7417 MiB／空き4356 MiB、使用率0%。計算プロセスはSAM3 PID7390（7258 MiB）のみ。
- 保存先空き177,106,153,472 bytes（約165 GiB）。資源値は確認時点の値。
- サービスへGET /health、GET /model-infoのみ実施。推論要求は送っておらず、既存サービスの起動停止はしていない。

## コピー用コマンド

以下の開始コマンドはユーザーが実機確認を始める際のもの。今回は実行していない。①を実行した端末で使用する。**開始コマンドは最初のEnter以前にも実機初期化・移動を伴う。**

### ① 仮想環境

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
```

### ② 事前確認の進捗（実機非接続）

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_pilot_20261215
```

### ③ 事前動作確認の開始

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_pilot_20261215
```

1～3件終えたところで再配架プロンプトにqを入力する。

### ④ 事前確認後のログ・プロセス・ロック確認（読取り）

```bash
python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root captures/thesis/manip_100test_75mm_pilot_20261215
pgrep -af '[r]etrieval_100test|[p]addle_ocr_worker' || true
lslocks --notruncate -o PID,COMMAND,PATH | rg 'manip_100test_75mm' || true
```

inspectは最近の結果、補正後画像成否・追加撮影秒数、shutdown各操作、OCR所有記録、主要ログの存在を表示する。終了後に下2コマンドの該当出力がなければ、その検索範囲ではworker／保持ロックなし。残存がある場合は開始を重ねず、PIDと記録を確認する。勝手にkillやlock削除をしない。

画像・詳細はpilotの `trials/<実験>/<試行>/` 内：`after_init_rgb.png`、`offline_recognition_result.json`、`tracking/`、`tracking/reprojection_y_correction.json`、`post_correction/rgb_after_correction.png`、`post_correction/capture.json`、`experiment_insert_diagnostics.json`。認識時間とは別に `additional_capture_time_s` を確認する。

正式開始前に、pilotの停止・再配架確認だけを保存する場合：

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --review-pending --results-root captures/thesis/manip_100test_75mm_pilot_20261215
```

この操作は停止状態のSDK読取り接続を伴う。実験動作は再開しない。実際に復元した後にSTOPとEnterで確認し、②で復元確認待ち「なし」を確認する。qは復元完了にはしない。

### ⑤ 正式実験の進捗（実機非接続）

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --status --results-root captures/thesis/manip_100test_75mm_formal_20261215
```

### ⑥ 正式100回実験の開始

pilot確認・ログ確認・書籍の再配架が完了し、正式側が001・0件の状態で使用する。

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_formal_20261215
```

### ⑦ 途中正常終了

シェルではなく、実行中の次のプロンプトにqとEnterを入力する。

```text
書籍を再配架してください．
Enter：次の実験へ / q：保存して正常終了
q
```

成否保存後に終了する。cleanup失敗時は正常終了表示にならず、失敗通知・非ゼロ終了になる。

### ⑧ 翌日以降の再開

①で環境を有効化し、⑤で状態確認後、同じ正式rootを指定する。

```bash
python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_formal_20261215
```

復元待ちがあれば、初回は停止確認STOP・再配架確認Enterだけを保存して終了する。その後、上と同じコマンドをもう一度実行して次番号へ進む。Pending時は既存の証拠・停止確認を行い、同じ番号の動作を勝手にやり直さない。pilotの続きならrootだけpilotにする。

## 開始可否・未解決事項

**事前動作確認の開始を妨げるソフトウェア上の未解決項目は、今回の検査範囲ではない。** 条件固定・モデル資材・master・計画・保存分離・mock・リソース・worker／lock状態は確認済み。

未確認なのは、実物の即時OFF後保持・引抜き、追加RGB取得の実機所要時間／監視との共存、実機での正常終了であり、これらが今回準備したpilotの確認対象。実機安全性や成功率をモックだけで保証していない。正式100件の開始判断はpilot結果を確認してから行う。SAM3のRAM上重みSHAがAPI非公開という証拠上の限界も上記のとおり残る。
