# 実機出庫100実験：75 mm条件への変更と準備

調査・準備日：2026-12-11 JST。実機・ハンド・カメラ・ROS・認識モデルを起動していない。

## 結果

- 専用workerの認識引数を **0.09 m → 0.075 m** に変更した。初回と、異常電流／空把持／補正上限超過後の再試行は同じループ内の呼出しを通る。
- 新保存先 `/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211` を準備した。**0/100実験、0試行、Pendingなし、次回001、未開始**。20冊×5回の計画は90 mm版とバイト単位で一致する。
- 実験条件と保存・表示以外の制御・認識アルゴリズムを変更していない。再試行条件・最大4試行を維持した。
- 新規13テストは全件通過。全体は **115件中113件通過、2件失敗**。2件は修正前102件にも同じ失敗があり、新規の失敗はない。全既存テスト通過とは報告しない。
- 旧データ・履歴 `43,813` ファイル、`24,578,114,148` bytesは件数・サイズ・SHA-256が全件一致した。既存結果、全バックアップ、部分再実施、098/099訂正履歴を移動・削除・更新していない。

## 変更箇所と限定範囲

| ファイル | 変更内容 |
|---|---|
| `captures/thesis/manip_100test/script/retrieval_100test_worker.py` | 770行の引数0.075、757行の要求高さ記録、認識開始表示。新保存先配下のraw_capturesを使用。ハードウェアimport前の条件照合とサービス起動結果の記録 |
| `captures/thesis/manip_100test/script/retrieval_100test.py` | 独立保存先を既定値にし、`--prepare`、条件照合・開始日時記録を追加。旧90 mm領域は`--status`だけ許可 |
| `captures/thesis/manip_100test/script/experiment_conditions.py` | 新設。ディスク・ASTから条件・モデルSHA・ソースSHA・計画を保存し、開始／再開時に照合する。動作・再試行処理は持たない |
| `captures/thesis/manip_100test/script/test_retrieval_100test.py` | モック認識が受け取ったtarget_height_mを記録する1項目のみ追加 |
| `captures/thesis/manip_100test/script/test_target_height_75mm.py` | 新規13テスト |

`experiment_runtime.py`、`experiment_recognition.py`、`retry_capture.py`、`experiment_tracking.py`、`experiment_arm.py`は変更前コピーとバイト一致。workerは`main_sequence`以外の全関数ASTが一致し、同関数も高さ引数・高さの記録／表示だけを正規化すると一致する（`scope_verification.json`）。共通認識・ROC・一般出庫・入庫・ハンド設定は編集していない。一般出庫側の90 mm指定は今回の対象外として保持した。

変更前の全専用Pythonソースは`before/`、変更した最終ソースは`after/`、差分は`changes.patch`とファイル別patch、SHAは`changed_files.json`。専用コードはGit追跡対象外なので、Git差分だけでなく今回の変更前コピーとの差分を保存した。

## 75 mmが渡る経路と目標点の定義

`worker.main_sequence`の`for insert_attempt in range(1, MAX_CURRENT_INSERT_ATTEMPTS + 1)` → `experiment_recognition.run_capture_and_pca_sam3_refined_sam2_width(target_height_m=0.075)` → 共通`run_capture_and_pca_offline_sam3_refined_sam2_width` → `run_capture_and_pca_offline_sam3_refined_median_depth(mode='refine_only')` → `_depth_and_pca` → `modules/grip_point.py:6 find_target_point_longitudinal`。

再試行のcontinueは同じ呼出しへ戻る。専用worker内の認識呼出しは1箇所で、90 mmへ戻る引数分岐はない。ラッパー・共通APIの既定値も0.075 mで、引数はそのまま長手方向目標計算へ渡る。

ROCの`Retrieval_integration_ROC.py:454`も同じ`_depth_and_pca`を呼び、高さ未指定のため既定0.075 mを使用する。両者ともPCA長手軸をcamera +Y側へそろえ、投影値の0.5 percentileを推定下端とする。**カメラY方向へ75 mm加算する方式ではない。**

設定値`target_height_m`と、実点選択後の`target_longitudinal.selected_height_from_bottom_m`は別量。±3 mm→±5/±8 mm→最近傍最大12 mmの既存探索を維持した。合成した傾斜点群のテストでは要求75 mm・選択79 mmとなる例を確認し、許容帯拡張やカメラYとの違いを検証した。PCA/RANSAC推定や実機を実行した証拠ではない。

各attemptの`result.json`内`attempts[].details.requested_target_height_m=0.075`を認識前に保存する。認識成功後の選択高さは既存幾何JSONへ保存される。認識失敗時は要求高さだけがあり、選択高さの欠損を補完しない。

## 維持した主要条件

| 項目 | 変更後（高さ以外は従来どおり） |
|---|---|
| 目標高さ | 0.075 m |
| SAM3モデルSHA-256 | `966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d` |
| OCR | GPU、各認識で起動・終了、時計回り60/90/120° |
| マスク・幅 | refine_only、slice_minmax_median |
| Depth | 従来の平滑化・穴埋め、中央値周辺30 counts、legacyモード |
| RANSAC | 距離0.008 m、3点、1200反復 |
| 位置補正 | 最小0.10 mm、上限10 mm（>=で再試行）、基準距離185 mm |
| 異常電流 | J1絶対電流>2.8 A、1回検知 |
| 空把持 | モータ位置3200～3800、両端含む |
| 挿入 | 既存+X指令87 mm |
| 試行上限・計画 | 初回込み4回、20冊を登録順に各5回、合計100実験 |

登録原本は`master_json/master_20260216.json`の20冊で、新旧planが完全一致する。共有YAMLの書換えは不要だった。設定一覧は`settings_before_after.csv`、詳細は新保存先の`experiment_conditions.json`。

## 現行再試行規則（実装変更なし）

| 事象 | 条件 | 維持した動作 |
|---|---|---|
| 異常電流 | J1絶対電流>2.8 Aを1回検知 | 既存退避・閉鎖・撮影姿勢復帰後に新規認識 |
| 空把持 | 把持後のモータ位置3200～3800、両端含む | 既存退避・閉鎖・撮影姿勢復帰後に新規認識 |
| 位置補正上限 | 要求abs(ΔY)>=10 mm | 補正・挿入を行わず退避・閉鎖・撮影姿勢復帰後に新規認識 |
| 認識失敗 | 認識例外、roll/目標点が無効等 | recognition_failed、通常の自動再試行対象外 |
| Depth異常 | 認識処理が例外として検出した場合 | recognition_failed。全Depth異常の検知・自動再撮影は未定義 |
| 特徴点追跡失敗 | LOST/PREDICTED/非有限値等 | 補正・挿入を進めず既存停止処理。一般的な再試行規則なし |
| 装置・通信異常 | 発生段階・例外・戻り値による | 既存停止／退避／Pending処理。SDK内部再送と実験再試行は別 |
| 手動中断 | SIGINT | 既存非常停止。Pendingを残し、停止確認・手動判定。自動動作再実行なし |
| 成否の誤入力 | Y/N入力形式の検査のみ | 誤Yの事後訂正・別番号から再試行への対応付け・部分除外は未定義 |

自動再試行3条件は初回込み最大4回の共通枠であり、条件ごとに4回ではない。最大4回後に操作者のY/N判定を1回受ける。成功条件は「指定書籍を完全に書架外へ取り出し、所定位置まで保持」。旧90 mm途中に追加された補正上限再試行は、新75 mmでは開始前から存在する現行規則として記録した。

誤入力の事後訂正、認識失敗の手動再試行、番号付替え、部分初期化・除外の事前規則は未定義のまま。今回勝手に許可・禁止条件を追加していない。詳細CSVと`retry_rules.md`を参照。

## 条件記録と世代混在防止

準備日時は`2026-12-11T20:47:04.663034+09:00`。`experiment_conditions.json`に高さ・定義、認識・補正・検知設定、再試行規則、モデルのディスクSHA、156ソース／設定ファイルのSHA、Git HEAD、関連環境変数、主要Pythonパッケージ情報、20冊計画を保存した。モデル名のck16というファイル名から学習epochは推定していない。

準備と実験開始を区別する。条件ファイルの`experiment_started_at`は準備時nullのまま固定し、最初のworker起動直前に別の`experiment_start.json:launch_requested_at`を記録する。これはモデル・実機初期化前の開始要求時刻であり、実際の各試行開始は既存journalのtimestamp。各起動は`launches/*.json`にも残す。

新保存先には`experiment.json`、固定100行plan、20行book_summary、条件ファイルとlockを用意した。まだ`results.csv`、`attempts.csv`、`trials/`、`raw_captures/`、開始日時ファイルはない。実際の開始・撮影・判定時に既存管理機構が作成する。準備に旧データの移動や初期化は必要なかった。

旧90 mm領域、その配下・上位への動作／準備指定は解決済みパスで拒否する（シンボリックリンクも検査）。新規領域でも既存データを準備済み75 mmとして自動採用しない。開始前に条件とplanを照合し、差があればworker起動前に停止する。worker自身もハードウェアimport前に再照合する。変更時は凍結ファイルを手編集して通過させず、別実験として再準備する。

既存SAM3サービスを利用する場合、ディスクSHAだけではメモリ内の重みを証明できない。サービスの既存health応答と起動／再利用状態を`launches/sam3_*.json`へ保存するが、healthには重み実体のSHAはない。モデルを変更・再ロードする処理は追加していない。開始前に、使うサービスがこの重みで起動されたことを既存起動記録で確認する必要がある。

## 保全結果

旧領域全体は変更前43,865、変更後43,868ファイル。増分3は新規コード2本と生成されたPythonキャッシュ1本。変更はmanager、worker、テスト記録部分の3ファイルで、削除0。これら以外の既存43,862ファイルはサイズ・SHA一致。

現行script/を除くデータ・全バックアップ・履歴は前後とも43,813ファイルで全件一致。`legacy_tree_before.json`／`legacy_tree_after.json`に各ファイルの相対パス・サイズ・SHA、`preservation_verification.json`に比較結果を保存した。旧statusは100実験・97成功・111試行を保持している。監査上の初回95%／最終97%の留保を撤回するものではない。

## テストと限界

| 検証 | 結果 |
|---|---|
| 修正前の全既存テスト | 102件、100通過、2失敗 |
| 新規75 mmテスト | 13件、全件通過 |
| 修正後の全テスト | 115件、113通過、同じ2失敗、新規失敗0 |
| workerの処理差分 | 高さ引数・ログ以外のmain_sequence AST一致。他の全関数一致 |
| 独立保存先・条件固定 | 旧領域／未知データ混在拒否、条件・plan変更拒否、開始日時と準備日時分離 |
| 実際の--prepare | ハードウェア・モデル関連importを拒否するガード下で成功 |
| 新旧計画・保存結果 | plan完全一致、旧データ全SHA一致、新0試行 |

既存失敗は`test_experiment_diagnostics.Diagnostics.test_tracker_all_original_code_identical_except_save_calls`と`test_retry_capture.CaptureImplementation.test_capture_and_recognition_operations_unchanged`。共通trackingには専用コピーと異なる処理があり、共通認識ラッパーには専用コピーにないDepth品質引数等が追加されている。今回禁止された追跡・Depth処理の変更を行ってテストだけを通すことはしていない。`tests_before.txt`と`tests_after.txt`で同じ失敗内容を確認できる。

テスト実行：

```bash
python3 -B -m unittest discover -s captures/thesis/manip_100test/script -p 'test_*.py'
python3 -B -m unittest discover -s captures/thesis/manip_100test/script -p 'test_target_height_75mm.py'
```

実機APIへ接続するテストは実行していない。合成点群・偽のアーム／認識・一時journalによる検証であり、75 mmの実機成功率・干渉・補正精度は未検証。

## 開始前に確認することとコマンド

1. `retry_rules.md`を確認し、未定義の誤入力訂正・Pending・除外の扱いを開始前に文書化する。現在の動作規則を変更する場合は別準備が必要で、実験途中に変更しない。
2. 既存2テストの失敗が専用コピーと共通処理との差分によることを確認する。今回の認識・追跡処理は保持した。必要なら別作業で比較テストの基準を整理する。
3. 通常の実機実行環境を用意し、既存の実機手順に従って停止状態・配置と使用サービスの重みを確認する。今回これらの実機確認は行っていない。
4. 保存先・条件を`--status`と条件JSONで確認する。準備済みなので初期化・旧データ移動は不要。

状態確認（実機なし）：

```bash
python3 -B /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211 --status
```

準備内容の再照合（実機なし、凍結条件の上書きなし）：

```bash
python3 -B /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211 --prepare
```

**以下は実際に実機100実験を開始するコマンド。今回実行していない。**

```bash
python3 -B /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_20261211
```

旧90 mmの状態確認だけを行う場合は`--status --results-root /home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test`を使用する。新75 mmの結果を旧領域に追記しない。
