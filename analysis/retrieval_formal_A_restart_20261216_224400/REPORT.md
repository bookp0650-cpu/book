# 正式A実験のバックアップ・独立再開始準備

確認日時: 2026-12-16T22:45:04.849556+09:00。今回の作業はディスク上の保全、既存管理機能による新規準備、オフライン検査のみ。実機接続・初期化・動作、カメラ起動、サービス操作、実験開始は実施していない。

## 結論

新規保存先を実験001から開始できる記録状態に準備した。起動前の固定条件検査とディスク上の管理preflightは通過。実機の停止・退避・配架状態と必要な録画開始は操作者が確認する。旧001のPendingは未解決のまま保全し、物理的復元を確認済みとして扱っていない。

## 保存先

- 元の実験: `/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_20261216`
- バックアップ: `/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452`
- 元実験の全コピー: `/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/experiment`
- 現行ソース・設定追加コピー: `/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot`
- 新規正式実験: `/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452`

中止・再開始理由は操作者申告の「カメラを回していなかったこと」をそのまま `restart_record.json` に保存。どのカメラのどの録画が未実施だったかは推測していない。保存済みRGB-D等の記録は存在し、そのまま保全した。

## 旧状態と新状態

|項目|旧保存先|新保存先|
|---|---:|---:|
|確定済み実験数|0|0|
|成功|0|0|
|失敗|0|0|
|総試行数|2|0|
|総リトライ|1|0|
|Pending|001・phase=running|なし|
|管理上の復元確認待ち|なし|なし|
|次回実験|001がPendingのため通常開始不可|001|
|次回対象|簡単実践ロボットシミュレーション|簡単実践ロボットシミュレーション|

旧試行には電流閾値超過検出2件を記録。最終成否は未確定であり、失敗2実験と扱っていない。旧Pendingのrestoration_confirmedはfalse。管理上の「復元確認待ちなし」は、物理的復元を保証するものではない。

作業前後とも実験worker・OCR workerの残存なし。旧・新 `.experiment.lock` とも最終確認で未保持。バックアップ中のみ旧lockの既存inodeを読み取りopenして排他ロックを保持し、内容を変更せず解放した。プロセスへのシグナル送信なし。

## バックアップ検証

- 元実験とコピー: **640ファイル、260,272,721 bytes**。相対パス・サイズ・全ファイルSHA-256が完全一致。
- 使用ソース・設定の追加スナップショット: **199ファイル、3,921,434 bytes**。全コピーのSHA-256一致。正式専用コード全体（テストを含む、キャッシュ除外）と固定対象の共通ソース・設定、および通常出庫の参照ソースを保存。
- 元実験の全ファイルをバックアップ前、コピー後、新規準備後に再計算し一致。
- 対象内のシンボリックリンクはなし。全試行画像・認識・tracking・開口・電流・CSV/JSON・計画・固定条件・旧preflightソーススナップショットを含む。
- `file_manifest.json`、`source_manifest.json`、`verification.json` がバックアップ内に存在。
- バックアップ追加メタデータ自身は上記640ファイルの集計外。

## 条件の一致

既存 `retrieval_100test.py --prepare --results-root 新規保存先` を使用。既存manifestを直接編集せず、旧・新の `conditions` オブジェクト全体が完全一致することを確認した。条件ファイル全体は作成日時prepared_atのみが異なるためSHA-256は異なるが、条件内容は同一。

|確認対象|結果|
|20冊×5回、計100、順序|experiment_plan.csvのバイト列・SHA-256一致|
|実験metadata|experiment.jsonのバイト列一致|
|目標高さ|75 mm・一致|
|バックラッシ|constant A案・全姿勢800 counts・gravity=False相当・一致|
|機構状態|テープ重ね貼りの機械的ストッパー・操作者申告・一致|
|Y補正|既存専用workerの1回処理維持、上限10 mm・一致|
|J1閾値、最大試行|2.8 A、4試行・一致|
|開口完了確認|位置誤差150未満・速度絶対値20未満・3回連続・一致|
|把持後トルク|同期OFF、3秒非同期保持なし・一致|
|補正後RGB追加撮影|無効・一致|
|認識、再試行、安全、入力、評価規則|ソース・固定条件一致、変更なし|
|master|固定masterファイルSHA-256・登録内容一致|
|ソース・設定|固定対象183ファイルSHA-256一致|
|モデル|SAM3 SHA-256と認識モデル関連30ファイルのSHA-256一致|
|環境・パッケージ条件|既存条件収集結果と一致|

旧・新とも実験用仮想環境のPythonで `validate_prepared` を通過。新規保存先では既存 `Session.preflight()` のディスク検査も通過し、結果CSVの空ヘッダーとゼロ集計を作成。`experiment_start.json` は存在せず、実験は未開始。今回はコード変更がないためモックテストの追加・全件再実行は行っていない。

モデル確認はディスク上のハッシュ検査であり、サービスのメモリ上のモデルや実機動作の検証ではない。既存サービスへの操作なし。

## 保全と成果物

旧保存先・既存コード・設定・master・モデルを変更していない。他の実験保存先は書込み対象にしていない。新規集計は新規保存先の空記録のみを読み、旧2試行・Pendingを混入させない。

- `verification.json`: 状態、全一致検査、旧新条件ファイルSHA-256。
- `old_status.log` / `new_status.log`: 既存status機能の出力。
- `prepare.log`: 既存prepareの出力。
- `final_process_locks.json`: 最終worker・lock確認。
- `prepare_restart.py`: 今回使用した一回限りの保全・準備スクリプト。再実行不要。
- `COMMANDS.md`: 開始、進捗、正常終了、再開方法。

開始前に必要な録画と実機状態を確認する。旧Pendingを消去・成功確定・復元済み扱いにはしない。新規保存先が空であることは、実機が復元済みであることを意味しない。
