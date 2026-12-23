# 正式A実験 再開拒否の原因調査（2026-12-17 JST）

## 結論

再開拒否の原因は `detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py` の内容変更1件。実験用仮想環境で固定条件を再収集したところ、差分は `source_sha256` 内の同ファイル1件のみだった。固定対象183ファイルのうち182ファイルは一致、追加0・削除0。保存済み199ファイルの追加スナップショットとの比較でも変更は同じ1件のみ。

現行 `validate_prepared()` を実機に接続せず直接呼び出し、申告と同じ例外を再現した。コード・設定・manifest・既存実験結果の変更、再固定、検査無効化、実機接続、サービス操作は行っていない。新規analysis配下に本報告と比較結果だけを保存した。

## 変更されたファイル

絶対パス:
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py`

|項目|固定時|現在|
|---|---|---|
|SHA-256|`fbde8836d709e9a99f87ab87128186255b9efaa4ec7207970f9930d4af9c81ca`|`ac573f8d0ff70b2b2cec933c3df0f3ca386b31744f01c55da97d3d185a19ac9c`|
|mtime（JST）|2026-12-15 17:15:00.652000（保存コピー）|2026-12-17 15:08:21.005826|
|行数|1434|1780|

mtimeはファイルの最終更新属性であり、編集開始時刻・編集者・全変更履歴を確定する証拠ではない。固定時コピーの内容SHAがmanifestと一致することを確認した。

比較した旧実体:
`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot/detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py`

実差分は `Storage_SAM3_image_merge.py.diff` に全量保存（397行追加・51行削除）。主な変更:

1. `HELD_RECTANGLE_PRIMARY=True`（現在420行）を追加。`merge()`（1064行）で、従来のRGB差分・GrabCutによる把持書籍検出を既定で使う処理から、書籍厚さと固定カメラ幾何に基づく全高の矩形遮蔽領域を作る処理に変更。`_held_width_rectangle_primary()`（553行）では幅ゲイン1.15、余白34 px、左端比率0.47等を使用し、位置合わせを検証する。
2. `_remove_connected_horizontal_seed()`（358行）、`_held_photometric_normalization()`（429行）、`_validate_held_completeness()`（473行）、`_held_rectangle_fallback()`（492行）を追加。棚につながった種領域の除去、RGB差分用の明るさ補正、上端欠落等の拒否、矩形へのフォールバックを実装。既存の輪郭拡張・上側端補完処理と再試行順序も変更。
3. live入庫認識では矩形の位置合わせ・外形条件が未確認なら停止する判定を追加（1349行付近）。
4. `SAVE_COMPACT_IMAGE_MERGE=True`（1026行）を追加。画像保存を参照ビュー中心に減らし、一部重複overlayを新規出力から除去する分岐等を追加（1115、1321、1383、1618行付近）。

これらは入庫の画像合成・把持書籍遮蔽処理への実質的な変更であり、単なるコメント変更ではない。入庫実験の認識・保存画像・処理時間には影響し得るため、共有ファイルを無断で旧版に戻すことは適切ではない。

## なぜ出庫実験が止まるか

`captures/thesis/manip_100test/script/formal75/experiment_conditions.py:58` の `source_files()` は `detection/pro_handbook/sam_py_demo/*.py` を一括で列挙する。このため、出庫の認識本体に加えて入庫用の本ファイルも固定対象になる。

同ファイル `validate_prepared()` の225行付近で、保存済みconditionsと現在収集したconditions全体を比較し、一項目でも違えば停止する。`retrieval_100test.py:49` の `run_worker()` はworker起動前にこの検査を行う。この例外は、workerの実機初期化より前に検出される。

認識の実経路は `retrieval_100test_worker.py` → `experiment_recognition.py` → `experiment_width.py` / `experiment_median.py` → `get_book_points_no_mask_merge_no_side_filter.py` / `get_book_points.py` である。追跡は専用 `experiment_tracking.py`。これらの固定対象ソースは一致。

今回の変更ファイルを明示的にimportする本体側コードとして `storage/storage_cycle_image_merge.py:465` が見つかった。専用workerの出庫認識経路から同モジュールを呼ぶ参照は確認されない。workerには旧入庫関数のimportも残っているが、それは別の `Storage.py` / `Storage_rev.py` の経路であり、同画像合成モジュールへの参照ではない。

したがって、保存ソースと静的な呼出し関係からは、今回の出庫動作アルゴリズムの変更を示す差分はなく、停止の直接原因は広い固定対象集合に含まれた入庫ファイルのSHA不一致である。動的な実機実行による検証は行っていない。

## その他の条件・ファイル

|対象|比較結果|
|---|---|
|バックラッシA案|constant・800 counts・gravity=False相当を維持。専用backlash/openingとDynamixel YAML、共有ハンドのSHA一致|
|把持高さ|0.075 m、一致|
|Y補正|専用workerの処理は同一。1回、上限10 mm、下限0.10 mm、基準185 mm維持|
|J1電流|2.8 A、一致|
|最大試行数|4（初回＋3）、一致|
|開口完了判定|位置誤差150未満、速度絶対値20未満、3回連続、同一コード|
|把持後トルク|同期OFF、3秒非同期保持なし、同一コード|
|補正後RGB追加撮影|無効、一致|
|認識・幅・傾斜推定|専用wrapperと固定対象の共通処理SHA一致|
|特徴点追跡|専用trackingソースSHA一致|
|OCR|専用client/bridge、共通worker等のSHA・固定条件一致|
|SAM3|モデルパス・期待SHA・実ファイルSHA一致|
|モデル・辞書|認識モデル関連30ファイルすべて一致|
|YAML|固定対象のRetrieval_integration.yaml・Dynamixel_config.yamlともSHA一致|
|master JSON|master_20260216.jsonの登録内容・SHA一致|
|実験計画|100タスク・20冊×5、計画CSVバイト列・SHA一致|
|環境・依存パッケージ・Git HEAD|今回の仮想環境での収集値は固定値と一致|
|評価・終了・再試行・Pending管理|該当専用ソースおよび条件一致|

master絶対パス:
`/home/book/pro_book_SAM3/pro_hand_book_python/master_json/master_20260216.json`
SHA-256: `656aa9594e08f9014f3c33cf8a18f29470c7d7dc8289cf596b2eeebe92270192`

SAM3絶対パス:
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt`
SHA-256: `966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d`

計画SHA-256: `2391c78b65cb3d7d2cc8d85219d50b3e2063c05dfcd023ad10f074389657a53c`
固定manifest SHA-256: `c46252fdd68bd17fae439351ea0f2e6f8a43ec46ca344181e22280ae2414a788`。準備時の記録と実験開始時のlaunch記録の両方に一致し、固定manifest自体の変更は検出されなかった。

全固定対象の絶対パス・変更前後SHA・mtime・旧コピー照合結果は `source_comparison.csv` に保存。追加0・削除0という結論は固定対象集合の範囲であり、リポジトリ全域の追加ファイルや固定対象外依存まで網羅したものではない。199ファイルの追加スナップショットも照合したが、当時の全リポジトリ一覧は存在しない。モデルはディスク照合であり現在のサービス内部のロード状態は未照会。ユーザーが失敗した端末の未保存環境変数までは断定できないが、検証用仮想環境では上記1差分だけでエラーが再現する。

## 現在の実験状態

対象:
`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452/`

既存のread-only `--status` と `Session.load(repair=False)` でCSV・journalを読み取り確認。

|項目|現在値|
|---|---:|
|確定済み|38（001～038）|
|成功|38|
|失敗|0|
|総試行|43|
|総リトライ|5|
|Pending|なし|
|復元確認待ち|なし|
|次回|039|
|次回対象|演習機械振動学（同書の4回目）|

038の現在のmanifestは `phase=recorded, restoration_confirmed=true`。2026-12-16 23:20:07のpause履歴には当時のfalseが残っているが、現在の状態はtrue。古いpause記録だけをもとに復元待ちとは判定していない。今回の調査で復元フラグを変更したものではなく、実際の物理的復元を新たに確認したものでもない。

ホスト側の実験worker・OCR worker残存なし、対象 `.experiment.lock` は非保持を確認。ロックファイルの存在と保持は区別した。シグナル送信なし。

## 比較可能性と復旧案（未実施）

保存済み38件の結果を無効化・初期化する根拠は今回の差分からは見つからない。準備・開始時の固定manifestは整合し、固定対象の出庫処理・条件は一致する。現在の変更ファイルmtimeは保存済み001～038の実施より後である。ただしmtimeのみから全編集履歴や当時の実行中モジュールを証明はできない。

優先する案は、**この正式実験のプロセスだけに、固定時と同一SHAの旧ファイルを見せる隔離実行環境を用意すること**。共通の現行入庫ファイルや通常出庫コードを直接戻さない。

具体案:

1. 検証済み旧コピーから、変更1ファイルの固定版を実験専用の読取り専用スナップショットとして用意する。
2. 独立したmount namespace等で、そのプロセスと子workerから見える元の絶対パスにだけ旧版をread-only bindする。ホスト側の共通ファイル・他の実験・既存サービスは現行版のまま維持する。独立名前空間・mount伝播隔離・権限・GPU/ROS環境・既存の排他ロック継承が使えるかは復旧作業時に確認が必要。
3. 同じ仮想環境・元の絶対パス・既存結果保存先を維持し、改変していない `validate_prepared()` で全項目一致を確認する。単に比較値を差し替える方法ではなく、検査対象として読み込まれる実ファイルを固定版に一致させる。
4. オフラインで状態が38件/43試行・次回039のままであることを確認後、操作者が同じ保存先から再開する。新規実験・001への戻し・再固定・manifest編集・除外リスト追加は不要。

この方式は現段階では提案であり、隔離環境の作成やmountは行っていない。単純にformal75を別ディレクトリへコピーするだけでは `PROJECT_ROOT` 算出や絶対パス、モデル・masterの記録が変わり得るため、同一条件再開の方法として未検証のまま推奨しない。

代替として共有ファイル1件を旧版へ戻せばハッシュ不一致は解消すると考えられるが、入庫の修正を取り消して他用途へ影響するため優先しない。ハッシュ対象から当該ファイルを削除する変更も固定時の条件検査変更となるので今回の復旧案にはしない。

## 成果物

- `comparison.json`: 差分一覧、モデル・master・計画・manifest照合、例外再現。
- `source_comparison.csv`: 固定対象183ファイルの絶対パス・新旧SHA・mtime。
- `Storage_SAM3_image_merge.py.diff`: SHA確認済み旧実体との全差分。
- `current_conditions.json`: 現在の読取り収集結果。
- `state.json` / `status.log`: 現在の保存済み実験状態。
- `audit.py`: 実機importなしの再現用比較スクリプト。

原因を特定したためここで調査を終了し、復旧作業は別途指示を待つ。
