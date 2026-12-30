# 正式A実験の隔離環境による復旧

2026-12-17 JST。復旧準備とオフライン検証が完了し、既存記録を維持したまま次回039から再開できる状態。実験開始・実機接続・初期化・アーム/ハンド動作・カメラ起動・サービスの起動停止は実施していない。

## 方式

新規runtimeディレクトリに起動ラッパーと固定時ソースの専用コピーを保存した。既存の正式実験プログラムは変更していない。

`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452_runtime/`

`launch.py status|check|resume` は既存の `/usr/bin/bwrap` を使い、そのプロセスと子孫だけのmount namespaceを作る。次の元の絶対パスに固定版をread-only bindする。

`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py`

ホスト上の最新版は、一時的にも上書きしていない。他の利用者や既存サービスからは引き続き最新版が見える。プロセス終了時に隔離viewは消えるため、ホスト側の戻し作業はない。

|参照元|SHA-256|
|---|---|
|ホスト・通常の入庫実行|`ac573f8d0ff70b2b2cec933c3df0f3ca386b31744f01c55da97d3d185a19ac9c`|
|隔離した正式出庫実験|`fbde8836d709e9a99f87ab87128186255b9efaa4ec7207970f9930d4af9c81ca`|

固定版の出典は次の保存コピーであり、コピー前後でSHA一致を検証した。

`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot/detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py`

runtimeの `frozen/Storage_SAM3_image_merge.py` は0444。子から見える元のパスもread-only mount。チェック対象ファイルとPythonがimportするファイルが同じ実体になる。値の偽装・検査処理の置換・除外は行わない。

同ディレクトリの `__pycache__` は隔離内だけ空のread-onlyディレクトリを重ね、ホスト側の別版bytecodeを使う可能性を排除した。`PYTHONDONTWRITEBYTECODE=1` を子にも継承する。ホスト側のキャッシュは削除・変更しない。これはbytecode参照/保存の扱いであり、認識アルゴリズムや実験条件の変更ではない。

PID、ネットワーク、IPCは新たに分離していない。既存サービス・ROS・端末・元の結果ディレクトリへの接続経路を維持し、実機アクセス権を追加しない。`--dev-bind /dev /dev` で既存のデバイスmountの扱いを維持した。初回検証では通常bindだけでは/dev/nullを使えずgit検査が停止したため、新規ラッパーのmount指定を修正した。修正後は全検査通過。

## 固定条件の検証

ラッパーの `check` から、変更していない `experiment_conditions.validate_prepared()` が成功。固定対象183ファイルのSHA-256、SAM3、認識モデル関連30ファイル、YAML、master、計画、環境・パッケージ条件がすべて固定manifestと一致した。元のmanifestはそのまま。

維持条件: 75 mm、constant A案800 counts、gravity=False相当、Y補正1回・上限10 mm、J1 2.8 A、最大4試行、開口位置誤差150未満/速度絶対値20未満/3回連続、同期トルクOFF、既存安全監視・記録・入力・終了/再試行処理。

ラッパーは固定版ソースと対象manifestのSHAを起動前に確認し、不一致ならbwrap起動前に停止する。既存の183ファイル全体の検査はresume時にも元のsupervisorとworkerが実行する。その他のファイル変更があれば従来どおり停止し、検査を迂回しない。

## 子プロセス・worker・ロック

親・子・孫で同一mount namespace、同じ元絶対パス、同じ固定版SHA・inodeを確認。Pythonの通常loaderで旧モジュールをimportし、固定版がロードされることも確認した（画像処理関数やmainは呼んでいない）。

実workerの1～24行（実機/runtime import前）のASTを、元ソースからそのまま切り出して模擬子プロセスで実行した。既存のBOOK_100TEST_LOCK_FD継承、結果ディレクトリlockのinode一致、worker側validate_preparedの成功を確認。別のopenによる排他lock取得は拒否され、二重起動防止が維持された。

worker全体は起動していない。実際のハードウェア初期化以降の動作検証ではない。resumeコマンド組立てのモックではos.execvを捕捉し、元のentryと元のresults-rootを指定することを確認した。

新規ラッパーのオフライン検証5件: check/status/resumeのコマンド構成3件、破損snapshot拒否、変更manifest拒否。すべて成功。既存の制御コードを変更していないため、制御全モックの再実行はしていない。

最終確認で実験worker・OCR worker残存なし、対象lock非保持。デバイスは開かず、/dev/book_hand、/dev/nvidia0、/dev/nullの存在・inode・read/write権限属性が隔離内外で一致することを確認した。

## CUDAとSAM3

実験用仮想環境を変更せず、隔離内でPyTorch 2.11.0+cu130 / CUDA 13.0を使用。RTX 5070 Ti Laptop GPUに4,194,304 bytesのtensorを割り当て、計算・synchronize・結果2097152を検証した。成功。確認時nvidia-smiは使用7599 MiB、空き4174 MiB（変動値）。これは小規模CUDA割当の検証であり、将来の全推論時のメモリ充足や実機動作を保証するものではない。

既存SAM3のhealth/model-infoをGETで確認。ready=true、error=null、device=cuda、spine/endともstrict_load=true、各model_loads=1、spineパスは固定モデルと一致。サービスへの推論要求・起動停止なし。サービスAPIにロード済み重みのSHAはないため、メモリ内容そのもののSHA同一性までは新たに証明していない。ディスクのモデルSHAは固定検査で一致。

## 実験結果・共通コードの保全

対象結果ディレクトリ全体を作業前後でファイルごとにSHA-256照合。

- 9,218ファイル、5,429,462,796 bytes。相対パス・サイズ・全SHA-256が一致。
- 元の001～038の全結果・画像・ログ・固定manifest・計画・復元状態を変更していない。
- 既存ソース199ファイルを同様に比較し全件不変。現在の入庫用ソース、通常出庫、既存実験専用コード、対象共通設定を含む。
- 仮想環境に対するinstall/update/editはなし。-B/bytecode無効でPythonを実行。
- 書込み先は新規runtimeおよび新規analysisのみ。既存サービスの変更なし。

|状態|確認値|
|---|---:|
|確定済み|38|
|成功|38|
|失敗|0|
|総試行|43|
|リトライ|5|
|Pending|なし|
|復元確認待ち|なし|
|次回|039|
|対象|演習機械振動学（4回目）|

## 操作と再現性

`COMMANDS.md` とruntime/README.mdを参照。毎回ラッパーで元の保存先を指定する。039は固定の起動番号ではなく既存管理機能が保存結果から決める。今後のq終了・復元確認・Pendingレビューも元のコードのまま。

直接retrieval_100test.pyを起動した場合は最新版の入庫ファイルが見え、SHA不一致が続く。正式実験を再開するときだけ本ラッパーを使う。通常出庫・入庫のコマンドは変更不要。

本方式はこのホストのbwrap・user namespace設定で検証済み。別ホストへの移設やOS側のnamespace制限変更時はcheckで再確認する。失敗時に共通ファイルを書き戻すフォールバックはない。

## 保存証跡

- launcher_check_verified.log / launcher_status_verified.log: 本番ラッパーからの条件・状態確認。
- isolation_validation.json / probe.log: 親子孫、worker前段、CUDA、SAM3。
- launcher_mock_checks.json: 新規ラッパー5件検証。
- preservation_before.json / preservation_after.json: 全記録と199ソースの保全。
- final_host_check.json: ホスト最新版・worker/lock・権限属性。
- verify_isolation.py / preservation.py: オフライン検証の再現用スクリプト。
- runtime_files.json: 新規runtimeファイルのハッシュ。
