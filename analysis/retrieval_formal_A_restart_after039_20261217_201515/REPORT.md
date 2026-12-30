# 正式A系列039中止・完全バックアップと独立新系列準備

2026-12-17 JST。バックアップ、既存管理機能による新規準備、オフライン検証まで完了。実機接続・カメラ起動・アーム/ハンド動作・非常停止解除・実験開始・サービス起動停止は行っていない。新系列の開始操作は操作者が行う。

## 保存先

プロジェクトルート: `/home/book/pro_book_SAM3/pro_hand_book_python`

- 旧系列: `captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452/`
- バックアップ: `captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452_backups/discontinued_20261217_201515/`
- 中止記録: 上記バックアップの `DISCONTINUATION.json`
- 新系列: `captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/`
- 新ランチャー: `captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py`

## 旧系列の確定状態

|項目|値|
|---|---:|
|確定実験|39|
|成功|38|
|失敗|1|
|総試行|44|
|総リトライ|5|
|Pending|なし|
|復元確認待ち|039|

039は `program_status=tracking_failed`、`manual_success=0`、phase=recorded。削除・除外・成功への変更をしていない。旧系列の停止記録は `pauses/2f6b1c70b9f445c8aa6ab1e6bc4851fe.json` の2026-12-17 20:05:34.017801 JST、復元確認false、次番号未予約。これは保存されたpauseの時刻であり、物理停止完了時刻の実測値ではない。

20:14の作業前確認と20:21の最終確認で、supervisor/実機worker/OCR workerなし。旧lock inode41188258に保持エントリなし。プロセスへのシグナル、停止、ロック解放を行っていない。

中止理由は依頼文のまま記録した。記録作成時刻と実験/停止時刻を区別し、旧集計・039の結果・Pending/復元状態・当時の固定条件を `DISCONTINUATION.json` に保存。旧保存先を初期化せず、中止記録は独立バックアップ側に追加した。旧系列の成功率/失敗は旧系列として残り、新系列の集計へ持ち込まない。

## 完全バックアップの検証

|コピー対象|ファイル数|bytes|
|---|---:|---:|
|experiment（旧保存先全体）|9,428|5,552,351,680|
|runtime（旧隔離環境全体）|5|88,024|
|source_snapshot（固定183＋追加依存/専用ソース等）|261|5,123,906|
|host_current_reference（現在の共通版2ファイルを別保全）|2|101,501|
|合計コピー対象|**9,696**|**5,557,665,111**|

コピー前後の全ファイルについて、相対パス集合・件数・サイズ・SHA-256が一致。コピー後に元データを再読込みし、不変性も確認。最終検証でも再照合した。ディレクトリ作成日時等のファイル内容以外はSHAの対象ではない。

上表はコピー対象であり、新規の監査用JSON5ファイル（FILE_MANIFEST、SOURCE_ORIGINS、HOST_CURRENT_REFERENCE_ORIGINS、DISCONTINUATION、VERIFICATION）は別。既存のバックアップは変更していない。

`experiment/` に全試行の画像、Depth、認識/追跡/位置補正、開口、電流、結果CSV/JSON、durable journal、実験計画、固定manifest、停止/復元記録を含む。使用ソースの各実体とSHAは `SOURCE_ORIGINS.json`、全コピーの照合内容は `FILE_MANIFEST.json` と `VERIFICATION.json` に保存した。

## 作業中に確認したYAML差分と隔離方法

バックアップの固定ソース照合時、現在の共通 `Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml` が変更済みと判明した。

|項目|旧正式系列の固定値|現在の共通版|新系列で使用|
|---|---|---|---|
|calib_width_a|0.9284|0.9284|0.9284|
|calib_width_b|−8.7664|−10.2664|**−8.7664**|
|YAML SHA|0c50860603b80415d4bf5a85e432a9eb55ad13d247bfd4fbe7909070e50be287|303e1cd3f9bc165418cbcaaabddfc07ddda76a13e5f3107e4187d8a55031cf14|旧固定SHAと一致|

共通YAMLのmtimeは2026-12-17 20:08:48.846563 JST。差分は校正Bの1行。現在版を旧版に上書きせず、「旧正式実験と同一条件」という依頼に合わせ、SHA一致の保存版を新規隔離環境内だけで参照するようにした。最初のバックアップ試行はこの不一致をassertで検出してコピー前に終了しており、不完全なコピーを正常バックアップとして扱っていない。

新ランチャーは従来の隔離方式を維持し、以下だけを同じ絶対パスにread-only bindする。

1. `Storage_SAM3_image_merge.py` の旧固定版（SHA `fbde8836d709e9a99f87ab87128186255b9efaa4ec7207970f9930d4af9c81ca`）。
2. `Dynamixel_config.yaml` の上記旧固定版。
3. sam_py_demo直下の空 `__pycache__`（従来と同じ）。

共通入庫ソースと現在の共通YAMLは保持した。新しいsnapshotは0444、mountもread-only。ランチャーはsnapshot2件と新manifestのSHAを検査してから既存実験プログラムを起動する。検査対象と実行時の参照パスを分離したり、ハッシュを偽装したりしていない。親と子の読取り検証で183ファイル一致、同じnamespace、同じ校正Bを確認した。

旧ランチャーは変更していない。旧/新の実験専用workerや認識・追跡コードも変更していない。新ランチャーの変更点は新保存先/新manifest SHA、旧YAMLの検査とmount追加のみ。

## 同一条件と新規準備

既存 `retrieval_100test.py --prepare --results-root NEW` を新隔離viewで実行した。実行前に `collect_conditions()` 全体と旧固定条件の完全一致をassertし、準備後にも全条件/計画を再比較した。固定manifestを直接編集していない。

|条件|旧→新|
|---|---|
|20書籍×各5回・100タスク・登録順|同一、計画CSV byte一致|
|目標高さ|75 mm、同一|
|A案、gravity=False、全姿勢800 counts|同一|
|Y補正|最大1回、下限0.10 mm、上限10 mm、基準185 mm、同一|
|J1電流|2.8 A、同一|
|最大試行/再試行|初回込み4回、異常電流・空把持・補正上限超過、同一|
|開口完了|位置誤差150未満、速度絶対値20未満、3回連続等、同一|
|把持後|同期トルクOFF、3秒非同期保持なし、同一|
|補正後RGB追加撮影|無効、同一|
|認識/OCR/特徴点追跡/露出のコード|変更なし|
|安全監視・評価規則・Pending・q・入力フロー|変更なし|
|テープによる機械的ストッパー|旧固定条件の記載をそのまま採用。材質/厚さ/枚数は推測しない|
|校正A/B|旧固定値を採用し同一|
|master、ソースSHA183件、モデル関連SHA30件|同一|

manifest全体の差分は `prepared_at` のみ。条件本体とplan SHAは一致する。

- 旧manifest SHA: `c46252fdd68bd17fae439351ea0f2e6f8a43ec46ca344181e22280ae2414a788`
- 新manifest SHA: `5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72`
- SAM3 spine SHA: `966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d`

新保存先の `preparation_evidence/source_snapshot/` に使用ソースも保存し、`restart_provenance/restart_record.json` に旧系列・バックアップ・中止理由ファイルへの参照と比較結果を記録した。旧結果CSVや試行は新系列へ取り込まない。

## 検証結果

- **既存モック224件すべて成功**。新隔離環境で実行し、非モックのRealSense/rclpy/xArm/Dynamixel SDK importを拒否する解析用ガードを付けた。出力中の模擬通信失敗等は異常系テストの期待ログ。
- 新ランチャーの `check` と `status` が成功。183固定ソース、30モデル関連ファイル、master、計画の整合性確認。
- 新旧共有ファイルや旧結果は最終SHA照合で不変。旧runtimeも不変。
- 20:19 JST、PyTorch `2.11.0+cu130`、CUDA13.0、GPU利用可。**4 MiB CUDA tensorの実割当と演算が成功**。既存venvを変更していない。
- nvidia-smi: GPU空き4,384 MiB。CUDA利用状況は照会時点のもので、後日の空きを保証するものではない。
- SAM3: ready=true、error=null、spine/endのロード各1、strict_load各true。health/model-info読取りだけ。稼働サービスの起動停止や推論要求なし。モデルパス/strict-load証跡はメモリ内重みSHAの独立検査とは区別する。
- コピー後ディスク空き144,448,679,936 bytes（約134.5 GiB）。新保存先への実際のprepare/証跡保存も成功。
- 最終20:21 JST、実験/ＯＣＲプロセスなし、旧/新lock保持なし。

## 新系列の開始状態

|項目|値|
|---|---|
|実施済み/成功/失敗|0 / 0 / 0|
|総試行/総リトライ|0 / 0|
|Pending|なし|
|復元確認待ち（新系列）|なし|
|次回|001「簡単実践ロボットシミュレーション」|
|experiment_start.json|なし（未開始）|

**ソフトウェア・保存先の準備は完了。ただし旧039の物理的復元は未確認。** 新系列に復元待ちがないことは実機復元済みを意味しない。操作者が停止・退避・ハンド停止・再配架を実際に確認してから開始する。旧フラグを確認済みに偽装していない。根本原因不明のLOSTに対する改善を施したわけではなく、同一条件で再実施する構成である。

実行コマンドは [COMMANDS.md](COMMANDS.md)。環境有効化、status、check、resume、q、翌日再開を順番に記載した。今回はresumeを実行していない。

証跡: [バックアップ検証](backup_verification.json)、[条件比較](condition_comparison.json)、[モックテスト](tests.log)、[固定条件検査](check.log)、[初期状態](status.log)、[CUDA/SAM3/子プロセス](environment_check.json)、[最終保全検証](final_verification.json)。
