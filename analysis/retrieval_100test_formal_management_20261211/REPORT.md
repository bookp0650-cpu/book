# 75 mm正式実験：記録管理の修正・検証結果

2026-12-11。対象リポジトリ：`/home/book/pro_book_SAM3/pro_hand_book_python`。

## 結論

**実験管理・記録・モデルロードの確認範囲では、正式実験を開始できる状態にした。** 前回の保留事項だった、明確な失敗の成功登録、履歴付き訂正、中断・Pending規則、実際のSAM3ロード確認に対応した。新実験は0件・0試行・Pendingなし・次回001のままである。

認識・追跡の既存比較テスト2件は失敗のまま明示する。新規管理16テストは全成功。最終全件は **131件中129成功・既知2失敗・エラー0**。テストを通すための認識・追跡変更や比較条件の緩和はしていない。

実機、マニピュレータ、ハンド、カメラの起動・初期化・動作・通信テストは行っていない。SAM3のみ起動してモデルロードと既存の保存画像ウォームアップを行い、そのまま待機させている。他の評価・GPU処理は停止していない。この結論は物理動作の成功率や現場の安全状態を実証するものではない。

## 1. 変更範囲

| ファイル（`captures/thesis/manip_100test/script/` 配下） | 変更内容 |
|---|---|
| `experiment_runtime.py` | 成否入力の制限、状態不明時のPending保持、失敗・実行段階の記録、訂正トランザクションの復旧接続 |
| `experiment_adjudication.py`（新規） | 失敗・正常完了・未知の分類、証拠付き訂正とPending解決、元記録保存、整合集計と中断復旧 |
| `retrieval_100test.py` | `--correct-result`、`--resolve-pending`、`--refreeze`。管理操作でworkerや装置接続を呼ばない。引数の誤組合せでも実機起動しない |
| `retrieval_100test_worker.py` | 既存コマンド前後の実行段階ログと、既存の追跡異常停止箇所への失敗記録追加のみ |
| `experiment_conditions.py` | 正式規則のハッシュ保存、旧準備記録を保持する未開始時だけの条件再固定 |
| `FORMAL_EVALUATION_RULES.md`（新規） | 本正式系列に適用する評価規則v1 |
| `test_formal_management.py`（新規） | 16件の管理・訂正・中断・タイムアウト検証 |
| `test_retrieval_100test.py`、`test_progress_gaps.py` | モックのPendingを観測可能にし、従来N確定を期待していた未知の停止を、要求されたPending保持の期待値へ変更 |

[changes.patch](changes.patch) に差分、`before/` と `after/` にソースを保存した。既存2比較テスト自体は変更していない。

目標高さ0.075 m、20冊と順序、各5回、最大4試行、再試行条件、モデル、幅推定、追跡、補正上下限、電流閾値、ハンド・アーム動作を維持した。`experiment_recognition.py`、`experiment_tracking.py`、`retry_capture.py`、`experiment_arm.py` は変更前と同一SHA-256。workerは追加した実行段階・失敗の記録を除くと**ファイル全体のASTが変更前と一致**した。[scope_verification.json](evidence/scope_verification.json) 参照。

## 2. 成功入力の制限とPending

| プログラムから分かる状態 | 入力・保存 |
|---|---|
| 認識失敗、幅推定失敗、追跡失敗、補正計算失敗、異常電流・空把持・補正上限で終了 | Yを拒否し、拒否した入力と時刻・試行番号を保存。Nで失敗を記録する。入力中断時は未確定のまま |
| 正常なシーケンス完了 | 従来どおり操作者が実物を確認してY/N。誤出庫・落下はN |
| 装置・通信異常、手動中断等で実際の状態が不明 | 自動Y/N確定せず `awaiting_evidence` のPendingを保持。次実験をブロック |

失敗状態は各試行の `failure_events` として残り、後続の例外で失敗の根拠が失われない。成功を禁止する分類は最終試行に適用するため、前試行の異常電流から規定内で再試行して正常完了した場合には、従来の操作者Y/N判定を維持する。

実行段階は `before_retrieval_motion`、`reaching`、`inserting`、`extracting`、`extraction_returned` として記録する。これらは書籍出庫シーケンス内の段階であり、システム起動前後とは区別する。`extraction_returned` は関数が戻った事実であり、物理成功の自動判定ではない。

予約前障害は開始前障害として扱い、試行を創作しない。予約後は番号と全試行を保持する。未知の中断をNで即確定せず、根拠が得られるまでPending。取出し関数復帰前で状態不明の試行は、管理操作でもYにできない。復帰後の場合も証拠と理由を必須とし、既知のタスク失敗がある場合はYを禁止する。

## 3. 履歴付き訂正と整合性

訂正できるのは、**同じ実験番号の同じ最終試行に対応する成否**だけ。別番号への割当て、試行の移動、最終以外の試行指定は拒否する。既知のプログラム失敗を成功へ変更できない。

`adjudications/<event_id>/event.json` に以下を保存する。

- 実験番号、試行番号、訂正前後の成否、訂正日時、理由、処理種類。
- 証拠の元パス、コピー、SHA-256。
- 更新対象の変更前・変更後のバイト列とSHA-256。

結果JSONには `original_decision` と追記する `decision_history` も保持する。訂正で変更する既存結果行の項目は `manual_success` のみであり、訂正理由は履歴に保存する。生画像、試行JSON、`attempts.csv`、計測値、動作履歴、順序、試行数は変更しない。

`results.csv`、実験単位の `result.json`、`summary.json`、`book_summary.csv` を保存済みジャーナルから整合して更新する。排他ロックを必須とし、更新予定と全変更前後スナップショットを先に永続化する。途中停止した場合、次の排他ロック取得時に同じ更新を再適用する。対象が既知の変更前・変更後のどちらとも違う場合は上書きせず停止する。書込み境界4箇所それぞれの中断・復旧をモックで確認した。

管理操作の使用例（説明用。今回、正式保存先には試行も訂正も作成していない）：

```bash
# 正常終了した実験001・最終試行1で、誤入力Nを証拠によりYへ訂正する例
python3 -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root captures/thesis/manip_100test_75mm_20261211 \
  --correct-result 001 --attempt-id 1 --decision Y \
  --reason '実物確認記録と入力が一致しないため訂正' \
  --evidence /absolute/path/to/observation.txt
```

`--evidence` は複数指定できる。実在するファイルが必要で、理由なし・証拠なし・変更のない訂正は拒否する。管理操作は装置に接続せず、workerの排他ロックが有効な間は実行できない。

Pendingの証拠付き解決には `--resolve-pending 001 --attempt-id 1 --decision N --reason ... --evidence ...` を使用する。全試行のアーカイブが済んでいなければ拒否するため、先に既存の停止確認レビューで記録を確保する。`--review-pending` は装置の停止状態を読み取る既存機能であり、今回実行していない。

外部要因を根拠付きで分類する場合は `--category external_interruption` を追加する。ただし同じ実験のいずれかの試行に既知のタスク失敗がある場合、この分類を拒否する。未知の装置例外というだけでは外部要因と断定せず、証拠の内容を操作者が確認する。

## 4. 正式規則

正式保存先の [FORMAL_EVALUATION_RULES.md](../../captures/thesis/manip_100test_75mm_20261211/preflight/management_20261211/FORMAL_EVALUATION_RULES.md) に規則v1を保存した。条件ファイルには原本 `script/FORMAL_EVALUATION_RULES.md` のハッシュを含めて固定した。

異常電流・空把持・要求補正量abs(ΔY)>=10 mmだけを自動再試行とし、初回込み最大4試行、毎回新RGB-Dから認識する。終端的認識・幅推定・追跡失敗、誤出庫、落下には追加試行を設けない。

外部中断の未成功も同じ番号のNとして主集計に残し、理由別内訳を示す。タスク失敗を外部中断に付け替えて除外しない。未確定・失敗試行を削除せず、確定済み実験を再実施せず、途中条件変更も行わない。Pendingが残れば100件完了とはしない。

**実施途中に判断して追加する例外規則は設けていない。** 個々の中断の成否・原因が証拠不足ならPendingを維持し、実験を止める。この状態で続行・再試行・除外する運用は認めない。証拠自体が物理状態を正しく表すかは操作者による確認を要し、ファイルが存在するだけで事実の正しさを機械判定するものではない。

論文記載用の再試行規則案：

> 自動再試行は、挿入時の異常電流、空把持、および要求位置補正量の絶対値が10 mm以上となった場合に限定し、初回を含め最大4試行とした。再試行ごとに新たなRGB-D画像を取得して認識から実行した。認識失敗、書籍幅推定失敗、補正に必要な最終追跡測定の取得失敗、誤出庫および落下は失敗とし、これらを理由とする追加試行は行わなかった。指定書籍を完全に書架外へ取り出し、所定位置まで保持できた場合のみ成功とした。中断・未確定試行を削除せず、外部要因による未成功も主集計に残して原因を区別した。

これは実施後の文章案であり、現在の正式実験は未開始である。

## 5. 実際のSAM3ロード確認

モデル：

```text
/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt
SHA-256: 966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d
```

起動前に通常ポート8765・評価用18765が未使用、GPU計算プロセスなしをホスト側で確認した。本作業のサービスは **PID 805749、`http://127.0.0.1:8765`**。21:47:41 JSTにロード証跡を保存し、最終照会でも同じPID・ready=true・strict_load=trueを確認した。APIの推論要求数はsingle/storageとも0。既存サービスの起動時ウォームアップは保存済み画像だけで実行した。

`sam3_preflight_service.py` は既存サービスとモデルローダーを呼び出し、次を同じプロセス内で観測する。

1. 元のSHA検証関数が実際のロード前に計算・照合した値。
2. 元のローダーが正常に返したモデルオブジェクトのcheckpointパスとstrict_load。
3. ロード完了後のファイルSHA再照合。
4. `/load-proof` で、証跡を採取したオブジェクトがサービスの現在のloadedオブジェクトであること。

75 mm認識評価manifestのパス・SHAと一致した。[sam3_load_proof.json](evidence/sam3_load_proof.json)、[sam3_service_final.json](evidence/sam3_service_final.json) に記録。12月10日manifestの重みSHAとも一致する。単に同名ファイルをディスクで確認したものではない。モデルパラメータのメモリ表現そのものをファイルSHAと比較したとは主張せず、実際のロード入力とロード成功の証跡による確認である。

共通の認識・モデルロード・推論コードは変更していない。専用起動用スクリプトはロード情報の観測とGETメタデータ追加、ログ保存先の指定だけを行う。既存のサービス管理機構は、このreadyサービスをそのまま再利用する。サービスは待機中のまま残した。停止・再起動された場合には、実験前に新しいPIDのロード証跡を再確認する。

## 6. テスト

| 対象 | 結果 |
|---|---|
| 管理機能の新規16件 | 全成功、1.852秒 |
| 最終全件131件 | 129成功、既存比較2失敗、エラー0、16.879秒 |
| 75 mm専用既存13件 | 全成功（全件実行に含む） |
| 初期フレームタイムアウト | 実際の初期取得コード断片を偽フレーム待ちで実行。3000 ms待ちの例外を再現し、リーチング・挿入0、既存の停止経路への移行、tracking_failed、Y拒否、1試行の失敗記録を確認 |
| 不明な停止 | safe_stop、部分補正動作異常、モニタ不明でY/Nを尋ねずPending保持・新動作禁止 |
| 訂正 | N→Y→N→Yの履歴、全関連CSV/JSON集計、原試行不変、証拠コピー、別番号・別試行・既知失敗の成功訂正拒否 |
| 訂正途中の停止 | 4書込み境界で復旧後に単一履歴・単一結果。不明なファイル内容は上書き拒否 |
| 条件再固定 | 旧準備の保全、未開始状態維持、予約・開始後や無関係なソース変更時の拒否 |

既存失敗の名称と影響：

- `test_experiment_diagnostics.Diagnostics.test_tracker_all_original_code_identical_except_save_calls`：一般用追跡には初期フレーム取得の再試行があり、専用版は最初のタイムアウトで失敗する。通常フレーム取得後の追跡計算を変更する差ではないが、一時的タイムアウトに対する頑健性は低くなり得る。本実験ではその失敗も結果として残し、除外しない。今回のモックで後続動作を開始しないことと記録を確認した。
- `test_retry_capture.CaptureImplementation.test_capture_and_recognition_operations_unchanged`：一般用ラッパーにDepth等の追加オプションがあり、専用版とASTが一致しない。本実験が用いるlegacy Depth・OCR閾値40・75 mm経路の実効引数は前回の監査で一致を確認済みで、今回そのソースは不変。

2件は75 mm変更前から存在し、今回はテストの一致条件を緩めていない。その他の既存テストの一部は、要求された仕様変更に合わせて「未知の停止をN確定」から「Pending保持と次動作禁止」へ検証内容を更新した。[tests_final.txt](evidence/tests_final.txt)、[tests_management.txt](evidence/tests_management.txt) 参照。途中のテスト失敗・修正過程も `tests_first.txt`、`tests_second.txt` に保持した。

## 7. データ保全と再固定

旧90 mm保存先の現行script配下を除く **43,813ファイル、24,578,114,148 bytes** を変更前後にSHA-256で照合し、一致。追加・削除・変更なし。既存結果、バックアップ、訂正、部分再実施履歴を保持した。[legacy_preservation.json](evidence/legacy_preservation.json) 参照。script内の今回の変更は別途差分に記録し、実験データの不変性と区別した。

新保存先：`captures/thesis/manip_100test_75mm_20261211/`。

旧準備記録は `preparations/a4c8e216972848b3950d39db002a3360/` に保全した。今回作業前のコピーも本報告の `before/prepared_75mm/` に保存。計画CSV・書籍別初期集計は変更前後で同一。

| 項目 | 最終状態 |
|---|---|
| 実施済み・総試行 | 0・0 |
| Pending・復元待ち | なし・なし |
| 次回 | 001、簡単実践ロボットシミュレーション |
| 計画 | 20種類×各5回、100番号、順序不変 |
| 高さ | 0.075 m |
| 開始記録 | なし |
| 固定したソース・規則 | 158ファイル、現在値と全件一致 |
| 再固定日時 | 2026-12-11T21:53:49.165472+09:00 |
| 更新後条件SHA-256 | `9f133d61f0312a78689c6dd31a548abc3dbd462360ed71155cff669365b77d12` |
| 旧条件SHA-256 | `e4b9721714e0dd2d72411f2205c763e1e19b648dfa4e668b2259fa83500dfd3a` |
| 正式規則SHA-256 | `ad720aad103a2e724e9385df511a108c76d02c6edc8b0cd2c7b1472f9a2032e4` |

[status_final.txt](evidence/status_final.txt)、[final_state.json](evidence/final_state.json)、[formal_conditions.json](evidence/formal_conditions.json) に保存した。起動日時は実際に開始したときに別の開始記録へ保存される。モデルロード確認だけでは実験開始記録を作らない。

## 8. 実験開始方法（今回未実行）

これまで使用しているROS等の実験環境を有効にした端末で、まず状態を確認する。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
python3 -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root captures/thesis/manip_100test_75mm_20261211 --status
```

実際の開始を指示する場合のコマンド：

```bash
python3 -B captures/thesis/manip_100test/script/retrieval_100test.py \
  --results-root captures/thesis/manip_100test_75mm_20261211
```

このコマンドは実機初期化・動作へ進むため、今回実行していない。通常起動は条件・ソース・モデルの固定値を検査する。現在のSAM3プロセスが変わった場合はロード確認を取り直す。既存の0件状態を再初期化する必要はない。
