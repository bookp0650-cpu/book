# 書籍出庫 SAM3 S125 保存記録監査（2026-12-18）

## 判定

| 質問 | 判定 | 確認できた内容 |
|---|---|---|
| 表Vの認識評価100シーンはS125か | **確認済み** | 配布S125の実ファイルSHA、配布SHA256SUMS、置換記録、評価manifest、専用サービスのロード処理・起動記録、全100要求を照合した。 |
| 正式実機100タスク・113試行はS125か | **確認済み** | 固定manifestだけでなく、同じ常駐サービス区間の保存応答11件にあるbook_spineの検証済みSHAと、全113要求のログを結び付けた。 |
| 両実験の重みは完全に同一か | **確認済み** | いずれも下記H125の同一チェックポイント。実験内で異なる重みが混在した記録はなく、全100シーン・全113試行を同一性の確認範囲に含めた。 |

ここでの「確認済み」は保存記録を連結した来歴確認を意味する。GPUメモリの全テンソルを実験時にダンプして再ハッシュしたという意味ではない。単独のhealthはパスだけを示し、manifestはディスク上のファイルだけを示すため、それらだけでは上記判定にしなかった。実機については後述のサーバー由来SHA付き応答と要求IDの連鎖が追加根拠である。

実際のモデル読込み開始・完了の**正確な壁時計日時は両実験とも未記録**。サービス初期化時刻の推定、ロード所要時間、推論時のモデル同一性は区別した。これはモデル同一性に欠落したシーンがあるという意味ではない。

## 対象・制約

- プロジェクトルート：`/home/book/pro_book_SAM3/pro_hand_book_python/`
- 表V：`analysis/recognition_offline_75mm_20261211/full/` の0001～0100のみ。
- 正式実機：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/` の `attempts.csv` 113行と `results.csv` 100行のみ。
- 旧実験、pilot、中止系列、バックアップを成績・件数に加えていない。同一常駐サービスのモデル来歴を調べる目的で、別の入庫処理の保存応答11件のみ補助証拠に使用した。book_endの重みは背表紙の比較から除外した。
- 既存コード・設定・重み・実験データ・manifest・TeXへの書込みなし。サービスへのHTTPアクセスなし。起動・停止・再起動、再推論、再学習、カメラ・実機接続なし。
- 新規出力は本ディレクトリのみ。重みはSHA計算とZIP内pickleの**非実行opcode解析**のみ。`torch.load`、モデルimport、GPU初期化は行っていない。

## モデル比較表

長いSHAを省略せず、以下の記号で参照する。

```text
H125 = 966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d
HE16 = 1b43d2906da3f11d9e49c056b169f567762fb96cf91579df0110f66fa27afcdd
HEND = a1a0c32fc6f2e2f9d10612ac55d6e851566b0a26c8dc2d83b9e6ae0ac1a3e83c
```

| 対象 | モデル名・重みファイル名 | 絶対パス | SHA-256 | 根拠・状態 |
|---|---|---|---|---|
| 表V | S125。運用名 `sam3_bookspine_expE_ck16_inference.pt` | `/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt` | H125 | 評価manifest、loaderのSHA検証、専用サービス、全100要求。 |
| 正式実機 | S125。同じ運用名 | `/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.pt` | H125 | 固定条件、同一サービス区間のSHA付き保存応答11件、全113要求、再開前後health。 |
| S125配布原本（ローカル保存物） | `sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt` | `/home/book/ダウンロード/box_upload-selected/sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt` | H125 | 今回実測。隣の `SHA256SUMS.txt:8` と一致。埋込みmetadataのrun名にs125、epoch=19。 |
| E16保存原本（推論用exportの退避物） | `sam3_bookspine_expE_ck16_inference_old.pt` | `/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference_old.pt` | HE16 | 今回実測。元metadataのoutput_sha256、README、置換記録のoriginal_e16_sha256に一致。 |
| book_end（比較対象外） | `checkpoint_50_modelonly.pt` | `/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/checkpoint_50_modelonly.pt` | HEND（保存記録値） | 別モデル。両サービスで併存するが出庫 `/infer` はbook_spineを使用。今回の実ファイル再ハッシュ対象ではない。 |

S125配布物と現行運用ファイルはいずれも3,371,906,201 bytes、実測SHAも一致。E16の退避exportは異なるSHAである。**ファイル名のexpE/ck16、および置換後metadataの上部に残るepoch=16を、S125の学習条件として読んではならない。**

S125の学習側trainer原本は推論用exportとは別ファイルであり、以下は埋込みmetadataに記録された値である。今回、そのtrainer原本自体は存在を確認できなかった（`/home/book/book01` が存在しない）。

| 学習側原本 | metadata記載パス | metadata記載SHA-256 |
|---|---|---|
| S125 trainer | `/home/book/book01/experiments/allocation_202610/runs/long_r4_lrp60_vb250_s125_anneal16x3/checkpoints/checkpoint.pt` | `3ffbe0c78d782298321bc6ecf6a2393fd11407ac6e4dfb8bfc5728ee15dac638` |
| E16 trainer | `/home/book/book01/experiments/loss_ablation_202609/runs/expE_bdice15_k3k9/checkpoints/checkpoint_16.pt` | `179de18db4c88d7e9774b22ccb3a7f239c498410145f6a4f91e8f3048ed74f96` |

S125 export日時：2026-11-17 15:39:32.700271 JST（metadataはUTC）。E16 export日時：2026-10-14 22:29:46.271060 JST。これらは**export日時であり、実機導入日時・サービスロード日時ではない**。

## 表V：再推論と100シーンの確認

1. `evaluation_manifest.json` の `models_sha256` に運用パスとH125、設定に `target_height_m=0.075` と `sam3_endpoint=http://127.0.0.1:18765` がある。
2. `evaluate.py:154-178` は旧評価CSVからシーン対応・書名・実測幅を取得し、入力RGB、Depth、カメラ内部パラメータだけを新しいシーンディレクトリへコピーする。保存RGB-Dを共通offline APIへ渡して認識する。過去の予測マスクをコピーする処理ではない。GTはIoU評価用で、予測マスクの代用ではない。
3. `service_launcher_executed.py.txt` は専用18765ポートと専用ログ先を設定し、サービスを新規起動する。`owned_service_process.json` のPIDは23730。
4. `service/model_loader.py:47-75` はcheckpointのSHAを計算して期待値との一致を要求し、続いて `Sam3Adapter` からstrict loadする。評価時 `source_comparison.json` のloader/settings/service/predictorのSHAは、正式実機の保存ソースと現在の対応ファイルに一致した。
5. `full/service_before.json` と `full/service_after.json` はready、cuda、book_spineのstrict_load=true、model_loads=1を維持。single request countは3→103。最初の3要求はpilotで、表Vの100件には含めていない。
6. 0001～0100の `sam3_service_inference.json` はすべて `prompt=book spine`。100個の一意なrequest_idが専用 `service_logs/service.log` に各1回一致し、すべて同一の起動区間（開始行1）に属する。モデル変更・要求欠落に該当するシーン番号はない。
7. `full/recognition_results.csv` の100行はユーザー指定の結果に一致：IoU平均0.9394874778612539、最小0.8064501245732214、幅MAE 0.8282543309718066 mm、幅最大絶対誤差2.687027706327642 mm、平均認識時間5.652765380 s（丸め）。

マスクが90 mm評価と一致していても、再利用を意味しない。今回の判断は実行スクリプト、100個の新規要求ID、サービス要求増分100から行った。元RGB-D撮影時のSAM3モデルまで遡る必要はない。

### 実験日時とモデル読込み日時（JST）

- manifest作成：2026-12-11 20:41:45.986179。評価作業完了：20:58:24.091136（manifest明記）。
- 本評価100件のサービス前後スナップショットのmtime：20:45:08.178884～20:54:38.023041。これは保存ファイル時刻による補助的な実行区間であり、明示的な試行開始・終了timestampではない。
- 同スナップショットのuptimeは166.816407442 s／736.660804510 s。mtimeとの差からサービスモジュール初期化は約20:42:21 JSTと推定できるが、mtimeに依存する推定である。
- ロード所要時間はbook_spine 11.274256809 s、book_end 5.658286465 s、全体18.770277199 s。これらは所要時間であり、正確なロード開始・完了の壁時計日時は未記録。
- 保存された起動ログのready=True、pilot前のロード、全100件の同一起動区間を確認。専用サービスの終了は当時の `post_run_process_state.json` に記録されている。今回サービスを操作していない。

## 正式実機：113試行と常駐サービスの同一性

### 集計対象と固定条件

`results.csv` は001～100の100タスク、`attempts.csv` は113試行。保存summaryと整合し、成功98、失敗2（044・081）、再試行13。044まで51試行、045以降62試行である。

`experiment_conditions.json` のSHAは次の値で、専用runtimeの `launch.py` と2回のlaunch記録の固定値に一致した。

```text
5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72
```

条件内の `model.disk_sha256`、`expected_sha256`、`recognition_model_sha256` はH125。目標高さは0.075 m。`prepared_at` は2026-12-17 20:18:08.136767 JSTだが、`experiment_started_at` はnullなので実験開始日時には用いない。

隔離runtimeは同じパスへ入庫ソース1本とハンドYAMLをmountするもので、SAM3重みを別コピーへ差し替える構成ではない。ネットワークも分離せず既存SAM3へ接続する。保存source_snapshot中のsettings、loader、service、predictor、clientは固定manifestのSHAに全件一致し、現在の同ファイルにも一致した。ただし、このソース一致だけを過去のプロセス内容の証明とはしない。

### healthだけでは足りない点と追加証拠

両launchのSAM3記録は `used_preexisting_ready_service=true`、`started_by_this_process=false`。`proof_scope` も「healthのパスはin-memory hashの独立証明ではない」と明記している。この制限はそのまま維持する。

追加で、`service.log:34315` のready=True起動以降に実行された入庫処理の保存応答11件を確認した。各応答の

```text
sam3_inference_metadata.model_configuration.book_spine.checkpoint_sha256_verified = H125
sam3_inference_metadata.model_configuration.book_spine.strict_load = true
sam3_inference_metadata.model_configuration.book_spine.prompt = book spine
```

が一致する。代表的な保存物は以下。

- `/home/book/pro_book_SAM3/pro_hand_book_python/captures_strage/20261217_120930_live_sam3_refined_sam2_width/shelf_storage_1797477019587934210/image_merge/merge_report.json`
  - request_id `144e6bd3-26c8-4ae5-89e9-12d05b20eca5`、service.log行34651。
- `/home/book/pro_book_SAM3/pro_hand_book_python/captures_strage/20261217_152220_live_sam3_refined_sam2_width/shelf_storage_1797488586741880040/image_merge/merge_report.json`
  - request_id `d9e8002b-e1df-4e34-916a-62cec87a7205`、service.log行34703。

**値の出所も確認した。** `service/predictor.py:137-147` がサーバープロセス内の期待SHA定数とロード済みbook_spineのcheckpoint/strict_loadを応答に入れる。`model_loader.py:70-75` は同じsettings由来の期待SHAでロード前にファイルを検証する。`client.py:197-203` はサーバーJSONを受け取り、`Storage_SAM3.py:392` と `Storage_SAM3_image_merge.py:1364-1372` を経由して保存する。クライアントが現在のディスクSHAを補記した値ではない。

ただし `checkpoint_sha256_verified` は毎回のGPUメモリ再ハッシュではなく、ロード時に検証する期待SHAのサーバー自己報告である。通常の保存記録による来歴確認として、loaderの検証、strict load、応答、連続ログを組み合わせた。

正式113要求はservice.log行34762～34989にすべて一意に一致し、対応するservice.stdout.logでも全113件が一意に一致する。全件が上記と同じ起動区間に属し、間に再起動ログ・別ロード経路はない。正式開始前のsingle要求数は183でhealthの183に一致し、正式実験の区間内single要求数はちょうど113。11件の入庫応答はモデル来歴用であり、113件へ加算していない。

`/infer` は `STATE['loaded'].book_spine` を使用し、`/infer-storage` も同じloaded_models.book_spineを使用する。保存ソースには推論中の重み差替え・再ロードAPIがなく、ロードは `main()` の初期化時に行われる。この対応により入庫側保存応答を出庫側の常駐モデル同一性に使用できる。

### 044中断前後

| 記録 | 中断前 | 再開後 |
|---|---|---|
| supervisor launch | 2026-12-17 21:15:23.909189 | 2026-12-17 22:44:36.161352 |
| health記録日時 | 21:15:31.463253 | 22:44:44.984102 |
| uptime_seconds | 105075.47016644478 | 110428.99083209038 |
| 記録日時−uptime（初期化時刻の推定） | 2026-12-16 16:04:15.993087 | 2026-12-16 16:04:15.993270 |
| book_spine model_loads | 1 | 1 |
| single / storage要求数 | 183 / 11 | 234 / 11 |
| book_spineロード所要時間 | 10.524705903 s | 同一 |
| 総ロード所要時間 | 17.490758951 s | 同一 |

起動時刻推定は約0.000183秒差で一致し、要求増分51は001～044の51試行と一致する。単に「model_loads=1が同じ」だけで継続と判断したのではない。

- 044の最終試行（A4、通算51）：request_id `42376df3-f4bc-4e3c-9bd6-6c23a9760e75`、service.log行34862。
- 中断記録：`pauses/5bbd87dedf35448ba6d13b6b4e24e8a8.json`、21:55:45.115959、trial_id=044。
- 045のA1（通算52）：request_id `b1eeda79-1965-4a35-a70a-98f6fdfbf280`、service.log行34867。
- 100のA1（通算113）：request_id `91b218ec-2d28-40dd-b673-907babeadbf5`、service.log行34989。

**044→045でモデル変更はないと保存記録上確認できる。** 全113件の個別照合は `formal_attempt_audit.csv`。raw_captures側とtrials側の認識記録も全件同一SHAである。

### 実施日時・ロード日時の限界

実験は2026-12-17。CSVに記録されたタスクtimestampは001が21:15:41.386617、045が22:45:09.232805、100が23:32:32.506519 JST。これらはタスク記録のtimestampであり、各再試行のSAM3実行開始時刻や最終動作完了時刻とは同一視しない。

使用サービスのモジュール初期化はhealthから2026-12-16 16:04:15.993頃と推定。モデルはその起動処理中に読まれ、12/17の実験開始時には既に常駐していた。正確なload開始・完了timestampは保存ログにない。全113件に使用された重みは確認できるが、ロードの秒単位壁時計時刻は未確認である。

## 導入記録・現在状態・履歴を区別する

`sam3_bookspine_expE_ck16_inference.metadata.json:77-84` の `replaced_20261127` は、旧E16から `sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt` へ置換し、新SHA=H125、旧SHA=HE16、旧ファイル名=`..._old.pt` と記録している。それ以外の上部項目は元E16の説明である、と同記録自身が明記する。

- **現在の設定**：`settings.py` の既定運用パス・期待SHAはH125。環境変数でoverride可能な設計であり、既定設定だけから過去の実行値を決めない。
- **現在のディスク**：今回ハッシュした運用ファイルとS125配布原本はH125、退避E16はHE16。
- **当時の評価**：表Vは専用ロード＋100要求、正式実機はSHA付きサーバー応答＋同一起動区間の113要求で確認。
- **現在の常駐モデル**：今回サービスにアクセスしていないため、現時点のメモリ内容を別途検証したとは言わない。
- **変更履歴**：既存 `service.log:30770` には「期待H125、実ファイルHE16」でロード失敗した記録もある。ログに日時がないため、この失敗を11/27 15時の導入切替や本実験時の出来事と断定しない。今回の対象要求は後のready=True区間にあり、この失敗区間には属さない。
- 11/27の置換日は記録で支持されるが、**15:00という厳密な境界**は林さんの回答に基づく。今回のS125判定は日付からの推測ではない。

## 論文の3記述に対する判断

| 記述 | 判断 | 根拠と残る確認 |
|---|---|---|
| ① 表IVのモデル比較とは別途学習したSAM3を用いた。 | **林さんの回答を学習来歴の根拠として採用するなら記述可能。保存ファイルだけでは学習系譜は未確認。** | 使用したものがS125であることは確認済み。ただしS125 trainer原本・学習開始時設定・表IVモデルの対応表はない。export metadataのbase SHAはexport時比較元であり、学習初期化元の独立証明ではない。 |
| ② 書架画像539枚を学習用、56枚を検証用として19エポック学習した。 | **林さんの回答に基づく記述として可能。全条件を保存ファイルから確認済みとはできない。** | S125にepoch=19の埋込み記録はある。一方dataset_identity=nullで、539/56、12,489/1,307 annotations、学習解像度1008×1008、AdamWを示す学習設定・データ分割一覧・ログは未入手。epoch値の数え方や完了epoch数も学習ログで確定するのが適切。 |
| ③ 認識評価実験と実機出庫実験には同一の学習済みモデルを用いた。 | **記述可能（確認済み）。** | 配布S125とのSHA一致と、全100シーン・全113試行のサービス来歴照合が根拠。 |

保存記録だけで確実に支えられる例文：

> 表Vの認識評価実験および正式実機出庫実験には、同一の学習済みSAM3背表紙セグメンテーションモデル（S125）を用いた。

①②を併記する場合は、林さんの学習条件回答を研究記録として保管し、以下の対応資料で補強する。回答と保存記録を混ぜて「すべてファイル検証済み」としない。

## 林さんへの具体的確認事項

1. **S125学習runとの対応**：推論用 `sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt`（H125）が今回の539枚／56枚・19エポック・book spine・AdamW・1008×1008のモデルであると、SHA付きで確認してもらう。モデル名との対応自体は配布原本まで確認済みであり、必要なのは学習条件との結合である。
2. **学習設定・データ分割**：`long_r4_lrp60_vb250_s125_anneal16x3` の実際に使用した設定ファイル（Hydraなら `.hydra/config.yaml` 等）、train/val annotation JSONまたは画像ID一覧とSHA、学習ログ、使用commitを依頼する。539画像・12,489 annotations／56画像・1,307 annotationsを重複・augmentation後枚数と区別して示してもらう。
3. **独立学習の証明**：同runの学習開始時checkpointパスとSHA、resumeの有無を示す起動コマンド／設定／開始ログを依頼する。表IVの比較モデルのファイル名とSHAも対にして、そこから継続学習していないことを確認する。埋込み `base_checkpoint_sha256=9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` はexport時比較元の値なので、これだけで独立学習を断定しない。
4. **S125 trainer/exportの対応**：上記trainer `.../long_r4_lrp60_vb250_s125_anneal16x3/checkpoints/checkpoint.pt`（記録SHA `3ffbe0c78d782298321bc6ecf6a2393fd11407ac6e4dfb8bfc5728ee15dac638`）とH125のexportログ・metadataを依頼する。
5. **E16の32と16の関係**：退避E16（HE16）にはepoch=16、元trainer `checkpoint_16.pt`（SHA `179de18db4c88d7e9774b22ccb3a7f239c498410145f6a4f91e8f3048ed74f96`）が記録され、同梱READMEも16 epochと記載する。回答の「32エポック」が総学習長で採用checkpointが16なのか、別モデルの説明なのかを確認する。これを矛盾と即断したり、32から16へ訂正したりしない。
6. **正確なロード日時が必要な場合**：ロボット側の当時の日時・PID付きサービス起動ログ／モデルロード完了ログが必要。S125原本を再入手しても過去のロード時刻は復元できない。表Vは2026-12-11 20:42頃のPID23730、正式実機は2026-12-16 16:04頃の8765サービスを対象に探す。

## 保存物と追跡方法

- `model_comparison.csv`：モデル比較表（絶対パス、完全SHA）。
- `model_files.csv`：今回実測したS125配布物・運用ファイル・E16のサイズ、SHA、mtime。
- `offline_scene_audit.csv`：全100シーンと要求ID・ログ行・開始区間・IoU・目標高さ。
- `formal_attempt_audit.csv`：正式113試行のtrial/attempt番号、要求ID、2本のサービスログ対応、raw/copy一致。
- `resident_service_identity_witnesses.json`：同一常駐サービス区間のSHA付き11応答の絶対パスと抜粋。成績集計対象外。
- `formal_service_log_excerpt.txt`：サービス起動から最終正式要求までの行番号付き抜粋。
- `audit_summary.json`：保存health、比較結果、集計値、推定起動時刻、metadata抜粋。
- `S125_metadata_opcodes.txt` / `E16_metadata_opcodes.txt`：重み内部metadataの非実行解析結果。
- `evidence_files_sha256.csv`：監査で主要根拠に使ったファイルのSHA。画像全体の再ハッシュではない。
- `evidence_index.md`：主要証拠の行番号付き抜粋。
- `audit_saved_records.py`：本監査の読取り専用集計スクリプト。既存実験やハードウェアのコードをimportしない。
- `verification.json`：件数・SHA・要求ID・ソース一致・監査中の根拠ファイル不変性の検証。

本監査では学習担当者との新規連絡は行っていない。林さんの情報は今回ユーザーから提示された回答として扱った。
