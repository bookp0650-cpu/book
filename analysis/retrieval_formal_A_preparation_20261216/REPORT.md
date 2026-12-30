# 正式75 mm A案・機械的ストッパー追加後の準備報告

**新規正式実験のソフトウェア準備は完了。操作者による実機状態の確認後、001から開始できる状態。** 現行通常出庫と同じA案の開口目標を送信する。通常出庫との他の動作差異は下表のとおり残しており、「通常出庫と全動作条件が同じ」「機構改善後の正式75 mmで実機検証済み」という意味ではない。

保存先：`captures/thesis/manip_100test_75mm_formal_A_20261216/`

既存の`retrieval_100test.py --prepare --results-root ...`で新規固定した。固定manifestを直接編集していない。実機接続・アーム/ハンド/カメラの初期化や動作、実験開始、既存サービスの起動停止は行っていない。依頼されたGPU検査としてCUDAコンテキスト初期化と小さなテンソル割当・演算だけを実施した。

## 1. 変更ファイル

すべて`captures/thesis/manip_100test/script/formal75/`配下。

|ファイル|変更内容|
|---|---|
|`experiment_backlash.py`|`BACKLASH_POLICY='constant'`へ変更。`MECHANISM_STATE`にテープによる機械的ストッパー追加と未確認事項を記録。実制御に関わる変更はこの2定数のみ|
|`test_backlash.py`|従来Dテストを明示的なD設定で保持。実運用のconstant設定、現行通常出庫関数との完全一致、初回＋全再試行のA案適用を追加|
|`test_retrieval_100test.py`|1回補正の従来動作回帰テストを、変更され続ける現行通常出庫ではなくSHA検証済み12/9保存版へ固定。既存アサーションは維持|
|`baseline/legacy_capture_loop_20261209.py`（追加）|上記回帰比較用保存版の完全コピー。実験workerからはimportしない。バックアップmanifestのSHA `2bf0dabe4b90f0a5dad6c70297288d5ed0a1923cb0b1e43a74f8f04f50d6169a`と一致|

D案の関数・境界−10/−15°・係数・姿勢検査を残した。現在はconstantのため、認識角度にかかわらずk=1、effective=GRIPPER_BL、removed=0となる。既存の角度/姿勢妥当性検査は維持し、不正値や非対応姿勢を許可する変更はしていない。

実験専用の開口・把持・認識・補正・監視・再試行・管理・終了処理そのものは変更なし。共通プログラム、YAML、通常出庫・入庫は今回一切編集していない。変更前専用ソースは本analysisの`source_before/`に保全した。

## 2. 通常出庫との実際の経路・比較

今回確認した「通常出庫」は**現在ディスクにある**`Retrieval_integration_from_capture_roop.py`。操作者が数回動かした際のソース/環境履歴を独立に証明するものではない。

通常：rootの統合プログラム → `Dynamixel_win_pro_hand_book.HandBook_Retrieval` → `PKG_DIR/config/Dynamixel_config.yaml` → `DynamixelCfg` → `dynamixel_cross_platform.Dynamixel`。幅開口の実呼出しは`open_until_width(..., book_width, gravity=False)`。

専用：`retrieval_100test.py` → `retrieval_100test_worker.py` → `experiment_hand.open_until_width` → `experiment_backlash.prepare` → `experiment_opening.open_verified`。校正・幾何定数・閉位置/全開位置は同じ共有HandBookとYAMLから参照する。把持は専用`experiment_hand.grasp`。

通常認識は`get_book_points_sam3_refined_sam2_width` → `get_book_points_sam3_refined_median_depth` → 共通SAM3/マスク/OCR/geometry。専用は`experiment_recognition` → `experiment_width` → `experiment_median`、OCRの所有・終了管理のみ`experiment_ocr_bridge/client`。width/median層の現行比較では計算処理の差ではなくimport先・root解決の差である。

|項目|現行通常出庫|今回の正式75 mm A案|差異・影響|
|---|---|---|---|
|認識処理|SAM3 refined SAM2-compatible width。RGB-D 1280×720、6 fps、10 frame warmup|同じ認識アルゴリズム。撮影識別子/時刻の追加保存と専用OCR lifecycle|初期認識・マスク/文字照合は同系統。専用は12/11条件と所有worker終了保証を維持|
|OCR条件|入口でreload=1、device=gpu、gpu_safe=1。OCR開始→SAM3→OCR待機→文字/マスク対応|同じ実効条件。類似度40、回転60/90/120°、同じモデル/辞書|終了・例外時の専用cleanupは維持。通常出庫実行時の外部環境変数履歴は未確認|
|書籍幅推定|SAM2-compatible geometryのpred_book_width_mm|同じ処理の専用コピーと共通geometry|同じ入力で同じ推定処理。幅は実爪間隔ではない|
|傾斜推定|共通PCA/傾き変換、相対rollをリーチングへ使用|同じ推定。rawPCA/手先姿勢の追加整合性検査|検査を無効化しない。画像角と絶対手先rollを区別|
|把持目標高さ|**90 mm**（通常入口の実引数0.09）|**75 mm**（専用入口0.075）|接触高さ・姿勢・出庫性能に影響し得る。指定どおり維持|
|開口要求幅|返却された推定book_widthをそのまま要求|同じ。幅への別の加算なし|一致|
|校正A/B|A=0.9284、B=−8.7664|同じYAML|一致。コメントの別候補値は採用しない|
|校正適用方向|`(requested_width - B) / A`|同じ|一致|
|角度変換|`20 * asin((calibrated_width+20)/80 - 0.252680)`|同じ|一致|
|バックラッシ|既存BL=800を加算|constant、全有効角度で800|D補間なし|
|位置基準|ON後に読んだ現在位置に相対増分を加算|同じ|閉位置を基準に変更しない。前位置の差は両者ともgoalへ伝わる|
|gravity|bool False|bool Falseのみ許可、constantによりA相当|二重減算なし|
|開口目標|下記式でint変換後、3425～12415へclamp|同じ式・順序・clamp|過去26件/追加42組すべて整数完全一致|
|開口完了待ち|指令後に戻る。幅開口自体に到達待ちなし|位置誤差<150 counts、速度絶対値<20、3連続、動作観測、期限、安全監視|待機/記録時間と開口中に次工程へ進むかが異なる。専用の安全条件を維持|
|開口後トルク|ON、通常区間にOFFなし|ON、通常区間にOFFなし|設計一致。実保持性能は今回未測定|
|リーチング|共通XArm7.move_to_target_xyz_and_roll|継承した同じメソッド＋専用診断callback|同じ目標なら動作方式一致。目標高さの差は残る|
|Y位置補正|**2回計測・2回補正**。上限**20 mm**、下限0.10 mm、基準185 mm|**1回**。上限**10 mm**で既存retry、下限0.10 mm、基準185 mm|大きな動作条件差。再計測で残差を詰める通常方式は今回は移植しない|
|補正量計算|signed gap/cos(roll)、handeyeによるbase-Y方向|同じ基本式、閾値/回数/異常扱いは上記の差|補正アルゴリズム・閾値は専用既存値を維持|
|補正後RGB|1回目の補正後、2回目計測用の新しい画像を取得|補正後追加撮影なし。補正前tracking/raw/99_final_rgb.pngを保存|画像・撮影時間・残差評価の有無が異なる|
|挿入前待機|1.0秒。挿入関数内にレポート設定後0.2秒|同じ待機|全工程時間は開口待機/補正回数の違いで一致しない|
|挿入量・速度|既定87 mm、180 mm/s、加速度40 mm/s²。現在の共通実装はrelative指令へ直接渡す|継承moveL_to_insert_right→同じrelative指令、同じ量/速度/加速度|既定の右棚挿入条件は一致。追加パラメータ形式の違いはある|
|電流監視|J1絶対値>2.8 A、1回検知、監視interval設定0.02秒、期限10秒|同条件、専用joint_samples保存|2.8 Aを変更しない。アームJ1電流でありハンド電流ではない|
|把持処理|ON→close=3425→速度停止検知→位置read→保持goal|ON→close=3425→速度停止検知→位置read→同期OFF|検知後の制御が異なる|
|把持後保持|**3秒の非同期保持**、後にOFF|**3秒保持なし、同期OFF**|引抜き時の保持力/接触に影響し得る。採用済みROC方式を維持|
|書籍引抜き|共通moveL_post_grasp_right|同じ継承メソッド|動作方式は一致、把持トルク状態は上記の差|
|通信異常|共有幅開口には再接続・再試行経路あり|開口goalの再送なし、異常を停止へ伝達|相対指令の二重送信を防ぐ専用仕様を維持|
|自動再試行|現在通常出庫の処理|電流/空把持/補正上限、初回込み4回、基準撮影姿勢復帰→再撮影/認識|専用既存条件を維持。通常出庫と一括置換しない|
|操作者入力・評価|通常の統合処理|正式実験の開始Enter、Y/N、失敗理由、再配架Enter/q、既存Pending/訂正|追加の角度・テープ寸法入力なし|

位置計算は両者とも、同じ要求幅w・現在位置p・設定に対し次式。

```text
w_cal = (w - (-8.7664)) / 0.9284
d = int(20 * asin((w_cal + 20)/80 - 0.252680) * 651.8986 + 800)
goal = max(3425, min(p + d, 12415))
```

同じ浮動小数演算順・int切捨て・clampで、専用A案の`nominal - effective`は0。非対応/不正入力は既存検査で停止する。**目標値の一致は、実爪間隔が要求幅に一致することの保証ではない。** テープの効果も今回は操作者申告であり実測をしていない。

## 3. 検証

- **224件合格**：既存221件＋A案3件。D案の比較テストも残し明示的にDへ設定して実行。開口異常・指令単一性・未完了時挿入禁止・電流/空把持/補正上限retry・OCR起動終了・q・復元/Pending/訂正・ログ・条件管理を含む。[tests_final.log](tests_final.log)
- 最初の全件実行は15件失敗。比較元の現行通常出庫が2回補正へ変わり、旧モックにないtracker.measureを必要として、従来動作との比較前に止まったため。回帰対象を保存済み1回補正版へ固定し、assertionsを残して解消。現行通常出庫の開口関数は別の新テストで直接AST実行して確認している。初回失敗ログも[tests.log](tests.log)に保全。
- 過去26試行は保存開口前位置/要求幅を使い、現行共有の`calib_width`/`open_until_width`の実関数ASTと専用`open_verified`をモックで実行。**共有goal=専用A goal=当時のA goalが26/26一致**。[CSV](offline_26_attempts_A.csv)、[検証](A_validation.json)
- 追加42組（左/右/直立、境界、異なる前位置/幅、上下clamp）も現行共有関数と一致。−89.99～89.99°の0.01°刻み17,999点で800 counts。D境界でも減算なし。
- 実workerのASTハーネスで、初回電流、2回目空把持、3回目補正上限、4回目正常という経路を通し、認識4回・開口4回のすべて800 counts、各goal送信1回、完了3連続を確認。無効な角度や監視異常での停止も維持。
- 専用39 Pythonファイル構文検査合格。既存開口/把持/認識/動作/終了の実装ファイルは変更なし。
- 正式条件検査`validate_prepared`合格。現在の設定・モデル・master・計画・評価規則のSHAを保存。プログラムソース183件（新しい回帰fixtureを含む）と、基準の通常統合プログラムも新保存先`preflight_20261216/source_snapshot/`にコピーしSHA一致を確認。[verification.json](verification.json)

これらはオフライン検査。機構変更後の実機で専用75 mmの全工程を実行した証拠ではない。D案の補間域を使う処理は実運用で無効だが、比較用コードは残っている。

## 4. 固定した正式条件と状態

新しい固定条件：`experiment_conditions.json`。補助証跡：`preflight_20261216/preparation_evidence.json`。機構情報は既存固定機能が収集する`formal75_private.gripper_opening.backlash_compensation.mechanism_state`に入る。

> リンク接触部分にテープを重ね貼りし、可動爪の過剰な開口を抑制する機械的ストッパーを追加した状態（操作者申告。テープの材質・厚さ・枚数は未確認）

材質・厚さ・枚数の数値は推測せず、補助証跡でもnull。planは既存D pilotとバイト一致、JSON登録順20冊×5回。masterの棚IDは現状のまま。目標75 mm、A、2.8 A、最大4試行、位置補正1回/10 mm、追加RGBなし、同期OFF、既存の失敗/訂正/Pending/q規則を固定した。

|初期状態|確認結果|
|---|---|
|実施済み/成功/失敗|0 / 0 / 0|
|総試行/総リトライ|0 / 0|
|Pending/復元確認待ち|なし / なし|
|次回|001「簡単実践ロボットシミュレーション」|
|開始記録|なし。trials/raw_captures/experiment_start.json未作成|
|旧データ混入|なし。新規独立保存先|

評価規則は既存`FORMAL_EVALUATION_RULES.md`をそのまま固定。20冊×5回の全100タスク、最大4試行、確定失敗の任意再実施なし、証拠付き訂正、既存Pending規則を維持。保存画像で後解析する項目の追加入力はない。

旧D固定条件との差は専用条件、source SHAとenvironment項目。environment差は追加の回帰fixture内から収集された`BOOK_AUTO_Y_CORRECTION: null`という未設定キーであり、今回環境変数を設定したものではない。共有YAMLのコメント等・HandBook_Retrieval_ver2の変更は作業開始前から存在した差で、今回編集していない。master・モデルは現在の旧D固定条件と一致。

## 5. ホスト・CUDA・保全

22:20 JSTの実験用`.pro_hand_book_fixed/bin/python`で、PyTorch **2.11.0+cu130**、CUDA runtime **13.0**、`cuda.is_available=True`、`cuda.init()`成功。**4 MiBのCUDA float32テンソル割当、GPU上での乗算/総和、synchronize成功**。得られた総和2,097,152を検証した。既存SAM3に推論要求を送っていない。[host_state.json](host_state.json)

同時点のGPUはRTX 5070 Ti Laptop、nvidia-smi報告の空き**4,384 MiB**。この値は将来の全推論ピークを保証しない。nvidia-smi表示のみでCUDA利用可と判断していない。今回の小規模演算ではCUDA初期化エラーは再現しなかった。

既存SAM3 PID6040稼働。GET `/health` ready=true、`/model-info` device=cuda、book_spine/book_end load回数各1・strict_load=true。APIが報告するロード先と新条件のモデルパスを照合。SAM3ディスクSHA=`966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d`、認識モデル/辞書30ファイルを検証済み。APIはメモリ内モデルのSHAを返さないため、その独立検証はしていない。

ディスク空き約**151.0 GiB**（162,186,002,432 bytes、検証時点）。新保存先への書込み/fsyncを確認。実験worker/OCR worker残存なしをホストで確認。22:27 JSTの最終確認でも実験/OCR/通常出庫workerなし、全21ロック保持なし（`final_process_locks.json`）。SAM3を停止・再起動していない。

既存実験・バックアップ・過去analysis・共有ソース等**293,257ファイル**についてサイズ/mtime一致、うちテキスト・コード・JSON/CSV等**88,490ファイルはSHA-256も一致**。追加・欠落・変更はいずれも0。画像等の全バイナリを再ハッシュした検査ではない。今回変更する専用コードと新保存先/本analysisは比較対象から分離。[preservation_after_summary.json](preservation_after_summary.json)

旧正式12/16は15件・復元確認待ち015、旧restartは4件・復元確認待ち004のまま。D pilotは3件、現存記録では復元確認待ちなし。今回それらのPending/復元/成否を変更していない。新保存先の作成を物理復元の確認代わりにしていない。

## 6. 開始可否とコマンド

**オフライン準備・条件検査・CUDA検査を妨げる未解決エラーはない。** 開口A案以外の通常出庫との差（特に90/75 mm、補正2回/1回と上限20/10 mm、把持後3秒保持/同期OFF）は意図的に維持した。通常出庫での機構改善後の成功を、これらの異なる条件での成功保証にはしない。

開始前の実機の停止・退避・書籍配架・ストッパー状態は操作者が確認する。今回は実機確認も正式実験開始も行っていない。

[コピーして実行できる全操作コマンド](COMMANDS.md)：環境有効化、進捗、開始、q、翌日/中断後再開、結果確認。`--prepare`を再実行したり旧保存先を初期化する必要はない。

解析再現スクリプト：`verify_A.py`（モック計算のみ）、`verify_prepared.py`（条件/保存状態の検査と新保存先への証跡コピー）、`audit_preservation.py`（保全比較）、`host_check.py`（GPU実割当を含むホスト検査）。古いanalysisは実行先にしていない。
