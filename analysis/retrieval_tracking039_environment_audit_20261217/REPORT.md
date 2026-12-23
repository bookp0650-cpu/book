# 正式75 mm出庫039・LOSTと隔離環境の比較調査

調査日: 2026-12-17 JST。対象は `captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452/`。本ディレクトリへの解析成果物作成だけを行った。既存コード・設定・固定条件・実験結果・Pendingを変更せず、実機接続、カメラ起動、サービス照会/操作、シグナル、ロック取得/解除、Y/N入力を行っていない。

## 結論と6項目への回答

**直接原因は既報どおり終端LOSTによる位置誤差計測拒否。追跡アルゴリズムが隔離導入で変わった証拠はない。LOSTに至った根本原因は保存データだけでは特定できない。**

前回報告の「開始画像が非常に暗い」は事実だが、追加比較により **001～038の43試行中42試行も開始平均輝度30未満** と分かった。暗い開始画像そのものを039固有のカメラ故障や隔離の副作用とは扱えない。039の開始→最初の保存中間画像の輝度増加は過去43試行より大きいが、これも露出の実測値ではない。

|質問|回答|
|---|---|
|① 038以前と039で実行条件に実質的変更があったか|追跡/認識/動作の固定ソース183件、開始時保存ソース199件は隔離側で一致。通常環境との安全なオフライン比較でも追跡コード・Python・cv2/NumPy・探索パスに差を検出しなかった。一方、起動方法はmount namespaceとbytecodeキャッシュ扱いが変わり、固定対象外 `storage/config.py` の入庫用定数変更も見つかった。後者の出庫使用値は不変。全依存ライブラリ・全環境変数・カメラの実設定を038時と完全一致と証明できる記録はない。|
|② 提案手法に起因する失敗か|評価上は提案システムの特徴点追跡失敗である。ただし、アルゴリズム自体、撮像過渡状態、フレーム間隔、動き等のどれが根本原因かは分離できない。「手法自体の限界が単独原因」と断定しない。|
|③ 実験環境の不具合の可能性|露出・照明・USB/フレーム遅延・CPU競合等は未排除。ただし、隔離によるimport違い・モデル変更・カメラ設定コード変更の証拠はない。独立した装置故障が立証されたわけでもない。|
|④ 039の扱い|固定評価規則の「終端的な特徴点追跡失敗」に該当。操作者がNで確定する対象。外部中断への付け替え、試行削除、無効化、039の再実施はしない。本調査では確定操作をしていない。|
|⑤ 現状のまま040以降を継続してよいか|本調査だけを根拠に無条件の継続可とはしない。現在039はPendingで、まず既存の判定/停止・復元確認手順が必要。原因診断を優先するなら正式系列は一旦保留し、別系列で通常/隔離の撮像過渡・連続追跡を確認することを推奨。これは隔離の不具合が見つかったという意味ではない。新規診断や撮像/追跡変更を本系列に無断で入れない。|
|⑥ 必要な修正案|今回の証拠では追跡ソース復旧や閾値変更を正当化できない。先に別系列でフレーム時刻・露出/gain・FB/RANSAC棄却理由を記録する。露出収束不足が確認された場合は、追跡初期化前に収束を確認する方法を検証する。実装/条件変更は別途判断する。|

## 1. 証拠の範囲とソース比較

略記: `CODE` = `captures/thesis/manip_100test/script/formal75/`、`RUN` = 対象実験、`RUNTIME` = RUN名末尾に `_runtime` を付けたディレクトリ。すべてプロジェクトルート `/home/book/pro_book_SAM3/pro_hand_book_python/` からの相対パス。

開始時保存版は `captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_snapshot/`。この実験への採用は固定manifestのSHAと照合した。038ごとのメモリ内ソース/`sys.modules`ダンプはないため、「038の実行時メモリを完全復元」とは表現しない。開始時の固定検査、保存ソース、前回復旧前の保全リスト、現在のファイルから復元可能な範囲で比較した。

|比較対象|結果|
|---|---|
|固定manifest対象183ファイル|隔離側183/183一致。追跡、専用worker、専用認識、OCR、アーム/ハンド、YAML、master、評価規則を含む|
|開始時保存199ファイル|隔離側199/199一致。通常出庫プログラム等の追加保存分も一致|
|ホスト共通ソース|固定183件のうち `Storage_SAM3_image_merge.py` だけが変更された版。隔離では開始時版を同じ絶対パスにread-only mount|
|固定対象外の依存|ASTで139ローカルPython依存候補を追跡（関数内/条件分岐内importも含む上限集合）。うち61件が固定対象外。前回A準備時の全体保全リストと比べ60件一致、1件の変更は下記 `storage/config.py`|
|固定集合の追加・削除|今回比較した183件に欠損なし。保存199件にも欠損なし。現在の依存候補61件は過去保全リストに存在。リポジトリ全体の完全な実行履歴を保証する検査ではない|
|SAM3/OCRモデル等|manifestのモデル関連30ファイルすべて現在のディスクSHA一致。サービスのメモリ内重みを直接検査したものではない|
|master/計画/固定manifest|SHA一致。旧001～038の試行/画像等と主要固定・結果ファイル9,201件は、039再開前の保全SHAとすべて一致|

詳細は [source_inventory.csv](source_inventory.csv)、[static_import_edges.csv](static_import_edges.csv)、[source_audit_summary.json](source_audit_summary.json)、[preservation_and_models.json](preservation_and_models.json)。`static_dependency` は実行済みの証明ではない。終了済み実機workerに対するimport履歴の後付け復元はできない。

`CODE/experiment_tracking.py` の開始時/現在SHAは共通:

`bd005be25e58afa1178331907751729bf5372a5831114d772cc0fd11b23e9431`

重点対象の検出、LK、FB、RANSAC、背景補助、マスクwarp、LOST条件、補充、開始/停止はこの1ファイル内にあり、差分はゼロ。通常出庫の `xarm7/control/tracking.py` ではなく、workerの96行目が専用 `experiment_tracking.ReachingBookTracker` をimportする。

### 固定対象外で新たに確認した変更

絶対パス: `/home/book/pro_book_SAM3/pro_hand_book_python/storage/config.py`

- mtime/ctime: 2026-12-17 12:14:30.023013 JST。
- 過去保全SHA: `ccad369dfa272c4beb1442c2cbdda84af8741d4b7ef8ebf3bf86ceb34b4c4dc0`
- 現在SHA: `bbe90909d262f38b88f9f17b336dc4dfff25b87377b5c63c7770c51bc9cbe552`
- 差分は35行付近 `STORAGE_SPACE_UPPER_REACH_RATIO = 0.90` → `0.8` の1行のみ。
- 過去SHAと完全一致する旧実体を12月9日の保存ソースから確認し、[実差分](diff_storage__config.py.txt)を保存した。単にGit HEADとの差分を「038との差分」としていない。
- 専用worker56行目は `STORAGE_CAPTURE_Z_OFFSET_MM` をimportし、1645行目で撮影姿勢へ適用。この値は旧/現在とも **-80.0 mm**。変更されたratioの利用先は `storage/analysis.py` と `storage/enod.py` の入庫処理であり、今回の出庫追跡へ適用する呼出し経路はない。
- カメラ露出やLK設定の変更ではない。固定対象外依存の変更を見落とさないために報告するが、LOSTの原因とする根拠はない。

`Storage_SAM3_image_merge.py` はホスト `ac573f8d…`、隔離 `fbde8836…`。今回の静的依存閉包には含まれず、出庫カメラや追跡の呼出し先でもない。変更内容は保存画像に対する入庫認識/輝度補正であり、カメラ露出レジスタ設定ではない。ファイル内の画像補正gainとRealSenseのsensor gainを混同しない。共通ファイルは上書きしていない。

## 2. 追跡アルゴリズムと停止条件

行番号は現在と固定版で共通の `CODE/experiment_tracking.py`。

|段階|実装と条件|行付近|
|---|---|---|
|対象マスク|SAM3候補とfinal.pngの赤マーカー、または明示indexから選択。039は選択index 2（0始まり）|137–180|
|初期位置合わせ|ORB 4,000、比率0.72、最低12対応、partial affine RANSAC。scale 0.85–1.15、shift上限200px。大きなmask切れを拒否|93–116|
|初期特徴点|goodFeaturesToTrack、quality 0.006、距離5px、block3。対象最大250、背景850。対象maskを3×3収縮、背景は9×9膨張mask外|64–71, 184–213|
|LK|window25×25、pyramid maxLevel3、30反復/epsilon0.01|215–239|
|FB|順逆両status有効、往復距離 **1.7px未満**、画像内|233–239|
|RANSAC|partial affine、reprojection3.5px、maxIters2000、confidence0.995。対象最低5/背景最低12、scale0.78–1.30、shift最大110px|74–89, 246–253|
|背景補助|対象transform無効で背景有効なら最大4フレームPREDICTED。対象を再検出し補充、次フレーム以降の復帰は可能|258–261, 289–291|
|LOST|対象も背景も有効でない、背景による予測限界、またはwarp後mask面積がmax(50,前面積×0.5)未満|262–275|
|LOST後|step冒頭でreturnする吸収状態。同一tracker内でLOSTから復帰しない|242–244|
|補充|既存点周囲8pxを除いて追加。TRACKING時とPREDICTED時で対象点再検出の扱いが異なる|196–213, 286–291|
|終端測定|LOST/PREDICTEDのfitは無効、位置誤差測定を拒否。worker936付近が挿入前に例外化|674付近、1224–1245|

039は初期ORB対応1,088、対象159点、背景850点で開始。開始時inlier表示0は未更新の初期値であり「検出0点」ではない。最初の保存中間から対象/背景0点・LOST。**最初に失敗した実フレームのFB残存数、RANSAC行列/scale/shift、予測連続数、マスク面積履歴は保存されていないため、上表のどの入口でLOSTになったかまでは確定できない。**

## 3. RealSenseの実装・実績比較

|項目|初期認識|リーチング追跡|038以前→039|
|---|---|---|---|
|実装|experiment_recognition.py:24–130|experiment_tracking.py:1003以降|固定ソース同一|
|ストリーム|1280×720、color BGR8/depth Z16、6fps|同解像度/形式、15fps|同一|
|初期化|新pipeline、colorへalign|認識pipeline停止後、別の新pipeline、colorへalign|同一|
|warmup|10フレーム破棄後に1組取得|4フレーム取得し、最後の1組で初期化|同一。時間や露出収束で判定していない|
|露出/AE/gain/WB|明示set_optionなし|明示set_optionなし|設定コード変更なし。ただしセンサー実設定値は未記録|
|初期取得失敗|例外、finallyでpipeline.stop|startup15秒待ち、各warmup wait3秒。失敗時ERRORにして終了|初期化失敗を新pipelineで繰り返す追加機構なし|
|通常取得|11番目のframesをalign、既存depth filter|wait1秒。RuntimeErrorはcontinue、RGB/Depth欠損もcontinue|一時的timeout/欠損の回数はログに残らない|
|停止時|保存後finallyでstop|リーチング・開口完了後stop要求、新規3組を各wait2秒で取得、最終mask/Depth/位置誤差を保存|同一。追加の補正後RGBとは別|
|停止/再起動|各試行ごとに開閉|finallyでstop。各試行で新tracker。finallyのstop例外はcatch|039は終端3組を取得しcapture_error=null。全API完了を保証するログではない|

44試行の初期撮影metadataはD435I serial **420122071084**、firmware **5.13.0.55**、6fps/10warmupが一致。カメラ内部設定をこのmetadataから推定しない。

入庫側のRealSense persistent sessionはこの追跡経路で使用していない。以前と同一ハッシュのソースである。`Storage_SAM3_image_merge.py` と上記storage定数の差分にもsensor exposure/gain/WB変更はない。別プログラムやViewerが過去にカメラを操作したか、設定が残ったかは実行履歴・option記録がないため未確認。今回はカメラを照会していない。

## 4. 隔離実行環境・依存ライブラリ

`launch.py` は `/` をbindし、旧入庫ソース1ファイルとsam_py_demo直下の空 `__pycache__` をread-only bindする。`/dev`は元のview、ネットワーク/IPC/PIDを分離せず、cwdをROOTにする。親は同じvenvのPythonを`-B`で起動し、`PYTHONDONTWRITEBYTECODE=1`を子へ継承する。

|項目|比較結果/限界|
|---|---|
|Python|準備時記録と039 supervisorは `.pro_hand_book_fixed/bin/python`、現在の実体 `/usr/bin/python3.10`。安全probeのhost/隔離で実体SHA・Python3.10.12一致。038時binary SHAは未保存|
|sys.path|worker9行目ROOT挿入、入口12行目SCRIPT_DIR挿入は同じ。infer_for_storage.py:739がsam_py_demoを挿入、bar_code関連のappend、service clientのowner_repo挿入も同一ソース。probeは入口部分を再構成した安全な比較であり、終了済みworkerの全sys.path取得ではない|
|PYTHONPATH/環境|稼働supervisorとそのbwrap親からホワイトリストを読み取り。ROOT/ROSの探索先、LD_LIBRARY_PATH、venv、ROS設定は両者同じ。子だけbytecode無効追加。前日の全環境変数履歴はなく、固定manifestはBOOK/SAM3等の選択項目のみ|
|import先|安全なprobeで追跡の実import先、cv2/NumPyの実import先と共有ライブラリSHAがhost/隔離一致。RS/xArm/rclpy/Dynamixelはimportしていない。その他139依存は静的解決であり全実importの動的証拠とは区別|
|実機worker|retrieval_100test.py:55、同じsys.executable、同じ絶対workerパス、cwd ROOT、copyしたenv、同じlock FDを継承。隔離により別workerロジックになる変更なし|
|OCR子|experiment_ocr_client.py:166、既存 `OCR/.paadle_ocr/bin/python` と共通 `OCR/paddle_ocr_worker.py`、cwd OCR。別Python環境であり制御側venvと混同しない。039 pid1275153、gpu:0、終了を保存済み。起動/終了方式も同じ|
|スレッド|PythonのBookTrackingスレッド、ROS executor/monitor、OCR子という設計同一。安全probeのcv2デフォルト24threads、OpenCL状態も両環境一致。039稼働中のCPUスケジュール/全thread時系列は未保存|
|キャッシュ|sam_py_demo直下pycを隠すため、そこにあるモジュールの初回importで再コンパイル時間が増える可能性。`-B`は一般にはpyc読取りを禁止しない。専用trackerの場所はこの隠蔽対象外。ここを「完全に何も変わらない」とはしない|
|ファイルI/O|実験保存先・モデル・YAML・masterは同じ絶対パス。コピーした別結果ディレクトリで実行しているわけではない|
|サービス|両launchの保存healthで既存サービス使用、spine/endロード回数各1、同じwarmup/モデルパス。request数は増加しており利用履歴はある。今回サービス照会なし、メモリ内重みのSHA証明ではない|

[environment_host.json](environment_host.json)、[environment_isolated.json](environment_isolated.json) の差分キーは **mount_namespace、storage_sha256だけ**。同じ現在envでの安全probeであり、038と039の撮像タイミングが同じと実証したものではない。実行中supervisorのmountinfoでも意図した2箇所のread-only bindを確認した。

### ライブラリ監査の注意点

固定manifestの `opencv-python=5.0.0.93` はdistribution metadataであり、**実際にimportされるcv2は4.13.0**。現在はopencv-python、headlessの5.0.0.93とcontrib 4.13.0.92のmetadataが併存し、cv2.abi3.soを共有する。現在のhost/隔離では同一の4.13.0と同一binary SHA。binaryのmtimeは2026-10-06で、今回隔離時の更新を示すものではない。しかし当時の実cv2 binary SHA/実versionが保存されていないので、「038も4.13.0だった」を断定しない。

現在の追跡側NumPy2.2.6/Scipy1.15.3/PyYAML6.0.2は固定metadataと一致。pyrealsense2は2.57.7.10387でbinary mtimeは10月6日。ライブラリの現在SHA/metadataはprobe JSONに保存。mtimeが古いことだけを過去同一性の証明にしない。パッケージを入れ替えたり環境を修復したりしていない。

## 5. 全44試行の画像・ログ比較

原画像は `tracking/raw/*_rgb.png` を使用。180°反転・注記済みの表示画像と混ぜず、OpenCV BGR→grayの平均を計算した。画像比較には縮小のみを施し、明るさ補正はしていない。CSVの空欄は未記録である。

|指標|001～038・43試行|039 A1|
|---|---:|---:|
|開始平均輝度 min / median / max|17.736 / 19.674 / 106.447|17.784|
|最初の中間画像平均輝度 min / median / max|94.405 / 105.451 / 111.500|112.253|
|輝度増加 min / median / max|5.053 / 85.335 / 88.659|94.469|
|初期ORB対応数 min / median / max|1,107 / 1,634 / 2,858|1,088|
|初期対象点数 min / median / max|127 / 186 / 250|159|
|最初の画像保存間隔 min / median / max|0.791 / 0.811 / 0.839秒|0.776秒|
|開始raw保存mtime→reaching stage記録|0.0329～0.0400秒|0.0363秒|
|tracking呼出し時間 min / median / max|5.770 / 6.565 / 7.970秒|6.577秒|
|summary区間duration min / median / max|3.980 / 4.254 / 4.546秒|4.187秒|
|rawスナップショットのstatus|301枚すべてTRACKING|開始TRACKING、以降6枚LOST|

画像のmtimeは**書込み時刻**。約0.8秒は保存間隔であって、15fps画像の実フレーム間隔ではない。`started`は初期画像/npz保存後、`_ready.set()`直後に設定される。readyイベントの実時刻と物理アーム運動開始時刻は未保存。stage記録はsafe_motion呼出し前のログであり、実移動開始とは別。したがって「追跡開始から物理アーム移動まで正確に36ms」とは言えない。

全44試行のCSV: [attempt_comparison.csv](attempt_comparison.csv)。全308保存フレームの輝度、Laplacian指標、対象/背景点数、inlier、status、mtime、原画像SHA: [saved_frames.csv](saved_frames.csv)。[全フレーム推移](graphs/all_snapshot_history.png)、[輝度・保存間隔](graphs/all_attempt_brightness_timing.png)、[特徴点比較](graphs/initial_and_first_points.png)、[鮮鋭度の補助指標](graphs/sharpness_proxy.png)。

### 同一書籍036～039

|試行|追跡後のprogram_status|reaching補正roll°|開始→最初の中間輝度|初期→最初の中間対象点|
|---|---|---:|---:|---:|
|036 A1|current_threshold|−2.415|21.128→108.923|162→200|
|036 A2|success|−2.146|20.280→107.710|189→211|
|037 A1|success|−3.140|20.208→105.542|195→225|
|038 A1|current_threshold|−2.983|18.767→100.557|167→196|
|038 A2|success|−3.733|20.176→107.227|183→199|
|039 A1|tracking_failed|−17.980|17.784→112.253|159→0|

ここでのrollは書籍認識から調整したreaching用角度で、TCPの絶対rollではない。CSVには指令TCPの6要素も別保存した。039の書籍は画像上で右傾斜、036～038はほぼ直立であり、配架/視点変化を固定した比較にはなっていない。過去には同程度以上の右傾斜（reaching roll < −15°）が7試行あり、追跡はすべて成功している。角度だけを原因としない。

039の正規化Laplacian分散は開始0.4286、最初の中間0.1189。過去範囲は開始0.2801～0.4849、中間0.1103～0.1653であり、単純指標では039だけの極端なブレとは言えない。Laplacianは文字密度・画角・輝度・noiseにも依存し、露光中の移動量やシャッター時間の実測ではない。失敗した瞬間のフレームがないため、途中の一時的ブレは否定できない。

![同一書籍・原画像比較](images/036_039_1.jpg)

全43過去試行と039の開始/中間/最終比較は `images/all_001_039_1.jpg` ～ `6.jpg`。[同一書籍の輝度・点数推移](graphs/036_039_history.png)。

## 6. 過去系列のLOST/PREDICTED

thesis全体の `tracking_summary.json` 730ファイルを列挙。`saved_images`の元追跡ディレクトリを物理試行キーにし、raw→trialsコピーとバックアップを重複除外した。379試行分。重複群内のsummaryハッシュ不一致は0。単に同じstatusだからまとめたのではない。

|系列|重複除外後|raw状態履歴あり|保存LOST|保存PREDICTED|
|---|---:|---:|---:|---:|
|旧manip_100test・保持済み正式90mm系列|110|110|0|0|
|旧manip_100test・バックアップにのみ残る過去試行|103|101|0|0|
|manip_100test直下の通常出庫アーカイブ（正式とは別条件）|83|0|0|0|
|中止75mm formal_20261216|18|18|0|0|
|formal_A_20261216|2|2|0|0|
|今回formal_A_restart|44|44|1（039）|0|
|pilot_20261215|2|2|0|0|
|pilot_v2|1|1|0|0|
|pilot_v2_restart|7|7|0|0|
|pilot_linear_D|9|9|0|0|

古いバックアップは準備試験/異なる時期の条件を含み、すべて現在の90mm正式条件とは断定しない。通常出庫83件には12月17日19:10までの記録もあるが、同じ75mm専用経路の比較実験ではない。条件別に分離した。ROCの補正なし出庫はこのtrackerの記録を持たず、追跡LOST率の分母には入れない。未実施の準備ディレクトリも除外。

JSON/log/CSVの状態文字列・追跡失敗例外の追加検索39行はすべて039由来で、別試行の同種例外を見つけなかった。[historical_tracking.csv](historical_tracking.csv)、[historical_dedup.csv](historical_dedup.csv)、[historical_counts.json](historical_counts.json)、[検索結果](historical_status_text_hits.txt)。

ただし85試行にはraw状態履歴がなく、他も0.7秒間隔の保存。**短いPREDICTED→TRACKINGは保存の間で生じ得るので「過去に一度もPREDICTEDにならなかった」とは言えない。** 現行と同じLOST吸収状態の実装では同一追跡内のLOST→TRACKING復帰は起こらない。過去各試行で実行した全tracker版のメモリ記録があるわけではない。保存履歴に復帰例は確認されなかった。

## 7. オフライン再実行

開始時版と現在版のASTから純粋な `TrackerConfig/_gray/_corners/_affine/_warp_mask/_DualFlow` だけを取り出し、記録済み開始mask・対象点・背景点と原RGBを使った。RealSense、robot、worker本体はimport/起動していない。cv2はCPU1thread、乱数seed0に限定した解析プロセス。実験プロセスの設定には触れていない。

001 A1、036 A1/A2、037 A1、038 A1/A2、039 A1の7試行×6遷移、旧/現在各42結果を比較し、status、inlier、点数、最終mask SHAまで全一致。

**7試行すべて、保存開始画像→最初の中間画像の直接遷移でLOSTになった。** 039だけの再現ではない。実際には成功した対照6試行も同様に失敗するため、間引きフレーム再実行でライブ失敗原因を特定することはできない。約0.7秒の間にある複数の隣接フレームを通して少しずつ追跡する処理が欠けている。

039の疎フレーム遷移ではFBを通る対象/背景点は0/0だった。ただしこれは**今回の再実行**での値であり、ライブ039の最初の失敗フレームの値ではない。実ライブの棄却理由として流用しない。

[sparse_replay.csv](sparse_replay.csv)、[sparse_replay_summary.json](sparse_replay_summary.json)。同一ソースの確認と同一入力での実装比較には有効だが、完全再現や隔離起動の撮像タイミングの検証ではない。

## 8. 原因候補と確度

|候補|得られた根拠|判断|
|---|---|---|
|追跡ソース変更|固定/保存版と同一SHA、旧/現在の疎フレーム結果一致|原因とする根拠なし。高確度で追跡実装差を否定できる範囲|
|入庫改修の波及|入庫mergeは出庫依存経路外。storage/configの1行差は入庫ratio、出庫Z値不変|今回特定した差分のLOSTへの作用経路なし|
|隔離の影響|同じPython/import/binary/paths。model/認識/開口まで動作。意図したmount差だけ|直接の実装差説は弱い。import初回時間、CPU/撮像同期の間接影響は未計測|
|カメラ設定変更|カメラ設定コード、stream、serial、FW一致。sensor option未保存|コード変更の証拠なし。実AE/exposure/gain/WBの変化は未確認|
|自動露出による輝度変化|039で+94.47、従来も多く+80前後。実AE値なし|撮像過渡と整合する有力な検討対象だが、固有原因・必要十分条件ではない|
|フレーム取得遅延|保存間隔/総追跡時間に増大なし。1秒timeoutを握ってcontinueする既存処理|大きな保存遅延の証拠なし。ただし隣接frame時刻/欠落番号がなく短時間遅延を排除不可|
|被写体/カメラ移動ブレ|039の中間画像鮮鋭度は低めだが過去範囲内。大きい姿勢変更あり|失敗瞬間のブレを特定できない。支持は限定的|
|アルゴリズムの限界|LKの局所対応、FB/RANSAC、予測4frame、LOST非復帰。終端無効なら安全停止|LOSTが発生すると回復しない設計は確定。どの入力/棄却条件が根本要因かは未確定|
|配架/テクスチャ/視点|同一書籍036～038と039で傾き/位置が異なる。ORB数は039で過去最小|複合要因候補。対象点159は十分な数で、少数点だけでは説明不能|
|別プロセスの負荷/カメラ使用|同時刻のCPU/USB/カメラ所有履歴なし。現在はsupervisorのみ|過去の競合を確定も否定もできない。現在の状態を当時へ外挿しない|

## 9. 診断・修正方針（未実施）

優先するのは原因を識別できる観測で、FB/RANSAC閾値緩和やLOST無視ではない。

1. 正式系列とは別の保存先で、同一配架・同一撮影姿勢の通常/隔離起動を交互に比較する。まずカメラだけの診断が可能な構成で、露出収束/フレーム間隔を調べ、その後に承認された安全な動作比較へ進む。今回はいずれも実施しない。
2. pipeline開始直後から、frame番号、sensor timestamp/domain、host monotonicの取得開始/終了、欠落/timeout、実AE/exposure/gain/WBを記録する。デバイスが対応するmetadata/optionのみを取得し、未対応は欠損とする。
3. 各stepの対象/背景点数、LK順逆status別の残存、FB誤差分布、RANSAC inlier・scale・shift・mask面積、PREDICTED連続数とLOST理由を記録する。初期フレームから失敗までの連続RGBを残せれば、今回不足した完全再現入力になる。
4. 診断ログ/画像の同期ディスクI/O自体がフレーム間隔を変えないよう、上限付きメモリバッファと別保存スレッド、欠落数と負荷計測を設計する。フル画像保存やsensor照会を無制限に追跡ループへ追加しない。
5. 露出収束不足が確定した場合は「4frame固定」から明るさ/露出の収束とdeadlineによる開始条件への変更を別系列で検証する。収束後のフレームでmask登録と特徴点初期化を行う。根拠なくsleepを追加したり、環境差を消すために本番ライブラリを更新したりしない。
6. 追跡の再検出/再初期化を検討する場合も別条件として扱い、対象同定・位置誤差の信頼性・停止判定を検証する。本100件の途中で再試行規則を追加しない。
7. 今後の新規実験では実importモジュールのsource/binary SHA、実cv2 version、依存するstorage設定も条件記録へ含める。既存manifestの追記・書換えやチェック無効化はしない。

## 10. 現在状態・再現方法

19:54 JSTのホスト/proc読取りでは、bwrap PID1274993とsupervisor1274994が残り、実機worker1274997とOCR worker1275153は存在しない。supervisorは1threadで実験lock inode41188258のFLOCK WRITEを保持。ロック取得試験はしていない。[process_readonly.json](process_readonly.json)。

保存状態は確定38、成功38、失敗0、総試行44、リトライ5、039 A1 `awaiting_manual`、result=null。以前の43試行から今回1試行追加済みである。039の確定/復元確認をせずに040を開始する提案はしない。調査中の入力も行っていない。

主解析は以下で再現できる。これらは解析専用で、実機workerやサービスを起動しない。既存実験結果を読むだけで、出力はこのanalysisディレクトリへ保存する。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/tracking039_mpl \
  .pro_hand_book_fixed/bin/python -B analysis/retrieval_tracking039_environment_audit_20261217/analyze.py
python3 -B analysis/retrieval_tracking039_environment_audit_20261217/source_audit.py
```

`environment_probe.py` はcv2/NumPy/追跡モジュールだけをimportする補助検査。実機worker全体の代替起動ではない。host/隔離比較結果、プロセス情報は取得時点のスナップショットであり、実験開始/再開コマンドは本報告では提示していない。

最終照合では対象RUNの **9,427ファイル、5,552,349,301 bytes** について解析途中の入力スナップショットと再比較し、SHA/mtimeの変更0、追加0。039は引き続きawaiting_manual、結果null。解析用Python3本の構文解析、44試行/308フレームの件数、旧/現在の再実行一致、報告書内リンクの存在も確認した。[final_verification.json](final_verification.json)。これは実機試験や安全機能の実動作検証ではない。
