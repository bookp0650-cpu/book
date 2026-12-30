# 現行認識処理による100シーンのオフライン再評価

## 論文転記用の計算機環境と主要評価値

| Item | Specification |
| --- | --- |
| CPU | Intel® Core™ Ultra 9 275HX；OS上24物理コア相当／24論理CPU |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU × 1；推論はGPU 0 |
| GPU memory | 12,227 MiB（nvidia-smiの可視総量） |
| RAM | 62.256 GiB（OS可視総量）；DIMM搭載公称容量は未確認 |
| Operating system | Ubuntu 22.04.5 LTS；Linux 6.8.0-149-generic |
| Python | 認識・OCR：3.10.12；SAM3：3.12.13 |
| CUDA | 実CUDA runtime：SAM3 12.8，PaddlePaddle 12.9；Driver 580.196.07，対応上限13.0 |

| 評価項目 | 今回の結果 |
| --- | --- |
| 評価数 | 100 |
| 認識関数完了数 | 100 |
| OCR照合成立数 | 100 |
| 対象GTとの選択整合数（選択生マスクIoU ≥ 0.5） | 100 |
| IoU 平均／中央値 | 0.93948748／0.94273208 |
| IoU 最小／最大／母標準偏差 | 0.80645012／0.97618756／0.02669776 |
| IoU ≥ 0.647 | 100/100（100.0%） |
| 幅 MAE／最大絶対誤差 | 0.828254／2.687028 mm |
| 幅絶対誤差 母標準偏差 | 0.587124 mm |
| 幅 符号付き平均誤差 | -0.580496 mm（推定−実測） |
| 有効幅推定数 | 100 |
| 認識時間 平均／中央値 | 6.060065／6.101445 s |
| 認識時間 最小／最大／母標準偏差 | 5.349018／7.280969／0.285058 s |
| 失敗数 | 0 |

対象書籍の正しい選択は，単一対象GTに対する選択生マスクのIoU ≥ 0.5という明示的な自動整合基準で確認した．独立した人手による書籍IDの全件再注釈は実施していないため，論文ではこの定義を併記する．IoU閾値0.647による成功割合とは別集計である．失敗時のIoUは0，有効幅以外は幅誤差から除き，有効数と全100シーンを分母とする成功割合を併記する設計とした．標準偏差はすべて母標準偏差（ddof=0）である．

今回の平均時間は，保存RGB-Dが親プロセスで利用可能になってから実機と同じ共通認識APIが返るまでの経過時間である．既存関数内の保存・再読込・OCR起動終了を含む．過去・実機と計測区間が異なるため，高速化倍率は算出しない．

## 実施範囲と保全

成果物は `analysis/recognition_offline_current_20261210/` のみに新規作成した．既存モデル・認識処理・実機コード・設定・評価データ・実験結果・TeXを編集していない．カメラ起動・新規撮影・ロボット制御・学習を呼んでいない．実機workerはインポートせず，`experiment_recognition` がそのまま公開する共通オフライン関数を直接呼び出した．追加防護として評価プロセス内の `rs.pipeline` 呼出しを例外化した．

実行前にGPU・プロセス・空き容量を確認した．GPU 0には既存SAM3 PID 10815が存在し，計算用GPUプロセスはこのサービスのみだった．利用率は0%，VRAM使用量7,389/12,227 MiB，ディスク空き約174 GiBだった．他プロセスは停止していない．OCR終了処理の対象は本評価が生成した自分のworkerだけである．初期・終了状態はハードウェア記録と `post_run_host_state.json` を参照する．

0001・0037・0100の3シーンを `pilot/` で確認し，GPU確認・worker終了・`refine_only`・90 mm・幅計算前後のマスク／点群不変性を検証してから，別プロセスの `full/` で0001→0100を各1回評価した．事前確認は100シーンの統計に含めていない．正式評価のworker PIDは100種類で，全件終了を確認した．

保護対象 7233 ファイルの前後SHA-256を照合し，変更 0，欠損 0 だった．対象には全入力，過去評価・実機のJSON／CSV，共通ソース，設定，SAM3／OCR資材を含む．全過去出力の画像・点群まで網羅的に再ハッシュしたという意味ではない．既存Git変更は開始時の状態を保持した．

## 入力データの同一性とDepth

以前の `reevaluation_sam3_latest_20261130_180905/results.csv` のシーン番号・書籍名・実測幅をそのまま使った．各5シーンで1冊，20冊×5シーン＝100シーンである．RGBは `ret/N/NNNN_rgb.png`，Depthは同じ場所の `NNNN_depth_filtered.npy`，GTは `ret/thesis_ret/SegmentationClass/NNNN_rgb.png`，内部パラメータ・depth scaleは `ret/camera_intrinsics.json` を使用した．GTラベルは既存labelmapの `book spine` とし，ラベルの再解釈やIoUを最大化する成分選択をしていない．

以前のmanifestに保存された 303 件の入力SHA-256をすべて照合し，不一致0件だった．対応一覧は `evaluation_manifest.json` に保持した．保存済みOCR・予測マスク・点群・幅推定値は認識入力に使っていない．以前のCSVは書籍名・GT実測幅の対応と事後比較だけに使用した．

保存DepthはZ16，depth scale = 0.0010000000474974513 m/count，1280×720，colorへ整列済みである．`captures/take_photo.py` は disparity→spatial（magnitude 2，alpha 0.5，delta 20）→depth→hole fillingを適用して `_depth_filtered.npy` を保存する実装で，decimationは未適用である．保存メタデータには個々のフィルタ全設定の実行時スナップショットはないため，過去取得時の各パラメータを独立に完全証明するものではない．今回その保存済みfiltered配列をそのまま用い，RealSense平滑化・穴埋めを再適用していない．共通認識関数の対象領域のDepth範囲処理・RANSACは別処理として実行した．

## 認識条件と実機経路

呼出しは `experiment_recognition.run_capture_and_pca_offline_sam3_refined_sam2_width(query, shot_dir, sam_device="gpu", intr=保存値, depth_scale=保存値, target_height_m=0.09)` である．この関数は共通実装の直接エイリアスである．設定・モデルを変更せず，RGB-D取得だけを保存入力に置き換えた．

|項目|現行実機に合わせた処理|
|---|---|
|SAM3|既存HTTPサービスのCUDA推論；book spine；bf16；モデルは後述|
|閾値|score 0.3，processor confidence 0.05，min area 200，NMS IoU 0.5|
|サービス|実験開始前からreadyの同一PIDを100シーンで再利用；各モデルload回数1のまま|
|OCR|ローカル PP-OCRv5_server_det / PP-OCRv5_server_rec；GPU 0；モデル初期化をシーンごとに実行|
|OCR寿命|BOOK_OCR_DEVICE=gpu，RELOAD_EACH_SEQUENCE=1，GPU_SAFE=1；認識後にterminate/wait|
|回転|CW90を基準に0，+30，−30度；角度ごと独立照合の最大スコア|
|並列|OCR subprocessへの要求後，SAM3推論とOCRモデルロード／推論を重ね，OCR完了を待つ|
|対応付け|OCR polygonとSAMマスクのIoU最大，同点は文字領域被覆率；正の交差を要する|
|選択|書籍名との既存類似度；閾値40を超えた候補から既存の最大角度スコアで選択|
|マスク|refine_onlyの保守的連結成分補正；remove_islandsやmedian flattenと区別|
|Depth|legacy；対象マスクの中央値周辺範囲処理（tolerance raw 30）；再平滑化なし|
|RANSAC|法線平面，距離0.008 m，ransac_n=3，反復1200；既存Open3D実装|
|傾き|RANSAC後点群の3D PCA主軸のXY方向からroll|
|幅|2D補正済みマスクPCAの横断slice_minmax_median幅を既存Depth・内部パラメータでmm化；sam2_width_only|
|目標点|書籍の頑健な下端から長手主軸方向90 mmの既存find_target_point_longitudinal|
|返り値|既存APIのroll，カメラ座標3D点，幅；実機のロボット座標変換・到達後追跡補正は認識時間外|

現行wrapperの既定高さは75 mmだが，実機workerの実際の呼出しは90 mmなので明示した．実機保存結果のmode・height・OCR GPUを確認した．共通依存ファイル全体が各実機試行時に保存されているわけではないため，「全依存の歴史的バイナリ一致」を主張しない．実機wrapperとworkerの現在SHAは保存履歴の比較に記録した．

## モデルの出自と一致の限界

現checkpointのSHA-256は `966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d` で，11月30日の評価manifestと一致した．前後ハッシュも一致した．ファイル名のexpE_ck16だけでモデルを同定してはいけない．metadataの `replaced_20261127` は現在モデルを `sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt` と記録している．同じmetadataの旧source_checkpoint・epoch16・output_sha256 `1b43...` は置換前モデルの説明であり，現在のファイルとは一致しない．これを隠してE16として論文へ転記しないこと．

現サービスは `/model-info` でCUDA，strict_load=true，モデルパスを確認した．現在のloaderは期待SHAを検証してからstrict loadする．ただし稼働サービスのAPIはメモリ内SHAを返さず，今回他者の既存サービスを再起動してロードし直していない．実機各試行にもcheckpoint SHAの直接保存がないため，現モデルと実機全試行の同一性をSHAで完全に確定することはできない．保存された閾値・OCR device・mode・目標高さおよび現行ローカルサービスとの整合は確認したが，試行別SHAの不足は未確認項目として残す．モデルや設定を差し替えて補っていない．

## 計測範囲と同期

総時間は親の `time.perf_counter()` で共通API呼出しの直前から返却直後までを1区間で測定した．最初の親RGB・Depth読み込みはタイマー前に済ませ，既存関数の最初の `cv2.imread(after_init_rgb.png)` と `np.load(after_init_depth.npy)` だけに事前読込配列を供給する限定的なメモリ内アダプタを使った．ファイルを読む既存ソースは編集していない．GT読込，IoU・誤差集計，評価CSV保存は区間外である．

区間内にはOCR worker起動，モデル初期化，3角度推論，停止，SAM3通信，マスク圧縮保存・overlay，Depth可視化，点群・debug画像・JSON保存，SAM2互換幅計算でのRGB等の再読込が入る．OCR worker自身のRGB読込も既存実装内なので含まれる．保存を取り除くために既存プログラムを変更していない．総時間は純粋なGPU forward時間ではない．内部関数の処理時間を単純加算していない．

内訳は既存関数境界の薄い計時wrapperと，既存worker／serviceの保存タイミングから取得した．`ocr_start_request_s` は起動から要求送信までの親側時間でモデルreadyまでではない．`ocr_startup_before_model_initialization_s` は子プロセス起動からモデル初期化開始までの差で，Python・import・socket準備等を含む．`ocr_worker_start_to_model_ready_s` は起動＋初期化の包括時間である．`ocr_shutdown_s` はworkerのterminate/waitを含む．`depth_and_geometry_including_saves_s` はDepth・RANSAC・PCA・目標点・保存の包括時間で，内側の個別値と重複する．

SAM3はservice/predictor.pyでCUDA synchronizeを推論前後に実施する．OCRは推論結果をCPU配列／JSONへ実体化して保存し，親は応答受信とworker終了を待ってから返るので，GPU非同期発行だけで総時間を打ち切っていない．角度別predict値は既存predict呼出しのwall時間で，独立したCUDA event計測ではない．モデル初期化・起動・最終保存などを含む総時間を正式な認識時間とした．

既存SAM3は起動時にbook spine・book endをwarmupしており，今回開始時点ですでに47要求を処理していた．この既存サービスのロード全体は23.322445 s（当時のサービス記録）で，今回の総時間から除外した．今回それを新たに測定した値ではない．追加の3シーンpilot後，正式評価を別親プロセスで開始した．各OCR workerには別途warmupを追加せず，最初のpredictの立上りを毎回含めた．正式評価の最初のシーンも除外していない．

| 計測項目 | 平均 s | 中央値 s | 最小 s | 最大 s | 母標準偏差 s | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recognition_total_s | 6.060065 | 6.101445 | 5.349018 | 7.280969 | 0.285058 | 100 |
| ocr_start_request_s | 0.928468 | 0.928822 | 0.886359 | 1.016795 | 0.029795 | 100 |
| sam3_client_including_ipc_and_saves_s | 0.675716 | 0.681051 | 0.582968 | 0.742854 | 0.031905 | 100 |
| ocr_response_timing_s | 0.000032 | 0.000028 | 0.000025 | 0.000098 | 0.000010 | 100 |
| ocr_shutdown_s | 0.134561 | 0.116589 | 0.113690 | 0.169344 | 0.024322 | 100 |
| ocr_wait_including_shutdown_s | 2.826051 | 2.838087 | 2.432346 | 3.100640 | 0.124903 | 100 |
| target_identification_s | 0.863448 | 0.868370 | 0.591404 | 1.869231 | 0.136360 | 100 |
| mask_refinement_s | 0.102593 | 0.101780 | 0.098333 | 0.116890 | 0.003445 | 100 |
| depth_range_including_saves_s | 0.015284 | 0.015165 | 0.013558 | 0.028822 | 0.001508 | 100 |
| depth_pointcloud_s | 0.001823 | 0.001800 | 0.001674 | 0.002310 | 0.000108 | 100 |
| ransac_s | 0.008445 | 0.007885 | 0.004069 | 0.016446 | 0.002739 | 100 |
| pca_axes_s | 0.000632 | 0.000598 | 0.000428 | 0.001986 | 0.000187 | 100 |
| initial_width_estimation_s | 0.006382 | 0.006272 | 0.005776 | 0.012596 | 0.000797 | 100 |
| target_point_s | 0.000485 | 0.000456 | 0.000348 | 0.001250 | 0.000123 | 100 |
| depth_and_geometry_including_saves_s | 0.100226 | 0.099221 | 0.086197 | 0.134279 | 0.007752 | 100 |
| terminal_width_including_saves_s | 0.236218 | 0.235642 | 0.227832 | 0.251614 | 0.004024 | 100 |
| sam3_model_predict_s | 0.299424 | 0.299491 | 0.264060 | 0.330881 | 0.012652 | 100 |
| sam3_server_inference_s | 0.329041 | 0.329631 | 0.291879 | 0.369441 | 0.014831 | 100 |
| ocr_model_initialization_s | 1.631360 | 1.615627 | 1.502962 | 1.796693 | 0.057670 | 100 |
| ocr_worker_start_to_model_ready_s | 2.550384 | 2.546558 | 2.403380 | 2.761769 | 0.072471 | 100 |
| ocr_predict_0_s | 0.741342 | 0.744779 | 0.627459 | 0.834495 | 0.041804 | 100 |
| ocr_predict_plus30_s | 0.358301 | 0.360433 | 0.282903 | 0.404074 | 0.028400 | 100 |
| ocr_predict_minus30_s | 0.377407 | 0.381941 | 0.297969 | 0.433304 | 0.026820 | 100 |
| ocr_startup_before_model_initialization_s | 0.919024 | 0.918644 | 0.872538 | 1.011398 | 0.029820 | 100 |

全シーンの詳細とイベントは `full/NNNN/measurement.json`，角度別詳細は `ocr_runtime_info.json` に保持した．worker終了時にPaddleがSIGTERMをFatalErrorとしてstderr出力する場合があるが，実機と同じ正常応答後のterminate経路であり，認識失敗数とは区別した．失敗はrecognition_results.csvのfailure_stageとerror_reasonに記録する．

保存タイムラインでは，SAM3クライアント処理区間とOCRモデルロードまたは推論区間の重なりを 100/100 シーンで確認した．ここでの重なりは2つのGPUカーネルが同時に走ったことまでを示すものではない．

## 以前の評価との比較と差の調査

| 評価項目 | 以前 | 今回 | 差 | 単位 |
| --- | ---: | ---: | ---: | --- |
| 評価シーン数 | 100.00000000 | 100.00000000 | +0.00000000 | scene |
| 平均IoU | 0.93948748 | 0.93948748 | +0.00000000 |  |
| 最小IoU | 0.80645012 | 0.80645012 | +0.00000000 |  |
| IoU中央値 | 0.94273208 | 0.94273208 | +0.00000000 |  |
| 最大IoU | 0.97618756 | 0.97618756 | +0.00000000 |  |
| IoU母標準偏差 | 0.02669776 | 0.02669776 | +0.00000000 |  |
| IoU閾値0.647以上の割合 | 100.00000000 | 100.00000000 | +0.00000000 | % |
| 書籍幅MAE | 1.21651587 | 0.82825433 | -0.38826154 | mm |
| 書籍幅最大絶対誤差 | 2.89045609 | 2.68702771 | -0.20342838 | mm |
| 幅絶対誤差母標準偏差 | 0.74259301 | 0.58712405 | -0.15546896 | mm |
| 幅符号付き平均誤差 | -1.10807946 | -0.58049599 | +0.52758347 | mm |
| 平均認識処理時間 | 10.99182779 | 6.06006516 | -4.93176264 | s |

以前の元CSVから平均IoU0.93948748，平均認識時間10.99182779 sを再計算した．提示値0.9395・10.992 sはその丸めと一致する．以前はCPU常駐OCRで初期化3158.306775 msを実験前に1回だけ行い，100件の総時間にはその初期化を含めていない．今回のGPU OCRは各シーンで初期化を含める．以前の認識経路は `no_mask_merge_no_side_filter`＋remove_islandsであり，現行 `refine_only`＋SAM2互換幅推定とは異なる．

保存結果だけを比較したところ，SAM3全候補マスクの二値配列一致は 100/100，選択生マスク一致は 100/100，最終マスク一致は 100/100，3角度すべてのOCR文字列列の完全一致は 4/100 だった．過去の生マスクはartifact manifestに従い `selected_mask_before_legacy_postprocess.png` 由来の二値 `selected_mask.png` を使用した．RGB overlayの `before_remove_islands.png` は二値マスクとして使っていない．OCRのCPU/GPU数値差や文字列差を，そのまま対象書籍誤選択やSAMモデル差と解釈しない．今回，全100シーンの最終マスクは画素単位で以前と一致し，IoU差は実質0である．IoU差のシーン別値と変化画素数を `comparison_per_scene.csv` に記録した．

今回は全マスクが同一であり，現行終段の幅置換前の3D幅は以前の推定幅と99/100件で差0.01 mm以内，差の平均絶対値0.000499 mm，最大0.046112 mmだった．幅MAEの変化は主に従来3D点群幅からSAM2互換2Dマスク幅への終段置換に対応する．同一マスクであるため，今回の幅精度差をマスク改善として説明しない．RANSAC等に由来し得る小さい残差は完全には単独分離していない．同じ点群の返り値を保って幅だけ置換する段階の前後差もCSVに記録した．過去と今回の全幅誤差差をOCR GPU化の単独効果として説明しない．未制御の追加再推論や別モデル実験は実施していない．

## 実機10.653秒との比較

実機 `attempts.csv` は111試行，recognition_time_s有効110件で，平均 10.652547153 s だった．これが提示10.653秒に対応する．最終 `results.csv` の100件平均は 10.678211768 s である．分母を混同しないこと．

|条件|実機|今回|
|---|---|---|
|SAM3|既存サービスをセッション再利用，CUDA|既存readyサービスを再利用，CUDA|
|PaddleOCR|GPU，各認識で起動・初期化・終了|同じ設定，100個の別worker|
|撮影|RealSense起動，10 warmup frames，aligned frame取得，保存，pipeline.stopを含む|撮影なし|
|保存|撮影保存＋共通認識内部保存|共通認識内部保存を含む；入力複製と評価専用保存は外|
|開始|workerの認識wrapper呼出し直前|保存RGB-Dを事前読込後，共通オフラインAPI呼出し直前|
|終了|live wrapper返却直後|共通オフラインAPI返却直後|
|並列|OCR要求後にSAM3推論を実行|同一|
|目標高さ|90 mm|90 mm|

実機の保存時刻にはcapture_started_at，rgbd_acquired_at，returned_atがある．`returned_at − rgbd_acquired_at` は画像配列化，撮影ファイル保存，pipeline.stop，認識，complete_capture内の軽微な処理を含むホストwall時刻区間である．撮影関数返却直後の単調時計境界がなく，今回と完全に同じ認識API時間を正確には取り出せない．また保存されたprocessing_secondsはrefine下位関数の途中までで，最終幅置換と最終保存を含まない．したがって正式な「撮影除外実機認識時間」は未確定とした．平均値を単純に差し引いた推定を正式結果にしていない．診断用の各試行区間と有効数は `real_experiment_timing_audit.csv` とsummaryに保持した．

## 計算機環境の比較と未確認事項

今回の仮想環境は以下の3系統である．システム既定Pythonや，認識親環境に偶然入っているPyTorch／PaddleをGPU実行系として採用していない．

|用途|実行環境|主要バージョン|
|---|---|---|
|認識親|.pro_hand_book_fixed/bin/python|Python3.10.12，NumPy2.2.6，Open3D0.19.0，実OpenCV4.13.0|
|SAM3 service|detection/pro_handbook/sam3_runtime/.venv/bin/python|Python3.12.13，SAM3 0.1.0，PyTorch2.10.0+cu128，CUDA runtime12.8，cuDNN9.10.2.21配布版，実OpenCV4.11.0|
|OCR worker|detection/pro_handbook/sam_py_demo/OCR/.paadle_ocr/bin/python|Python3.10.12，PaddlePaddle GPU3.2.2，PaddleOCR3.3.2，PaddleX3.3.12，CUDA runtime12.9，cuDNN9.9.0.52配布版，実OpenCV4.10.0|

複数OpenCV配布物が同じ仮想環境に共存するため，配布物のmetadata値を単一の実import版と混同しない．追加の実import値とlibcudartの `cudaRuntimeGetVersion` 照会を `runtime_library_verification.json` およびsoftware_environment.jsonに保存した．SAM3サービスの実プロセスmapsでも同じvenvのCUDAライブラリを確認した．nvidia-smiの13.0はドライバ対応上限で，SAM3の12.8やPaddleの12.9と別物である．Pythonは旧環境と同じ3.10.12表記でもビルド日が11月30日記録と現在で異なるため，過去環境との完全なバイナリ一致は主張しない．

CPUはOSが24個の異なるcore IDと24論理CPUを報告する．一方lscpuのsocket表示は24で一般的な単一ノートPCの表示と異なるため，元出力を保存し，CPUトポロジー全体のハードウェア独立検証は未実施とした．RAMはMemTotal 66846851072 bytes（62.255981 GiB）である．DMI読み取りはsudo認証が必要で非対話照会に失敗したため，公称64 GBなどを推測で断定しない．

`experiment_environment_comparison.csv` に各実験の根拠と未確認事項を記録した．11月30日評価では今回と同型GPU・同じVRAM容量と各venvは確認できるが，CPU/RAM/hostname/UUIDは当時未保存であり，同一物理PCは未確認である．実機はgpu:0と実行条件の保存値を確認できるが，試行時のGPU製品名・UUID・CPU/RAMの保存がなく，全期間の同一PCを断定できない．IoU閾値実験の計算機型式やライブラリ版も保存ログから未確認である．

SAM3・Mask2Former・SOLOv2の比較用実行ログは，指定プロジェクトの実験記録から特定できなかった．同梱Pythonライブラリ内のモデル名やハッシュ一覧への出現は比較実験の証拠として扱わない．3モデルの同一GPU・batch・入力解像度・CUDA同期・warmup・計測開始終了・前後処理の同一性は未確認とする．学習PCと推論PCの同一性も未確認であり，metadataの存在しない学習パスから現在のPC仕様を遡って割り当てない．

## 再現と成果物

以下は今回実行したコマンドである．`pilot/`・`full/` がすでに存在する場合は上書きを拒否するため，再実行は本ディレクトリ一式を別の新規解析先へ複製してから行う．既存成果物を削除して再実行しないこと．readyなローカルSAM3サービスが必要で，スクリプトは他者のサービスを停止・再起動しない．

```bash
PYTHONPATH="$PWD:$PWD/detection/pro_handbook/sam_py_demo" .pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_current_20261210/evaluate.py --phase pilot
PYTHONPATH="$PWD:$PWD/detection/pro_handbook/sam_py_demo" .pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_current_20261210/evaluate.py --phase full
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_current_20261210/analyze_results.py
```

`collect_environment.py` は読み取り専用のホスト・venv調査と事前ハッシュを保存し，`evaluate.py` が新規認識，`analyze_results.py` が保存出力のみの集計・比較を行う．`collect_runtime_libraries.py` が実import・runtimeライブラリを確認する．新規評価プログラム自身のSHAとコマンドはmanifestの `evaluation_programs` に保存した．

新しい解析先へプログラムだけを複製して再現する場合は，`reproduce.py --output-root analysis/新規の名前` を認識用Pythonで実行できる．元入力・ソース・モデルのハッシュが変わっている場合は開始前に拒否する．

REPORT.md，hardware_info.json，software_environment.json，experiment_environment_comparison.csv，recognition_results.csv，timing_per_scene.csv，timing_summary.csv，comparison_previous.csv，summary.json，paper_metrics.csv，evaluation_manifest.jsonを出力した．追加の差分調査・入力監査・サービス前後・各シーンの新規OCR／マスク／点群／幅・console logも同じディレクトリ以下に保持した．
