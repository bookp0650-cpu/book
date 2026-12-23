# コンテナ内部認識の実測Depth化と検証結果

実施日: 2026-12-05。対象: `/home/book/pro_book_SAM3/pro_hand_book_python`。

## 結果

`Strage_integration_SAM3.py:recognize_container_book()`だけが新しい `depth_processing_mode="measured_only"` を指定するように変更した。共通APIの既定値は `legacy` のままである。コンテナではSpatial Filter・Hole Filling・Disparity Transform・新規平滑化・欠損補完を使用せず、アライメント後の正常な実測Depthだけを使う。

固定姿勢での独立したカメラ起動10回はすべて認識成功。起動直後の対象書籍内有効率は2.31～3.51%で、10回とも採用せず、品質を満たす後続フレームを使用した。採用フレームの対象書籍内有効率98.26～98.90%、非ゼロ異常率0%、点群27,039～27,269点、RANSACインライア率99.680～99.904%。PCA入力のZは0.321～0.341 mで、65535相当の異常点は0点だった。

**異常値の後段への混入とHole Fillingによる伝播は、今回の保存データおよび固定場面の実機検証では防止できた。センサ起動直後の欠損・65535自体を直したわけではなく、除去と品質不良フレームの棄却で対処している。**

保存データを含むテスト60件が通過。安定データ36例で前回条件Cの点群・位置・姿勢・幅と整合し、通常出庫の保存データ3例でも旧関数との一致を確認した。統合プログラムやアクチュエータは実行していない。

## 参照した先行結果

- [Depth異常調査](../storage_integration_depth_diagnostics_20261205/REPORT.md): 起動直後の不安定性、65535と最遠Hole Fillingによる伝播、可視化と実値の区別。
- [後処理比較](../book_spine_depth_filter_comparison_20261205/REPORT.md): 条件Cの十分な実測点数、不要な補完の回避、0.1～2.0 mの暫定範囲と品質基準。

先行データの `normal_retrieval/repeat_async` は「通常出庫設定で撮影したコンテナ場面」であり、書架の実データとは区別した。通常出庫の回帰には別途 `already_filtered_control` の履歴3場面を使用した。先行レポート・保存画像・配列は変更していない。

## 変更ファイルと関数

行番号は今回完了時点。詳細差分は [task_changes.patch](evidence/task_changes.patch)。Git HEADとの差分ではなく、依頼開始時の作業ツリーを基準にした差分である。

| ファイル | 関数・行 | 変更 |
|---|---|---|
| `Strage_integration_SAM3.py` | `recognize_container_book`, 638、指定箇所653 | `measured_only` の明示指定だけ。把持高さ0.1 mを維持 |
| `detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py` | `run_capture_and_pca_sam3_refined_sam2_width`, 192 | legacy既定を維持し、measured専用のカメラセッションに分岐 |
| 同上 | `run_capture_and_pca_offline_sam3_refined_sam2_width`, 52 | 検証セッション必須、幅入力の再確認、最終品質通過時だけ成功確定 |
| `detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py` | `run_capture_and_pca_offline_sam3_refined_median_depth`, 548 | 異常値除去、既存マスク認識後の対象内・時間品質判定、採用Depthへの切替 |
| 同上 | `_depth_and_pca`, 316 | 中央値前・点群直前の有効性確認、RANSAC支持率・把持点近傍支持の確認、段階データ保存 |
| 新規 `detection/pro_handbook/sam_py_demo/modules/measured_depth.py` | `DepthQualityConfig`, 21; `clean_depth`, 55; `spatial_quality`, 69; `rgb_correspondence`, 101; `temporal_quality`, 136; `MeasuredDepthSession`, 200 | 独立した数値品質判定とカメラ単体の有界取得・終了処理 |

OCRによる同定、SAM3要求、マスク精製、RANSACの8 mm/3点/1200回、PCA、把持点選択、幅計算、把持高さ、動作シーケンスには数式・パラメータ変更を加えていない。品質不良時の例外と保存処理だけを追加した。

## 処理フロー

旧コンテナ経路:

`1280×720 RGB-D / 6 FPS → 固定フレーム破棄 → RGBへalign → disparity → spatial → depthへ逆変換 → 最遠hole filling → OCR/SAM3/精製 → 中央値±30 raw → 点群 → RANSAC → PCA → 既存把持点・幅`

新コンテナ経路:

`同じ解像度/FPSで起動 → RGB-D時刻・実露光が安定した認識参照フレーム → align後Depthの異常値除去 → 既存OCR/SAM3/精製 → 後続RGBと参照RGBの対応確認 → 対象マスク内空間品質 → 1秒以上の異なるDepthフレームの時間品質 → 採用した実測Depth → 既存中央値±30 raw → 有効性再確認 → 既存点群/RANSAC/PCA/把持点/幅 → 最終品質確認 → 成功結果`

露光・同期の参照取得だけでは対象Depth合格としない。対象の精製マスクが確定した後、再度品質判定する。マスクを追跡・変形する処理は導入せず、対応が崩れたら認識失敗とする。画面全体の欠損率は採否に使わない。

## 暫定しきい値と今回の実測

| 判定 | 採用値 | 根拠・今回の結果 |
|---|---|---|
| 距離 | 0.1～2.0 m、端点含む | ユーザー指定の先行解析範囲。実Depth Scaleを毎セッション取得 |
| 無効値 | 0、65535、非有限値、上記範囲外 | 元配列を保持し、有効性マスクとゼロ化配列を分離 |
| 書籍内有効実測率 | ≥60% | 先行暫定値。採用98.26～98.90%、起動直後2.31～3.51% |
| 書籍内非ゼロ異常率 | ≤1% | 先行暫定値。採用0%。ゼロ欠損と分離して数える |
| 中央値選別点数 / RANSAC支持 | ≥500点 / ≥80%、インライアも≥500点 | 実測27,039～27,269点 / ≥99.680% |
| 長手方向 | 2DマスクPCAで10分割、8区間以上が実測支持≥20%、両端区間も≥20% | 点数だけ多く末端欠損のある画像を棄却。今回10区間を支持。分割は品質判定のみで幾何計算を変更しない |
| 把持点近傍 | 半径8 px内に実測インライア≥20点 | 今回105～107点。0.326 m付近では約2.9 mm半径。暫定的な局所支持基準 |
| 幅 | 有限値、2～150 mm | 既存幅処理の妥当範囲を最終成功の条件にも使用。今回16.571～16.589 mm |
| 時間窓 | ≥1秒、≥3異なるフレーム、最大間隔0.5秒 | 今回は全10回で7フレーム、1.0007～1.0062秒 |
| 対象内中央値変動 | ≤3 mm | 今回採用窓は0 mm（Depth量子化のある中央値） |
| 共通有効画素の差 | 全フレーム対の絶対差中央値≤3 mm、共通画素≥500 | 今回最大0 mm。各画素が不変という意味ではない |
| 有効率変動 | ≤5 percentage points | 今回最大0.879 percentage points |
| 実露光変動 | `(max-min)/min ≤5%` | 今回最大3.801%。actual_exposureメタデータを使う |
| フレーム整合 | Depth番号・時刻が単調増加、同一時刻ドメイン | 重複・古いフレームを採用しない |
| RGB-Depth時刻差 | ≤40 ms | 6 FPSの1周期166.7 msより十分小さい暫定値。実測0.380～0.383 ms |
| RGB対応 | 対象周辺のECC affine相関≥0.97、四隅最大変位≤0.75 px、テクスチャ不足も棄却 | 実測相関≥0.999279、最大変位≤0.148 px。5 px移動のモックを棄却。無変形の古いマスクを使える範囲を厳しく制限 |
| タイムアウト | 参照取得20秒、マスク確定後の品質取得20秒 | 各取得段階に上限。OCR/SAMの実行時間はこの20秒に含めない |

しきい値を本番最適値と断定しない。今回の固定場面では良好フレームを通し、欠損の多い起動フレームを棄却できた。鏡面・透明カバー、別距離、暗い書籍、動いている対象の受入性能は未評価。RGB対応は画像による検査であり物理的な完全同一性の保証ではない。

## カメラ起動試験

独立スクリプト [live_camera_validation.py](scripts/live_camera_validation.py) から認識APIだけを呼び出した。対象書名は「コンピューターがネットと出会ったら」、通常のOCR/SAM3/精製を毎試行実行、`BOOK_OCR_ANGLES=0`、把持高さ0.1 m。統合エントリポイントをimportしていない。

- D435I / serial `420122071084` / firmware `5.13.0.55`。
- RGB BGR8、Depth Z16、各1280×720、6 FPS、Depth Scale `0.0010000000474974513 m/raw`。
- 自動露光、Laser Power、Gainなどは変更せず。開始前・終了後の全sensor option値は一致（[camera_settings_comparison.json](evidence/camera_settings_comparison.json) は空配列）。
- 10回は同じプロセス内でpipelineを毎回新規作成・停止。間に0.5秒休止し、リセットは挟んでいない。OCRモデルは初回ロード後に同プロセスの専用workerで再利用。
- 詳細: [camera_startup_results.csv](camera_startup_results.csv)、[quality_history.csv](quality_history.csv)、[live_summary.json](evidence/live_summary.json)、`captures/startup_10/trial_01`～`trial_10`。

| 時間（秒） | 最小 | 中央値 | 最大 | 定義 |
|---|---:|---:|---:|---|
| 最初のRGB-D | 1.171 | 1.174 | 1.509 | pipeline.start完了から |
| 露光・同期の参照準備 | 4.824 | 4.994 | 5.162 | pipeline.start完了から。対象Depthの合格ではない |
| 対象Depth採用 | 6.665 | 6.833 | 10.503 | pipeline.start完了から。OCR/SAM待ちを含む |
| 幾何品質まで完了 | 7.430 | 7.605 | 11.259 | pipeline.start完了から |
| API全体 | 7.889 | 7.898 | 11.710 | pipeline初期化・停止等を含む呼出し全体 |

最初の試行が長い主因は専用OCR workerの初回モデルロード（約1.89秒）を含む認識待ち。対象マスク確定後に観測したホスト時間は0.845～1.002秒だが、センサ時刻の採用窓は全回1秒以上である。取得キューに既に存在するフレームを受け取るため、この2つの時間は一致しない。

10回の推定範囲は、X −63.769～−63.574 mm、Y −21.448～−21.090 mm、Z 326～327 mm、roll −92.385～−92.344°、幅16.571～16.589 mm。最大最小差はZ 1.000 mm、roll 0.0417°、幅0.0179 mm。**GTがないため再現性の結果であり、実寸・実姿勢に対する誤差ではない。** 各回でマスクを再認識したため、この変動には認識マスクとDepthの両方の変動を含む。

![起動時間・品質・幾何の変動](figures/startup_stability.png)

### 試験前のカメラ無配信と回復

初回pilotは1秒の単発待機で失敗した。この実装上の短い待機を修正し、1秒ごとのpollを全体20秒の上限まで継続する形にした（対応テストあり）。その後のpilot2と、認識を含まない最小6 FPS/30 FPSプローブでもフレームが届かなかった。20秒のpilot2は成功結果を返さず終了した。

他プロセスによるカメラ所有がないことを確認し、**RealSenseだけを1回hardware_reset**した。advanced設定を前後比較して一致を確認し、その後6 FPSで配信が回復した。ロボットやROSは停止・再起動していない。無配信の根本原因は確定していない。30 FPSでも改善しなかったため、今回は撮影FPS変更の優位性を評価できておらず、6 FPS既定を維持した。

回復後pilot3が成功し、その後上記10回を実施。10/10という値には、回復前のpilot/pilot2失敗は含めていない。記録は `captures/pilot*`、`evidence/camera_probe*.json`、`camera_reset_record.json`。**自動hardware_resetは本番コードに実装していない。**

## 修正前後の同一フレーム比較

新しいtrial_01の保存済みaligned Depthに旧SDKフィルタをsoftware_deviceで再生し、新実測処理と比較した。実カメラを再撮影した比較ではない。新規画像は全パネル共通Turbo、0.1～1.0 m、黒=ゼロ、紫=非有限・65535・範囲外。この表示範囲と採用距離0.1～2.0 mは別である。

![同一フレームの旧処理と新処理](figures/depth_before_after.png)

起動直後フレームの65535は、alignedで1,545画素、旧Spatial+Hole Filling後で666,257画素、新処理後で0画素。対象書籍内は旧処理後97.46%が異常値となった。新処理は欠損を埋めず、実測有効率2.54%のままなので品質不良として棄却する。安定フレームは実測の欠損を維持しつつ十分な支持点を得ている。

数値・元配列: [same_frame_depth_comparison.csv](same_frame_depth_comparison.csv)、`captures/same_frame_comparison/{startup,accepted}.npz`。0を平均に含める処理や補完値の連鎖はない。

## 回帰・失敗経路・既存経路

`python analysis/storage_container_depth_fix_20261205/scripts/run_tests.py` で60件成功（5.88秒）。[unit_tests.json](evidence/unit_tests.json)、[単一スレッド実行ログ](evidence/unit_tests_single_thread.log)。

- 実Depth Scale=.002のケースを含め0/65535/NaN/Inf/距離範囲外を除去し、元配列を保持。
- 保存済み安定フレーム2系列×t5/t10×9書籍=36例で、実際の修正関数を実行。点群入力配列、RANSAC点数、把持点、roll、既存マスクPCA幅が先行条件Cと一致（roll許容2e-5°、位置/幅許容1e-9）。
- 保存済みt0/t1の欠損例を棄却。65.535 m点群なし。
- 重複フレーム、時刻逆転、ドメイン相違、同期不良、実露光欠落・変動、Depth変動、長い欠落、短い窓、書籍末端欠損、RGB移動、テクスチャ不足を検査。
- 新APIをlegacy既定で呼ぶモックで従来captureと従来offlineへそのまま渡ることを確認。
- セッション失敗時、部分的な把持候補を成功結果として残さず、JSONは `success:false`、有効な `point_3d` を含まない形に置き換え、自分のpipelineを停止。
- 統合コードをimportせず、ASTで `recognize_container_book` と2か所のcatchブロックだけを抽出。認識API、logger、失敗handler等をモック化し、既存3回試行後の `ContainerRecognitionError` と上位での失敗処理選択、後続成功処理へ進まないことを確認。

最初の60件実行では5件がRANSACの点数完全一致で失敗した。先行解析と同じ `OMP_NUM_THREADS=1`、乱数seed=41で実行すると全件一致した。テストランナーにこの再現条件を明記した。本番のRANSAC乱数・スレッド条件は変更していない。最初の失敗ログも `evidence/unit_tests.log` に保持している。

実機タイムアウトは上限0.05秒の独立試験で確認し、0.114秒で `DepthQualityError`、`success:false`、把持点なしとなった（`captures/forced_timeout`）。回復前のpilot2では通常20秒上限も確認できた。終了時の全video deviceはfuser所有者なし。

**既存上位失敗handlerはinit/homeへの復帰を含む。そこは変更せず、今回の試験ではhandler自体をモックに置換した。将来統合コードを起動した際に「失敗時にも一切動かない」設計へ変更したという意味ではない。今回その復帰動作は実行していない。**

呼出し全18か所を調査し、明示 `measured_only` は対象コンテナ呼出し1か所とその内部転送だけ。通常出庫・旧入庫ファイル・persistent camera・オフライン・論文用100回worker等はlegacy既定のまま（[callsite_audit.json](evidence/callsite_audit.json)）。

通常出庫の履歴3場面では開始時バックアップから旧 `_depth_and_pca` のみをAST抽出し、変更後legacyと同じ配列を入力。Depth配列、PLYバイト、位置・roll・既存幅出力が全件一致（[legacy_regression.json](evidence/legacy_regression.json)）。この3例は既にフィルタ済みの履歴入力であり、通常出庫の新規カメラ撮影を行った証明ではない。

書架側は `storage.storage_cycle.store_held_book` → `Storage_SAM3` / persistent cameraの別経路で、対象のwidth wrapperを呼ばない。開始時の追跡対象9,391ファイルのSHA-256を比較し、変更は上表の既存3ファイルだけだった。書架処理、カメラヘルパー、OCR、SAM、精製、幾何ヘルパー、動作・設定ファイルは同一（[tracked_change_audit.json](evidence/tracked_change_audit.json)）。書架側の認識再実行・収納実行はしていないため、影響確認はこの経路・ソース不変性と共通legacy回帰の範囲である。

## 保存構成と再現方法

各成功trialに以下を保存する。`measured_depth_startup/`、`measured_depth_reference/`、`measured_depth_accepted/`、`measured_depth_window/frame_XX/` はそれぞれ別の実フレームである。

| 保存物 | 意味 |
|---|---|
| 各フレームの `rgb.png` | 対応RGB |
| `01_sensor_depth.npy` | native座標のセンサ未加工Depth |
| `02_aligned_depth.npy` | RGB座標へalignした直後のDepth |
| `03_validated_depth.npy` | 異常値除去後。補完なし |
| `04_depth_validity.npy/.png` | 正常な実測値のマスク |
| `frame_metadata.json` | actual exposure、RGB/Depth番号・時刻・domain、実Depth Scale、aligned/native内部パラメータ |
| trial直下 `05_target_book_spine_mask.png` | 既存精製済み対象マスク |
| `06_median_selected_depth.npy` / `07_pointcloud_input_depth.npy` | 中央値±30 raw後 / 実際の点群入力（今回は同じ配列） |
| `08_pca_input_points_m.npy` / `pointcloud_sent_to_pca.ply` | RANSAC後、実際のPCA入力 |
| `measured_depth_config.json` | 実行時の全品質しきい値 |
| `depth_quality_result.json` | 履歴、最終採否、タイミング |
| `measured_geometry_quality.json` | RANSAC、把持近傍支持 |
| `camera_params.json` / `realsense_capture_metadata.json` | 実パラメータ、機種、フィルタなし、stream設定 |
| 従来の認識JSON・画像 | 後段互換を維持 |

従来名 `after_init_depth.npy`、`after_init_depth_raw.npy`、`depth_raw_visualization.png` は互換のため残す。measured経路では検証後Depthを指すため、センサの生Depthを調べる際は必ず `01_sensor_depth.npy` を使用する。認識参照RGBと最終採用RGBは区別して残し、従来オーバーレイの一部は参照RGBに対する描画のままである。

再現用スクリプトは `scripts/`、数値・モックテストは `tests/`。`live_camera_validation.py` はカメラ専用だが、再実行は現場の固定姿勢・カメラ占有状態が保たれている場合に限る。既存結果を上書きしないよう新しい `--prefix` を指定する。`summarize_results.py` は保存データ解析のみだが、SDK software_deviceのudev初期化にホストアクセスが必要な環境がある。

## 安全・残課題

import依存33モジュールのトップレベル処理を確認した記録を [import_audit.json](evidence/import_audit.json) に保存。既存統合コード、robot、hand、ROS制御ノードは起動していない。専用OCR workerの終了時SIGTERMログは今回作成したworker自身の終了であり、既存ROSやSAM serviceの停止ではない。

最終確認で既存SAM PID5848、IAI関連PID741595/741596は開始時刻も変わらず存続。全video deviceは解放済み（[final_process_state.json](evidence/final_process_state.json)）。サーボ・アクチュエータ指令は送っていない。

残る未検証事項は、無配信になったカメラの根本原因、他の照明・書籍・距離での品質しきい値、RGB対応検査の誤棄却率、GTに対する精度、長期連続運用、動作を伴う統合時の検証である。20秒の上限はカメラ取得各段階であり、外部OCR/SAM全体の停止まで保証するwatchdogではない。今回の結果をもってロボット動作を含む統合試験合格とはしない。
