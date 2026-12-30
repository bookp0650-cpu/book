# 出庫目標高さと変更履歴の追加調査

調査日：2026-12-10 JST。対象ルート：`/home/book/pro_book_SAM3/pro_hand_book_python`。

**ROC正式100試行の設定値は全件75 mm、現在確定している実機出庫100実験の設定値は全件90 mmだった。両者は同じ長手方向・同じ推定下端を使い、15 mmは基準点の違いによる換算ではない。一方、保存100シーンの認識評価と2026-11-30の再評価は、長手方向75/90 mm方式ではなく、旧来の「カメラY最小値＋100 mm」方式だった。**

75 mmは2026-08-04の明示的な開発依頼に基づく。90 mmの呼び出し側指定は2026-11-16のGitスナップショットで初めて確認できるが、その数値を選んだ理由は確認できなかった。爪形状、棚干渉、成功率、追跡補正の改善を目的とした変更だったとは断定できない。

本調査で行ったのは、保存ファイルの読取り、Git・開発記録の読取り、既存点群での数値計算、新しい報告・CSV・図の作成だけである。カメラ、ROS、xArm、Dynamixel、SAM/OCR、RANSACを起動・再実行していない。既存プログラム、目標高さ設定、実験結果、TeXは変更していない。

## 1. 論文用の整理表

| 評価実験 | 使用プログラム | 設定した目標高さ | 実際に選択された高さ | 設定理由 | 根拠 |
|---|---|---|---|---|---|
| ROC実験100試行 | `Retrieval_integration_ROC.py` → `run_selected_mask_depth_and_pca_roc()` → `_depth_and_pca()` → `find_target_point_longitudinal()` | **長手方向75 mm、100/100件**。呼び出し側は指定を省略し、下流デフォルトを継承 | **72.006169～81.472724 mm**、平均73.235509 mm。通常帯98件、拡張帯2件 | 75 mm自体は8/4の姿勢追従・旧100 mmからの引下げ依頼。**ROCだけ75 mmとした固有の設計理由は不明** | `roc_final_100_heights.csv`、各正式試行の `downstream_result.json/target_longitudinal`、ソース455行付近 |
| 認識手法の評価：保存RGB-D 100シーン | `thesis_ret.py` → `get_book_points_no_mask_merge_no_side_filter.py` → **`find_target_point()`**。正式飛び地除去セットはさらに `export_remove_islands_refined.py` | **カメラY方向100 mm**。長手方向の (h_g=100\) mmとは同義でない | 10/17元評価：Y差97.002085～102.975253 mm、100件。正式飛び地除去後：不変87件は97.002085～102.819498 mm、再計算13件は数値復元不能 | 旧方式の継承は確認。100 mmの機構上の選定理由は不明 | `recognition_original_20261017_heights.csv`、`recognition_formal_remove_islands_100_heights.csv`、正式 `run_info.json`、exporter 236行 |
| 認識手法の再評価：2026-11-30 | 同じ `thesis_ret.py` → `no_mask_merge_no_side_filter` → **`find_target_point()`** | **カメラY方向100 mm、100/100件** | **Y差97.002085～102.918193 mm**、平均98.563865 mm。補助計算の長手方向高さは95.004935～126.999187 mm | 保存済みの実行条件は旧評価経路を使用。現行実機の90 mm経路へ統一した再評価ではない | `recognition_reevaluation_20261130_heights.csv`、`evaluation_manifest.json/evaluator_command`、保存geometryと点群100件の一致 |
| 100冊実機出庫実験 | `manip_100test/script/retrieval_100test.py` / `retrieval_100test_worker.py` → `experiment_recognition.py` → refined + SAM2幅互換経路 | **長手方向90 mm、確定100/100実験**。再認識を含む111呼び出しも90 mm指定 | 最終100件：**87.005884～92.993839 mm**、平均89.419389 mm。全111呼び出し中、目標点あり110件、未決定1件 | `target_height_m=0.09` の明示指定を継承。**90 mmを選んだ具体的理由は不明** | `manip_final_100_heights.csv`、`manip_all_111_attempt_heights.csv`、worker 762行、原版・再開版workerスナップショット |
| 今回のオフライン再評価 | 新規 `analyze_saved_heights.py`。既存ソースからAST抽出した数値関数だけを実行 | **同一点群に75 mm／90 mmをそれぞれ指定** | 保存点群410件で両方の点を選択可能。75 mm時72.000595～81.472724 mm、90 mm時87.000582～92.993839 mm | 本依頼による目標点選択の感度解析 | `offline_same_cloud_75_vs_90.csv`、入力SHA-256、210件の保存目標点完全再現 |

「100冊実験」は**20タイトル×5反復＝100実験**であり、100種類の書籍ではない。今回の「オフライン再評価」は**目標点の数値比較**を指す。調査開始時に `analysis/recognition_offline_current_20261210/` は存在しておらず、今回、新しい認識手法の100シーン推論評価を実施したとは扱わない。

表の「実際に選択された高さ」は保存点群内の推定下端を基準にした値であり、物差し等で測った真の書籍下端からの物理距離ではない。特にROCは人工マスクから推定した下端である。設定高さの一致は、推定下端の正確さまで保証しない。

## 2. 現行ソースの設定と呼び出し

実際の変数名は **`target_height_m`** と **`selected_height_from_bottom_m`**。対象認識経路には `target_height_from_bottom_m` という引数・設定はない。旧方式は **`y_offset_m` / `y_band_half_m`** を使う。機能ごとのデフォルトと実効値を混同しない。

| 場所・呼び出し | 関数のデフォルト | 呼び出し側の指定 | 実効値・意味 |
|---|---|---|---|
| `modules/grip_point.py:6` `find_target_point_longitudinal()` | `target_height_m=0.075` | 呼び出し元による | 長手方向の推定下端から75 mmまたは指定値 |
| `get_book_points_sam3_refined_median_depth.py:316` `_depth_and_pca()`、329行 | `target_height_m=0.075` | 477行でselectorへ伝達 | 入口の値を維持 |
| 同558行付近 `run_capture_and_pca_offline_sam3_refined_median_depth()` | `target_height_m=0.075` | 736行で下流へ伝達 | 同上 |
| `get_book_points_sam3_refined_sam2_width.py:52,194` のoffline/live入口、62/200行 | 両方 `target_height_m=0.075` | 86/243行で下流へ伝達 | **幅互換処理は目標点を再決定しない** |
| `Retrieval_integration_SAM3.py:1586` | 呼ばれるlive入口は75 mm | **高さ引数なし** | **75 mm** |
| `Retrieval_integration_from_capture_roop.py:696`、699行 | 呼ばれるlive入口は75 mm | **`target_height_m=0.09`** | **90 mm** |
| `Retrieval_integration_ROC.py:455` | 呼ばれる `_depth_and_pca()` は75 mm | **高さ引数なし** | **75 mm** |
| `manip_100test/script/experiment_recognition.py:131,139,164` | wrapperは75 mm | workerから受領し伝達 | 下流の幅互換offline入口に同じ値 |
| `manip_100test/script/retrieval_100test_worker.py:759,762` | wrapperは75 mm | **`target_height_m=0.09`** | **90 mm** |
| `get_book_points_no_mask_merge_no_side_filter.py:532` | 旧selector `y_offset_m=0.1` | **`find_target_point(points_for_pca)`** | **camera Y最小値＋100 mm** |
| `thesis_ret.py:349,355` | 上記no-merge経路を使用 | 長手方向高さ引数なし | refined + SAM2幅互換経路の75/90 mmは使わない |
| `export_remove_islands_refined.py:236` | 旧selectorは100 mm | `find_target_point(points_for_pca)` | 正式飛び地除去後の再計算も旧方式 |

補足として、`Retrieval_integration_input_SAM3.py:617` には90 mm、`Retrieval_integration_SAM3_ridai_festival.py:1436` には80 mmの明示指定も存在する。これは対象の正式ROC／100回実験の値へ混ぜない。**全出庫プログラムで設定が統一されていないことはソース上の事実**である。

`Retrieval_integration.yaml` に当該目標高さの項目はなく、ハンドYAMLが75/90 mmを供給する経路も見つからなかった。`storage/config.py:45` の `STORAGE_CAPTURE_Z_OFFSET_MM=-80.0` は**撮影時のTCP Zオフセット**であり、書籍の目標高さではない。`xarm7.py` の `INSERT_DX=87.0`、収納tipの80 mm等も別の距離である。

注意点：`get_book_points_sam3_refined_median_depth.py:106` のデバッグ画像ラベル `NEW bottom +75mm` と471行付近の75 mmコメントは固定文字列で、90 mm指定時にも値に応じて変化しない。**画像ラベルやコメントだけでは実際の高さを判定できない**。今回、実行引数と保存JSONを採用した。これらの不整合は修正していない。

全関数の署名・呼び出し引数は `source_call_inventory.json`、行番号付き抜粋は `source_excerpts.txt` に保存した。

## 3. 二つの高さ定義

### 3.1 長手方向方式：75 mmと90 mmの共通定義

`grip_point.py:6–154` の実行処理は次のとおり。

1. 書籍点群 (p_i\) のPCA第一主成分を単位化し、camera (+Y\) を向くよう符号をそろえて (b\) とする。cameraに対する傾きの保存値は `book_tilt_camera_xy_deg=atan2(b_x,b_y)`。
2. (o=\operatorname{mean}(p_i)\)、(s_i=(p_i-o)^Tb\) とする。
3. **(s_{\rm bottom}=Q_{0.5\%}(s_i)\)**、上限は (Q_{99.5\%}(s_i)\)。下端は単独のY最小点ではない。
4. 設定値 (H\) に対し (s_*=s_{\rm bottom}+H\)。上限を超えれば `target_height_exceeds_book_extent` で失敗。
5. (|s_i-s_*|\leq3\) mmの実点を候補にする。空なら **±5 mm → ±8 mm** の順に拡張。なお空なら、最近傍長手方向距離が **12 mm以下**の場合だけ、その最小距離＋0.5 mm（最大12 mm）の帯で選ぶ。
6. **最初に非空となった帯の中でcamera Xが最小の実点**を返す。設定高さへの補間・再投影は行わない。

保存される選択高さは

\[
h_{\rm selected}=(p_{\rm selected}-o)^Tb-s_{\rm bottom}
\]

である。最も設定高さに近い点を選ぶアルゴリズムではないため、通常帯でも最大約±3 mmの差がある。`fallback_method="primary_band"` は通常帯を表し、fallback使用とは数えない。`expanded_band` は実際の拡張帯使用を表す。

**75 mmと90 mmは (H\) の値だけが異なり、同じ推定下端・同じ軸・同じ点群処理を使う。** TCP中心／爪先という別々の基準から測って15 mm違うわけではない。

### 3.2 旧方式：camera Y方向100 mm

`grip_point.py:155` 以降の `find_target_point()` は

\[
y_0=\min_i y_i+0.100,\quad C=\{i:|y_i-y_0|\leq0.003\},\quad
p_{\rm selected}=p_{\arg\min_{i\in C}x_i}.
\]

PCA軸は高さ帯の計算に使わない。底面の0.5 percentileも使わない。候補がなければ失敗し、長手方向方式の段階的拡張はない。

従って旧方式の `y_offset_m=0.1` を、そのまま論文の「書籍下端から長手方向に測る (h_g=100\) mm」と記述することはできない。本調査では旧方式の選択高さを **`selected_height_mm = target_Y - min_Y`** として記録し、長手方向に換算した値は補助列 `selected_longitudinal_height_mm_aux` へ分けた。

旧SAM2版もGitから確認した。`ccc9343`（2026-05-19）の `Retrieval_integration.py:6` は `get_book_points_revised.run_capture_and_pca` を呼び、同認識コード502/668行の `find_target_point(pts_f)` は高さ指定を省略する。そこで使われる実行デフォルトは **0.1 m＝100 mm**。同commit内の複製 `pro_book/pro_hand_book_python/.../grip_point.py` も同じだった。**「80mm」と書かれた旧コメントは実行値0.1と不一致**であり、80 mmの証拠にはできない。今回、この旧版を実際に走らせた過去の全試行ログまでは特定していないため、旧版の全実機実行が100 mmだったとまで一般化しない。

旧版のソースは `historical_sources/ccc9343__*` に新規保存した。現在存在しない旧checkoutを推定で復元・実行したものではない。

## 4. 正式結果と再試行の全件照合

### 4.1 ROC：100/100件で75 mm

正式結果は `captures/thesis/ROC/ret/results/trials.csv` の100行を基準とした。成功ラベルは42 true／58 false。これは人工マスク条件の結果であり、通常認識の成功率ではない。

| 項目 | 件数・値 |
|---|---|
| 設定値75 mm | **100件** |
| 目標点・選択高さ取得 | **100件** |
| 通常±3 mm帯 | 98件 |
| ±5 mmへの拡張 | `0031`：選択79.920117 mm、設定差+4.920117 mm |
| ±8 mmへの拡張 | `0059`：選択81.472724 mm、設定差+6.472724 mm |
| 最近傍fallback | 0件 |
| 設定との差 | −2.993831～+6.472724 mm、平均−1.764491 mm |
| 保存PCA軸に基づくcamera XY傾き | −3.511708～+12.926581° |

`0075/0088/0093/0097` は、ルートのmetadataが未完了でも、**正式CSVが参照する `retry_attempts/<時刻>/` に完了結果**がある。再試行結果を使わずルートだけを数えると誤って96件になる。

`0007` は正式CSVでfalseだが、`downstream_result_path` と `trial_metadata_path` が空欄で、ルートmetadataも `task_result_recorded=false` のまま。**ルート `downstream_result.json` には75 mm設定・目標点が保存されている**。認識失敗扱いにはせず、出庫成否は正式CSVのfalseを採用し、対応付けの例外を `result_resolution` / `issues.json` に明記した。既存記録の修復はしていない。

ROCの保存識別子は `book_id=01–20` という連番で、正式CSV/metadataに書名・ISBNとの対応表がない。`query=null`、OCR非実行でもある。**書名は欠損とし、現在のmasterの並びから機械的に埋めていない**。書籍ID、傾き、IoU、人工誤差種類、出庫成否は全100件を取得済み。

### 4.2 実機出庫：100確定実験／111呼び出しを分離

現在の `results.csv` 100行と `attempts.csv` 111行だけを本体集計にした。`results.csv/capture_path` は実験ディレクトリを指すため、その下の最終 `attempt` 番号と照合して認識ディレクトリを決定した。

| 対象 | 設定90 mm | 選択高さあり | 未決定 | 高さ範囲 | 高さ差 | fallback |
|---|---:|---:|---:|---|---|---|
| 全認識呼び出し | **111** | **110** | **1** | 87.005884～92.993839 mm | −2.994116～+2.993839 mm | 110件すべて通常±3 mm |
| 各実験の最終認識 | **100** | **100** | **0** | 同上 | 同上 | 100件すべて通常±3 mm |

欠損は **`098/attempt 1`、書名「工業力学第４版」**。`book width estimation failed: no_valid_slices` が目標点選択より前に発生した。設定90 mmは呼び出し側と保存worker版で確認できるが、**選択された高さ・座標・候補数・fallbackは未計測**である。目標高さの設定が未指定だったわけではなく、選択高さ0 mmだったわけでもない。その後の同実験の最終認識には高さがある。

全111行の内部状態は97 success／13 current_threshold／1 recognition_failed。**実験単位の最終手動成否は97成功／3失敗**。途中attemptには個別の手動Y/Nがないため、CSVでは内部 `program_status` と `final_trial_manual_success` を分けた。最終手動成否を全attemptそれぞれの成功ラベルとして解釈しない。

設定値の履歴について重要な補足：`experiment.json/worker_sha256` は `3aaecb...910ef3` だが、現在のworkerは `5f7b76...856e7`。メタデータと現在ソースが同一とは主張しない。原版ハッシュと一致する保存worker、および061再開時の保存workerと再開記録を照合し、**両版とも `target_height_m=0.09`** であることを確認した。`worker_snapshot_provenance.json` に完全ハッシュと参照先を保存した。認識wrapperの保存ハッシュは現在のものと一致した。

### 4.3 退避済みの旧試行・バックアップ

現行の `trials/` 外にある `offline_recognition_result.json` は330ファイルあり、すべて90 mm指定だった。ただしバックアップ内の複製を含み、**330独立試行ではない**。本体111行には合算しない。

拡張帯を使う3ファイルは、いずれも退避済み旧 `066/1` の同一記録の複製で、設定90 mm・選択97.686102 mm・±8 mm帯。現在の確定100実験の066とは別の実行である。このため「現在の最終100件では拡張帯0」と「旧066で97.686 mmが選択された」は両立する。

一覧は `manip_archived_recognition_results.csv` に保存した。

### 4.4 保存RGB-Dの100シーン評価

論文用の正式保存先は `ret/final_results/20261103/selected_result_ft_expE_ck16_3angle_remove_islands/1~100/`。保存 `README.md/run_info.json` によれば、元の推論は **2026-10-17**、飛び地除去と必要なgeometry再計算は **10/20**、正式先へのコピーは **11/3**。

元推論の100件については、`source_case_log_dir` に残る **`final_points_xyz_m.npy` と `final_points_uv.npy`** を読み、旧 `find_target_point()` で保存把持点が100/100件完全一致することを確認した。設定camera Y差100 mm・実選択Y差97.002085～102.975253 mm。補助計算した長手方向高さは **94.636654～127.608642 mm**。傾斜時には100 mmのcamera Y差と長手方向高さが異なることを保存データでも確認できる。

正式飛び地除去後の87件はgeometry再計算なしで、元点群・目標をそのまま利用できる。残り13件は `refinement_info.json/final_recognition_regenerated=true` であり、**有効な再計算後の目標は `target_point_after_m` / `target_pixel_after`**。`geometry_result.json` と `result.json` は元推論から継承された値を含むため、これを新目標と誤認しない。

この13件では再計算後のPCA入力・下端・RANSAC inlier集合が当該正式セットに保存されていない。正確な選択高さを得るために新たなRANSAC・geometry再評価を実行することはせず、**設定100 mmと保存目標XYZ/UVは取得、実選択高さは欠損**とした。これは認識失敗ではなく、必要な幾何記録の欠損である。対象IDはCSVで確認可能。

別の保存結果を混ぜないよう、`ret_result_directory_inventory.csv` にret直下の評価結果CSVの所在を記録した。正式100件の全認識成功は保存基準IoU≥0.5であり、11/30再評価の0.647とは判定設定が異なる。ただし保存された両セットのIoUは全件0.647以上。

### 4.5 2026-11-30の再評価

保存先は `ret/reevaluation_sam3_latest_20261130_180905/`。保存manifestの起動モジュールは `detection.pro_handbook.thesis.thesis_ret`、`--iou-threshold 0.647 --ocr-device cpu --ocr-resident --ocr-overlap`。実際のgeometry variantは `no_mask_merge_no_side_filter`。

100件すべて旧selectorで保存把持点が完全一致し、camera Y設定100 mmを確認した。目標点未決定はない。長手方向の補助値95.004935～126.999187 mmは、**当時の設定値が75/90 mmだったことを意味しない**。100件の書名・傾き・目標点・選択Y高さ・IoU判定をCSVへ取得した。実機出庫はしていないため出庫成否は空欄。

## 5. 変更時期と理由の根拠

| 時点 | 確認した内容 | 言えること／言えないこと |
|---|---|---|
| 2026-05-19 `ccc9343` | 旧SAM2系に `y_offset_m=0.1`、camera Y方式、引数省略呼び出し | この保存版は100 mm。コメント80 mmは誤記。100 mmを選んだ機構上の理由は不明 |
| **2026-08-04 21:37 JST** | 開発依頼添付文に「書籍底面から，書籍長手方向へ75 mm」「カメラY方向の100 mm基準を廃止」「既存目標を25 mm平行移動する方法は採用しない」と明記 | **75 mmと姿勢追従の意図的導入を確認**。旧目標の長手方向高さが傾斜時に100 mmでない問題への対処。棚干渉・成功率改善までの理由は記録なし |
| **8/4 21:44～21:49 JST** | 開発セッションのpatch記録で `find_target_point_longitudinal` 追加とrefined経路への適用 | 実装記録の時刻。現在のファイルmtimeから推定した日付ではない |
| 2026-08-18 18:01 JST `df0066f` | 上記75 mm方式がGitに初めて登場 | Git初出は8/18だが、開発記録上の実装は8/4 |
| 2026-10-22 `8e2038f` | capture_roopの呼び出しは高さ指定なし | このGit版は下流の75 mmを使用 |
| 2026-11-03 ROC正式100件 | 保存 `target_height_m=0.075` を全件確認 | ROCの実効75 mmは現在コードからの推測ではなく保存結果で確定 |
| **2026-11-16 18:19 JST `bcd7886`** | capture_roopへ `target_height_m=0.09` を追加。同時にwidth/median経路へ高さ引数の伝達を追加、デフォルト75 mmは維持 | **Git上、90 mm呼び出し指定を初確認**。実際の編集時刻は10/22版と11/16保存版の間であり、11/16のその瞬間に編集した証明ではない |
| 同11/16 formal/isolatedバックアップ | capture_roopに同じ90 mm指定 | 独立した保存ソースでも確認。数値の理由を述べる記録はない |
| 2026-12-02 `fb593ed` | `ReachingBookTracker` 等を含む追跡機能のGit保存 | 90 mmはその前の保存版に既に存在。追跡の実際の開発開始日や90 mmとの因果関係はこのcommit日だけでは分からない |
| 2026-12-09 正式100実験・再開版 | 原版／061再開版workerとも90 mm、認識成功110件の保存JSONも90 mm | 途中の再開やリトライ方針変更で高さが75→90へ変わった証拠はない |

8/4の一次記録は次に保存した。

- `development_request_20260804_75mm.txt`：明示的な変更依頼の写し。
- `development_record_75mm.json`：元セッションのパス、行、UTC時刻、依頼とpatchの抜粋。
- `development_record_hashes.json`：元記録のSHA-256。
- `git_75mm_introduction.patch` / `git_90mm_override_introduction.patch`：実際のGit差分。

開発セッションの出力に90 mmが出現する記録も検索したが、**出現した時刻は変更を行った時刻や理由の証拠ではない**。対応表は `90mm_session_observations.json`。Gitコミットのメッセージは一括バックアップであり、90 mmの理由の説明はない。

質問ごとの結論は以下のとおり。

| 質問 | 結論 |
|---|---|
| 75 mm導入理由 | **確認済み**：camera Y基準からPCA長手方向基準へ変更し、底面から75 mmを直接狙う。旧100 mmから25 mm下げる要望に対応 |
| 90 mm導入理由 | **確認不能**：明示指定は存在するが、15 mm上げた機構上・実験上の根拠がない |
| 75→90は意図的か | コード上は明示的な引数追加であり、単位変換や計算誤差で90になったものではない。**操作者の設計意図、目的、承認経緯までは確認不能** |
| ROCだけ75 mmとした理由 | ROCは引数省略で75 mmを継承し、別経路が90 mmへ変更されたという実装上の経緯は説明可能。**ROCで75 mmを独立に最適化・選定した根拠はない** |
| 爪・ハンド形状との関係 | 当該高さは認識点のパラメータ。爪長さ等から75/90を算出するコード・校正表なし。機構上の理由は不明 |
| 棚干渉・成功率改善が目的か | その理由を裏づけるログ・対照実験なし。断定不可 |
| 特徴点追跡・位置補正との関係 | 現行100回実験では併用。ただし90 mmの保存記録が先行し、**同時導入または必要条件とは確認できない** |
| プログラム間の未統一の可能性 | **実際に未統一**：SAM3入口75、capture_roop/worker90、認識評価旧100、祭版80。ただし未統一になった動機が単なる失念か意図的分離かは不明 |
| 75/90は別の基準からの距離か | **否**：同じ長手方向selector・同じ底面percentile。旧100 mmとの間には基準・方向の違いがある |

## 6. 現行コード上の動作への影響

### 6.1 画像・カメラ座標

高さ75→90 mmは、理想的な同一背表紙上では長手方向上側へ15 mm動かす変更である。ただし実装は各高さ帯から**別の実点**を選ぶため、

\[
p_{90}-p_{75}\ne0.015b
\]

となる場合がある。帯の端のどちらが選ばれるか、camera X端の凹凸、Depthの欠測・ばらつき、人工マスク形状によりcamera X/Zも変わる。

UVは選択点と同じ保存点群インデックスに対応する実画素を使用する。投影式は (u=f_xX/Z+c_x,\ v=f_yY/Z+c_y\)。傾斜や深度に依存するので一定pixel移動ではない。現在の倒立設置では (b_y>0\) とし、75→90では生画像の **vが大きくなる方向**が基本。画像を回転して表示した場合の上下と区別する。

高さだけを変更して同じ入力点群を使う場合、PCA軸・roll・推定幅は同じ。新しい点のDepthはその実点のZであり、75 mm時のZを流用するわけではない。

### 6.2 ロボット基準座標

`robot_base_coordinate.py:59–126` の実行合成は、JSONキーの名称にかかわらず

\[
T_{B,C}=T_{B,TCP}\,\text{JSON}[\texttt{T_cam_tcp}],\quad
p_B=T_{B,C}p_C.
\]

同一撮影姿勢・同一校正なら、差分は

\[
\Delta p_B=R_{B,C}\Delta p_C.
\]

今回、ROC100件は保存 `position_diagnostics.json/hand_eye` の撮影姿勢と実使用行列、実機110件は保存 `approach_pose_before_motion` と現行校正行列を使用した。まず**保存カメラ点から保存ロボット点の復元**を検証し、最大誤差はROC約 (1.14\times10^{-13}\) mm、実機約 (2.84\times10^{-13}\) mm。変換規約と保存値が一致することを確認した。これはロボット移動や校正精度の実測ではない。

### 6.3 リーチング位置姿勢

`xarm7.py:663` の `move_to_target_xyz_and_roll()` は、右側の場合、ロボット基準点 (p_B=(x,y,z)\) に次を適用する（単位mm）。

\[
\begin{aligned}
c_x(y)&=7\times10^{-5}y^2+0.0691y+18.852,\\
c_y(y,r)&=0.0056y+0.4879+q(y)+\frac{4.1523r+0.3206}{\cos r},\\
q(y)&=\begin{cases}-1.5[1-((y+250)/50)^2],&-300\le y\le-200\\0,&\text{otherwise.}\end{cases}
\end{aligned}
\]

\[
P_{reach}=[x-15+c_x(y),\ y+c_y(y,r),\ z,\ roll_{capture}+r,\ pitch_{capture},\ yaw_{capture}].
\]

同じ点群なら補正済み書籍roll (r\) は変わらない。従って高さ単独変更ではRPYは同じだが、(y\) が変わればX/Yの位置校正項もわずかに変わる。`offline_same_cloud_75_vs_90.csv` の `delta_reaching_current_code_mm` はこの**現行式の差分**。過去の全試行で同じソース版がロードされていたことを独立に証明するものではない。

### 6.4 爪の挿入位置と干渉

右側挿入はそのリーチング位置から `INSERT_DX=87.0` 等の既存挿入処理へ進む。高さ (H\) を変更しても挿入距離87 mm自体は変わらず、**挿入を開始する手先位置と、その後の爪の通過位置が移る**。固定姿勢・固定ハンド形状なら、各爪の剛体上の点にもTCPと同じ並進差分が作用する。

ただし現行コードには、認識の75/90 mmを「爪先の物理的高さ」へ換算するための一意の実行中tool寸法モデルがない。TCP offset設定例も `xarm7.py:397–399` ではコメントであり、実機に設定された値を今回読み出していない。**絶対的な爪先高さ、棚板とのクリアランス、隣接書籍との接触を数値確定することはできない**。

目標点の高さを上げると、傾いた書籍の横位置も変わり、隣接書籍との隙間が異なる断面へ爪が入る。Depth差による前後位置の変化もあり、単純に「15 mm上げると干渉が減る」とは言えない。爪・棚・隣接書籍の3D形状と挿入軌跡をそろえた接触評価が必要だが、今回は行っていない。

100回実験ではリーチング後に追跡端とTCP再投影誤差から**robot-base Y補正**を行う。高さ変更で画像の目標点・手先の撮影位置・観測が変わり、追跡や補正結果も変わり得る。今回の保存動画は元の高さ条件の実行なので、75 mm仮想点での追跡結果・補正量をそのまま予測することはできない。CSVの差分は**追跡補正前の認識点／リーチング**に限定した。

## 7. 同一点群75 mm／90 mm比較の結果

点群メンバーを固定し、SAM3、OCR、Depthフィルタ、RANSACを再実行せず、PCAと目標点選択だけを行った。

| 入力 | 点群数 | 75/90両方決定 | 3D点差の平均 | 3D点差の範囲 | UV差ノルムの平均 |
|---|---:|---:|---:|---:|---:|
| ROC正式100件 | 100 | 100 | 15.461183 mm | **5.965981～31.784093 mm** | 33.008821 px |
| 現行実機認識成功attempt | 110 | 110 | 15.014782 mm | **9.808483～21.182406 mm** | 31.957124 px |
| 10/17元認識評価 | 100 | 100 | 14.891442 mm | 9.570018～21.265155 mm | 31.675676 px |
| 11/30再評価 | 100 | 100 | 15.101142 mm | 9.504782～19.973643 mm | 32.142165 px |

設定差は15 mmだが、実際の3D点差は一律15 mmではない。実機保存110件で75→90 mmのrobot-base差分は、Zが+9.7472～+19.9851 mm、Xが−16.9385～+11.0652 mm、Yが−8.1111～+5.0858 mmだった。X/ZのDepth変動もあるため、高さ差だけの一次元移動と扱えない。

具体例：

| 入力 | 75 mm時のUV・選択高さ | 90 mm時のUV・選択高さ | camera差 [mm] | robot-base差 [mm] |
|---|---|---|---|---|
| 実機 `001/1` | [508,168]、72.032687 mm | [508,210]、91.216517 mm | [+0.473245,+19.136092,−3.000000] | [−2.920462,+0.978056,+19.129252] |
| ROC `0001` | [692,176]、77.907367 mm | [676,196]、87.383046 mm | [−7.584155,+9.643125,−1.000000] | [−0.940006,−7.325697,+9.846817] |
| ROC `0059` | [381,201]、81.472724 mm、±8 mm帯 | [383,213]、87.342782 mm、±3 mm帯 | [+1.224123,+5.752778,−1.000000] | [−0.978842,+1.375252,+5.722192] |

実機001/1の現行式によるリーチング差は [−2.923689,+0.983533,+19.129252] mm、RPY差は0。同じ入力で設定を変えた計算値であり、75 mmで実機を動かした記録ではない。

![同一入力の目標点比較](same_input_target_comparison.png)

青が75 mm、赤が90 mm。原画像をそのまま使用し、新規図にのみ点を描画した。対象マスクを変更していない。ROC0068のように人工マスクと点群形状によって横方向にも点が大きく変わる例、ROC0059のように拡張帯の影響で差が15 mmより小さくなる例を含む。

![設定差と点の変位分布](height_and_displacement_distributions.png)

**点が変わったことやfallback件数の違いだけから、出庫成功率の改善／悪化は判断できない。** 反実仮想の75 mm実機動作と90 mm実機動作の対照結果は存在しない。

### 数値復元の精度

ROC／実機のPLYは小数点以下6桁で保存されており、その丸め値をそのままPCAへ入れると厳密再現にならない。このためPLYからUVを復元し、**保存intrinsicsと保存された選別後Depth**から元の倍精度XYZを復元した。全点でPLYとの差≤0.501 μm、UV重複なし、対応Depth>0を検証。RANSAC後の所属と点順序を保存PLYのまま維持した。

その結果、ROC100件・実機110件の**保存目標XYZ、高さ、候補数、fallback方法がすべて一致**した。元認識100件と11/30の100件は保存倍精度配列を直接使用し、旧selectorの保存把持点が各100件とも一致した。

## 8. ROCと100回実機実験の条件差

| 条件 | ROC正式100試行 | 現在の100回実機出庫実験 | 根拠と制限 |
|---|---|---|---|
| 入力マスク | GTに人工誤差を加えたマスク | SAM3＋OCR・書名照合で選んだ実際の予測マスク | ROC保存JSONは `sam3_executed=false`, `ocr_executed=false`, `query_matching_executed=false` |
| マスク後処理 | 人工マスクを下流へ直接供給し、再選択・refinementなし | OCRを参照するconservative refinement後のマスク | ROC `refinement_applied_to_artificial_mask=false`。通常経路は `refine_only` |
| マスク／IoUの分布 | 5 IoU Bin×4誤差×各5＝100、20連番書籍×各5Bin | 20タイトル×5反復、自然な認識出力。実験計画に人工IoU割当なし | ROC plan metadata、実機 `experiment_plan.csv` |
| 目標高さ | 長手方向75 mm | 長手方向90 mm | 全件の保存値で確認 |
| 下端の推定元 | 人工マスクが残した点群 | 実予測マスクが残した点群 | 同じ推定式でも下端誤差の分布は同一とは限らない |
| 書籍傾き | camera XY −3.51～+12.93° | 最終100件 −23.58～+17.12° | 保存PCAに基づく値。物理角の真値ではない |
| リーチング後追跡 | ROC経路に `ReachingBookTracker` 呼び出しなし | experiment版 `ReachingBookTracker` を起動 | 各entrypointの実行呼び出しを確認 |
| 挿入前Y補正 | なし | TCP再投影誤差からbase Y補正、閾値・追跡成立条件あり | worker 917行以降。高さ単独の比較にならない |
| リトライ・集計単位 | 正式CSV100試行。人工マスク候補生成や4件の再試行保存は最終参照先で解決 | 最大4attempt、111attemptから100実験を確定。97/100は再試行を含む最終手動判定 | 分母と判定単位が異なる |
| 補正上限超過時の再試行 | 当該追跡補正なし | 061再開から上限超過の安全復帰・再認識方針を適用 | `experiment_history_20261209_211111_restart_061.json`。100実験内にも手順の段階差あり |
| 撮影基準 | direct p3＋Zオフセット、保存capture poseあり | 同系のp3／Zオフセット、保存approach前poseあり | **撮影高さが大幅に違うとは確認されない**。下記数値参照 |
| 幅・姿勢・Depth下流 | refined経路のDepth中央値±30、normal RANSAC、PCA、SAM2互換幅 | 同系処理 | ROI/マスク入力は異なる。全過去モジュールのロード版一致までは保証しない |
| J1閾値 | 現行ROCは2.8 A明示 | experiment_armは2.8 Aデフォルト | **現行コード上、この値は共通**。差として数えない |
| 成否 | 正式CSV true/false（0007はmetadataと残存不整合） | 操作者の最終Y/N＋attempt内部状態を別保存 | ラベル取得手順とretry方針を分けて記述する |

ROCの保存capture poseは100件とも `[263.509552,-450.446899,-125.608498,-3.12104,0.001007,3.140004]`（mm/rad）。実機110件の保存approach前姿勢も同基準付近で、Z範囲−125.608559～−125.608322 mm。少なくとも保存ログから「高さ差の原因は撮影TCP高さが15 mm違うため」とは説明できない。ROC側の全件で同じ保存値が使われていることは、各試行で独立に姿勢計測した証明とは区別する。

ROC連番book_idと実機ISBNの対応表がないので、**両実験で同じ20冊を使ったという同一性は今回の保存記録だけでは確定しない**。見た目や現在のmaster順からの補完はしていない。

## 9. 論文での説明案

まず、手法節で (h_g\) を定義した上で、**実験ごとに使用値と後段制御条件を明記**する。共通の固定75 mmまたは90 mmを全評価へ一律に当てはめない。認識評価の旧camera Y方式は別式として説明する。

記載案：

> IoU閾値の評価では，対象書籍の正解マスクに人工誤差を付与し，書籍長手方向に投影した点群の下端推定位置から75 mmを目標高さとして，出庫成否を評価した．一方，提案システムの実機出庫実験では目標高さを90 mmとし，実際の認識出力に対する特徴点追跡および挿入前の位置補正を用いた．したがって，両実験は後段動作条件が同一ではなく，IoU閾値は前者の条件において得られたタスク依存の判定基準である．高さおよび位置補正の条件差が閾値の一般性へ及ぼす影響は，本実験では分離して検証していない．

認識評価についての追記案：

> 保存RGB-D画像を用いた認識評価および2026年11月30日の再評価では，点群のカメラY座標の最小値に100 mmを加えた位置の近傍から目標点を選ぶ旧方式を使用した．この距離は，PCA長手方向に沿って定義した目標高さ (h_g\) とは異なる．対象マスクのIoU，書籍幅および認識処理時間の評価条件と，実機で使用した目標点計算・後段制御の条件を区別して示す．

目標点はマスク生成・書名照合より下流なので、**同じ保存予測マスクのIoU値自体は高さ値から計算される量ではない**。ただし、IoUに対する実機成否や処理成功判定、実行時間は別問題。旧認識経路と新refined経路には高さ以外の処理差もあるため、「11/30の再評価が実機使用手法全体と完全同一」とは記述しない。

90 mmの理由として「棚板干渉回避」「爪長さに最適」「成功率向上のため」と補うことは、現状の証拠では不適切である。「各実験の実装ではそれぞれ75 mm／90 mmを用いた」と事実を記し、理由の記録がないことを調査上の限界として保持する。

ROCで得た0.647等の閾値を90 mm・追跡補正ありの条件にも使う場合、その値を**同条件で再検証した閾値**とは扱わない。異なる条件で定めた基準を認識評価へ適用したことと、実機100実験でシステム全体の結果を測ったことを分けて説明する。今回のオフライン点比較は幾何変化の証拠であり、同条件ROCの追加検証にはならない。

将来、条件の影響を検証するなら、書籍・配架・入力マスク・Depth・試行順・追跡補正・retry判定をそろえた75/90 mm比較や、90 mmの実機条件での閾値再検証が考えられる。今回はその実機実験も設定統一も実施していない。

## 10. 成果物と検証

| ファイル | 内容 |
|---|---|
| `summary.json` | 件数、高さ・差・傾き・比較変位の統計 |
| `roc_final_100_heights.csv` | 正式ROC100件、再試行参照解決、0007例外、成否、設定・実高さ |
| `manip_all_111_attempt_heights.csv` | 本体全111attempt。098/1の設定値と計測欠損を区別 |
| `manip_final_100_heights.csv` | 本体最終100件 |
| `manip_archived_recognition_results.csv` | 退避済み330ファイル。複製あり、本体分母へ合算しない |
| `recognition_original_20261017_heights.csv` | 元認識100件の旧Y方式と補助長手方向高さ |
| `recognition_formal_remove_islands_100_heights.csv` | 正式飛び地除去後100件、13件の高さ欠損を区別 |
| `recognition_reevaluation_20261130_heights.csv` | 11/30の100件 |
| `offline_same_cloud_75_vs_90.csv` | 同一点群410件の点・UV・高さ・fallback・base/reaching差分 |
| `same_input_target_comparison.png/.pdf` | 新規の代表点比較図 |
| `height_and_displacement_distributions.png/.pdf` | 設定差・変位の分布 |
| `source_call_inventory.json` / `source_excerpts.txt` | 実際の関数署名・呼出し・行番号 |
| `motion_source_excerpts.txt` | 変換・reaching・挿入の行番号付き抜粋 |
| `historical_sources/` / `git_*` / `development_*` | 旧SAM2版、75/90導入差分、8/4の開発記録 |
| `worker_snapshot_provenance.json` | 原版と再開版workerのハッシュ、設定90の継続証拠 |
| `paper_experiment_summary_table.csv` / `roc_vs_manip_conditions.csv` | 論文用の整理表・条件差表のCSV版 |
| `input_manifest_before.json` / `integrity_verification.json` | 読み取った入力のハッシュと再確認 |
| `final_integrity_verification.json` | 報告・描画を含めた最終の変更検証 |
| `analyze_saved_heights.py` / `collect_source_evidence.py` / `make_figures.py` / `verify_outputs.py` | 新規の再現用解析・静的抜粋・描画・独立読戻し検証スクリプト |

CSVの空欄は0とは解釈しない。`height_definition` を見てcamera Y差と長手方向高さを区別し、`configured_height_evidence` / `selected_height_missing_reason` / `task_success_missing_reason` を併読する。傾きはcamera XYにおけるPCAの角度であり、実機の補正rollとは別。

再現用コマンドは、本ディレクトリに対する数値解析・静的読取り・新規描画だけである。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python analysis/recognition_offline_current_20261210/target_height_investigation/analyze_saved_heights.py
PYTHONDONTWRITEBYTECODE=1 python analysis/recognition_offline_current_20261210/target_height_investigation/collect_source_evidence.py
MPLCONFIGDIR=/tmp/target_height_mpl_20261210 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python analysis/recognition_offline_current_20261210/target_height_investigation/make_figures.py
PYTHONDONTWRITEBYTECODE=1 python analysis/recognition_offline_current_20261210/target_height_investigation/verify_outputs.py
```

数値解析終了時点で読取入力2616件、作業開始時の保護ソース36件のSHA-256が一致した。追加調査ソース、開発記録、図の元画像を含む最終照合2665エントリにも変更はなく、Git statusにも作業開始時からの差はなかった（既存の未追跡 `analysis/` 配下への新規成果物作成であるため）。件数・欠損・単位定義・保存点一致の独立読戻し検証も通過した。図やCSVの生成先はすべて本ディレクトリ内。実機・カメラの状態確認や姿勢読取りも実施しておらず、解析結果を実機動作の証明として扱わない。
