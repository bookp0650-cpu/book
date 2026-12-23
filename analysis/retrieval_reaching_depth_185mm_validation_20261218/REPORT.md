# 固定換算距離185 mmのリーチング幾何監査

作成日: 2026-12-18。保存記録だけのオフライン調査。正式001～100の確定100タスク・全113試行を保持。旧90 mm、pilot、中止系列、バックアップ、同じ試行のrawコピーは母集団に含めない。

## 結論（依頼の①～⑩）

1. **設計上の基準は認識点からbase Xに−15 mm**。経験的X補償を加えた指令上の後退量は平均12.258 mm（9.113～13.201 mm）。平面法線距離や物理爪間隔15 mmを保証する設計式ではない。
2. TCP原点―移送背表紙平面の推定間隔は法線方向平均11.658 mm（符号付き−11.658 mm）、指令挿入方向11.755 mm、光軸方向11.756 mm。
3. camera座標のTCP原点Zは177.905496 mmで正しい（保存hand-eyeモデル）。camera―TCP斜距離は201.777816 mm。物理爪先距離は未確認。
4. **177.905+約7 mmで185 mmを説明する仮説は、全体の代表値として支持されない。** 推定間隔は約12 mmであり、7 mmを設定・測定した記録もない。
5. 全113試行の推定奥行きは、移送目標点Aで平均190.169 mm、最小187.025、最大191.113 mm。TCP視線―平面交点Bで平均189.834 mm、最小184.829、最大202.175 mm。両方を報告し都合のよい方だけ選ばない。
6. 185 mmは約190 mmのモデル奥行きを数%低く近似する固定スケールとして定量評価できるが、**独立実測に裏付けられた幾何学的正確値とは確認できない**。目的とする許容指令差が未規定のため、無条件に精度上妥当とは結論しない。
7. 補正移動111試行でBへ置換した指令差は絶対値平均0.050960 mm、最大0.605234 mm。0.6 mm爪厚に対し平均8.49%、最大100.87%。0.6 mm超は1件。省略・上限判定変更0件。残留位置誤差ではない。
8. 正式結果を変えず、固定モデルを使った事実と事後感度分析を分けて論文に説明できる。ただし185の**当初の選択理由は由来未確認**。
9. 文案:「リーチング後の背表紙奥行きを一定とみなす近似の下で、画素誤差の実寸換算には全試行共通の基準距離 d₀ = 185 mm を用いた。保存姿勢と初期認識平面による事後幾何推定の奥行きは平均189.8 mmであり、これを試行別に用いた場合の補正指令差は、補正を実行した111試行で絶対値平均0.051 mm、最大0.605 mmであった。」 根拠と注意点は [論文修正案](paper_revision_suggestions.md)。
10. 将来の最小確認はcamera光学中心→特定固定爪点のcamera Z成分と、その爪点→背表紙面の光軸方向間隔。TCPから導くなら正式有効TCP設定とTCP→爪点の3Dオフセットも必要。面傾斜があれば法線も必要。今回は実測しない。

## 1. 実効ソース・条件・母集団

最初に [captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py:14)、[captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/experiment_conditions.json](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/experiment_conditions.json:1)、`snapshot_provenance.json` と固定ソース一覧を確認。launchの59–61行は `Storage_SAM3_image_merge.py` と `Dynamixel_config.yaml` だけをruntime/frozenから同パスへoverlayし、pycacheを隠す。他のコードはmanifest記載の元パスを参照する。

`source_hashes.csv` は183/183一致。現行hostで不一致なのは上記overlay対象2件のみで、正式解析ではfrozen版を使用。manifest SHA256は `5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72`。worker SHA `ef0132cec3395da22d9d72e69930975e1033b495e2b27aa18aa8ca5c5503bb36`、専用tracking SHA `bd005be25e58afa1178331907751729bf5372a5831114d772cc0fd11b23e9431`、xarm7.py SHA `dab8e1d57aed3ad0e027501c2fd0436a85567db903e07f06203718ecd8c2d804`。

正式条件は把持高さ75 mm、位置補正は試行ごと最大1回、基準185 mm（conditions:45,91–98行）。`results.csv` の100件、各task `result.json:phase=recorded`、attempt_count合計と `attempts.csv` の113組の一意な `(trial_id,attempt_id)` を照合。集計対象は `attempts.csv:capture_path` のtrials配下のみ。`original_capture_path` のraw複製は重ねて数えない。補正 `completed`111、`skipped`2（033/1、035/1）。全100タスク最終手動成否98成功・2不成功。初回群100件と全試行群113件を混同しない。

入力と出力の対応は `depth_estimation_all_113.csv:capture_path`。各行に書名、幅、PCA傾き・調整roll、初期camera点、初期capture姿勢、base認識点、指令/到達/補正前姿勢、hand-eye行列、plane係数、各補償項、画素誤差、fx、gamma、指令値、時刻を収録。認識・指令・SDK報告を独立真値としない。

## 2. リーチング・TCP・換算式

処理と全数再構成の詳細は [reaching_offset_analysis.md](reaching_offset_analysis.md)、座標と物理点の区別は [tcp_camera_geometry.md](tcp_camera_geometry.md)。

[captures/thesis/manip_100test/script/formal75/experiment_tracking.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:24) は `DISTANCE_CONVERSION_DEPTH_MM=185.0` を「Experimental image-plane px-to-mm scale; NOT a measured RealSense depth」と明示。[captures/thesis/manip_100test/script/formal75/experiment_tracking.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:706) で符号付き垂直画素誤差e_pxを185/fx倍し、[captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:399) でcamera +Xのbase Y成分gammaの符号とroll補正を適用。

\[\Delta s=\operatorname{sgn}(\gamma)\frac{185\,e_{px}}{f_x|\cos\phi|}.\]

保存 `tracking/reference_error_mm.json:signed_mean_perpendicular_distance_px,camera_fx_px` と `tracking/reprojection_y_correction.json:reaching_adjusted_roll_deg,camera_plus_x_in_robot_y`、attempts `commanded_delta_y_mm` を使用。fxは全113件912.4371948242188 px。式(6)は保存指令を全113件再現し最大誤差0 mm。gammaは符号に使うだけで1/|gamma|は掛けない。|cosφ|<0.5と軸整合|gamma|<0.35はガード、|Δs|<0.1 mmは省略、|Δs|>=10 mmは上限棄却。後者2条件を感度分析でも同じ演算子で評価。

## 3. 幾何推定と統計

初期認識の保存目標点・保存RANSAC平面を、初期capture姿勢と到達実TCP姿勢およびhand-eyeで移送。平面は新しく再fitせず保存係数を使用。座標式・A～E定義はgeometry文書を参照。計算可能条件は有限・前方交点、保存plane `used=true`、inlier>=100、保存inlierとplaneの残差P95<=8.01 mm（元RANSAC8 mm＋数値余裕）。全113件が計算可能、欠測0。**計算可能は面位置の実測妥当性を保証しない**。追加品質フィルタで032を恣意的に除外していない。

母標準偏差はddof=0、P5/P95は線形補間、閾値判定は丸め前。距離すべてmm。

群 | 量 | 有効/総数 | 欠測 | 平均 mm | 中央値 mm | 母SD mm | 最小 mm | 最大 mm | P5 mm | P95 mm
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
全113試行 | A: 移送目標点Z | 113/113 | 0 | 190.169 | 190.633 | 1.107 | 187.025 | 191.113 | 187.842 | 191.106
全113試行 | B: TCP視線と平面の交点Z | 113/113 | 0 | 189.834 | 189.931 | 2.239 | 184.829 | 202.175 | 186.325 | 192.899
補正移動111試行 | A: 移送目標点Z | 111/111 | 0 | 190.173 | 190.633 | 1.108 | 187.025 | 191.113 | 187.806 | 191.106
補正移動111試行 | B: TCP視線と平面の交点Z | 111/111 | 0 | 189.837 | 190.044 | 2.259 | 184.829 | 202.175 | 186.323 | 192.929
初回100試行 | A: 移送目標点Z | 100/100 | 0 | 190.147 | 190.610 | 1.097 | 187.025 | 191.113 | 187.622 | 191.106
初回100試行 | B: TCP視線と平面の交点Z | 100/100 | 0 | 189.819 | 189.914 | 2.242 | 184.829 | 202.175 | 186.405 | 192.786

185 mmとの差は「推定−185」。

群 | 量 | 平均差 mm | 平均絶対差 mm | 最大絶対差 mm | 185±5 mm | 185±10 mm
--- | --- | --- | --- | --- | --- | ---
全113試行 | A: 移送目標点Z | 5.169 | 5.169 | 6.113 | 39/113 (34.51%) | 113/113 (100.00%)
全113試行 | B: TCP視線と平面の交点Z | 4.834 | 4.837 | 17.175 | 57/113 (50.44%) | 112/113 (99.12%)
補正移動111試行 | A: 移送目標点Z | 5.173 | 5.173 | 6.113 | 38/111 (34.23%) | 111/111 (100.00%)
補正移動111試行 | B: TCP視線と平面の交点Z | 4.837 | 4.840 | 17.175 | 55/111 (49.55%) | 110/111 (99.10%)
初回100試行 | A: 移送目標点Z | 5.147 | 5.147 | 6.113 | 35/100 (35.00%) | 100/100 (100.00%)
初回100試行 | B: TCP視線と平面の交点Z | 4.819 | 4.823 | 17.175 | 51/100 (51.00%) | 99/100 (99.00%)

TCPから面までの異なる方向の距離:

群 | 量 | 平均 mm | 母SD mm | 最小 mm | 最大 mm
--- | --- | --- | --- | --- | ---
全113試行 | C: 符号付き垂直距離 | -11.658 | 2.076 | -20.819 | -6.928
全113試行 | C: 正の法線間隔 | 11.658 | 2.076 | 6.928 | 20.819
全113試行 | D: 指令挿入方向間隔 | 11.755 | 2.158 | 6.948 | 22.773
全113試行 | E: 光軸方向間隔 | 11.756 | 2.157 | 6.946 | 22.762
補正移動111試行 | C: 符号付き垂直距離 | -11.659 | 2.094 | -20.819 | -6.928
補正移動111試行 | C: 正の法線間隔 | 11.659 | 2.094 | 6.928 | 20.819
補正移動111試行 | D: 指令挿入方向間隔 | 11.758 | 2.177 | 6.948 | 22.773
補正移動111試行 | E: 光軸方向間隔 | 11.758 | 2.176 | 6.946 | 22.762
初回100試行 | C: 符号付き垂直距離 | -11.642 | 2.058 | -20.819 | -6.928
初回100試行 | C: 正の法線間隔 | 11.642 | 2.058 | 6.928 | 20.819
初回100試行 | D: 指令挿入方向間隔 | 11.738 | 2.153 | 6.948 | 22.773
初回100試行 | E: 光軸方向間隔 | 11.739 | 2.152 | 6.946 | 22.762

中央値・P5・P95等の全項目は `depth_statistics.csv`。方向間隔の185差は意味が異なるため空欄。A・Bの欠測理由欄は空欄（欠測0）。独立Depthの欠測は次節で別集計。

### 独立性・外挿・最大例

Aは認識点から計算した指令位置を再利用するので認識点が代数的に相殺され、特にc_Xとの相関が−0.999996。これは実装整合性の確認であり独立した距離実測ではない。Bも初期面・同じ校正・静止仮定に依存。Bの交点は初期mask内9件、外104件。直線・平面を画像外へ延長するため隣接書籍の実測Depthを代用しない。

最大例032/1（プラスチック、program success）: A=190.959270、B=202.175136 mm。保存planeのinlier16035、比率0.768733、残差RMS4.524962 mm、P95絶対残差7.521567 mm、選択目標点のplane残差−8.058383 mm、B交点の最近傍inlier距離12.091828 mm。平面法線と光軸23.842337°。BとAの差11.215865 mmは平面・点選択の不一致に敏感な例。正式指令−6.519207 mm→Bで−7.124441 mm、差−0.605234 mm。Aによる代替は−6.729206 mm、差−0.209998 mm。最大値を除外せず、モデル依存性を明示する。

### Y・傾き・幅・姿勢・成否・再試行

`depth_correlations.csv` は3群それぞれ、`depth_strata.csv` は成否/再試行/書籍別の記述統計。全113件のPearson rは次の通り。

|説明変数|A目標点Z|B平面視線Z|
|---|---:|---:|
|認識base Y|−0.929694|−0.605150|
|調整roll|0.099847|−0.001720|
|書籍幅|0.076111|0.004174|
|到達TCP roll（±π跨ぎ補正）|0.099846|−0.001721|
|到達TCP pitch|0.241934|0.150186|
|到達TCP yaw|一定のため算出不可|同左|
|総Xオフセットc_X|−0.999996|−0.576437|

Y依存補償がAをほぼ決めることに整合する。pitchの変動はSDK報告値の微小変動を含み、相関の因果解釈はしない。B平均はprogram success98件189.735 mm、current_threshold15件190.482 mm。初回100件189.819、retry13件189.948 mm。最終タスク成功に属する105試行189.730、失敗タスクに属する8試行191.199 mm（失敗タスクは2つであり8タスクではない）。同じ書籍・タスクの反復、配置、Y位置を含むため独立標本の有意差や失敗原因と断定しない。

## 4. リーチング後Depthによる独立検証

保存 `tracking/raw/99_final.npz:depth_mm`、`99_final_mask.png`、`post_reaching_capture.json` の対応を113件で確認。専用tracking [captures/thesis/manip_100test/script/formal75/experiment_tracking.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:1022) はsensor scale×1000を掛けmm化、aligned RGB座標のraw Depthを保存（1160–1206行）。元のuint16センサー値のscale数値そのものは保存されていないが、`depth_mm` の単位をコードとmetaから追跡できる。raw mask/Depthは720×1280で未回転、表示は180°回転。表示上部はraw y大側に相当。initial画像と取り違えない。

既往監査の品質基準を維持し、mask5 px侵食と各行中央60%をベースに、内部全体、y15–85%（既往）、中央40–60%、表示上部（raw70–90%）を追加点検。隣接環状領域はdilate121−dilate41で点検するが、対象面と同一平面の証拠がないので代表奥行きには採用しない。

有効画素はfiniteかつ0<depth<65535、領域200画素以上、有効率>=50%。中央値とMADから±max(5 mm,3×1.4826×MAD)を残し、残存200点以上、残存率>=70%、残存3点以上を持つ行の割合>=50%、残存P90−P10<=30 mm、RGB–Depth時刻差<=33.333 ms（15 Hzの半周期）。閾値は185への近さを使っていない。

|領域|有効代表Depth/113|最大有効画素率|
|---|---:|---:|
|mask内部|0|21.048%|
|既往15–85%|0|21.347%|
|中央40–60%|0|26.672%|
|表示上部|0|31.217%|
|周辺環状・対象面ではない|0|30.525%|

全領域・全試行で有効率50%未満。041/3、043/1は時刻差約66.67 msで同期基準も不合格。棄却理由は重複あり、`independent_depth_regions.csv:reasons` と `summary.json:independent_depth` に全件記録。補正111群は0有効/111品質欠測、初回100群も0/100、全113群0/113。ファイル不存在の欠測は0。候補中央値は監査用に保存するが正式な代表Depthには使わない。 sparseな周辺点や過去Charuco板を背表紙面と同一視してfitしない。

したがって**この保存資料から品質を確保した独立な背表紙奥行き検証は不能**。幾何推定A/Bの全件有効と混同しない。

## 5. 奥行きのみを置換した感度分析

次節のA～Eは「比較条件名」であり、幾何量A～Eとは別。Cは幾何量B（TCP視線―平面交点Z）、D/Eはその全113件の平均/中央値を固定値として全群に共通適用。群ごとに再調整しない。参考として幾何量A（目標点Z）の置換も併記。画素誤差、fx、gamma、rollを保持し `Δs_new=Δs_saved×Z_new/185`。固定185の指令は別途式(6)から再現した上で比較差を0とする。

補正を省略した2件の `commanded_delta_y_mm` は計画された換算量であり、実移動量と呼ばない。主集計は補正移動111件。全件と初回の補足集計でも全比較条件の省略・上限変更は0。

### 全113試行

条件 | 有効/総数 | 平均\|指令\| mm | 最大\|指令\| mm | 平均\|Aとの差\| mm | 最大\|Aとの差\| mm | >0.1 mm | >0.3 mm | >0.6 mm | 省略変更 | 上限変更
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
A: 固定185 | 113/113 | 1.693 | 6.519 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0
B: TCP Z=177.905 | 113/113 | 1.628 | 6.269 | 0.065 | 0.250 | 21 | 0 | 0 | 0 | 0
C: 試行別平面交点Z | 113/113 | 1.743 | 7.124 | 0.050 | 0.605 | 10 | 1 | 1 | 0 | 0
D: 全113平均189.834 | 113/113 | 1.737 | 6.690 | 0.044 | 0.170 | 3 | 0 | 0 | 0 | 0
E: 全113中央値189.931 | 113/113 | 1.738 | 6.693 | 0.045 | 0.174 | 4 | 0 | 0 | 0 | 0
参考: 試行別目標点Z | 113/113 | 1.742 | 6.729 | 0.049 | 0.210 | 9 | 0 | 0 | 0 | 0

### 補正移動111試行

条件 | 有効/総数 | 平均\|指令\| mm | 最大\|指令\| mm | 平均\|Aとの差\| mm | 最大\|Aとの差\| mm | >0.1 mm | >0.3 mm | >0.6 mm | 省略変更 | 上限変更
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
A: 固定185 | 111/111 | 1.722 | 6.519 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0
B: TCP Z=177.905 | 111/111 | 1.656 | 6.269 | 0.066 | 0.250 | 21 | 0 | 0 | 0 | 0
C: 試行別平面交点Z | 111/111 | 1.773 | 7.124 | 0.051 | 0.605 | 10 | 1 | 1 | 0 | 0
D: 全113平均189.834 | 111/111 | 1.767 | 6.690 | 0.045 | 0.170 | 3 | 0 | 0 | 0 | 0
E: 全113中央値189.931 | 111/111 | 1.768 | 6.693 | 0.046 | 0.174 | 4 | 0 | 0 | 0 | 0
参考: 試行別目標点Z | 111/111 | 1.771 | 6.729 | 0.049 | 0.210 | 9 | 0 | 0 | 0 | 0

### 初回100試行

条件 | 有効/総数 | 平均\|指令\| mm | 最大\|指令\| mm | 平均\|Aとの差\| mm | 最大\|Aとの差\| mm | >0.1 mm | >0.3 mm | >0.6 mm | 省略変更 | 上限変更
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
A: 固定185 | 100/100 | 1.631 | 6.519 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0
B: TCP Z=177.905 | 100/100 | 1.569 | 6.269 | 0.063 | 0.250 | 16 | 0 | 0 | 0 | 0
C: 試行別平面交点Z | 100/100 | 1.680 | 7.124 | 0.048 | 0.605 | 6 | 1 | 1 | 0 | 0
D: 全113平均189.834 | 100/100 | 1.674 | 6.690 | 0.043 | 0.170 | 2 | 0 | 0 | 0 | 0
E: 全113中央値189.931 | 100/100 | 1.675 | 6.693 | 0.043 | 0.174 | 3 | 0 | 0 | 0 | 0
参考: 試行別目標点Z | 100/100 | 1.678 | 6.729 | 0.046 | 0.210 | 5 | 0 | 0 | 0 | 0


左右各0.6 mmというユーザー提供の爪厚に対し、C−Aの111件平均絶対差は8.49%、最大100.87%。比較条件Bでは平均11.01%/最大41.67%、Dでは7.50%/28.39%、Eでは7.65%/28.96%。爪厚を隙間の許容値や実際の位置決め精度と同一視しない。感度解析は奥行き係数の差のみを評価し、mask・直線外挿・校正・傾斜面モデル・接触等の誤差を測っていない。

## 6. 185 mmの由来と過去資料

検索語: 185, 0.185, 177.9, 178, 7 mm, 0.007, 15 mm, x_offset, fixed_depth, conversion_depth, reaching offset, TCP offset, カメラと爪先の距離, 背表紙までの距離。実行argvと全文出力は `evidence/history_search.json`。専用コード・control・calibration・ハンド設定・過去報告を対象とし、Gitは `--all`。全ての未追跡バックアップ・外部PC・口頭説明を網羅したという主張ではない。

`git log -S DISTANCE_CONVERSION_DEPTH_MM -- xarm7/control/tracking.py` は `fb593ed939ad088ad9313951312c15f492e3757d`（2026-12-02）で既に185。上記実測Depthではない旨のコメントはあるが、数値の導出や7 mmの根拠はない。−15および0.0691は `bcd7886843000cbe4c0c58fdaa772977ef025b52`（2026-11-16）時点ですでに存在し、そのcommitが初設計を証明するわけではない。

追加で [xarm7/calibration/charuco_reaching_realsense_depth.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/calibration/charuco_reaching_realsense_depth.py:207) と `calibration_valid_pnp_charco_roop.py:207–220` に **EVAL_REF_Z_MM=178.2** を確認。ただしコメントは暫定基準を一致時反復計測で置き換える趣旨であり、185への変換説明はない。過去CSV `xarm7/calibration/charuco_single_board_reaching_eval_live_base_compact_uv_mm_rad_with_z.csv` の2026-11-13の53件にはref Z178.2が残るが、Charuco板の別実験であって正式背表紙の検証値ではない。これと7 mmを後付けで足す根拠もない。

整理: **当初の採用根拠＝由来未確認**／**正式実効値＝185 mm**／**事後幾何＝約190 mm、独立実測ではない**／**指令への影響＝平均0.051・最大0.605 mm（111件、平面モデル）**。Depthを毎回使わず固定した当初判断の理由も記録から未確認。現在の保存Depthの品質不良を、当時の決定理由だと逆算して断定しない。

## 7. 根拠・再現・成果物

主要コードの行付き抜粋は `evidence/numbered_source_excerpts.txt`、ハッシュは `source_hashes.csv` と `evidence/source_evidence_hashes.csv`。一次記録は各試行の以下のキー。

|ファイル|使用キー|
|---|---|
|sam3_refined_sam2_width_result.json|point_3d|
|experiment_tcp_target.json|xyz_mm|
|experiment_tcp_reaching.json|approach_pose_before_motion, approach_offsets_mm, commanded_tcp_pose, actual_tcp_pose_after_motion|
|depth_flattening_result.json|normal_ransac.used, plane_model, inlier_ratio|
|pointcloud_sent_to_pca.ply|保存inlier x/y/z（m）|
|tracking/reprojection_y_correction.json|planning_pose_mm_rad, reaching_adjusted_roll_deg, camera_plus_x_in_robot_y|
|tracking/reference_error_mm.json|signed_mean_perpendicular_distance_px, camera_fx_px|
|tracking/post_reaching_capture.json|capture_timestamp, realsense_timestamps_rgb_depth_ms, depth_source|
|tracking/raw/99_final.npz|depth_mm|
|results.csv / attempts.csv|確定対象、capture_path、trial_id、attempt_id、correction_status、commanded_delta_y_mm、成否|

図は `figures/01`～`08` のPNG/PDF。英語・白背景・単位付き。模式図の緑面は概念図であり実面の傾きを表さず、物理爪先は未確認として位置を捏造していない。全入力の前後ハッシュは `input_integrity.csv`、独立な座標計算照合は `verification.json`、手順は [README.md](README.md)。既往seam監査およびその表III案は変更していない。
