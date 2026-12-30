# 正式75 mm出庫実験：継ぎ目判定と185 mm換算の保存記録監査

調査日：2026-12-18（JST）。対象は `manip_100test_75mm_formal_A_restart_20261217_201515` の確定済み001～100、計113 attempt。補正完了111、微小量による補正省略2。実験・認識・追跡プログラムの実行、機器に接続するモジュールのimport、カメラ・ROS・認識サービスへの接続は行っていない。新規出力は本ディレクトリ内だけである。

## 結論

|区分|確認結果|根拠|
|---|---|---|
|正式実験の実効値：継ぎ目判定|有効。探索±18 px、局所輝度差7、6区間、支持率≥2/3、距離罰則0.10、次点との差≥2。保存時の採用89／不採用24／未実行0／不明0|専用tracking T:54–56,600–658；`seam_by_attempt.csv`；各 `reference_error_mm.json:edge_refinement`|
|正式実験の実効値：式(6)|d0=185.0 mm、fx=912.4371948242188 px。全113件で保存指令を式(6)から再現、最大差0.0 mm|T:706–709；worker W:399–455；`equation_by_attempt.csv`|
|当初の採用根拠|**由来未確認**。コードは実測Depthではない固定換算仮定と明記するが、185を選んだ計測・寸法・最適化記録を特定できない|T:24–25,801–802；Git初出 `fb593ed9`；本報告B|
|保存Depthによる事後検証|RGB/Depth/mask/内参は113件すべて存在。ただし本監査の保守的品質基準を満たす代表奥行きは0/113、主集計0/111。Depth置換の感度分析は行わない|T:985–1000,1150–1234；`depth_by_attempt.csv`；`summary.json`|

185 mmを「カメラからTCPまでの実測距離」「爪先までの距離」「正式試行のDepth平均」「事後Depthで妥当性確認済み」とは記述できない。継ぎ目の採用数はアルゴリズムの保存判定数であり、継ぎ目の正解率ではない。

## 参照記号・対象の固定

以下のパスはプロジェクトルート `/home/book/pro_book_SAM3/pro_hand_book_python/` からの相対パス。

- **R**：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/`
- **I**：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/`
- **S**：`captures/thesis/manip_100test/script/formal75/`
- **T**：`S/experiment_tracking.py`（本報告のT:行番号）
- **W**：`S/retrieval_100test_worker.py`（本報告のW:行番号）

`evidence/source_excerpts.txt` は実ファイル名・SHA-256・元行番号付きの抜粋である。全183ファイルの対応は `source_hashes.csv`、集計対象の一意なパスは各attempt別CSVに保存した。

### 起動とハッシュ

最初にI/launch.py、R/experiment_conditions.json、I/snapshot_provenance.jsonを読み、参照先を特定した。Iは全コードをコピーした環境ではない。`launch.py:14–24,36–42,50–66` は、専用entry `S/retrieval_100test.py` を `.pro_hand_book_fixed/bin/python -B` で起動し、次の2件をbubblewrapのread-only bindで差し替える。バイトコード用ディレクトリも空の表示に差し替える。

|参照対象|実効ファイル|SHA-256|
|---|---|---|
|`detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py`|I/frozen/Storage_SAM3_image_merge.py|`fbde8836d709e9a99f87ab87128186255b9efaa4ec7207970f9930d4af9c81ca`|
|`Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml`|I/frozen/Dynamixel_config.yaml|`0c50860603b80415d4bf5a85e432a9eb55ad13d247bfd4fbe7909070e50be287`|
|専用worker|W|`ef0132cec3395da22d9d72e69930975e1033b495e2b27aa18aa8ca5c5503bb36`|
|専用tracking|T|`bd005be25e58afa1178331907751729bf5372a5831114d772cc0fd11b23e9431`|
|共通tracking（workerが定数をimport）|`xarm7/control/tracking.py`|`8624bed59c4b04f52081575853e6de94eda7fa41186c2cccc9acbebb63c19325`|
|共通arm（ハッシュ固定された依存先）|`xarm7/control/xarm7.py`|`dab8e1d57aed3ad0e027501c2fd0436a85567db903e07f06203718ecd8c2d804`|

現在のホスト共通ファイルを無条件に正式条件とは扱わない。manifestが参照する実効ファイル183件を照合し、**183/183一致、相違0**。manifest自体のSHAは `5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72` で、ランチャーの定数と2件の正式起動記録（21:15:23、22:44:36 JST）の `conditions_sha256` と一致する。entryの `run_worker` は起動前に `validate_prepared` を呼び、保存conditionsと収集conditionsの相違で停止する（S/retrieval_100test.py:48–58、S/experiment_conditions.py:218–226）。これは保存起動記録と現在のディスク同一性の証拠であり、全依存モジュールの当時のロード状態を独立記録した証明とは区別する。

正式目標高さは `R/experiment_conditions.json:45–47` の0.075 m（推定底端からPCA長手軸方向）。各attemptの補正はW:953–1065の1回のみで、同attempt内の再計測反復補正はない。再試行は別attemptであり、最大4 attemptという再試行上限と「補正最大1回」を混同しない。

### 母集団と重複除外

R/results.csvの001～100が一意であること、全100件の `trials/*/result.json:phase=recorded`、attempt数の合計113、R/attempts.csvの `(trial_id,attempt_id)` 113組、`original_capture_path` 113個の一意性を照合した。読み取り対象はattempts.csvの `capture_path`（R/trials/.../attempt番号）だけ。R/raw_captures内の同一試行コピー、旧90 mm、pilot、中止系列、バックアップは集計しない。正式113試行全件を保持し、Depth不採用も削除せずCSVへ記録した。

## A．低輝度領域による継ぎ目判定

### A1．実際の呼出し経路と有効化

`I/launch.py → S/retrieval_100test.py:48–58 → W`。
W:96は専用Tの `ReachingBookTracker` をimportする。W:97–102で共通trackingから取得するのはハンドアイ関連の定数であり、tracker本体は専用版である。

`W:872 ReachingBookTracker(shot_dir=shot_dir)` はconfigを渡さない。T:894の `config or TrackerConfig()` から `edge_refine_enabled=True`、radius=18、min_contrast=7、flip=-1がそのまま有効になる。該当フィールドの引数上書き、環境変数上書き、実行経路内の再代入はない。manifestに独立したseam設定キーはないが、実効値はハッシュ固定されたTに含まれる。

1. T:136–185 `_select_target_mask` が `after_init_rgb.png` と `sam3_service_masks.npz` の対象SAM3マスクを選ぶ。`tracking_inputs.json` に明示indexがあればそれを使い、なければ `final.png` の赤マーカーで対応を選ぶ。
2. T:1037–1038の初期ORB登録と `_DualFlow`（T:189–283）の特徴追跡・アフィン変換でmaskを更新する。終端maskは認識時maskの追跡結果であり、終端RGBでの新規セグメンテーションではない。
3. W:888–927でリーチングと開口完了後に `tracker.stop()`。T:1159–1181はstop後の3組目の新しいaligned RGB-Dを残し、そのRGBで `flow.step` したmaskを対応付ける。
4. T:1210–1212でraw RGB/Depth/maskを保存し `_fit_target_rectangle` を実行。T:1224–1234の `_reference_comparison` が表示右端を作り `_refine_display_book_edge` を呼ぶ。
5. 採用時は右端の切片のみ更新、不採用時は元の近似端を維持。T:706–718でTCP投影点と最終直線の符号付き垂直距離を計算。W:935–955がその保存値を位置補正計画に使う。

`_affine_to_reference`、`_save_corrected_sample`、過去の `reference.json` の平均線はこの計測経路では使わない。T:914で校正保存はFalse、Wは `stop_and_save_calibration()` を呼ばない。したがって、過去校正用の40 mm Depth差や8 px外れ値閾値などは表IIIへ追加しない。

### A2．側端近似・座標・探索

raw画像は1280×720。mask内画素のraw yの3–97百分位区間で、4画素以上ある行の最小xと最大xを取る。行幅の中央値から `max(3 px,3×1.4826×MAD,0.22×median_width)` を超える行を除く。左右端を6反復の重み付き最小二乗で個別に近似し、左右の傾きを平均する。各切片は `median(x−a y)`。mask画素数≥60、採用行≥12、幅≥2 px等が必要で、追跡状態がTRACKINGのときだけ有効（T:373–449）。

表示画像は180°回転 `(u,v)=(1279−u_raw,719−v_raw)`。変換した2本の長辺のうち平均uが大きい方を右端とする。raw側の左端に相当する。直線は `u(v)=a(v−v_m)+b`、`v_m=(H−1)/2=359.5`（T:476–491,524–536）。

探索するのは表示画像下1/3（v≥480）と近似矩形の長手範囲の交差であり、可視区間が40 px未満なら計測を中止する。seam関数内の評価行は

```text
arange(max(2, ceil(v_start)), min(H-2, floor(v_end)+1), 2)
```

で、上限はexclusive。各行の近似端から水平にδ=−18,…,+18を1 px刻みで試す。長手軸の法線方向に18 pxという意味ではない。`base−18−6≥0` かつ `base+18+6<W−1` を満たさない行を丸ごと除く。評価行が25未満なら棄却する。この行数チェックは画像幅除外の前後両方にある（T:613–623）。探索点をmask内部に制限する処理はない。maskの端は基準線を決めるために使い、線の左右の画像輝度を評価する。画像外の人工canvasでは探索しない。

### A3．低輝度の定義と採否式

注釈前BGR画像を `COLOR_BGR2GRAY` でグレースケール化してfloat32へ変換し、3×3、σ=0.7 pxのGaussian平滑化を行う（T:60–61,612）。輝度は8bit灰度相当の尺度であり、[0,1]への正規化や二値化はない。

候補δについて、`x_i=a(v_i−v_m)+b+δ` とし、双線形補間した輝度をIとする。

```text
L_i = (I(x_i−3,v_i)+I(x_i−5,v_i))/2
R_i = (I(x_i+3,v_i)+I(x_i+5,v_i))/2
E_i(δ) = max(0, min(L_i−I(x_i,v_i), R_i−I(x_i,v_i)))
```

これは**両側の局所輝度差**である。絶対輝度I<閾値ではなく、局所平均に対する比率閾値でもない。7という固定値は「暗さの差」の閾値である。

有効行を順序通り6ブロックへほぼ等分する（`np.array_split`）。ブロックkの各候補の中央値 `P_k(δ)=median_i E_i(δ)` を取り、候補スコア `S(δ)=median_k P_k(δ)`、順位付け値 `Q(δ)=S(δ)−0.10|δ|` を作る。Q最大の候補δ*を選ぶ。同点時はoffset配列の先頭、すなわちより小さいδ。次点は `|δ−δ*|>3` の候補に限る（T:635–643）。

次の全条件で採用する（T:647–648）。

- `S(δ*)≥7`。
- `P_k(δ*)≥7` のブロックの比率≥2/3、すなわち6個中4個以上。
- `Q(δ*)−max_{|δ−δ*|>3}Q(δ)≥2`。
- δ*が探索の両端−18,+18ではない。

連続した暗画素の最短run-length、連続行長、全画素支持率、全行の暗画素比を直接判定する実装はない。「連続する継ぎ目」というコメントの実体は、複数ブロックの中央値による合意である。6ブロックのうち支持ブロックが隣接している必要もない。画素レベルの別の有効数閾値はなく、探索用の有効性条件は25評価行と画像内条件である。

採用候補に対してのみ、`D=S(δ*−1)−2S(δ*)+S(δ*+1)<−10^-6` なら `0.5[S(δ*−1)−S(δ*+1)]/D` を±0.5 pxにclipしてδ*に加える。ここでは罰則を引く前のSを使用する。最終変位δ_hatの絶対値は最大17.5 px、`a_new=a`、`b_new=b+δ_hat`。不採用ならa,bを変更せずoffset=0。`disabled`、`insufficient_rows`、`search_outside_image`、`weak_or_ambiguous_seam` の理由を保存する（T:605–658）。

全パラメータ（46項目、座標・端近似・継ぎ目・換算を区分）の英語名、記号、実効値、単位、比較演算子、意味、変数、ファイル・行は **`seam_parameters.csv`**。可変許容幅・残差重み・順位付け・補間も式を保存した。

### A4．保存時判定の集計と例

|母集団|採用|不採用|未実行|不明|
|---|---:|---:|---:|---:|
|全113 attempt|89|24|0|0|
|補正完了111 attempt|87|24|0|0|
|補正省略2 attempt（033/1、035/1）|2|0|0|0|

不採用24件の理由はすべて `weak_or_ambiguous_seam`。評価行数は109～113。各attemptの `tracking/reference_error_mm.json:edge_refinement` を直接集計しており、継ぎ目処理を再実行していない。`[TRACK EDGE REFINE]` の出力元もT:696で同じ辞書である。JSONの保存があるため、端末ログの重複表示を数えない。

|例|候補δ px|S|block_support|score_margin|最終offset px|保存判定|
|---|---:|---:|---:|---:|---:|---|
|001/1|9|1.025558|0/6|0.125557|0|不採用：contrast等不足|
|002/1|3|81.753365|6/6|81.553360|3.258434|採用|
|044/4|4|10.166129|3/6|9.766129|0|不採用：支持率不足|
|091/1|17|51.982643|4/6|46.881187|17.371077|採用：端候補18ではなく17なので許容|

根拠パス：

- R/trials/001_20261217_211541_386617_3d3cbcfa69bf/1/tracking/reference_error_mm.json
- R/trials/002_20261217_211620_883052_99c728504a8f/1/tracking/reference_error_mm.json
- R/trials/044_20261217_215346_815170_a2d9f5b8f22a/4/tracking/reference_error_mm.json
- R/trials/091_20261217_232522_482871_6c293b88132e/1/tracking/reference_error_mm.json

091/1はraw gap +10.372296 pxから採用後−6.998770 pxへ変わる。これも保存値であり、正しい継ぎ目を選べたとの外部評価ではない。採用変位全体は−4.648013～+17.371077 px。

## B．185 mmの意味と由来

### B1．式(6)と正式実装

T:25の `DISTANCE_CONVERSION_DEPTH_MM=185.0` はmm単位。T:707–708は

```text
e_px = (u_TCP − [a(v_TCP−v_m)+b]) / sqrt(1+a²)
e_mm = e_px * 185.0 / fx
```

W:415–439は `e_mm / abs(cos(phi))` にgammaの符号を掛けてbase-Yの指令を作る。phiは生PCA角ではなく、W:795–804で変換してリーチングにも渡す角度。PCA角r[deg]に対し、r>90ならphi=90−r、r<−90ならphi=−r−90、それ以外はphi=0である。gammaは現在TCP姿勢の回転とハンドアイ回転から得たcamera +Xのbase-Y成分。

`|cos(phi)|<0.5`、`|gamma|<0.35`、非有限値等を拒否する。gammaの絶対値で距離を割る処理はない。`|Δs|≥10 mm`は補正前の上限拒否、`|Δs|<0.1 mm`は移動省略。許容された移動はbase-Yだけ、速度20 mm/s・加速度30 mm/s²（W:418–454,1018–1038、R/experiment_conditions.json:91–98）。

**ユーザー提示の式(6)と実装の計算は一致する**。保存された `e_px, fixed_depth_mm, camera_fx_px, cos_reaching_adjusted_roll, camera_plus_x_in_robot_y` から、全113件の `commanded_delta_y_mm` を再現した（最大絶対差0.0 mm）。省略2件も「算出した要求量」が保存されており、実移動量0と混同しない。

fxはtrackingのcolor streamから取得（T:1023–1024）、全113件で912.4371948242188 px、fy=912.258056640625 px。180度回転しても焦点距離の大きさは変えない。換算はfxのみで、画像直線の傾きに応じたfx/fy異方性補正はない。式もこの同じ近似を使っている。`tcp_tip_to_book_right_mm_fixed_depth` は水平差の別診断キーであり、式(6)に投入する `signed_mean_perpendicular_distance_mm` と区別する。`num_evaluated_rows=1` はTCP点での評価1点を指し、継ぎ目探索の109～113行とは別である（T:790–813）。

### B2．何の距離を近似しているか

式 `e_mm=e_px*d0/fx` におけるd0の役割は、**画像誤差を横方向の実寸相当量へ換算するための仮定した光軸方向Z（有効な対象平面の奥行き）**。数式上はカメラ投影中心から対象背表紙側の平面までの光軸方向奥行きに対応する。ただし「実験者がどの物体・測定点の距離として185を決めたか」はコードから確定しない。

|量|確認値・位置づけ|185との関係|
|---|---|---|
|換算用の有効光軸奥行き|d0=185 mmの固定仮定|これが実装上の役割|
|camera座標でのTCP原点Z|177.905496 mm|ハンドアイから算出。185そのものではない|
|camera投影中心―TCP原点の3D距離|201.777816 mm|ユークリッド距離でありZでも185でもない|
|画像内の背表紙の実測Z|今回の品質基準を満たす保存Depth推定なし|185に一致する実測根拠なし|
|camera―物理的な固定爪先端の距離|未確認|TCP offsetが0だから物理爪先と同一、とは断定できない|

根拠はハッシュ固定された `xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json:13–64` とT:557–595。実装はJSONキー `T_cam_tcp` を **camera→TCP** として扱い、逆行列でTCP原点をcameraへ変換する。これは `xarm7/control/robot_base_coordinate.py:188–197` の既存使用方向に合わせている。名前だけから変換方向を決めていない。投影offsetは(0,0,0) mm。全113保存記録の `point_in_camera_mm` は `[4.142831,-95.114449,177.905496]`、raw投影は `[673.182922,-114.707001]`、表示投影は `[605.817078,833.707001]` px。

### B3．画像外TCPの扱い

表示画像はv=0～719で、TCP点v=833.707は最下行より114.707 px外側にある。TCP点そのものはハンドアイと内参による幾何学的再投影で得ている。画像からTCPを検出する処理ではない。

画像内で近似・必要に応じて継ぎ目補正した **書籍端の直線 `u=a(v−359.5)+b` をTCPのvまで外挿**し、その線とTCP点の垂直距離を取る。同じ傾きでTCP点を通る平行線も描く。可視化canvasを720+240=960行へ延長するが、追加領域は人工背景であり、RGBもDepthも存在しない（T:715–758）。TCP位置のDepthを直接読んだとは扱えない。

### B4．当初の採用根拠を追った結果

1. **コードコメント**：T:24は “Experimental image-plane px-to-mm scale; NOT a measured RealSense depth.”、保存キーは `depth_source=fixed_assumption_not_realsense_measurement`。W:451も固定仮定の奥行きとrollのcosを使うと記す。値を選んだ理由や測定手順はない。
2. **Git履歴**：`git log --all -S DISTANCE_CONVERSION_DEPTH_MM -- xarm7/control/tracking.py` は2026-12-02の `fb593ed939ad088ad9313951312c15f492e3757d`（Add reaching book tracker and dependencies）1件。追加時点ですでに185.0で同じコメントが存在する。このcommitは導入が記録された最初の追跡可能な履歴であり、値を考案した日時ではない。導出・比較測定・理由はcommit本文にもない。専用Tの先頭のBase SHAはコピー元の識別であり、校正証明ではない。コマンドとGit版全文は `evidence/history_search.txt`。
3. **ハンドアイ校正**：2026-10-26の行列と手法・単位は保存されているが、185の算出規則はない。TCPのZ177.905や3D距離201.778を185へ丸めたとする記述もない。近い数値を理由に由来を推定しない。
4. **TCP・寸法**：`xarm7/tcp_calib_logs/tcp_pivot_result.json:1–8` のflange→TCP校正値は別の量である。`xarm7/control/xarm7.py:397–398` のset_tcp_offsetはコメント化されており、その校正値が正式実行時のコントローラ設定だった証拠にはならない。保存資料内で、185 mmをcamera・背表紙・爪先の寸法に結ぶ設計図または測定表を特定できなかった。既存の寸法調査も実験ハンドとの対応する図面未特定としている（`analysis/thesis_reviewer_response_audit_20261211/gripper_specifications.md:1–22`）。市販xArmのメッシュ寸法は本研究の爪の根拠にしない。
5. **リーチング目標・姿勢**：ハッシュ一致の `xarm7/control/xarm7.py:663–720` は認識点にx_offset=−15 mmと `7e−5*y²+0.0691*y+18.852` 等の経験補正を加えて目標を作る。これと姿勢・ハンドアイから幾何学的予測は可能だが、「この式から185を決めた」という記録はない。初期認識点を伝播したZを補正直前の実測Depthへ代用しない。
6. **過去報告書**：`analysis/retrieval_y_correction_diagnosis_20261217/REPORT.md:163–171` は、別範囲の保存記録でDepthの不安定性や初期認識からの予測Zを記す。しかしこれは185採用後の調査であり、採用当初の理由にならない。その51件は今回の113件の集計に混ぜていない。

したがって、**185 mmの当初の決定理由は「由来未確認」**。毎回Depthを使わない実装であることは確実で、Depthは別の `_fit_depth_plane` 診断に使われても換算式へ入力されない（T:286–319,708）。欠測抑制・安定化・近距離限界を狙って固定化したのか、経験的スケールとして決めたのかは未確認。今回見つかったDepth品質の問題を、当初の判断理由へ遡って結び付けない。

## C．保存Depthによる事後検証

### C1．データの対応・時刻・単位

使用したのは各attemptの `tracking/raw/99_final_rgb.png`、`99_final_mask.png`、`99_final.npz:depth_mm`、`99_final.json`、`tracking/post_reaching_capture.json`、`final_rectangle_fit.json`。初期認識の `after_init_depth*.npy` は使用していない。

T:1021–1024で `rs.align(rs.stream.color)`、sensorのDepth scale×1000を使ってmmへ変換する。T:1165–1181では同じframesetのcolor/depthを取得し、colorで追跡更新後のmaskとDepthを保存する。raw3点は**180°回転前のcamera RGB座標**で一致し、overlay画像だけ180°回転している。全113件で1280×720のサイズ、TRACKING、`capture_error=null`、stop後3組取得、保存metadata一致を確認した。

NPZはfloat32のmm値である。sensorが返したscale数値そのものと変換前z16配列は最終保存には含まれないため、単位の根拠は固定版の変換コードと `depth_mm` 保存経路であり、最終raw countからscaleを独立に再検証したものではない。保存内参はfx,fy,ppx,ppy、歪みモデル、係数まである。全件fx=912.4371948242188、fy=912.258056640625、ppx=651.935302734375、ppy=373.01776123046875、係数は0。

stop要求→最終pair読取りは179.969～269.381 ms（平均222.982 ms）。RGB/Depthのフレーム番号は別カウンタで一致を要求していない。タイムスタンプ差は中央値0.057861 ms、最大66.673584 ms。**041/3：66.673584 ms、043/1：66.628174 ms** は約1フレーム（15 fps）のずれがあり、同一時刻の露光とは主張しない。本監査では半フレーム33.333 ms超として追加棄却理由にした。残り111件はほぼ同時刻の保存ペアである。時刻の計測domain自体はJSONに保存されていない。

フレーム・時刻・内参・stop後取得の証拠は `depth_by_attempt.csv` と元JSON。W:927–955により、この保存はリーチング・開口後かつ補正指令計算前である。保存Depthが最終TCP投影点で測れたという意味ではない。

### C2．監査用領域と品質基準

以下は**今回の事後解析で明示した保守的基準**であり、正式実験の実効パラメータでもセンサの仕様閾値でもない。最初の保存例の確認後に同じ規則を全113件へ適用した。185に近い画素を選別する規則はない。少数の正値が真の表面でないと断定するための基準ではなく、代表奥行きを掲載するのに十分な面内支持を要求する基準である。

1. 終端追跡maskを11×11 squareで侵食（境界から5 px、画像外は0）。mask画素yの15～85百分位を残し、各行の元maskのx範囲の中央60%（左右20%ずつ除外）との共通部分をROIにする。隣接本、境界、上下端の混入を抑えるためで、継ぎ目探索ROIとは異なる。
2. ROI内の非有限値、0以下、65535以上（保存数値範囲の上端）を除外。上端除外は監査上の保守的扱いであり、最終z16未保存のため各画素のセンサinvalid codeを独立確認したわけではない。
3. 残った候補の中央値m、MAD=median(|z−m|)を計算し、`|z−m|≤max(5 mm,3×1.4826×MAD)` を残す。空間平面の外挿やhole fillingは行わない。
4. ROI≥200画素、正値有効率≥50%、残存≥200点、候補からの残存率≥70%、3残存点以上を持つ行がROI行の50%以上、残存DepthのP90−P10≤30 mm、時刻差≤33.333 ms、対応metadata正常をすべて満たす場合だけ代表奥行きを採用する。採用値は残存中央値。

計算は `audit_saved.py` に全文保存。未処理候補中央値は `candidate_median_mm`、外れ値処理後候補は `robust_candidate_median_mm`。これらは品質判定前の診断列であり、`representative_depth_mm` と区別する。

### C3．有効数・欠測・棄却

|母集団|必要ファイル存在|ファイル欠測|代表奥行き採用|品質棄却|
|---|---:|---:|---:|---:|
|全attempt|113/113|0|0|113|
|主集計：補正完了|111/111|0|0|111|
|補正省略|2/2|0|0|2|

主集計111件のROI内正値有効率は**平均8.3958%、中央値7.1269%、最小1.2926%、最大21.3474%**。全113件でも最大は21.3474%。ファイル欠測0でも、画素Depthの欠測が多い。0値・上端値・非有限値の数は試行別CSVに分離してある。

|棄却理由（重複計上）|全113|補正完了111|
|---|---:|---:|
|正値有効率<50%|113|111|
|残存率<70%|32|32|
|3残存点以上を持つ行の割合<50%|111|110|
|残存DepthのP90−P10>30 mm|51|49|
|残存点<200|3|3|
|RGB/Depth時刻差>半フレーム|2|2|

主集計の品質判定前候補中央値は269～1418 mm（候補中央値群の平均425.436937、中央値302、母SD234.636446 mm）。**これは背表紙の妥当な奥行きの統計ではない**。大部分の画素が欠測した中の候補分布を明示したもので、185との差や実寸換算の妥当性を論じる対象にしない。保存 `depth_plane.center_mm` も別列で保持したが、全maskへ平面を外挿する診断値（T:286–319）であり、今回の品質判定を代替しない。例えば001/1の保存plane中心869.126761 mmを正式な奥行きとして採用しなかった。

### C4．依頼された奥行き統計・感度分析の扱い

採用可能な代表奥行きが0のため、主集計の平均・中央値・母標準偏差・最小・最大、185との差の絶対値の平均・最大は**算出不能（n=0）**。`summary.json:depth_correction_completed.depth_mm` と `abs_difference_from_185_mm` にnullで保存した。失敗を除いて残った一部の都合のよい値を採用したり、初期Depth・初期認識点の伝播・保存plane中心で補完していない。

比較に適するz_iが得られた場合だけ、他項固定の感度差は `Δs_i(z_i)−Δs_i(185)=Δs_i(185)(z_i/185−1)` となる。今回は有効z_iがないため、全件 `sensitivity_delta_mm` を空欄とし、数値感度を報告しない。これは仮に実施しても換算の感度であり、補正後の物理的な残留誤差ではない。

不足しているのは、終端背表紙面の十分な空間支持を持つ信頼できるDepth、最終フレームの数値scaleとraw countsの独立照合資料、2件の同時刻対応、camera/TCP/爪先と185を結ぶ採用時の校正・寸法記録である。今回は資料不足を示すにとどめ、追加撮影・再認識・再試行は行わない。

## 論文へ追加する最小項目と文案

### 表III

新規追加の最小案は、探索半幅、ブロック数、局所contrast閾値、支持率下限、変位罰則、最良・次点差の**6項目**。英文LaTeXは `table_III_rows.tex` に保存した。輝度の単位は8bit灰度の差。Gaussian平滑化、近傍位置、サンプリング、候補端拒否、補間、棄却時の処理はMethodへ置く。未使用の過去校正用定数は入れない。

既存表IIIの `Reference distance / d0 / 185 mm` は重複追加せず維持する。今回対象の `Target height / h_g` は75 mm。既存形式の照合には保存済み2026-12-10原稿抽出 `analysis/thesis_reviewer_response_audit_20261211/evidence/paper_20261210.txt:347–357` を使った。同資料は旧90 mm表記を含む過去版なので、今回の実効条件の根拠には使わない。最新原稿が別に存在するかは確認しておらず、原稿には変更を加えていない。

### Method向け日本語案

> 追跡終了時の背表紙マスクから両側端をロバストに直線近似し，両側の傾きの平均を用いて側端の傾きを定めた．取得画像を180°回転した座標系で右側端を選び，画像下1/3と推定背表紙の可視範囲の共通区間において，側端から水平方向±18 pxを1 px刻み，長手方向を2 px刻みで探索した．注釈前のグレースケール画像に3×3，σ=0.7 pxのGaussian平滑化を施し，候補点の左右それぞれ3 pxと5 px離れた2点の平均輝度から候補点輝度を引いた値の小さい方を，0を下限として低輝度の評価値とした．評価行を6区間に分け，区間内中央値の中央値を候補スコアとし，側端からの変位1 px当たり0.10の罰則を差し引いて候補を選択した．
>
> 可視区間長40 px以上，画像内の評価行25行以上を要し，候補スコア7以上，区間内中央値が7以上となる区間の割合2/3以上，候補から3 pxを超えて離れた次点との罰則適用後スコア差2以上を満たす場合に限り継ぎ目を採用した．探索範囲の両端の候補は棄却し，採用候補には局所的な負曲率が得られた場合のみ±0.5 px以内の放物線補間を行った．傾きを維持して切片だけを更新し，不採用時は元の近似側端を用いた．画像外のTCP投影位置では側端直線を外挿し，TCP点と側端の符号付き垂直距離を式(6)へ入力した．

厳密な再現用にはA2/A3の行範囲・画像余白・補間式と `seam_parameters.csv` を補足資料に置く。「一定長の連続した黒画素を検出した」「絶対輝度7未満を継ぎ目とした」とは記述しない。

### 式(6)で185 mmを用いた事実の1文

**採用当初の理由を説明する1文は、現在の資料だけでは提案できない。** 掲載可能な事実だけの文案：

> 式(6)の基準距離d0には，画素誤差を実寸相当の補正量へ換算する固定値185 mmを全試行で用い，試行ごとのDepth測定値による置換は行わなかった．

「固定化により欠測を回避するため」「平均撮影距離だったため」「ハンドアイ校正に基づくため」を付加する根拠はない。今回のDepth事後検証でも185を裏付ける有効な代表奥行きは得られていない。

実験者に確認すべき質問：

1. 185 mmを最初に決めた日・資料・コード変更はどれか。cameraの投影中心から背表紙面までの光軸Z、TCP原点、固定爪先端、別の基準点のいずれを想定した値か。
2. 実測・CAD寸法・複数試行の平均・画像移動量の校正・経験調整のどれで決めたか。元の測定表、条件、平均や丸めの計算は残っているか。
3. 毎回のDepthではなく固定換算値を選んだ当時の理由は何か。その判断時の比較データまたは記録はあるか。
4. 採用時と正式系列のcamera取付、TCP設定、爪の基準点、リーチングオフセット・姿勢は同一か。変更後に185を確認した記録はあるか。

## 成果物・再現・保全

- `REPORT.md`：本報告。
- `seam_parameters.csv`：46項目の実効値・式・演算子・行番号。
- `table_III_rows.tex`：追加6行（Parameter / Symbol / Value）。
- `seam_by_attempt.csv`：113試行の保存採否と根拠パス。
- `depth_by_attempt.csv`：113試行の時刻、ROI、候補値、欠測数、棄却理由。代表奥行きと感度の採用欄は空欄。
- `equation_by_attempt.csv`：保存スカラーだけを使った式(6)照合。実験コードを再実行した値ではない。
- `summary.json` / `audit_stdout.json`：集計。主集計111と全113を分離。
- `source_hashes.csv`：manifest記載183件の実効参照先とSHA一致。
- `input_integrity.csv`：解析が読んだ1197ファイルの前後サイズ・SHA一致。
- `evidence/source_excerpts.txt`、`history_search.txt`、`additional_input_hashes.json`：行番号付きコード、Git調査と補助資料の識別情報。
- `audit_saved.py`、`build_assets.py`：保存データ解析と表・証拠生成スクリプト。
- `verify_outputs.py` / `verification.json`：113件の件数・集計・全件内参一致、1197入力と追加証拠12ファイルのハッシュ再照合。すべて合格。
- `output_sha256.csv`：本調査の出力ファイルのサイズとSHA-256（自身は対象外）。

再現コマンド（今回新設した調査スクリプトだけを実行する。実験プログラムは実行しない）：

```bash
python -B analysis/retrieval_seam_d0_audit_20261218/audit_saved.py
python -B analysis/retrieval_seam_d0_audit_20261218/build_assets.py
python -B analysis/retrieval_seam_d0_audit_20261218/verify_outputs.py
```

依存は標準ライブラリ、NumPy、OpenCVの画像ファイル・配列処理だけ。環境バージョンはsummary.jsonに保存した。機器SDK、ROS、実験モジュールをimportしない。保存継ぎ目判定は再計算していない。解析前後の入力SHAはすべて一致し、既存コード・設定・結果・原稿には書き込んでいない。
