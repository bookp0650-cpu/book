# 書籍の傾きと制御角

## 先に確認すべき論文上の不一致

【確認済み】認識評価の`book_inclination.csv`は、`book_tilt_camera_xy_deg=atan2(book_up_x,book_up_y)`を集計していた。最小は0044の−35.883651582456444°、最大は0056の＋36.65592431380514°。現在の論文V-Cを再現するが、**表示画像で左を正、右を負**にした値である。

正式実機の報告用角度は`raw_roll mod 180−90`で右正。したがって数値の由来はどちらも追跡できるが、現在のV-CとV-Dは符号規約が統一されていない。V-Cの範囲を−36.66°～＋35.88°に変更するのが、IV-Eの「上端が右に傾く方向を正」を維持する修正になる。

根拠：[experiment_median.py:144–164](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:144)、[analyze.py:41–46,140](/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/analyze.py:41)、[認識100件](recognition_angles_100.csv)。画像の左右も0056・0044で確認した。

## PCAと最初の角度

【確認済み】姿勢用PCAは**3次元点群**。非零Depthの中央値帯選別→メートル単位の3D点群→平面RANSACのinlier→中心化したN×3行列のSVD。`vt[0]`をpc1、`vt[1]`をpc2とし、float32化する。pc1_x>0ならpc1を反転し、pc1_x≤0へ固定。pc1×pc2のz<0ならpc2を反転し、それぞれ正規化する。

XYへの射影は(pc1_x,pc1_y)であり、射影の再正規化をせずともatan2の角度は同じ。

```latex
\alpha=\operatorname{atan2}(v_y,v_x),\qquad
\theta=\left(\alpha\bmod\pi\right)-\frac{\pi}{2}.
```

αはカメラ+Xから+Yへ向かう向きを正とする。元画像のu右・v下の軸で見れば時計回り。NumPyの出力はradian、通常範囲[−π,π]。pc1_x≤0の固定により非退化例は[−π,−π/2]または[π/2,π]に入る。XYノルム<1e−8ならroll=0とする防御分岐がある。この退化値から実物のθを定義できるとは扱わない。

根拠：[pca_axes_fix_dir:7–36](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/modules/pca_vector.py:7)、[_depth_and_pca:402–465](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:402)。保存pc1から倍精度atan2を計算した生角との最大差は9.11×10^−6°。元実装のfloat32 atan2を経た保存角と、JSON成分を倍精度で再計算した角の丸め差を含む。採用角の集計には保存roll_radを使い、PCAは再実行していない。

【確認済み】最終の幅推定には**2次元のrefined mask全画素**のPCAも使う。`modules/sam2_compatible_geometry.py:71–111`がuv共分散と固有ベクトルを求め、長手軸に直交する方向のpixel幅をスライスごとに測る。この2D角度`mask_pca_axis_angle_deg`は姿勢指令へ置換されない。`experiment_width.py:113–157`は3Dのrollと目標点をそのまま返す。初段の3D幅推定と最後に採用する2Dマスク由来幅も区別する。

## 座標系

| 座標 | 定義・対応 |
|---|---|
| カメラX,Y,Z | 元RGB基準でX右、Y下、Z前方。3Dの単位m。保存点群もこの軸 |
| 元RGB u,v | 左上原点、u右、v下。u=fx X/Z+cx、v=fy Y/Z+cy |
| 表示u_d,v_d | u_d=W−1−u、v_d=H−1−v。180°回転で、水平鏡映ではない |
| 正立表示でのカメラ軸 | +Xは画面左、+Yは画面上。保存生RGBの書籍は上下逆で、180°回転で正立する |
| ロボット基準への対応 | R_base←cam=R_base←tcp R_tcp←cam。正式の撮影／リーチング前姿勢では概ねカメラX→ロボット+Y、カメラY→+Z、カメラZ→+X |

RealSenseの軸定義は[公式SDK資料](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)、この実験の軸対応は保存hand-eyeと姿勢で確認。`coordinate_transform_check.csv`の対応成分は約0.99964,0.99963,0.99999。リーチング後はカメラも手先と回転するため固定の軸対応と決めつけず、実装は毎回のTCP姿勢で符号γを計算する。

【確認済み】表示180°回転、保存画像の上下、保存変換行列。【推定】カメラの上下逆取り付けという物理的説明はこれらと整合する。【未確認】取付け状態の独立した実測図面。本報告では重力方向そのものを計測したとは扱わない。

θは厳密にはカメラXY平面の計量的な投影角で、画像ピクセルへの2D PCA角や世界重力角ではない。fxとfyはわずかに異なるため、pixel軸の見かけ角と数学的に完全同一ではない。図は保存pc1のXY成分にfx/fyを適用して描いた方向で、位置依存の透視投影や新規直線フィットではない。180°回転は無向の傾斜自体の左右符号を反転させない。

## 変数一覧

| 値 | 意味・単位・基準 | 変換／用途 |
|---|---|---|
| `pc1_raw` | カメラ3Dの第1主成分、単位ベクトル、x≤0 | PCAから出力 |
| `roll_rad` / raw PCA roll α | カメラXY、+X基準、rad | atan2(v_y,v_x) |
| `raw_pca_book_roll_deg` | 同じαをdegree化 | workerの診断値 |
| `estimated_book_roll_deg` | attempts.csvの認識戻り値、degree | 生角α、報告θではない |
| `book_up_vector` | 長手軸をカメラ+Y向きへ固定、単位ベクトル | 75 mm目標点用 |
| `book_tilt_camera_xy_deg` | atan2(up_x,up_y)、degree | 旧認識集計。右正θと逆符号 |
| `adjusted_roll_rad/deg` | リーチングへ加える相対roll φ | 下記分岐 |
| `recognized_book_roll_deg` | workerで保存した相対φ、degree | reachingと補正計算に共用 |
| `reaching_roll` | ログの呼称、相対φ、degree | 別のPCA角ではない |
| `d_roll_rad` | move_to_targetに渡す相対φ、rad | リーチング前rollへ加算 |
| 指令TCP roll r_cmd | ロボット基準のEuler姿勢成分、rad | r_before+φ。他のpitch/yawは同じ |
| 実TCP roll r_actual | SDK readbackのEuler成分、rad | ±πの折返しを含む。差はwrapして比較 |
| 式(6)のφ | 上と同じ相対roll、数式内rad | cosの分母へ使用 |
| 論文θ | カメラXY、鉛直0、右正、degree又は数式rad | α mod 180−90。対象実験では−φ |

全113件でreaching前rollは−3.121042～−3.121036 rad（約−178.822°）。指令の絶対rollをφと呼ぶと約180°のオフセットを混入する。001-A1の例：α=95.479494°、θ=＋5.479494°、φ=−5.479494°、r_before=−3.12104 rad、r_cmd=−3.2166752194 rad、readback=＋3.06651 rad。同じ姿勢を±πの異なる表現で保存しているため、直接の引算で360°の誤差としない。

## 分岐と全範囲の注意

実装は次の分岐で、任意の生角にmodをかける実装そのものではない。

```latex
\phi_{\rm deg}=
\begin{cases}
90-\alpha_{\rm deg}, & \alpha_{\rm deg}>90,\\
-90-\alpha_{\rm deg}, & \alpha_{\rm deg}<-90,\\
0, & -90\le\alpha_{\rm deg}\le90.
\end{cases}
```

【確認済み】pc1_x≤0で非退化、水平境界を除く対象範囲ではθ=−φ。直立α=±90°はθ=φ=0。右傾斜20°ならα=110°,φ=−20°、左傾斜20°ならα=−110°,φ=＋20°。PCAの符号固定を外してα=80°を渡すと分岐はφ=0だがmod式はθ=−10°となり同値ではない。α=＋180°ではθ=−90°,φ=−90°でθ=−φが数値として成立しない（水平の±90°は同じ無向軸）。α=−180°ではθ=−90°,φ=＋90°。したがって「全ての実数角でθ=−φ」とは書かない。[境界表](angle_boundary_examples.csv)。

## 保存値からの極値

| 母集団 | 番号 | 生α [deg] | 右正θ [deg] | 旧認識出力 [deg] |
|---|---|---:|---:|---:|
| 認識100：最小θ | 0056 | −126.6559270628 | −36.6559270628 | ＋36.6559243138 |
| 認識100：最大θ | 0044 | ＋125.8836512338 | ＋35.8836512338 | −35.8836515825 |
| 正式100のA1：最小θ | 075-A1 | −113.2223451542 | −23.2223451542 | — |
| 正式100のA1：最大θ | 074-A1 | ＋116.6724991002 | ＋26.6724991002 | — |

旧認識値と−θの微小差は、保存float32 raw rollと正規化された倍精度book_upによるatan2の丸め差。2桁表示の違いの原因ではなく、掲載範囲の違いは符号による。

全113試行の極値も今回はA1と同じだったが、集計母集団を分けて計算した。`results.csv`の最終試行をA1として使っていない。

| 113試行の検証 | 一致数・最大差 |
|---|---|
| θ+保存adjusted | 113/113、7.16×10^−15° |
| 保存adjustedとrecognized | 113/113、0° |
| 指令TCP roll−リーチング前rollとφ | 113/113、0° |
| 補正計算の保存φとadjusted | 113/113、0° |
| 符号の不一致 | 0件 |
| 生角とattempts.csv | 113/113、0° |
| 指令TCPとreadback（wrap） | 最大5.18×10^−5°。外部姿勢計測ではない |
| 式(6)から補正要求値を再計算 | 113/113、0 mm |

## 式(6)との対応

```latex
\Delta s=\operatorname{sgn}(\gamma)
\frac{d_0 e_{\rm px}}{f_x|\cos\phi|},\qquad \phi=-\theta.
```

[tracking:706–708](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:706)が背表紙側端への符号付き**垂線距離**（pixel）をd0/fxでmmへ換算し、[worker:415–439](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:415)が|cosφ|で割り、hand-eyeから求めたカメラ+XのロボットY成分γの符号を掛ける。φは認識時の相対指令で、追跡終了時の画像直線角を再計算して代入していない。γは113件で0.905276～0.999997、保存変換行列からの再計算最大差7.77×10^−16。

cosの役割は、書籍長手方向に垂直なずれを補正移動方向の変位へ換算する傾斜補正。これは実装の幾何近似であり、固定d0、fx単独換算、γの大きさで割らず符号だけ使う点を含む。追跡姿勢・透視効果まで含む一般的な厳密3D式として証明したものではない。|cosφ|<0.5や|γ|<0.35は実装で停止する。

【確認済み】式の形は実装に一致。ただしΔsは計算された補正**要求量**。補正上限等で止めた試行も113件に含むので、113回すべての補正移動完了を意味しない。φ=−θなのでcosφ=cosθだが、定義を曖昧にする理由にはならない。

## 本文修正方針

**C案（B案に変換・符号を追記）を推奨。** A案は2D画像PCAや実測鉛直角を想起させやすく、B案だけでは符号規約が残る。

**III-A（日本語）**：背表紙点群の第1主成分をカメラXY平面に射影し，+X軸基準の角度αを求めた．書籍の傾きはθ=(α mod π)−π/2とし，鉛直方向を0，上端が右へ傾く方向を正とした．

**III-B（日本語）**：式(6)のφは，リーチング前の基準姿勢からの相対roll補正角であり，本実験の角度範囲ではφ=−θである．|cosφ|は背表紙に垂直なずれを補正方向の変位へ換算するために用いる．

**IV-E**：書籍の傾きθはカメラXY投影上の鉛直方向を0°とし，上端が右へ傾く方向を正とした．

**V-C / V-D**：認識評価100シーンのθは−36.66°～＋35.88°．実機実験100タスクの初回試行のθは−23.22°～＋26.67°．いずれも推定角。

**English**: The first principal component of the spine point cloud was projected onto the camera XY plane to obtain its angle α from the +X axis. The book tilt was defined as θ=(α mod π)−π/2, with zero denoting the vertical direction and positive values indicating a rightward lean of the book top. In Eq. (6), φ is the relative roll correction from the pre-reaching reference orientation; φ=−θ over the experimental angle range.

## 図

全て元の保存RGBを180°回転して表示。黄線は画像鉛直、水色は保存pc1のXY方向。認識評価のφは同じ式を適用した参照値で、実機で送った角度ではない。正確に0°の真値例ではなく、直立**近傍**の最小|θ|例を選んだ。

- [認識0027 直立近傍](figures/recognition_0027_near_vertical.png)、[0056 左](figures/recognition_0056_left.png)、[0044 右](figures/recognition_0044_right.png)
- [実機046-A1 直立近傍](figures/retrieval_046_near_vertical.png)、[075-A1 左](figures/retrieval_075_left.png)、[074-A1 右](figures/retrieval_074_right.png)
