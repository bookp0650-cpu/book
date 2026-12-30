# Depth scaleと30 counts

## 保存記録で確定できる換算

【確認済み】認識評価100件と正式113件の保存scaleは全て同じ。

| 項目 | 保存値からの計算 | 論文での表記 |
|---|---:|---|
| s [m/count] | 0.0010000000474974513 | 0.001 |
| 1 count [mm] | 1.0000000474974513 | 1 mm |
| 30 counts [mm] | 30.00000142492354 | 30 mm |

末尾の差は保存された浮動小数scaleの表現に由来する。距離センサの精度がnm単位という意味ではない。

```latex
1\ {\rm count}=1000s\ {\rm mm},\qquad
\tau_d=30\times1000s\ {\rm mm}\simeq30\ {\rm mm}.
```

## scaleの来歴

**正式113件【確認済み】**：[experiment_recognition.py:44–103](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_recognition.py:44)はcolor BGR8とdepth Z16を1280×720,6 fpsで有効にし、10フレームを捨て、Depthをcolorへalign、保存前フィルタを実施する。その後`profile.get_device().first_depth_sensor().get_depth_scale()`を73–75行で取得し、camera_intrinsicsと撮影metadataへ保存、同じ値を認識へ渡す。各試行の`realsense_capture_metadata.json`にはD435I、uint16、`meter per Z16 count`、上のscaleが記録される。113/113でcamera_params、camera_intrinsics、撮影metadataが一致。

**認識100件【確認済み】**：[evaluate.py:152–178](/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/evaluate.py:152)が`captures/thesis/ret/camera_intrinsics.json`からscaleを読み、元の`NNNN_depth_filtered.npy`をコピーして認識に渡した。100件すべてで評価時camera_params、コピーcamera_intrinsics、元`NNNN_metadata.json`のscaleが一致。元撮影metadata例：[0001_metadata.json:3–7](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/ret/1/0001_metadata.json:3)。元撮影日時は2026-10-05、評価実行日は2026-12-11であり、撮影と評価の日付を混同しない。

**depth_units設定【確認済みの探索範囲】**：対象の実行経路では`rs.option.depth_units`へのset_optionはない。実際の取得値を読む設計である。センサがこの設定になった過去の設定操作、装置外の設定履歴は【未確認】。D435iの一般的な工場既定値は今回の結論の根拠にしていない。

## ファイルと処理段階の単位

| 保存物／段階 | 形式・単位・注意 |
|---|---|
| 元評価入力 `NNNN_depth_filtered.npy` | uint16,1280×720、device counts、color整列・撮影時filter済み |
| 正式 `after_init_depth.npy` | uint16,720×1280配列、color整列・spatial/hole filling等処理後のcounts |
| `after_init_depth_raw.npy` | 認識入口の上記配列の保存コピー。213/213でafter_init_depthと一致。「raw」は未整列・未フィルタのsensor rawを保証しない |
| `refine_only_median_depth_filter_depth_masked.npy` | uint16 counts、選択マスク外／中央値帯外を0。距離換算なし |
| `pointcloud_sent_to_pca.ply` | カメラXYZ、m。中央値帯選別とRANSAC後。ASCII出力の丸めあり |
| `point_3d`などJSON | m。生Z16 countに保存scaleを掛けてからXYZ化 |
| 色付けDepth PNG | 表示用の正規化画像。countsやmmを直接読めない |

raw depthとaligned depthは座標対応の違いであり、alignでcountの物理単位をmmへ変えるわけではない。保存／読み込みではnp.save/np.loadのみで単位変換しない。距離換算は[get_book_points.py:2764–2779](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:2764)の`z = depth.astype(float64) * depth_scale`、`x=(u-cx)/fx*z`, `y=(v-cy)/fy*z`で行う。

## 閾値の実体

対象関数は保存`get_book_points.save_masked_and_cropped`（217行）。引数`z_tolerance_raw=30`。正式の`experiment_width`→`experiment_median._depth_and_pca`は`depth_merge_tolerance_raw=30`を`z_tolerance_raw=int(...)`として渡す（[402–413行](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:402)）。この変数名にmergeとあっても、今回調査したDepth中央値帯の使用箇所を別に確認した。

対象モードは全213件`refine_only`。`depth_reference_mask01`を指定せず、**refined書籍マスク全体の非零Depth**を参照する。関数の一般コメントにOCR領域中央値と書かれていても、この呼出経路ではOCR領域を中央値計算に指定していない。

[261–288行](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:261)の処理は

```python
selected_nonzero = depth_masked[depth_masked > 0]
ref_values = selected_nonzero
z_med = int(np.median(ref_values))
z_min_keep = z_med - 30
z_max_keep = z_med + 30
keep = (depth_masked >= z_min_keep) & (depth_masked <= z_max_keep)
```

したがって境界を含む**30以下**。帯幅全体は60 countsで、30 countsは中央値から片側の許容差。0は点群化時も除外される。中央値が半整数ならintで0.5 count下へ切捨てる仕様だが、今回213件の中央値はすべて整数で、この差は生じていない。

この中央値帯は全画素を中央値に置換する処理ではない。`depth_flattening_result.enabled=false`で、残った画素の元のcountsを維持する。`depth_flattening_result.json`のmedian欄nullはscaleや中央値選別未実施の意味ではなく、呼出し側が`median_depth_raw`を参照するのに実際のinfoキーは`z_median_raw`であるためである（m:445–446付近／g:297）。今回の中央値は保存入力から独立に計算した。

## 平滑化・補完との順序

正式撮影：align→depth-to-disparity→spatial(magnitude=2,alpha=0.5,delta=20)→disparity-to-depth→hole filling→uint16保存→書籍マスク→中央値±30 counts→3D化→RANSAC(8 mm)→PCA。decimationはオブジェクトを作るがprocessしていない。temporal filterはこの関数にない。根拠：[get_book_points.py:71–93](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:71)。spatialのdelta=20、RANSACの0.008 m、中央値帯30 countsは別パラメータ。

認識評価：保存済みfiltered Depthをそのまま使い、RealSense filterを再適用しない（`evaluation_manifest.settings.no_extra_realsense_filter=true`、evaluate.py:128–131）。両者は同じ中央値帯を使うが、実機は撮影時にfilter、評価はfilter済み画像の再利用という段階差がある。`measured_only`経路を今回の実験に当てはめない。

## 数値照合

全213件の保存Depthとrefined maskから、中央値と包含帯を独立に再計算した。保存masked Depthとの配列一致は **213/213、相違画素0**。入力dtypeは全件uint16。元評価入力と評価時入力は100/100一致。scaleの例外・閾値による出力の不一致は見つからなかった。

保存目標点のuvでDepthを読み、Z=count×scaleと比較したところ **213/213で差0 m**。逆算したZ/countも同じscaleに一致。これは同じ係数を用いて作られた結果の**内部整合性**であり、独立した距離標準による実測検証ではない。

例：正式001-A1の目標点Zは0.4310000204714015 m、元Depthは431 counts。431×0.0010000000474974513が一致する。全一覧は[depth_scale_check.csv](depth_scale_check.csv)。

## 論文修正案と必要な確認

**表II Value**：`30 mm (30 counts)`。単位換算済みの物理量として30 mmと記載して問題ない。

**IV-A（日本語）**：Depth値の1 countは1 mmに対応し，中央値からの許容差を30 mm（30 counts）とした．

**English**: One depth count corresponded to 1 mm; the allowable deviation from the median depth was 30 mm (30 counts).

**III-Aを厳密化する場合**：補正後の書籍マスク内の非零Depthの中央値を整数化し，そこからの偏差が30 counts以下の非零画素を採用した．ページ制限が厳しければ、全対象で中央値が整数だったため既存の中央値説明とIV-Aの追記で足りる。

【未確認】外部測距による絶対深度精度と、撮影前に誰がdepth_unitsを設定したか。単位を説明するための追加接続は不要。より強い履歴証拠が必要なら当時のRealSense設定エクスポート／撮影ログを確認する。現在のカメラへ接続して値を読むことは過去の設定の証明にはならず、今回は実施していない。

**τdとd0は別。** τdは認識点群のDepth外れ値を除く許容差30 mm。d0=185 mmはリーチング後のpixel誤差換算に使う固定仮定距離で、センサのDepth scaleでも、中央値帯でもない。
