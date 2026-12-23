# Depthパイプライン比較

詳細・測定値・制約は[REPORT.md](REPORT.md)。パスの基準はプロジェクトルート。

|段階|A/B Viewer系|C/D 共通カメラ経路|保存名/単位|
|---|---|---|---|
|センサ取得|848×480/30 FPS|1280×720/6 FPS|`01_raw.npy`: uint16 Z16 count|
|RGB|1280×720/30 FPS RGB8|1280×720/6 FPS BGR8|PNG出力はOpenCV BGR→PNG標準色|
|align|標準出力にはなし; 比較用に別実行|RGB座標へalign|`02_aligned.npy`: uint16 count|
|Decimation|magnitude1; no-op|構築2だが未適用|`03_decimation.npy`|
|HDR Merge|有効; sensor HDR off|なし|`03_hdr_merge.npy`|
|Depth→Disparity|nativeフレーム|alignedフレーム|`03_disparity.npy`: float32 disparity buffer|
|Spatial|2,.5,20,holes0|同左|`03_spatial.npy`: float32 disparity|
|Temporal|.4,20,persistence3,連続履歴|なし|`03_temporal.npy`: float32 disparity|
|Disparity→Depth|有効|有効|`03_depth_from_disparity.npy`: uint16 count|
|Hole Filling|無効|mode1 farthest|`03_hole_filling.npy`: uint16 count|
|カメラ最終|native座標|RGB座標|`04_final_camera.npy`: uint16 count|
|全画面距離制限|なし|なし|本番Threshold filterなし|
|単位変換（診断）|scaleを一度乗算|同左|`05_meters.npy`: float64 m|
|可視化|Jet histogram equalization|2–98 percentile TURBO|PNG/BGR uint8; pointcloudへの入力禁止|
|対象領域抽出|Viewer自体にはなし|SAM選択マスク内の非ゼロ中央値±30 count|ライブは`07_pointcloud_input_roi_proxy.npy`で手動ROIによる代理。実保存マスクはintermediate_depth/historical_storage|
|幾何用単位変換|なし|float64 Z16×depth_scale; RGB intrinsicsでxyz|過去保存の再構成は`04_pointcloud_depth_m.npy`,`05_pointcloud_reconstructed_xyz_m.npy`|
|RANSAC/PCA|なし|8 mm plane RANSAC→PCA|既存recognitionは実行せず、実PLYの解析のみ|

共通可視化は0.1–1.0 m/TURBO/invalid0黒。Disparityは距離ではないので別scalar表示。初回記録のuint32 DisparityはIEEE754 view(float32)で別保存した（REPORT制約参照）。

## 呼出しとソース行

`Strage_integration_SAM3.py:649` / `Retrieval_integration_SAM3.py:1464`
→ `get_book_points_sam3_refined_sam2_width.py:190`
→ `get_book_points_no_mask_merge_no_side_filter.py:653`
→ `get_book_points.py:71`
→ 保存 `after_init_depth.npy`
→ `get_book_points_sam3_refined_median_depth.py:550-559`
→ `get_book_points.py:217` mask/median範囲
→ `get_book_points.py:2745` xyz
→ `get_book_points_sam3_refined_median_depth.py:407-418` RANSAC/PCA用PLY。

C/DのDepth処理差はない。入庫のOCR0°、保存先、target_height_m=.1はDepth処理の変更ではない。通常はtarget_height_m=.075。今回の機種・serialはライブで確認し、既存取得関数はserial指定をしない。今回診断スクリプトは誤デバイス選択防止のためserialを固定した。

## 最初の異常と増幅

Rawから65535と多数の0を観測。align/Spatial後には少数だった65535がHole Fillingにより広範囲へ伝播した。保存済み実書籍では中央値65535±30が異常値だけを残す。scaleは一度だけ適用され、65535→65.535003 mとなり保存PLYと一致。

Native DepthとRGB aligned Depthは同じサイズでも別の座標系。Depth848→RGB1280はalignによる投影だがC/DのDepthは元から1280。cv2.resizeによる補間は対象経路にない。intrinsicsは出力profileから取得している。
