"""Build the Japanese report from measured CSVs; no camera access."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'

def main():
    summary=list(csv.DictReader((ROOT/'capture_summary.csv').open()))
    get=lambda c,t:next(r for r in summary if r['condition']==c and r['frame']==t)
    pct=lambda x:f'{100*float(x):.3f}%'
    reps=[('A Viewer bag','realsense_viewer/extracted'),('B Python同等','python_viewer_equivalent'),('C 通常出庫','normal_retrieval/repeat_async'),('D 入庫統合','storage_integration/repeat_async')]
    steady=[]
    for label,c in reps:
        r=get(c,'t10');steady.append([label,f"{float(r['time_s']):.3f}",pct(r['raw_nonzero_fraction']),pct(r['raw_saturated_65535_fraction']),pct(r['final_nonzero_fraction']),pct(r['final_saturated_65535_fraction']),r['actual_exposure_us']])
    swept=[]
    for c,label,reference in [
        ('storage_integration/repeat_async','基準1280×720 / 6 FPS','D'),
        ('parameter_sweep/depth848_fps6','Depth解像度848×480','D; RGBは1280×720/6'),
        ('parameter_sweep/depth1280_fps30','Depth FPS=30','D; RGBは1280×720/6'),
        ('parameter_sweep/auto_exposure_off','AE無効 / 8500 us','D; AEのみ変更'),
        ('parameter_sweep/manual_exposure17000','露光17000 us','AE無効条件; 露光のみ変更'),
        ('parameter_sweep/manual_gain32','Gain=32','AE無効条件; Gainのみ変更'),
        ('parameter_sweep/laser300','Laser Power=300','D; Laserのみ変更'),
        ('parameter_sweep/emitter_off','Emitter無効','D; Emitterのみ変更'),
        ('parameter_sweep/preset_high_accuracy','Preset=3 High Accuracy','D; preset選択のみ。内部は複数設定が連動')]:
        a=get(c,'t0');b=get(c,'production_frame11');z=get(c,'t10')
        swept.append([label,reference,a['actual_exposure_us'],pct(a['raw_nonzero_fraction']),pct(a['final_saturated_65535_fraction']),pct(b['final_saturated_65535_fraction']),pct(z['raw_nonzero_fraction'])])
    report='''# 入庫統合Depth異常の原因調査・実機比較

調査日: 2026-12-05（JST）。対象: `/home/book/pro_book_SAM3/pro_hand_book_python`。

## 結論

**可視化だけの問題ではない。保存Depthと実際のPCA入力点群に異常値が残っていた。**

問題の保存データでは、全921,600画素の **71.0199%がZ16=65535**。選択書籍マスク26,228画素の **98.8867%が65535**。中央値±30カウントの抽出で残った25,936画素は全て65535で、保存されたPCA入力PLYの25,936点も **全てZ=65.535003 m** だった。

実機再現で確認した発生連鎖は、**低FPSで起動直後の露光が収束していないDepth → 欠損と少数の65535 → Hole Fillingの最遠値補完による65535の大面積への伝播 → 不適切な中央値を基準にした抽出 → 非ゼロだけを有効扱いする点群生成**。1280×720という解像度だけを原因にはできない。

最初に異常が観測できる段階は **センサから取得した未加工Z16**。広い赤色領域を作る大幅な増幅が最初に生じる段階は **Hole Filling**。Spatial/Disparity変換、uint8の可視化、mm/m変換で初めて65535が生成されたのではない。

過去15:42:07の撮影には「真の未加工Depth」と実露光の記録がないため、その瞬間の露光や欠損発生を直接遡及して確定することはできない。同じ設定・現在の固定姿勢で同じ異常伝播を再現したこと、保存データから実際の点群を再構成できたことを根拠とする。原始的なステレオ誤対応・IR画像の飽和などカメラ内部の原因までは確定していない。

![異常が発生・増幅する処理段階](figures/first_abnormal_stage.png)

## 1. 実施範囲と保全

- 実行したのはRealSense Viewer、カメラ専用の新規スクリプト、保存データ解析だけ。既存の統合・認識・ロボット・ハンドモジュールはimportも実行もしていない。
- マニピュレータ、ハンド、スペーサ、IAI、モバイルロボットへの通信・指令、サーボ切替、既存ROSノードの停止/再起動は行っていない。物体配置を変更する操作も行っていない。姿勢保持の独立したエンコーダ計測は行っていない。
- 既存SAM3サービスPID 5848、IAI ROSプロセスPID 741595は調査前後とも存在。カメラデバイスの競合使用は事前・終了時のfuserで検出されなかった。
- Viewerは既存設定JSONをコピーし、bubblewrapで元のパスへコピーをバインドした隔離環境で実行。元の設定・コード・画像への書込みを防止した。最初の録画は標準Documents保存先への書込みが阻止され失敗したため、解析用コピーの保存先のみ変更して成功した。
- 原本のソース7ファイル・Viewer設定のSHA-256、および問題撮影の全ファイルのSHA-256は調査前後で一致。`evidence/*integrity_after.txt`参照。開始時から多数の既存変更があるため、作業ツリー全体がcleanとは主張しない。
- カメラの初期設定は`evidence/camera_before.json`、設定試験後は`camera_after.json`、最終再撮影後は`camera_after_exact.json`。Stereo/RGB/Motionの読み取れた全option値が一致。Preset試験のadvanced JSONも復元後に完全一致。記録したdisparity shift=0、depth clamp min=0/max=65536、depth units=1000で、コンテナ用の短距離上限制限は設定されていない。`camera_restoration_validation.json`参照。温度等の読み値一致はこの比較時点に限る。

## 2. 対象コード経路

現在の入庫エントリは`Strage_integration_SAM3.py`（綴りはStrage）。`recognize_container_book()`の649行で共通の`run_capture_and_pca_sam3_refined_sam2_width()`を呼ぶ。通常出庫`Retrieval_integration_SAM3.py:1464`も同じ関数を呼ぶ。

1. `detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py:171-204`: 新規撮影先作成→共通取得→offline認識。カメラ関連に渡す引数はC/D同一。
2. `get_book_points_no_mask_merge_no_side_filter.py:653-754`: RGB/Depth双方1280×720、6 FPS、BGR8/Z16。10 framesを破棄し11回目のframesetを使用。RGBへalign後、共通Depthフィルタを適用。処理後のintrinsicsとscaleを保存。finallyでstop。
3. `get_book_points.py:71-94`: Depth→Disparity→Spatial(2, alpha=.5, delta=20, holes=0)→Depth→Hole Filling(default=1, farthest)。Decimationオブジェクトは2で構築するが適用しない。Temporal/Thresholdなし。
4. `get_book_points_sam3_refined_median_depth.py:550-559`: `after_init_depth.npy`を読み、同じ配列を`after_init_depth_raw.npy`へ保存し、`depth_raw_visualization.png`へ描画。**rawという名前でもalignとフィルタ適用後**。
5. `get_book_points_sam3_refined_sam2_width.py:65-76`: 現在のモードは`refine_only`。中央値平坦化モードではない。
6. `get_book_points_sam3_refined_median_depth.py:390-418`→`get_book_points.py:217-334`: 選択マスク内の非ゼロ中央値±30 rawで抽出。コンテナ用の絶対距離上限はない。
7. `get_book_points.py:2745-2780`: maskかつDepth>0を採用し、float64へ変換してscaleを一度だけ乗算。RGB座標系に対応したintrinsicsでxyz[m]へ投影。
8. `get_book_points_sam3_refined_median_depth.py:407-418`: RANSAC閾値8 mm、3点、1200反復→`pointcloud_sent_to_pca.ply`→PCA/把持幾何。65535で埋まった平面はRANSACだけでは除外できない。

入庫側固有の違いは保存先`BOOK_CAPTURE_ROOT=captures_strage`、OCR角度0°、target_height_m=0.1（通常0.075）など。これらはDepth取得処理の差ではない。現在の`organize_container_capture():609`は認識成功後にサブディレクトリへ移すが、問題撮影は直下にファイルがあり最終認識result JSONもない。現在ソースの成功時経路と過去実行の完了状態は同一と断定しない。

`Retrieval_integration.yaml`は統合動作で使うが、上記カメラ関数の解像度/FPS/10枚待機は関数の既定値。Preset/Laser/AE等はこの取得関数内で明示設定されず、デバイス状態に依存する。複数認識の長い全経路は実行しておらず、過去のカメラ状態競合は保存記録だけでは否定できない。現在経路は一回ごとstart/finally-stopで、Temporalオブジェクトを使わないため、その履歴の姿勢間持越しは当該経路にはない。

## 3. 撮影条件A–D

実機: **Intel RealSense D435I / serial 420122071084 / firmware 5.13.0.55**。Viewer 2.57.7、Python SDK 2.57.7.10387。

|項目|A Viewer|B Python Viewer同等|C 通常出庫カメラ再現|D 入庫コンテナカメラ再現|
|---|---|---|---|---|
|Depth|848×480 Z16 / 30 FPS|同左|1280×720 Z16 / 6 FPS|同左|
|RGB|1280×720 RGB8 / 30 FPS|同左|1280×720 BGR8 / 6 FPS|同左|
|Depth座標|native Depth|native Depth。比較用alignも別保存|RGBへalign後処理|同左|
|Preset|Custom=0|同左|同左|同左|
|Laser / Emitter|150 / Laser=1|同左|同左|同左|
|Exposure option / AE / Gain|8500 / on /16|同左|同左|同左|
|Depth Scale|0.0010000000474974513 m/count|同左|同左|同左|
|Decimation|on, magnitude=1|同左|適用なし|同左|
|HDR Merge|on（HDR sensorはoff）|同左|なし|同左|
|Disparity変換|on|同左|on|同左|
|Spatial|2 / .5 /20 /holes0|同左|同左|同左|
|Temporal|on, alpha=.4, delta20, persistence3|同左、各取得フレームへ連続適用|なし|なし|
|Hole Filling|off|off|on, mode1 farthest|同左|
|Threshold / rotation / sequence filter|off|同左|なし|同左|
|可視化|Jet, histogram equalization on; min0/max6 m設定|SDK colorizer同等＋共通表示|2–98 percentile TURBO＋共通表示|同左|

全条件の共通表示は **0.1–1.0 m固定、OpenCV TURBO、ゼロ黒、範囲外は表示上クリップ**。これは解析表示範囲であり、センサの保証精度や本番採用閾値ではない。65535は黒へ隠さず上限色になる。元配列をクリップしていない。Viewerはヒストグラム均等化がonなので0–6 m設定だけで線形色対応を解釈してはいけない。

**Exposureのoption値8500とフレーム実露光は別物**。後者は`frame_metadata_value.actual_exposure`で保存した。RGBのExposure/Gain/AE等も`camera_settings_comparison.csv`に全optionとして記録。Viewerの目視設定は`captures/realsense_viewer/07_controls.png`〜`10_colorizer.png`で確認できる。

AはViewer実録`20261205_160220.bag`と実画面スクリーンショット。bagをSDKでオフライン再生してRGBと数値Z16を抽出した。Aの処理済み画像は記録したViewer設定を再適用した再構成であり、Viewerの内部処理バッファそのものではない。bag開始前のTemporal履歴はなく、初回再構成に差が出る余地がある。Aのt0は**録画開始後**で、センサ起動直後ではない。

B/C/DはViewer終了確認後に順番に撮影。保存I/Oの影響を減らしたC/Dの再試行を`repeat_async/`に保存し主解析に使用。最初の同期保存試行も削除せず残す。時刻0は最初の取得可能フレームで、実際の到着はB約0.49秒、C/D約1.16秒。要求時刻と実測時刻を混同せず各metadata/CSVに記録した。frame11はAPIから受け取った11 frameset目で、センサの絶対frame numberとは別。

### 10秒付近の比較

'''+table(['条件','実時刻s','Raw非ゼロ率','Raw65535率','処理後非ゼロ率','処理後65535率','実露光us'],steady)+'''
![条件別RGB・共通Depth・ヒストグラム](figures/conditions_comparison.png)

A/Bの安定後Raw非ゼロ率は約81.8%、中央値は双方約326 mmで、数値分布は近い。初期の19%程度のB Raw非ゼロ率を、起動済みAと混同して「Python常時故障」と判断しない。C/Dの安定後Rawは約75.5%、align後は約94%、補完後は約99.9%となる。座標系・視野・補完の違う非ゼロ率をそのまま精度の優劣にしてはいけない。**補完値は実測点とは限らない**。

## 4. 異常段階の同一フレーム比較

D再試行の最初のフレーム（start復帰後1.165秒、実露光164822 us）ではRawの65535が1.365%、align後0.105%、Spatial/Disparity復帰後も約0.105%、Hole Filling後 **71.958%**。Rawの大部分は0で、最遠値補完がわずかな異常な大値をゼロ領域へ順次伝播した。

C再試行t0を保存データからSDK software_deviceで再構成し、通常列・spatial off・hole off等を同一フレームに適用した。t0/frame11/t10の通常列再構成は元の実機処理結果と**完全一致**。したがって以下の差は再撮影の揺らぎではない。

'''
    ab=list(csv.DictReader((ROOT/'filter_ablation.csv').open()))
    report+=table(['入力座標','一項目変更','非ゼロ率','65535率','非ゼロ中央値m'],[[r['alignment'],r['variant'],pct(r['nonzero_fraction']),pct(r['saturated_65535_fraction']),f"{float(r['p50_m']):.6f}"] for r in ab if r['frame']=='t0'])
    report+='''
Hole Fillingだけを外すと、拡大した65535領域が消え、元の欠損が残る。Spatialだけを外しても、Disparity領域処理を外しても拡大は残る。alignを外したnative側でも補完後65535が83.93%に達し、alignが必須の発生原因ではない。

Threshold 0.1–1 mを前置すると65535伝播は止まるが、補完後の値が正しいという保証はない。nearest補完も65535を完全除去しない。Temporal追加は単一保存フレームで履歴なしの限定比較で、連続Temporalの効果とは異なる。連続TemporalはA/Bで検証した。Decimation1はno-op。実機設定は変えず保存データで比較した。

## 5. 一項目ずつの撮影設定比較

'''+table(['変更','比較基準','初回実露光us','初回Raw非ゼロ率','初回最終65535率','frame11最終65535率','10秒Raw非ゼロ率'],swept)+'''
Depth FPSのみ30へ変えるとRGB6 FPSを維持したまま初回から正常域が多く、解像度のみ848へ変えて6 FPSを維持すると初期異常が残った。AE無効・8500 usでは同じ1280/6でも初回約75%のRaw非ゼロが得られ、65535の大面積伝播がなかった。露光/GAIN試験はAE offを共通基準とし、AE自動調整との同時変化を避けた。

Presetは単一UI項目だが複数内部パラメータが連動するため、個々の内部変数の因果分離には使わない。High Accuracyで65535が減っても有効画素が増えるとは限らず、初回Raw非ゼロ率は0.67%だった。Laser増加も初期異常を解消しなかった。新たな本番設定を推奨値として確定する試験ではない。

### 本番と同じ10枚破棄を厳密に再現した追加試験
+
+`scripts/exact_warmup_capture.py`はstart→10回wait_for_frames（この間にメタデータ読出し・フィルタ・保存を挟まない）→次framesetを採用→align/filterという本番順序だけを3回再現した。ここでもロボット/認識コードは一切実行していない。
+
+|試行|11回目受信時刻s|Depth実frame number|実露光us|Raw非ゼロ率|最終65535率|
+|---|---|---|---|---|---|
+|1|2.816|9|23441|37.871%|0%|
+|2|2.812|9|23441|38.191%|0%|
+|3|2.648|8|61774|13.718%|71.126%|
+
+**3回目で、問題保存の71.020%に近い広範囲65535を、本番の採用タイミングそのものでも再現した。** 3回目のRaw65535率0.845%、align/Spatial後0.417%が、Hole Filling後71.126%に増えた。単に「待機を省いた初回だけの現象」ではない。一方、3試行だけから障害発生確率を推定しない。11 frameset目でもDepth番号が8–9であることから、受信回数だけでは11個の異なるDepthフレームの取得も保証しない。
+
+![本番待機手順による再現](figures/exact_production_reproduction.png)
+
+### 時間安定性
+
![露光・有効率・飽和率の時間変化](figures/stability.png)

6 FPS/AE onの実露光は初期164822 usから、frame11付近23441 us、5–10秒付近およそ7 msへ低下。C frame11では5.25%の65535がまだ補完後に残った。D frame11で65535がなくてもRaw非ゼロは38.64%で、十分に安定した値とは言えない。**固定10枚破棄は安定性の保証にならない**。10秒で改善したという結果も、全環境で10秒固定が十分という保証ではない。

`frame_stability.csv`は取得時点間の共通有効画素での絶対差/中央値/RMSE、ゼロ領域変化、65535領域変化を記録。`late_book_roi_stability.csv`はalign座標で書籍内部の固定矩形（x=10–40%、y=20–80%）に対する5→10秒の中央値・絶対差・2標本標準偏差を記録した。これは手動診断ROIであり、SAM/GTの書籍セグメンテーションではない。不同解像度や座標系を無補正で画素差比較していない。連続全フレームの分散ではなく保存した時点間の変動である。

初期RGB/Depthは同一frameset由来でもtimestamp差が大きいことがあり、差を`capture_summary.csv`に記録した。時間待機だけでなく、frame numberの前進、RGB/Depthの時刻整合、露光・Raw品質の収束を確認するのが修正候補になる。

## 6. 保存済み異常データと正常例

対象フォルダの全ファイルを一覧・SHA・JSONキー・PNG/NPY/NPZのshape/dtypeまで確認した結果は`evidence/historical_file_inventory.json`。解析対象の3 NPYと選択マスク、PCA PLYを使用。正常比較例は`captures/retrieval/20261130_235751_live_sam3_refined_sam2_width/`。異なる撮影姿勢・日時なので画素単位の直接差分には使用しない。

|項目|問題の入庫保存|正常出庫保存例|
|---|---|---|
|Depth型/shape|uint16 /720×1280|同左|
|全体非ゼロ率|97.1794%|99.8560%|
|全体65535率|71.0199%|0%|
|全体非ゼロ中央値|65535 count|412 count|
|選択書籍内65535率|98.8867%|0%|
|選択書籍中央値|65535 count|410 count|
|PCA点数|25936|18843|
|PCA Z範囲|65.535003 mのみ|0.405–0.417 m|

異常例のマスク抽出を独立再計算すると、中央値65535、保持範囲65505–65565になり、保存されたmasked Depthと完全一致する。保存されたintrinsicsとscaleだけでxyzを再計算すると、保存PCA点群と最大差0.000000500 m以内で一致（PLY小数6桁丸め）。これは可視化画像を点群に入力したのではなく、異常なuint16 Depthを正しい単位変換で点群化していたことを示す。

`depth_raw_visualization.png`も現在の2–98 percentile TURBO式で**全画素一致**する。65535がp98を占めるため、本来数百mmの有効値が色範囲の低端に押しつぶされ、65535が高端の赤になる。異なる可視化は見かけを変えるが、元の65 m値は解消しない。ここにuint8→Depthへの逆流やscale二重適用は見つからなかった。

![過去データのヒストグラムと再可視化](figures/historical_depth.png)

別の`*_depth_masked_vis.png`は`get_book_points.py:321-330`の非ゼロmin-maxグレースケールで、raw可視化とは別式。65535だけなら全て黒になる。uint16のまま255倍する実装は幅の広い値域でオーバーフローし得るが、これは今回の元Depth65535発生原因ではない。

## 7. 原因候補の順位・除外事項

1. **最有力: 6 FPS/AE onの初期過渡と不十分なウォームアップ。** 0/1/3/5/10秒の段階、FPSのみ変更、AEのみ変更で改善の対応を確認。過去撮影の実露光は未保存なので過去瞬間の直接証明ではない。
2. **確定した増幅機構: Hole Filling farthest。** 同一フレームでon/off差を確認し、SDK再構成も完全一致。ローカル`librealsense/src/proc/hole-filling-filter.cpp:22`でdefault=farthest、同`.h:87-122`で周辺の大値をゼロへ書き込み、その値が後続画素へ伝播し得る。
3. **確定した下流防御不足: 65535/絶対距離を棄却せず中央値・点群化。** 保存masked Depth、再計算、PLYが一致。RANSACも巨大な平面を通す。
4. **副次的な見かけ: percentile TURBOとViewer histogram Jetの差。** 再描画で確定。ただしDepth異常を説明し尽くす原因ではない。
5. **残る環境候補: 最小測距距離、表面反射、遮蔽、IRパターン。** 近距離/視野差が定常Raw欠損に影響する余地はあるが、配置不変で待機/FPS/AEだけにより大きく改善したことから今回の広範囲65535の唯一原因ではない。IRストリーム・照度・独立距離基準は今回未取得。カメラ移動や照明・物体変更はしていない。

「1280×720への不適切なOpenCVリサイズ」「単位変換の二重適用」「可視化用uint8を点群へ利用」「入庫だけの棚用絶対距離閾値」「Temporal履歴の持越し」は、今回対象の共通コード経路と保存データでは原因として支持されなかった。サーボ/ロボット幾何や制御動作の成否は評価していない。

解像度848×480と1280×720は主に**要求したネイティブDepthストリームが違う**。Bの補助alignは848×480→RGB1280×720への再投影だが、C/Dは最初からDepthも1280×720。alignは同じ配列サイズでも視野・画素対応を変える。通常経路にcv2.resizeによるDepth補間はない。align前のDepth fx≈645とalign後RGB fx≈912を混同せず、処理後profileのintrinsicsを使用している。

メーカー資料でもD435の推奨Depth解像度を848×480とし、露光不良がDepth品質を損ねること、解像度が最小動作距離に影響することを説明している。ただし資料の一般論から今回の原因を断定していない。[RealSense公式調整資料](https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance/)／[公式Hole Filling実装](https://github.com/realsenseai/librealsense/blob/master/src/proc/hole-filling-filter.cpp)。参照日2026-12-05。実行SDKとローカルソースの版差の一般的な可能性は、今回の画素一致検証で補っている。

## 8. 修正候補（未実施）

|優先|ファイル・関数・行|具体的方針|
|---|---|---|
|1|`get_book_points_no_mask_merge_no_side_filter.py:653`, `capture_rgbd_once_no_mask_merge_no_side_filter`; 待機679–681|固定10枚のみを採用条件にせず、最小経過時間＋Raw非ゼロ/65535率＋露光変動＋フレーム更新/時刻差を複数フレームで検査。不合格時は認識へ進めず、有限時間で撮影失敗にする。値は別途評価して決定。|
|1|`get_book_points.py:71`, `depth_filter_like_viewer`; hole生成83/適用92|真のRaw/align済み/各filter出力を分離保存。測定点群用のHole Fillingを外す、または有効性マスクを保持して補完画素を幾何入力から除外。遠値を先に棄却する案も比較する。単にnearestへ変更だけでは不十分。|
|1|`get_book_points.py:217`, `save_masked_and_cropped`; 中央値282–299|65535/非有限/用途の物理範囲外を中央値から除外。最低実測画素数・比率を満たさない場合は失敗を返す。誤中央値±30による誤平面保持を防ぐ。|
|1|`get_book_points.py:2745`, `_mask_depth_to_points_uv_for_plane_filter`|Depth>0だけでなく品質マスク・物理範囲・65535棄却を共通化。PCA前にも妥当なZ/形状の条件を入れる。|
|2|`get_book_points_no_mask_merge_no_side_filter.py:656-672`|D435iの848×480/30 FPSや1280×720/30 FPSを認識精度・同期・負荷と共に評価し、明示設定化。既定値を直ちに変更する提案ではない。|
|2|`get_book_points_sam3_refined_median_depth.py:227`, `_save_depth_visualization`; 550–559|raw命名を段階に合わせる。固定mスケール、色バー、ゼロ/65535の区別、percentile範囲数値を併記。uint16実データを別保存。|
|2|`get_book_points.py:321-330`|masked可視化の乗算前にfloat/uint32へ変換。可視化のみの候補であり元Depth修正とは分離。|

これらは通常出庫と入庫が共有する関数なので両方へ影響する。今回は本番コード・設定を変更していない。残る確認は、承認された修正後に保存データで同一不良値が点群へ渡らないこと、カメラ単体で複数回起動・異なる照明/距離でも品質ゲートが機能すること、独立した距離基準による正確さの検証。ロボット動作試験は含めない。

## 9. 成果物と再現上の制約

- `depth_pipeline_comparison.md`: 経路・段階・単位・設定の比較。
- `depth_statistics.csv`: 非ゼロ/ゼロ/65535/解析範囲内率、最小最大、平均、標準偏差、パーセンタイル、最頻値、書籍/左右領域。
- `camera_settings_comparison.csv`: 全sensor/filter optionの縦長表。`camera_settings_overview.csv`: 条件別要約。
- `capture_summary.csv`, `frame_stability.csv`, `late_book_roi_stability.csv`, `filter_ablation.csv`: フレーム品質・露光・時間差・変動・一項目比較。
- `captures/realsense_viewer`: 実画面、bag、設定コピー、抽出RGB-D。`python_viewer_equivalent`, `normal_retrieval`, `storage_integration`: 各時点のRGBと全段階NPY/PNG、メタデータ。
- `captures/intermediate_depth/historical_storage`: 保存済み選択マスクから厳密再構成した点群入力・xyz・一致検証。
- `captures/parameter_sweep`: 一項目ずつの実機設定変更と、保存同一フレームのfilter ablation。
- `figures`: 共通比較、異常発生段階、安定性、過去ヒストグラム、個別再可視化。
- `scripts`: カメラ専用取得・Viewer操作補助・保存解析・レポート生成。`evidence`: 保全SHA、設定前後、全ファイル目録、環境。

有効率は混同しないよう、`nonzero_fraction`（従来の>0）、`zero_fraction`、`saturated_65535_fraction`、`plausible_0p1_1m_fraction`を分けた。0.1–1 m内であっても実測の正確さを保証しない。マスク後の全画面非ゼロ率は書籍面積に依存するため、書籍ROI内の率を併用する。

初回B/C/DのDisparity中間配列はSDK bufferがuint32として露出したまま保存された。32bitのビット列は保存されており、IEEE-754 float32として解釈した別成果物を`intermediate_depth/disparity_float32/`へ出力した。元NPYは保持し、対応は`disparity_interpretation.json`。以降の取得スクリプトはfloat32として保存する。これは中間記録の型解釈であり、SDK内filter計算とZ16結果は影響を受けていない。Disparity画像は距離画像ではないため別スカラー表示とする。

ライブ撮影ではSAM/OCR再認識を実行していない。`07_pointcloud_input_roi_proxy`は固定矩形によるカメラ処理診断で、実際に選択された書籍の点群という意味ではない。実際の認識マスクと実PCA入力については過去保存データで厳密検証した。マスク後の実装通りのmin-maxグレースケール画像も`*_existing_grayscale.png`として別保存し、過去保存画像とは画素一致を確認した。ライブ段階の「距離制限」はこのROI中央値±30の再現、カメラ全画面への固定棚距離閾値は存在しない。

単一場面・順次撮影なので全条件が同じセンサフレームではなく、撮影順・温度等を完全ランダム化した統計試験でもない。Aの実処理画像、Temporal履歴、ライブ書籍の真のGT、IR画像、過去瞬間のRawは未取得/未保存として区別する。許可された範囲内で原因の主要連鎖を特定し、未確認事項を上記に残した。
'''
    (ROOT/'REPORT.md').write_text(report)
    pipeline='''# Depthパイプライン比較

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
'''
    (ROOT/'depth_pipeline_comparison.md').write_text(pipeline)
    print('REPORT.md and depth_pipeline_comparison.md written')

if __name__=='__main__':main()
