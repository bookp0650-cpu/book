from pathlib import Path
import csv,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def load(n):return list(csv.DictReader(open(ROOT/n)))
def val(r,k):
    try:return float(r[k])
    except:return float('nan')
def med(rows,k):return float(np.nanmedian([val(x,k) for x in rows]))
def mx(rows,k):return float(np.nanmax([val(x,k) for x in rows]))
def mn(rows,k):return float(np.nanmin([val(x,k) for x in rows]))
def main():
 d=load('depth_filter_comparison.csv');g=load('geometry_comparison.csv');s=load('frame_stability.csv');conditions=['A','B','C','D','E','A_clean']
 stable=lambda rows,c:[r for r in rows if r['condition']==c and r.get('tag') in ['frame_t5','frame_t10']]
 table=[];delta=[];time=[]
 changes=load('evidence/paired_geometry_changes.csv')
 for c in conditions:
  a=stable(d,c);b=stable(g,c);ss=[r for r in s if r['condition']==c and r['stable_window']=='True']
  table.append(f"|{c}|{med(a,'valid_measured_origin_ratio')*100:.3f}|{med(a,'newly_filled_pixels'):.1f} / {mx(a,'newly_filled_pixels'):.0f}|{med(b,'points'):.1f}|{med(b,'inliers'):.1f}|{mn(b,'inlier_ratio')*100:.3f}|{med(b,'residual_rms_mm'):.4f}|{mx(ss,'target_displacement_mm'):.3f}|{mx(ss,'roll_change_deg'):.4f}|{max(abs(val(x,'width_change_mm')) for x in ss):.4f}|")
  cc=[x for x in changes if x['condition']==c and (x['frame'].endswith('_t5') or x['frame'].endswith('_t10'))]
  if cc:delta.append(f"|{c}|{mx(cc,'target_distance_from_C_mm'):.3f}|{max(abs(val(x,'roll_minus_C_deg')) for x in cc):.4f}|{max(abs(val(x,'width_minus_C_mm')) for x in cc):.4f}|")
  time.append(f"|{c}|{med(a,'filter_ms'):.3f}|{med(b,'geometry_ms'):.3f}|{'画像全体1回' if c in ['A','B','A_clean'] else '1マスクごと'}|")
 ranges=load('evidence/range_sensitivity.csv');keys={}
 for r in ranges:keys.setdefault((r['frame'],r['book']),[]).append(int(r['retained']))
 different=sum(len(set(v))>1 for v in keys.values())
 scope=json.loads((ROOT/'evidence/scope_comparison.json').read_text());sc=[x for x in scope if x['frame'].endswith('_t10') or x['frame'].endswith('_t5')]
 orig=json.loads((ROOT/'evidence/retrieval_range_survey.json').read_text());cont=json.loads((ROOT/'evidence/container_range_survey.json').read_text())
 survey_normal=(min(x['percentiles_raw'][0] for x in orig),max(x['percentiles_raw'][-1] for x in orig))
 survey_container=(min(x['percentiles_m'][0] for x in cont),max(x['percentiles_m'][-1] for x in cont))
 text=f'''# Book spine領域のDepth後処理・追加比較

調査日: 2026-12-05。対象: `/home/book/pro_book_SAM3/pro_hand_book_python`。

## 結論

**第一候補は条件C: RGBへのalign → 異常値除去 → 固定したBook spineマスク内の実測Depthで時間・空間品質判定 → 中央値±30 raw → 点群 → RANSAC → PCA・把持点・幅。Spatial/Hole Fillingは常用しない。** 品質判定にはマスク内のフィルタ前Depthを用いる。条件D/Eを既定処理へ追加するだけの改善は今回得られなかった。

安定後の9冊×4フレーム=36件で、Cの有効実測率は最小95.113%、点群は最小20,424点、RANSACインライア率は最小99.638%。全36件で現在の幾何計算の前提を満たした。Spatialによる残差の小さな低下はあるが、把持点の時間変動は改善せず、補完は不要だった。**GTがないため、これは点群の充足性・再現性の評価であり、真の位置・姿勢・幅の精度保証ではない。**

通常出庫の真のフィルタ前データは今回の選定資料では確認できなかった。通常出庫への全面的な無影響、異なる場面すべてでの共通化までは未検証。既存本番コードは変更していない。

![安定時の全条件比較](figures/stable_summary.png)

## 1. データと比較単位

- 主比較: 前回 `storage_integration_depth_diagnostics_20261205/captures/normal_retrieval/repeat_async` と `storage_integration/repeat_async` の各6フレーム、および `parameter_sweep/exact_10_discard_repeat1..3` の各1フレーム。計15フレーム。**フォルダ名normal_retrievalも撮影対象はコンテナ**であり、書架画像ではない。
- 主比較の入力は `02_aligned.npy`。センサ未加工DepthをRGBへalignした直後、Spatial/Hole Filling前のZ16。native Depthからalignへの変化は前回調査を参照。
- 基準RGB: `normal_retrieval/repeat_async/frame_t10/rgb.png`。稼働済みの認識専用SAM3サービスへ保存RGBの推論を1回のみ要求し、9インスタンス全てを固定して評価。今回OCRやDepth依存のマスク再選択・再精製は行わない。全条件に同一RGB・同一マスクを使う。時系列も固定マスクを用い、SAM再推論の変動を除いた。
- 推論のscores、boxes、9マスク、モデル情報は `captures/container_masks/`。入力パス・intrinsics・scale・実時刻・露光は `captures/manifest.json`。9冊×15フレーム×7条件=945件。
- 補助対照: 通常出庫 `20261130_224404`、`20261130_230825`、`20261130_235751` の保存RGB、selected_mask_refined、after_init_depth。密に配架された正常書架の3場面。保存既存、C/D/E/F相当の追加操作を各5条件、計15件。**既に全画面フィルタ済みなので、Cの未加工実測のみという本来の条件を満たさない**。B/Aの再フィルタを行って未加工比較と見せることはしていない。実測/補完の原由が不明な指標はCSVで空欄。
- 合計960行のDepth/幾何比較。前回資料の矩形 `book_roi_proxy` は今回のBook spine評価に用いない。
- 空きが多いコンテナ、境界で書籍と背景の距離が異なる場面、書籍内の欠損は主比較に含む。正常出庫・密配架は補助対照に含むが、こちらの全条件の真の比較は未完。新しい配置は作っていない。

![固定した9マスク](captures/container_masks/overlay.png)

### 時間・位置合わせ

「t0」はAPI start復帰後約1.16秒、t1約1.31秒、frame11約2.81秒、t3約3.15秒、t5約5.15秒、t10約10.16秒。0秒そのもののフレームではない。t0/t1実露光164822 us、frame11/t3は23441 us、t5/t10は7113 usまたは7292 us。同一試行の5秒と10秒で露光が一致したため、この4フレームを安定後の主集計とした。exact10再試行3のframe11は2.648秒・61774 us。

RGBのECC平行移動照合では連続保存画像の推定ずれは0.06 px未満、相関0.989以上。明るさ変化が大きい初期画像では通常のLucas–Kanade追跡が失敗した値も保存し、これを物体移動と解釈しない。補正・再サンプリングはせず元のDepthとマスクを使った。ECCは画像上の対応確認であり、ロボットのエンコーダによる姿勢保持の証明ではない。

## 2. 現在の処理と独立再現

1. `get_book_points_no_mask_merge_no_side_filter.py:653-754` の `capture_rgbd_once` 系: RGB/Depth 1280×720、6 FPS、10フレーム破棄後取得、RGBへalign。
2. `get_book_points.py:71-94` の `depth_filter_like_viewer`: Depth→Disparity→Spatial(magnitude2, alpha0.5, delta20, holes0)→Depth→Hole Filling(mode1: farthest)。生成されるDecimationオブジェクトは未適用。Temporalはない。
3. RGBのSAM3、OCRによる選択、マスク精製。現在の正式経路は `get_book_points_sam3_refined_sam2_width.py:65-76` から `refine_only`。
4. `get_book_points_sam3_refined_median_depth.py:390-418` → `get_book_points.py:217-334`: マスク内非ゼロの中央値±30 rawを選択。現行は65535も中央値候補になり得る。
5. `get_book_points.py:2745-2780`: Z16×scaleを一度だけ適用し、RGB intrinsicsでカメラ座標xyz[m]。現行は非ゼロ・有限・正値だけでは65535を拒否できない。
6. 同:2784以降のOpen3D平面RANSAC: 距離8 mm、3点、1200反復。インライアをPCAへ渡す。
7. `get_book_points_sam3_refined_median_depth.py:435-455`: PCA第一軸からroll、底面0.5 percentileから所定高さの実点を把持点とする。候補帯±3 mm、必要時±5/8 mm。camera X最小点を選ぶため、小さなDepth変更でも選択点が跳ぶことがある。
8. `modules/sam2_compatible_geometry.py:313-358,371-447`: 固定マスクの2D PCA、長手方向8 pxスライス内のmin-max幅の中央値×代表Depth×焦点距離換算で最終幅。位置・rollは3D側を維持。

上記ファイルは `detection/pro_handbook/sam_py_demo/` 以下。数値専用のPCA・把持点・幅関数だけをASTで新規 `scripts/geometry_pure_snapshot.py` に抽出した。元モジュールや統合コードはimportしない。投影・中央値・RANSACの呼出しを独立スクリプトに再現し、seed=41、OMP/BLAS=1に固定。

SDK software_deviceによるAの再現は15/15フレームで保存済み `04_final_camera.npy` と完全一致。実カメラは開いていない。通常出庫3件では幅が保存値と完全一致、roll差は8e-6度未満。保存当時のtarget_heightは90 mmで、現在既定は75 mm。そのまま比較すると14–19 mmの差になるが、90 mmへ揃えた検算では把持点も全件完全一致した。主比較のコンテナには現行入庫の100 mmを使用。補助対照の条件間比較は全て75 mmで統一。`evidence/geometry_regression.json`参照。

書架側 `Storage_SAM3.py:2786-2794` も保存前に `legacy_geometry.depth_filter_like_viewer` を呼ぶ。`depth_u16_raw.npy`は後段のlegacy depth ignore前という意味で、名前だけでセンサ未加工と判断できない。

## 3. 条件・距離範囲

|条件|処理|補完値の扱い|
|---|---|---|
|A|現行全画面Spatial + farthest Hole Filling。異常除去なし|異常伝播を含め基準として残す|
|B|異常除去→全画面Disparity/Spatial/Depth。Holeなし|補完なし|
|C|異常除去→マスク内の正常なalign後実測のみ|補完なし|
|D|Cの実測画素だけをマスク考慮5×5メディアンで平滑化|元の欠損を保持|
|E|D＋限定した小穴の単発補完|別ラベルで保存|
|A_clean|異常除去だけ追加し、その後はAと同じ|異常除去の効果を分離|
|F_same_median_global|Dと同じメディアン、同じ5×5、同じ距離差制限でマスク外も参照|方式を同一にして範囲の効果を分離|

B〜E、A_clean、Fは、0・65535・非有限・0.1 m未満/2.0 m超を**最初に**除外。SDK後にも同じ検査を実施。これはこの近距離撮影群用の広い候補範囲で、一般的なRealSense保証範囲ではない。

範囲の根拠: 正常出庫10保存例のマスク内非ゼロ・非65535は{survey_normal[0]:.0f}〜{survey_normal[1]:.0f} raw（この系では約mm）、中央値397〜429 raw。コンテナ安定時18マスク観測の実測は{survey_container[0]*1000:.0f}〜{survey_container[1]*1000:.0f} mm。今回0.1–2 mはこれらを十分含み、背景との差を理由に0.3 m周辺だけへ狭めてはいない。0.05–1、0.1–2、0.15–3 mの感度比較では、138組中保持数が異なった組は{different}組。`evidence/*range*`参照。上限内の誤対応値はなお残り得るため、絶対距離だけでは十分でない。

D: 中心が正常実測のときだけ処理。マスク内の正常実測で中心との差≤10 mmの近傍を採用し、5点以上あれば中央値。無効値を0として平均せず、中央値計算から除外。元の欠損は埋めない。

E: 元値0の欠損成分のみ。8近傍連結面積≤9 px、マスク端から2 px以上内側、5×5内の元の正常実測≥12点、上下左右に支持、近傍max-min≤8 mmの場合だけ元の実測中央値を代入。65535や範囲外値の位置は埋めない。大穴・端の穴は維持。近傍参照はDで平滑化した値でも今回補完した値でもなく**元の正常実測**であり、連鎖しない。閾値は保守的な実験候補で、本番最適化済みとはしない。

比較画像は全てTURBO、0.1–1.0 m固定。解析の物理候補範囲0.1–2 mとは区別する。表示上限を超える値は上限色だが元数値は保持。由来図: 緑=正常実測由来（D等では平滑化済み）、橙=新規補完、黒=無効/外側、桃=異常。通常出庫補助図の緑は「保存入力由来」で実測とは断定しない。

## 4. 安定後の幾何と時間変動

以下の中央値は36件、時間変動は各試行5→10秒の18組。画素数はマスク面積で割る。RANSAC率は中央値±30 rawで残った点数を分母にする。

|条件|有効実測由来率中央値 %|補完点数 中央値/最大|点群数中央値|RANSAC後中央値|最小インライア率 %|残差RMS中央値 mm|把持点変動最大 mm|roll変動最大 deg|幅変動最大 mm|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

Cの平面残差中央値0.8043 mmに対しBは0.7566 mm、Dは0.7893 mm。平滑化は平面からのばらつきを多少減らすが、残差低下自体が真値への接近ではない。Cの把持点時間変動最大2.449 mmに対し、A/Bは5.232 mm、D/Eは3.442 mm。D/EがCより安定したという根拠はない。

同一フレーム・同一書籍のCとの差（最大絶対値）は次の通り。これはGT誤差ではない。

|条件|把持点差 mm|roll差 deg|幅差 mm|
|---|---:|---:|---:|
{chr(10).join(delta)}

幅が変わりにくいのは、マスクの画素幅が固定で、距離の代表値が1 raw単位の中央値であることにもよる。「幅変動0」は高精度の証明ではない。`geometry_comparison.csv`にxyz・長軸・平面法線・roll・幅、`frame_stability.csv`に共通有効画素の差・欠損XOR/共通割合・幾何変動、`frame_stability_summary.csv`に4観測の平均/標準偏差/範囲と実測画素の時間標準偏差を保存。

![安定フレーム、空き側の書籍](figures/normal_retrieval_frame_t10_book5.png)

## 5. 不安定Depthと棄却

起動初期36件でAの異常率最大99.088%、見かけの幅最大4777.9 mm。65535だけの平面はRANSACの残差が小さくても正しくない。**RANSACやPCAは異常Depthの代わりの検査にはならない。**

A_cleanは65535を全て除去できたが、初期画像で補完率最大97.392%、exact10再試行3では最大99.782%。同再試行の9冊すべてで計算上の幾何を返せても、ほとんどが補完で作られた値であり、認識成功と扱えない。異常除去のみではHole Fillingの広域推定を止められない。

B〜Eは全評価で異常値0。C/Dでは欠損を増幅せず、そのまま残す。Eの初期補完率最大0.155%、exact10再試行3最大0.243%で、大穴を無理に埋めなかった。これは元の不安定Depthを修復したという意味ではない。

![初期品質と補完の推移](figures/startup_quality.png)

### 品質判定の候補

フィルタ/補完の前の**対象Book spine領域**で判定する。画面全体の有効率は補助ログにとどめ、空きスペースを撮影失敗としない。

- 0、65535、非有限、候補距離外を最初に除去。元の実測有効率、異常率、ゼロ率を別々に保存。
- 仮の空間基準: マスク有効率≥60%、非ゼロ異常率≤1%、中央値選別後≥500点、RANSAC率≥80%、把持点/幅計算の成立。これらは本データでの棄却検証用で、量産仕様として確定しない。点数だけでなく長手方向10分割の支持率も `evidence/spatial_support.csv` に保存。実装時は底面・把持候補帯の支持欠落も拒否する。
- 時間基準: マスク内中央値変動≤3 mm、共通実測画素の差の中央値≤3 mm、有効率変動≤5 percentage points、実露光変動≤5%。固定10枚ではなく、少なくとも1秒を覆う連続した複数の**異なる**Depthフレームで確認する。
- 今回は保存間隔が疎なので、1秒以上離れた2標本による簡易判定を実施。18組の5→10秒比較が通過し、それ以前の比較は全て通過しなかった。これはオンラインの3フレーム以上の連続品質判定を実証したことにはならない。判定が安定しなければ有限時間で撮影失敗を返す。フィルタを強めて成功扱いにしない。
- センサ露光が落ち着いても対象マスク内の欠損/変動が悪ければ棄却する。逆に画像全体に空間が多いだけでは棄却しない。必要ならマスク推論は安定RGBに1回、その後短い同姿勢Depth窓で品質確認する。

## 6. 境界・処理範囲・通常出庫

境界はマスク内3 px帯。書籍内部の中央値から30 mm超離れた有効値は、安定36件合計でA/A_clean=2940、B/C/D=914、E=915画素。Aの補完により境界付近の大きな距離差を持つ画素が増えた。これらは既存中央値ゲートで多くが除かれるが、補完を正当化する根拠にはならない。

![境界分布](figures/boundary_distribution.png)

Cにも914画素あるため、align時の対応ずれ、元のステレオ誤対応、SAM境界の含み方など、後処理以前の混入候補は残る。30 mm差の指標はGTによる背景ラベルではなく、斜面/形状差も含み得る。**マスク内処理は外側から新しく値を持ち込むことを防ぐが、既にマスク内に入った誤Depthを全て修正するわけではない。**

DとFは同一方式・同一パラメータなので範囲だけの対照。安定時に範囲の違いで変わった画素は1書籍観測あたり{min(x['same_filter_scope_different_pixels'] for x in sc)}〜{max(x['same_filter_scope_different_pixels'] for x in sc)}画素、最大差{max(x['max_scope_delta_mm'] for x in sc):.1f} mm。大きな奥行差は両者の10 mmゲートでも抑制されるため、A対Dの全差をマスク範囲だけの効果としない。人工fixtureではマスク外の距離を変更してもD/Eが不変、ゼロ平均なし、大穴維持、65535不使用、深度段差のある穴の棄却、補完非連鎖を確認した。これは実測精度のGT試験ではなく実装上の制約試験。

正常出庫3保存例では異常除去だけのC相当は元の保存Depthと同じ。D/E追加でも把持点差0 mm、幅差0 mm、roll差最大0.000519度。これは**既に平滑化/補完された入力への追加操作の影響が小さかった**ことだけを示す。過去の補完を取り消せないので、通常出庫でSpatial/Holeを外しても同じ精度になるとは結論しない。GT寸法/位置姿勢の対応記録は本選定データで確認できず、誤差表は作成していない。

## 7. 処理時間

保存I/O、モデル推論、カメラ起動を除く実測wall time。Python数値処理、単一スレッド設定。各条件1回/標本の中央値であり、厳密な性能ベンチマークではない。

|条件|Depth処理中央値 ms|後段幾何中央値 ms/書籍|Depth時間の対象|
|---|---:|---:|---|
{chr(10).join(time)}

A/B/A_cleanのDepth時間を9冊分に重複加算しない。Cの処理時間は今回マスク選別部分で、全画面の共通異常値検査は事前計算のため含まない。D/Eも共通前処理を含まない。Fは画像全体の値を参照するが計算対象はマスク内だけ。D/Eが高速であるという主張はせず、不要な演算を足す利点が今回なかったと解釈する。SAM3固定マスクの取得は一回約0.25秒、各Depth条件の時間には含めない。

## 8. 質問への回答

|質問|回答|
|1 Spatialは必要か|今回の安定したコンテナ9冊では不要。平面残差の僅かな減少に対し、位置の時間安定性は改善しない。すべての書架場面へ一般化は未検証。|
|2 Hole Fillingは必要か|不要。安定時の点数は十分で、初期の異常伝播・広域の推定値生成のリスクが明確。|
|3 実測だけで十分か|今回の安定36件は全て十分。初期フレームは不足があり、品質判定して待機/棄却すべき。|
|4 マスク内処理で混入を抑制できるか|マスク外から平滑化/補完で持ち込むことは防げる。元からマスク内にある誤対応は残る。D/Eで精度向上したというGT証拠はない。|
|5 幾何への影響|幅/roll差は小さいが、把持点は同フレームC比最大A/B5.569 mm、D/E3.098 mm変わる。Cの時間変動が最大値では最小。|
|6 共通化できるか|「異常除去→マスク内実測→品質判定→現行幾何」という設計は共通候補。通常出庫の未加工Depthでの前向き検証前に本番共通化を確定しない。把持高さは用途別に維持。|
|7 取得時の品質判定|全画面率でなく対象マスクの実測率・異常率・空間支持・時系列のDepth/露光安定性。補完後の率を判定に使わない。|
|8 最終推奨|条件Cを第一候補。Dは将来GT付き比較で必要性が確認されたときのみ。Eや全画面Holeを常用しない。|

## 9. 修正候補（今回は未変更）

|ファイル・関数|具体的方針|
|---|---|
|`detection/pro_handbook/sam_py_demo/get_book_points_no_mask_merge_no_side_filter.py:653-754` 取得関数|align直後のZ16とscale・intrinsics・frame number・実露光を保持。固定10枚だけで完了せず、タイムアウト付き安定窓を取得。マスク取得後に対象領域の品質を判定できる契約を設ける。|
|`detection/pro_handbook/sam_py_demo/get_book_points.py:71-94` `depth_filter_like_viewer`|既定変更は別途検証して行う。C候補はSpatial/Holeを省略し、整数のまま有効マスクを別保持。必要な可視化用補完は幾何入力と混ぜない。|
|同:217-334 `save_masked_and_cropped`|中央値前に0/65535/非有限/距離外を除外。正常実測が不足するとき中央値を作らず失敗を返す。距離はscaleに基づくm指定。|
|同:2745-2780 `_mask_depth_to_points_uv_for_plane_filter`|既に検査済みでも投影直前に有効Depthと由来を再検査。補完点を通常実測と同じに扱わない。|
|`get_book_points_sam3_refined_median_depth.py:390-455` `refine_only`経路|中央値前の品質結果を受け取り、RANSAC後も支持範囲・把持点成立を確認。異常平面をRANSAC成功だけで通さない。|
|`modules/sam2_compatible_geometry.py:313-358,433-447` 幅の代表Depth|有効な実測由来のみで中央値を求める。現行の幅範囲外warning/fallback情報を上位の失敗判定と接続する方針を検討。|
|`modules/realsense_persistent_session.py:196-205`、`Storage_SAM3.py:2786-2794`|別取得経路も未加工align後Depthを取り出せるよう契約を統一する候補。ただし今回の対象外の書架空間認識へ機械的に変更を波及させない。|

入庫 `Strage_integration_SAM3.py:649-652` と通常出庫 `Retrieval_integration_SAM3.py:1464` は共通認識経路の呼出し元。アクチュエータ処理に変更は不要。D/Eを採用する場合だけ、マスク抽出後の数値専用関数として追加し、原始Depth/有効/補完の別配列を保持する。

## 10. 成果物・検証・制約

- `depth_filter_comparison.csv`: 有効実測/異常/補完/無効の数と率、中央値・分位点、境界分布、時間。`measurement_provenance_available=False`では実測/既存補完数は空欄で、input_valid/newly_filledの意味だけが有効。
- `geometry_comparison.csv`: 中央値抽出後点数、RANSAC点数/率/残差、カメラ座標のcentroid/target、pc1/plane normal、roll、幅、候補計算成立と空間品質判定。`geometry_ok`は計算成立であり、品質通過や正確さを意味しない。
- `frame_stability.csv`, `frame_stability_summary.csv`: 異なる条件や異なる書籍を混ぜない時系列比較。過去書架3場面は異なる姿勢/対象のため時系列にしない。
- `captures/comparison/<frame>/input.npz`: 入力Depthと固定マスク全体。`book_XX.npz`: cropの位置 `bbox_yxyx`（終端exclusive）、mask、全条件のDepth、由来ラベル。`book_*_pointclouds.npz`: 代表的な正常/異常の実際の投影点とRANSAC後点[m]。
- `captures/sdk_replay/`: 全画面A/B/A_cleanの実数値。`figures/`: 全条件共通色域、由来、分布、時系列、集計。RGBは各フレームにも保存。
- `scripts/`: 新規解析のみ。元プロジェクトモジュールをimportせず、SDKは仮想デバイス、SAM3は稼働サービスへ画像推論だけ。手順は `scripts/README.md`。
- `evidence/`: ソース/入力SHA-256、再現一致、純関数の出典行、回帰照合、境界/範囲の対照、品質制約試験。

今回新しいRGB-D撮影やViewer起動は不要だった。カメラを開かず、設定も変更していないため復元操作もない。ロボット/ハンド/スペーサ/IAI/モバイル/サーボへの通信・動作指令、統合プログラムの起動、既存ROSプロセスの停止/再起動は行っていない。原本49ソースと84入力ファイルは検査前後SHA-256一致。既存作業ツリーの変更はそのまま保持。

制約: 主比較は同一コンテナ1配置・9冊・疎な時系列。Depth値/点の独立性はなく、36件を36独立場面とはしない。書架の真のフィルタ前Depth、GT、連続オンライン品質窓の実証が不足している。今回の推奨はこの証拠に基づく最小構成の候補であり、本番変更や精度保証ではない。
'''
 (ROOT/'REPORT.md').write_text(text)
 print('REPORT written',len(text))
if __name__=='__main__':main()
