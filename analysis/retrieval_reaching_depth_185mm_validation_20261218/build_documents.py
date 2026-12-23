#!/usr/bin/env python3
"""Build audit documents from saved analysis outputs only."""
from pathlib import Path
import csv,json
O=Path(__file__).resolve().parent; ROOT=O.parents[1]
S='captures/thesis/manip_100test/script/formal75/'
R='captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
W=S+'retrieval_100test_worker.py';T=S+'experiment_tracking.py';X='xarm7/control/xarm7.py'
H='xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json'
def link(p,line=None,label=None):return f'[{label or p}]({ROOT/p}'+(f':{line}' if line else '')+')'
def rd(name):return list(csv.DictReader((O/name).open()))
def f(x):return '—' if x in ('',None) else f'{float(x):.3f}'
def table(headers,rows):
 esc=lambda s:str(s).replace('|','\\|')
 return '\n'+' | '.join(map(esc,headers))+'\n'+' | '.join(['---']*len(headers))+'\n'+'\n'.join(' | '.join(map(esc,row)) for row in rows)+'\n'
def save(name,s):(O/name).write_text(s.strip()+'\n')
ss=json.loads((O/'summary.json').read_text());ds=rd('depth_statistics.csv');sens=rd('correction_sensitivity_summary.csv');rr=rd('depth_estimation_all_113.csv')
groups={'all_113':'全113試行','correction_moved_111':'補正移動111試行','first_attempt_100':'初回100試行'}
names={'A_target_point_depth_mm':'A: 移送目標点Z','B_TCP_ray_plane_depth_mm':'B: TCP視線と平面の交点Z','C_signed_point_plane_distance_mm':'C: 符号付き垂直距離','C_forward_normal_clearance_mm':'C: 正の法線間隔','D_insertion_direction_clearance_mm':'D: 指令挿入方向間隔','E_optical_axis_clearance_mm':'E: 光軸方向間隔'}
depthstats=table(['群','量','有効/総数','欠測','平均 mm','中央値 mm','母SD mm','最小 mm','最大 mm','P5 mm','P95 mm'],[[groups[r['group']],names[r['metric']],f"{r['valid']}/{r['total']}",r['missing'],*[f(r[k]) for k in ['mean','median','population_sd','min','max','p05','p95']]] for r in ds if r['metric'] in list(names)[:2]])
depthdiff=table(['群','量','平均差 mm','平均絶対差 mm','最大絶対差 mm','185±5 mm','185±10 mm'],[[groups[r['group']],names[r['metric']],*[f(r[k]) for k in ['difference_from_185_mean_mm','absolute_difference_from_185_mean_mm','absolute_difference_from_185_max_mm']],f"{r['within_185_plus_minus_5_count']}/{r['total']} ({100*float(r['within_185_plus_minus_5_fraction']):.2f}%)",f"{r['within_185_plus_minus_10_count']}/{r['total']} ({100*float(r['within_185_plus_minus_10_fraction']):.2f}%)"] for r in ds if r['metric'] in list(names)[:2]])
gapstats=table(['群','量','平均 mm','母SD mm','最小 mm','最大 mm'],[[groups[r['group']],names[r['metric']],*[f(r[k]) for k in ['mean','population_sd','min','max']]] for r in ds if r['metric'] in list(names)[2:]])
sensnames={'A_fixed_185':'A: 固定185','B_TCP_origin_Z':'B: TCP Z=177.905','C_attempt_plane_ray':'C: 試行別平面交点Z','D_fixed_all_mean':'D: 全113平均189.834','E_fixed_all_median':'E: 全113中央値189.931','supplement_attempt_target_point':'参考: 試行別目標点Z'}
senstables=''
for g,gn in groups.items():
 senstables+='\n### '+gn+'\n'+table(['条件','有効/総数','平均|指令| mm','最大|指令| mm','平均|Aとの差| mm','最大|Aとの差| mm','>0.1 mm','>0.3 mm','>0.6 mm','省略変更','上限変更'],[[sensnames[r['condition']],f"{r['valid']}/{r['total']}",*[f(r[k]) for k in ['absolute_command_mean_mm','absolute_command_max_mm','absolute_difference_from_A_mean_mm','absolute_difference_from_A_max_mm']],*[r[k] for k in ['difference_gt_0p1_count','difference_gt_0p3_count','difference_gt_0p6_count','skip_decision_changes','limit_decision_changes']]] for r in sens if r['group']==g])
save('reaching_offset_analysis.md',f'''
# 正式75 mm実験のリーチング目標とオフセット

固定manifestと実効ソース183件のハッシュ照合後の静的追跡。式の単位は位置mm、姿勢rad。現在の通常出庫設定は根拠にしない。

## 呼出し経路と認識点

{link(W,689)} → `experiment_recognition` → {link(S+'experiment_width.py',13)} の専用 `experiment_median` → {link(S+'experiment_median.py',410)} → {link('detection/pro_handbook/sam_py_demo/modules/grip_point.py',6)} `find_target_point_longitudinal`。

`experiment_width.py:77–87` は `mode=refine_only`、workerから `target_height_m=0.075` を渡す。基底認識の点を保持し幅のみ更新する。専用medianはDepthを処理し、平面RANSAC（距離閾値0.008 m、最小点3、1200反復）のinlier点群をPCAへ渡す（410–481行）。保存 `pointcloud_sent_to_pca.ply` は平面上へ投影した理想点ではなく元のinlier座標。

長手方向の単位ベクトルをcamera +Y向きにそろえ、点群重心からの長手座標の0.5パーセンタイルを底側とし、そこから75 mmを狙う。候補帯は±3 mm、空なら±5、±8 mmへ拡大、さらに近傍点を最大±12 mmまで許容する。候補中のcamera X最小点（180°回転表示では右側）を選ぶ。したがって認識点は背表紙右側の把持高さ付近の保存3Dサンプルであり、厳密な底端+75 mmや理想平面上の点とは限らない。保存 `sam3_refined_sam2_width_result.json:point_3d` はm。

## camera → base変換

{link('xarm7/control/robot_base_coordinate.py',58)} `PoseChain` がJSONの `T_cam_tcp` を **camera→TCP** として使用。名前だけで逆向きに解釈しない。保存TCPの並びは `[x,y,z,roll,pitch,yaw]`、x/y/zはmm、角はrad。`Rotation.from_euler('xyz', ..., degrees=False)` は固定軸xyz、行列は Rz(yaw) Ry(pitch) Rx(roll)。元のコードは一度mへ変換し最後mmへ戻す。解析では全てmmへ統一。

\\[p_B = {{}}^BT_{{TCP,0}}\,{{}}^{{TCP}}T_C\,p_{{C,0}}.\\]

worker {link(W,835)} で `cam_mm_to_robot_mm`、862行で `experiment_tcp_target.json:xyz_mm` を保存。初期画像の姿勢はtask `result.json:details.initial_capture_pose_mm_rad`、retryではattempt `result.json:details.retry_capture_return.pose_after_mm_rad`。`experiment_tcp_reaching.json:approach_pose_before_motion` と両方で再構成し、113/113の保存base目標点との最大誤差4.14×10⁻¹³ mm。露光時刻に同期した独立姿勢計測ではない点は残る。

## 実効オフセット式

{link(X,663)} `move_to_target_xyz_and_roll`。正式記録は全てright側。Yは認識点のbase Y (mm)、φはworkerの `reaching_adjusted_roll_deg` をradにしたもの。

\\[c_X=-15+(7\\times10^{{-5}}Y^2+0.0691Y+18.852).\\]
\\[c_Y=0.0056Y+0.4879+h(Y)+\\frac{{4.1523\\phi+0.3206}}{{\\cos\\phi}},\\]
\\[h(Y)=\\begin{{cases}}-1.5[1-((Y+250)/50)^2],&-300\\le Y\\le-200,\\\\0,&\\text{{otherwise}}.\\end{{cases}}\\]

TCP指令位置は `(p_Bx+c_X,p_By+c_Y,p_Bz)`、姿勢は `(roll_before+φ,pitch_before,yaw_before)`（714–719行）。raw PCA roll r (deg)からのφは、r>90なら90−r、r<−90なら−r−90、その他0（{link(W,795)}）。実際の姿勢を各試行に使い、傾きによるカメラ回転と平面法線の変化も変換する。

|区分|正式実効値と意味|根拠|
|---|---|---|
|基準後退設定|base Xに−15 mm|xarm7.py:676 `x_offset_mm`|
|経験的X補償|平均+2.742126 mm、範囲+1.799107～+5.886601 mm|同692、保存`approach_offsets_mm.right_translation_x`|
|最終指令上の後退量 −c_X|平均12.257874 mm、範囲9.113399～13.200893 mm|同714、認識点との差|
|到達位置|`actual_tcp_pose_after_motion`（SDK報告値）|同742付近、診断保存778–817|
|指令とSDK到達値の差|位置ノルム平均0.000300 mm、最大0.000804 mm|保存commanded/actual比較。物理絶対精度ではない|
|物理爪先―背表紙間隔|未確認|TCP―爪先同定および独立面位置計測なし|

−15 mmは認識点から挿入と逆方向に退く基準であり、平面法線方向15 mmという式ではない。経験的補償は認識・校正・機構を含む誤差補償項として実装されているが、係数の元の回帰データとの対応は未確認。+2.742 mmを物理的な爪間隔と読み替えない。

## 挿入方向と補正までの時系列

専用arm {link(S+'experiment_arm.py',475)} → inherited `right_insertion_book` {link(X,842)} は `moveL_relative([87,0,0,0,0,0])`。{link(X,576)} が現在のbase位置に加算して絶対目標へ渡すため、指令挿入方向は **+base X**。画像位置補正はbase Y、把持高さはbase Z。爪の物理軸と+base Xの厳密な一致は記録だけでは未確認。

worker {link(W,888)}: reaching → 実TCP保存(902) → ハンド開指令(905–920) → tracker stop(927)で最終RGB-D取得 → 補正計画(953)。この間にarm移動を指令する経路はなく、保存 `actual_tcp_pose_after_motion` と `tracking/reprojection_y_correction.json:planning_pose_mm_rad` は全113試行で位置・姿勢が同一。ただしハンド開閉による接触、微小変形、書籍変位、サンプリング以下の運動を否定する独立計測ではない。

全113試行の光軸と指令挿入方向の角度は平均0.281489°（0.273010～0.311809°）。移送した平面法線と光軸の角度は平均5.651095°、最大27.221513°。単に「TCP Z +一定の面間隔」とするには前面が光軸に垂直という追加近似が必要。
''')

save('tcp_camera_geometry.md',f'''
# TCP・カメラ・爪先・背表紙面の区別

## 校正行列の方向と確認できる距離

{link(H)} の `T_cam_tcp` は {link('xarm7/control/robot_base_coordinate.py',61)} でcamera→TCPとして適用。`T_tcp_cam` はその逆行列。解析はmmへ単位変換後に積を照合した。

逆行列をTCP原点に適用すると、camera座標は `(4.142831169, −95.114448720, 177.905496360)` mm。**光軸方向成分177.905496 mmは保存校正モデルで正しい**。カメラ―TCP間のユークリッド距離は201.777816 mmであり177.905496 mmと異なる。校正時のTCP定義が正式実験時にも保持されているという実装上の前提を含む。

{link(T,31)} `TCP_TIP_OFFSET_TCP_MM=(0,0,0)`、{link(T,557)} `_project_tcp_tip`はこの点を投影する。実効点はTCP原点であり、関数名のtipを物理爪先の証拠にしない。画素はraw `(673.182922,−114.707001)`、180°回転表示で `(605.817078,833.707001)`。1280×720画像の外。原点の3D→2D投影と背表紙端直線の外挿を使い、画像外Depthを測定していない。

## 物理爪先の位置は未確認

{link(X,397)} の `set_tcp_offset([-226.96,-19.125,54,0,0,0])` と `[-226.96,-35,54,0,0,0]` はコメントアウト。正式稼働時に実行されたTCP設定の証拠にはならない。

{link('xarm7/tcp_calib_logs/tcp_pivot_result.json')} にflange→TCPの過去pivot結果 `[-386.5313825,6.1935502,17.5896556]` mmがある（回転identity、残差平均2.619305 mm、最大4.550330 mm）。{link('xarm7/calibration/tcp_pivot_calibration.py',115)} と346–366行は先端を一点に固定し既存TCP offsetをzeroとする前提を記す。しかし対象が固定爪のどの点か、正式実験時のcontroller offsetにこの値が適用されたかは未確認。{link('xarm7/calibration/handeye_capture_charuco_5x7.py',279)} もget_positionが有効TCP設定に依存する旨を警告する。

対象ハンドの独立寸法図・爪先座標・正式実験時の有効 `tcp_offset` の保存記録を今回の検索では特定できなかった。vendorの一般ロボットmeshを対象ハンドのCADとみなしていない。したがってカメラ光学中心―**固定爪先**のZ距離、TCPと固定爪の内側先端・角・中央との一致、物理爪軸と挿入指令方向の角度はいずれも未確認。ユーザー提供の左右各0.6 mmの爪厚は、指令差の大きさを比較する尺度だけに使う。

## 各試行の幾何量の定義（A～E）

H = camera→TCP、T₀ = initial TCP→base、Tᵣ = reached TCP→base、M₀=T₀H、Mᵣ=TᵣH。平面π₀=(n₀,d₀_plane)は `depth_flattening_result.json:normal_ransac.plane_model` の係数で、平面のdと式(6)の固定距離d₀は別物。平面係数のdのみm→mmへ変換し法線を正規化、camera +Z向きにそろえる。

\\[p_B=M_0p_0,\quad p_r=M_r^{{-1}}p_B,\quad \pi_B=M_0^{{-T}}\pi_0,\quad \pi_r=M_r^T\pi_B=(n,d).\\]

q=H⁻¹(0,0,0,1)の3D成分、v=q/q_z（v_z=1）、a=Mᵣの回転転置×base単位Xとする。

|量|式|意味と限界|
|---|---|---|
|A|Z_point=(pᵣ)z|初期認識の選択点を移送。光軸Z成分であり斜距離でない|
|B|Z_ray=−d/(n·v)|平面とTCP投影視線の交点のcamera Z。局所換算位置に対応するモデル|
|C|g_signed=n·q+d|正規化面への符号付き垂直距離。camera側を負、正の前方間隔は−g_signed|
|D|g_insert=−g_signed/(n·a)|TCPから指令挿入方向+base Xに沿う交点まで。物理爪軸の実測ではない|
|E|g_optical=−g_signed/n_z|TCPを通りcamera +Zに平行な直線に沿う面までの間隔|

B−q_zとEは一般には異なる。Bは光学中心を起点とする斜めのTCP視線、EはTCPを起点とする光軸平行線を使う。従って「177.905+7」は定義を区別しない限り厳密式にならない。全113試行でB−q_z平均11.928599 mm、E平均11.755796 mm、A−q_z平均12.263060 mm。

式(6)は傾斜面の完全なprojective Jacobianではなく、代表camera Zによる局所スカラー換算。比較位置の観点ではBを主感度分析に採用するが、画面外の平面外挿に依存する。初期画像に逆投影したB交点は9/113のみ対象mask内、104/113はmask外。最近傍保存inlier点まで平均2.243079 mm、最大12.091828 mm。Aも併記し、両モデルの差を隠さない。

## 独立検証ではない理由

TCP到達位置 tᵣ=p_B+(c_X,c_Y,0)+ε とすると、

\\[p_r=q+R_{{BC,r}}^T(p_B-t_r)=q-R_{{BC,r}}^T[(c_X,c_Y,0)+\epsilon].\\]

**Aでは制御に使った認識点p_Bが代数的に相殺される。** Aの狭い分布は物理奥行きの高精度証明ではなく、主として設定・経験的オフセットと到達姿勢の整合性を示す。Bは保存初期平面の形状を追加するが、同じ認識・校正系に依存し、書籍・カメラ取付が不変であるという仮定を持つ。どちらも独立したpost-reaching Depth実測ではない。

## 今後の確認に必要な最小寸法（今回は実施しない）

正確な185 mmの機構説明には、正式姿勢での **(i) camera光学中心から固定爪の特定点までのcamera Z成分** と **(ii) 同じ点から背表紙面までのcamera +Z方向間隔** を同一座標定義で確認する。前者を既存hand-eyeから導くなら、正式controllerのflange→TCP設定を記録した上でTCP→固定爪点の3Dオフセットを測る必要がある。面が傾く場合は法線も必要で、TCP視線上の面Zと単純な二距離の和は一致しない。歴史的な採用理由そのものは新しい寸法測定では復元できず、実験者の記録・説明の確認が必要。
''')

paper='''リーチング後の背表紙奥行きを一定とみなす近似の下で、画素誤差の実寸換算には全試行共通の基準距離 d₀ = 185 mm を用いた。保存姿勢と初期認識平面による事後幾何推定の奥行きは平均189.8 mmであり、これを試行別に用いた場合の補正指令差は、補正を実行した111試行で絶対値平均0.051 mm、最大0.605 mmであった。'''
save('paper_revision_suggestions.md',f'''
# 論文修正案と掲載上の根拠

## そのまま使用できる1～2文の事実記述案

> {paper}

前半は正式実験の実効モデル、後半は今回の事後解析であり、**事後解析に基づいて当初185 mmを決めたという因果関係を記していない**。185という厳密な数値の当初選択理由は未確認なので、この2文で当初理由が証明されたとは扱えない。査読・指導教員への説明では以下の注記も添える。

「この幾何推定は制御に使用した初期認識結果と校正に依存するため独立した奥行き実測ではない。リーチング後Depthでは品質基準を満たす検証値が得られず、補正指令差は残留位置誤差を表さない。」

推定値の有効性を強く述べずMethodだけに記すなら1文目のみが確実な記述。指導教員が『なぜ185という数値か』を求めている場合は、現存資料では当初理由を説明し切れないと併記する。

## 185 mmの評価の分離

|論点|掲載できる内容|掲載できない断定|
|---|---|---|
|当初採用根拠|固定定数として導入された履歴はあるが由来未確認|177.905+7を測って185にした、校正で185を得た|
|正式実効値|全113試行185 mm、保存指令再現誤差0|通常出庫の別設定から推測した値|
|機構・制御からの説明|基準−15 mmと経験的補償、TCP Z177.905 mm、推定面Z約190 mm|TCPが固定爪先に一致、物理隙間7 mm|
|事後評価|平面モデルBの平均189.834 mm、111補正の指令差平均0.050960・最大0.605234 mm|全試行0.6 mm未満、独立Depthで185 mmを検証|
|性能|保存結果を変えず、奥行きだけ置換した感度分析|差を残留位置誤差、爪干渉率、改善後成功率として報告|

185 mmは約190 mmのモデル奥行きに対して数%低いスケール設定。平均だけから精度上十分と判定せず、最大例と平面推定の不確かさを残す。185を190に置換して過去結果を再ラベルしない。

## 実験者への最小確認事項

1. 185 mmを最初に選んだ日時・測定対象・記録は何か。実測距離か、画像スケールの経験的調整か。
2. 当時および正式実験時のcontroller TCP offsetと、TCP原点が指す固定爪の具体的な点は何か。
3. 7 mmを実測・設計した資料はあるか。その方向は光軸、面法線、挿入軸のどれか。
4. −15 mmとY依存補償係数の校正資料はどれか。過去Charucoの178.2 mmと185 mmの関連を記録しているか。

必要な将来寸法確認は `tcp_camera_geometry.md` の最後に記載した。今回は測定・追加実験・コードや論文の変更を行っていない。
''')

save('REPORT.md',f'''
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
9. 文案:「{paper}」 根拠と注意点は [論文修正案](paper_revision_suggestions.md)。
10. 将来の最小確認はcamera光学中心→特定固定爪点のcamera Z成分と、その爪点→背表紙面の光軸方向間隔。TCPから導くなら正式有効TCP設定とTCP→爪点の3Dオフセットも必要。面傾斜があれば法線も必要。今回は実測しない。

## 1. 実効ソース・条件・母集団

最初に {link(R+'_runtime/launch.py',14)}、{link(R+'/experiment_conditions.json',1)}、`snapshot_provenance.json` と固定ソース一覧を確認。launchの59–61行は `Storage_SAM3_image_merge.py` と `Dynamixel_config.yaml` だけをruntime/frozenから同パスへoverlayし、pycacheを隠す。他のコードはmanifest記載の元パスを参照する。

`source_hashes.csv` は183/183一致。現行hostで不一致なのは上記overlay対象2件のみで、正式解析ではfrozen版を使用。manifest SHA256は `5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72`。worker SHA `ef0132cec3395da22d9d72e69930975e1033b495e2b27aa18aa8ca5c5503bb36`、専用tracking SHA `bd005be25e58afa1178331907751729bf5372a5831114d772cc0fd11b23e9431`、xarm7.py SHA `dab8e1d57aed3ad0e027501c2fd0436a85567db903e07f06203718ecd8c2d804`。

正式条件は把持高さ75 mm、位置補正は試行ごと最大1回、基準185 mm（conditions:45,91–98行）。`results.csv` の100件、各task `result.json:phase=recorded`、attempt_count合計と `attempts.csv` の113組の一意な `(trial_id,attempt_id)` を照合。集計対象は `attempts.csv:capture_path` のtrials配下のみ。`original_capture_path` のraw複製は重ねて数えない。補正 `completed`111、`skipped`2（033/1、035/1）。全100タスク最終手動成否98成功・2不成功。初回群100件と全試行群113件を混同しない。

入力と出力の対応は `depth_estimation_all_113.csv:capture_path`。各行に書名、幅、PCA傾き・調整roll、初期camera点、初期capture姿勢、base認識点、指令/到達/補正前姿勢、hand-eye行列、plane係数、各補償項、画素誤差、fx、gamma、指令値、時刻を収録。認識・指令・SDK報告を独立真値としない。

## 2. リーチング・TCP・換算式

処理と全数再構成の詳細は [reaching_offset_analysis.md](reaching_offset_analysis.md)、座標と物理点の区別は [tcp_camera_geometry.md](tcp_camera_geometry.md)。

{link(T,24)} は `DISTANCE_CONVERSION_DEPTH_MM=185.0` を「Experimental image-plane px-to-mm scale; NOT a measured RealSense depth」と明示。{link(T,706)} で符号付き垂直画素誤差e_pxを185/fx倍し、{link(W,399)} でcamera +Xのbase Y成分gammaの符号とroll補正を適用。

\\[\\Delta s=\\operatorname{{sgn}}(\\gamma)\\frac{{185\,e_{{px}}}}{{f_x|\\cos\\phi|}}.\\]

保存 `tracking/reference_error_mm.json:signed_mean_perpendicular_distance_px,camera_fx_px` と `tracking/reprojection_y_correction.json:reaching_adjusted_roll_deg,camera_plus_x_in_robot_y`、attempts `commanded_delta_y_mm` を使用。fxは全113件912.4371948242188 px。式(6)は保存指令を全113件再現し最大誤差0 mm。gammaは符号に使うだけで1/|gamma|は掛けない。|cosφ|<0.5と軸整合|gamma|<0.35はガード、|Δs|<0.1 mmは省略、|Δs|>=10 mmは上限棄却。後者2条件を感度分析でも同じ演算子で評価。

## 3. 幾何推定と統計

初期認識の保存目標点・保存RANSAC平面を、初期capture姿勢と到達実TCP姿勢およびhand-eyeで移送。平面は新しく再fitせず保存係数を使用。座標式・A～E定義はgeometry文書を参照。計算可能条件は有限・前方交点、保存plane `used=true`、inlier>=100、保存inlierとplaneの残差P95<=8.01 mm（元RANSAC8 mm＋数値余裕）。全113件が計算可能、欠測0。**計算可能は面位置の実測妥当性を保証しない**。追加品質フィルタで032を恣意的に除外していない。

母標準偏差はddof=0、P5/P95は線形補間、閾値判定は丸め前。距離すべてmm。
{depthstats}
185 mmとの差は「推定−185」。
{depthdiff}
TCPから面までの異なる方向の距離:
{gapstats}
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

保存 `tracking/raw/99_final.npz:depth_mm`、`99_final_mask.png`、`post_reaching_capture.json` の対応を113件で確認。専用tracking {link(T,1022)} はsensor scale×1000を掛けmm化、aligned RGB座標のraw Depthを保存（1160–1206行）。元のuint16センサー値のscale数値そのものは保存されていないが、`depth_mm` の単位をコードとmetaから追跡できる。raw mask/Depthは720×1280で未回転、表示は180°回転。表示上部はraw y大側に相当。initial画像と取り違えない。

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
{senstables}

左右各0.6 mmというユーザー提供の爪厚に対し、C−Aの111件平均絶対差は8.49%、最大100.87%。比較条件Bでは平均11.01%/最大41.67%、Dでは7.50%/28.39%、Eでは7.65%/28.96%。爪厚を隙間の許容値や実際の位置決め精度と同一視しない。感度解析は奥行き係数の差のみを評価し、mask・直線外挿・校正・傾斜面モデル・接触等の誤差を測っていない。

## 6. 185 mmの由来と過去資料

検索語: 185, 0.185, 177.9, 178, 7 mm, 0.007, 15 mm, x_offset, fixed_depth, conversion_depth, reaching offset, TCP offset, カメラと爪先の距離, 背表紙までの距離。実行argvと全文出力は `evidence/history_search.json`。専用コード・control・calibration・ハンド設定・過去報告を対象とし、Gitは `--all`。全ての未追跡バックアップ・外部PC・口頭説明を網羅したという主張ではない。

`git log -S DISTANCE_CONVERSION_DEPTH_MM -- xarm7/control/tracking.py` は `fb593ed939ad088ad9313951312c15f492e3757d`（2026-12-02）で既に185。上記実測Depthではない旨のコメントはあるが、数値の導出や7 mmの根拠はない。−15および0.0691は `bcd7886843000cbe4c0c58fdaa772977ef025b52`（2026-11-16）時点ですでに存在し、そのcommitが初設計を証明するわけではない。

追加で {link('xarm7/calibration/charuco_reaching_realsense_depth.py',207)} と `calibration_valid_pnp_charco_roop.py:207–220` に **EVAL_REF_Z_MM=178.2** を確認。ただしコメントは暫定基準を一致時反復計測で置き換える趣旨であり、185への変換説明はない。過去CSV `xarm7/calibration/charuco_single_board_reaching_eval_live_base_compact_uv_mm_rad_with_z.csv` の2026-11-13の53件にはref Z178.2が残るが、Charuco板の別実験であって正式背表紙の検証値ではない。これと7 mmを後付けで足す根拠もない。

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
''')

save('README.md','''
# Reaching-depth audit reproduction

保存記録を読むだけの解析。既存コード・設定・固定manifest・実験結果・論文を変更しない。実験モジュールをimportしない。launch.py、worker、カメラ、ロボット、ROS、認識サービスを起動しない。

依存: Python 3、NumPy、SciPy、OpenCV、Matplotlib（インストールや環境変更は行っていない）。実行環境のversionはsummary.json:environment。MatplotlibはAggで、この成果物内のmplconfigにのみcacheを書く。

プロジェクトrootから:

```bash
python analysis/retrieval_reaching_depth_185mm_validation_20261218/reproduce.py --pilot
python analysis/retrieval_reaching_depth_185mm_validation_20261218/reproduce.py
python analysis/retrieval_reaching_depth_185mm_validation_20261218/collect_evidence.py
python analysis/retrieval_reaching_depth_185mm_validation_20261218/build_documents.py
python analysis/retrieval_reaching_depth_185mm_validation_20261218/verify_results.py
```

pilotは最初5試行のみの入出力確認で、正式集計に混入しない。全実行では183固定ソースのSHAを照合し、100 task/113 attemptと一意性・確定状態を検証。trials側capture_pathのみ読む。解析の再実行はこの分析用ディレクトリ内の派生成果物だけを更新する。新たな監査版を作る場合は日時付きの新規analysisディレクトリに4本のスクリプトをコピーして実行し、既存成果物を残す。

主要ファイル:

- REPORT.md: 依頼①～⑩、全統計、感度分析、限界と由来。
- reaching_offset_analysis.md / tcp_camera_geometry.md: 静的経路、変換式、物理爪先との区別。
- paper_revision_suggestions.md: 掲載文案・実験者に確認する事項。
- depth_estimation_all_113.csv: 113試行、pose/point/planeの配列はJSON表記、単位は列名に記載。
- depth_statistics.csv: 幾何量A～Eと補足量、3群、ddof=0、percentile線形。空欄は該当しない量または欠測。
- correction_sensitivity.csv: 113×6比較条件。比較条件A～Eは幾何量A～Eとは別。Cは幾何量B、参考条件は幾何量A。
- correction_sensitivity_summary.csv: 3群×6条件、閾値は丸め前に厳密に>で比較。
- independent_depth_regions.csv: 113×5領域。candidateは品質不合格値を含む監査用、representative_depth_mmは全て空欄。
- depth_correlations.csv / depth_strata.csv: 記述的関連のみ、独立・因果の推論をしない。
- figures/: 白背景英語、単位付きPNG/PDF各8枚。主に全113件を表示。
- source_hashes.csv / input_integrity.csv / verification.json / output_sha256.csv: 来歴・非変更・数値照合。
- evidence/: 行番号付き原文抜粋、Git/rgのargvとstdout/stderr、証拠ファイルハッシュ。

独立検証のverify_results.pyは、手書きRzRyRxでTCP姿勢を組み、base座標でray–plane交点を解く別表現を使ってA～Eを照合する。hardware-freeの数値チェックであり物理校正の正しさは保証しない。
''')
print('Wrote REPORT.md, reaching_offset_analysis.md, tcp_camera_geometry.md, paper_revision_suggestions.md, README.md')
