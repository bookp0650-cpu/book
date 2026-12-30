# 正式75 mm実験のリーチング目標とオフセット

固定manifestと実効ソース183件のハッシュ照合後の静的追跡。式の単位は位置mm、姿勢rad。現在の通常出庫設定は根拠にしない。

## 呼出し経路と認識点

[captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:689) → `experiment_recognition` → [captures/thesis/manip_100test/script/formal75/experiment_width.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_width.py:13) の専用 `experiment_median` → [captures/thesis/manip_100test/script/formal75/experiment_median.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_median.py:410) → [detection/pro_handbook/sam_py_demo/modules/grip_point.py](/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam_py_demo/modules/grip_point.py:6) `find_target_point_longitudinal`。

`experiment_width.py:77–87` は `mode=refine_only`、workerから `target_height_m=0.075` を渡す。基底認識の点を保持し幅のみ更新する。専用medianはDepthを処理し、平面RANSAC（距離閾値0.008 m、最小点3、1200反復）のinlier点群をPCAへ渡す（410–481行）。保存 `pointcloud_sent_to_pca.ply` は平面上へ投影した理想点ではなく元のinlier座標。

長手方向の単位ベクトルをcamera +Y向きにそろえ、点群重心からの長手座標の0.5パーセンタイルを底側とし、そこから75 mmを狙う。候補帯は±3 mm、空なら±5、±8 mmへ拡大、さらに近傍点を最大±12 mmまで許容する。候補中のcamera X最小点（180°回転表示では右側）を選ぶ。したがって認識点は背表紙右側の把持高さ付近の保存3Dサンプルであり、厳密な底端+75 mmや理想平面上の点とは限らない。保存 `sam3_refined_sam2_width_result.json:point_3d` はm。

## camera → base変換

[xarm7/control/robot_base_coordinate.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/control/robot_base_coordinate.py:58) `PoseChain` がJSONの `T_cam_tcp` を **camera→TCP** として使用。名前だけで逆向きに解釈しない。保存TCPの並びは `[x,y,z,roll,pitch,yaw]`、x/y/zはmm、角はrad。`Rotation.from_euler('xyz', ..., degrees=False)` は固定軸xyz、行列は Rz(yaw) Ry(pitch) Rx(roll)。元のコードは一度mへ変換し最後mmへ戻す。解析では全てmmへ統一。

\[p_B = {}^BT_{TCP,0}\,{}^{TCP}T_C\,p_{C,0}.\]

worker [captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:835) で `cam_mm_to_robot_mm`、862行で `experiment_tcp_target.json:xyz_mm` を保存。初期画像の姿勢はtask `result.json:details.initial_capture_pose_mm_rad`、retryではattempt `result.json:details.retry_capture_return.pose_after_mm_rad`。`experiment_tcp_reaching.json:approach_pose_before_motion` と両方で再構成し、113/113の保存base目標点との最大誤差4.14×10⁻¹³ mm。露光時刻に同期した独立姿勢計測ではない点は残る。

## 実効オフセット式

[xarm7/control/xarm7.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/control/xarm7.py:663) `move_to_target_xyz_and_roll`。正式記録は全てright側。Yは認識点のbase Y (mm)、φはworkerの `reaching_adjusted_roll_deg` をradにしたもの。

\[c_X=-15+(7\times10^{-5}Y^2+0.0691Y+18.852).\]
\[c_Y=0.0056Y+0.4879+h(Y)+\frac{4.1523\phi+0.3206}{\cos\phi},\]
\[h(Y)=\begin{cases}-1.5[1-((Y+250)/50)^2],&-300\le Y\le-200,\\0,&\text{otherwise}.\end{cases}\]

TCP指令位置は `(p_Bx+c_X,p_By+c_Y,p_Bz)`、姿勢は `(roll_before+φ,pitch_before,yaw_before)`（714–719行）。raw PCA roll r (deg)からのφは、r>90なら90−r、r<−90なら−r−90、その他0（[captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:795)）。実際の姿勢を各試行に使い、傾きによるカメラ回転と平面法線の変化も変換する。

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

専用arm [captures/thesis/manip_100test/script/formal75/experiment_arm.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_arm.py:475) → inherited `right_insertion_book` [xarm7/control/xarm7.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/control/xarm7.py:842) は `moveL_relative([87,0,0,0,0,0])`。[xarm7/control/xarm7.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/control/xarm7.py:576) が現在のbase位置に加算して絶対目標へ渡すため、指令挿入方向は **+base X**。画像位置補正はbase Y、把持高さはbase Z。爪の物理軸と+base Xの厳密な一致は記録だけでは未確認。

worker [captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:888): reaching → 実TCP保存(902) → ハンド開指令(905–920) → tracker stop(927)で最終RGB-D取得 → 補正計画(953)。この間にarm移動を指令する経路はなく、保存 `actual_tcp_pose_after_motion` と `tracking/reprojection_y_correction.json:planning_pose_mm_rad` は全113試行で位置・姿勢が同一。ただしハンド開閉による接触、微小変形、書籍変位、サンプリング以下の運動を否定する独立計測ではない。

全113試行の光軸と指令挿入方向の角度は平均0.281489°（0.273010～0.311809°）。移送した平面法線と光軸の角度は平均5.651095°、最大27.221513°。単に「TCP Z +一定の面間隔」とするには前面が光軸に垂直という追加近似が必要。
