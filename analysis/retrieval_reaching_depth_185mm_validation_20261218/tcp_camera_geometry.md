# TCP・カメラ・爪先・背表紙面の区別

## 校正行列の方向と確認できる距離

[xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json) の `T_cam_tcp` は [xarm7/control/robot_base_coordinate.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/control/robot_base_coordinate.py:61) でcamera→TCPとして適用。`T_tcp_cam` はその逆行列。解析はmmへ単位変換後に積を照合した。

逆行列をTCP原点に適用すると、camera座標は `(4.142831169, −95.114448720, 177.905496360)` mm。**光軸方向成分177.905496 mmは保存校正モデルで正しい**。カメラ―TCP間のユークリッド距離は201.777816 mmであり177.905496 mmと異なる。校正時のTCP定義が正式実験時にも保持されているという実装上の前提を含む。

[captures/thesis/manip_100test/script/formal75/experiment_tracking.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:31) `TCP_TIP_OFFSET_TCP_MM=(0,0,0)`、[captures/thesis/manip_100test/script/formal75/experiment_tracking.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:557) `_project_tcp_tip`はこの点を投影する。実効点はTCP原点であり、関数名のtipを物理爪先の証拠にしない。画素はraw `(673.182922,−114.707001)`、180°回転表示で `(605.817078,833.707001)`。1280×720画像の外。原点の3D→2D投影と背表紙端直線の外挿を使い、画像外Depthを測定していない。

## 物理爪先の位置は未確認

[xarm7/control/xarm7.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/control/xarm7.py:397) の `set_tcp_offset([-226.96,-19.125,54,0,0,0])` と `[-226.96,-35,54,0,0,0]` はコメントアウト。正式稼働時に実行されたTCP設定の証拠にはならない。

[xarm7/tcp_calib_logs/tcp_pivot_result.json](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/tcp_calib_logs/tcp_pivot_result.json) にflange→TCPの過去pivot結果 `[-386.5313825,6.1935502,17.5896556]` mmがある（回転identity、残差平均2.619305 mm、最大4.550330 mm）。[xarm7/calibration/tcp_pivot_calibration.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/calibration/tcp_pivot_calibration.py:115) と346–366行は先端を一点に固定し既存TCP offsetをzeroとする前提を記す。しかし対象が固定爪のどの点か、正式実験時のcontroller offsetにこの値が適用されたかは未確認。[xarm7/calibration/handeye_capture_charuco_5x7.py](/home/book/pro_book_SAM3/pro_hand_book_python/xarm7/calibration/handeye_capture_charuco_5x7.py:279) もget_positionが有効TCP設定に依存する旨を警告する。

対象ハンドの独立寸法図・爪先座標・正式実験時の有効 `tcp_offset` の保存記録を今回の検索では特定できなかった。vendorの一般ロボットmeshを対象ハンドのCADとみなしていない。したがってカメラ光学中心―**固定爪先**のZ距離、TCPと固定爪の内側先端・角・中央との一致、物理爪軸と挿入指令方向の角度はいずれも未確認。ユーザー提供の左右各0.6 mmの爪厚は、指令差の大きさを比較する尺度だけに使う。

## 各試行の幾何量の定義（A～E）

H = camera→TCP、T₀ = initial TCP→base、Tᵣ = reached TCP→base、M₀=T₀H、Mᵣ=TᵣH。平面π₀=(n₀,d₀_plane)は `depth_flattening_result.json:normal_ransac.plane_model` の係数で、平面のdと式(6)の固定距離d₀は別物。平面係数のdのみm→mmへ変換し法線を正規化、camera +Z向きにそろえる。

\[p_B=M_0p_0,\quad p_r=M_r^{-1}p_B,\quad \pi_B=M_0^{-T}\pi_0,\quad \pi_r=M_r^T\pi_B=(n,d).\]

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

\[p_r=q+R_{BC,r}^T(p_B-t_r)=q-R_{BC,r}^T[(c_X,c_Y,0)+\epsilon].\]

**Aでは制御に使った認識点p_Bが代数的に相殺される。** Aの狭い分布は物理奥行きの高精度証明ではなく、主として設定・経験的オフセットと到達姿勢の整合性を示す。Bは保存初期平面の形状を追加するが、同じ認識・校正系に依存し、書籍・カメラ取付が不変であるという仮定を持つ。どちらも独立したpost-reaching Depth実測ではない。

## 今後の確認に必要な最小寸法（今回は実施しない）

正確な185 mmの機構説明には、正式姿勢での **(i) camera光学中心から固定爪の特定点までのcamera Z成分** と **(ii) 同じ点から背表紙面までのcamera +Z方向間隔** を同一座標定義で確認する。前者を既存hand-eyeから導くなら、正式controllerのflange→TCP設定を記録した上でTCP→固定爪点の3Dオフセットを測る必要がある。面が傾く場合は法線も必要で、TCP視線上の面Zと単純な二距離の和は一致しない。歴史的な採用理由そのものは新しい寸法測定では復元できず、実験者の記録・説明の確認が必要。
