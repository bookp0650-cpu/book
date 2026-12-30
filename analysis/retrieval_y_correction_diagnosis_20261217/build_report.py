from analyze import *
def table(rows,cols):
 out=['| '+' | '.join(title for key,title in cols)+' |','| '+' | '.join('---' for _ in cols)+' |']
 for row in rows:
  vals=[]
  for key,title in cols:
   v=row.get(key)
   if isinstance(v,float):v=f'{v:.3f}'
   if v is None or v=='':v='未記録'
   vals.append(str(v).replace('|','/').replace('\n',' '))
  out.append('| '+' | '.join(vals)+' |')
 return '\n'.join(out)
def rows(n):return list(csv.DictReader((OUT/n).open(encoding='utf-8-sig')))
def numeric(rs):
 for r in rs:
  for k,v in list(r.items()):
   if k not in ['trial','attempt','trial_id','attempt_id','book_index']:
    try:r[k]=float(v)
    except:pass
 return rs
backup=read(OUT/'backup_verification.json');summary=read(OUT/'analysis_summary.json');target=numeric(rows('target_all_attempts.csv'));cur=[r for r in target if r['series_root']==str(RUN)];abc=numeric(rows('ABC_comparison.csv'));geo=numeric(rows('geometry_saved_values.csv'));geo=[r for r in geo if r['book']=='英語論文のミス100'];opening=numeric(rows('opening_B_sensitivity.csv'));bs=summary['book_statistics'];ss=read(OUT/'supplement_summary.json')
source_root=SNAP
source=lambda file,line: f'[{file}:{line}]({source_root/file}:{line})'
T='captures/thesis/manip_100test/script/formal75/experiment_tracking.py';W='captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py';X='xarm7/control/xarm7.py'
report=f'''# 正式75 mm出庫実験：Y位置補正の調査・保全報告

対象：`{RUN}`  
解析日：2026-12-17（JST）。既存コード・設定・結果・manifestは変更していない。実機、カメラ、サービス、実験管理の書込み処理は起動していない。新系列は作成・固定していない。

## 結論と確度

**「位置補正後に物理的にずれが増えた」ことの根本原因は、現在の保存データだけでは確定できない。単純な補正方向の符号反転は見つからなかった。低輝度探索だけを原因とする説明も成立しない。** 補正後RGBが無いため、画像誤差が実測で増減したか、固定爪がどちら側へどれだけずれたかは評価できない。

最優先の原因候補は、**画像上のゼロ誤差基準と物理的に適正な固定爪位置との不一致**である。ここには、追跡マスクの側端・傾きの誤差を画像外へ外挿すること、TCP原点を固定爪先端と同一視すること、既存のリーチング校正との関係が含まれる。現時点でこの候補群のどれか一つを確定原因と順位付けするだけの独立した実測はない。

具体的に確定した重要な事実：

- 今回の「英語論文のミス100」は041～044、計10試行。041は3試行目、042は初回、043は2試行目で成功。044は4試行すべて挿入中の電流閾値検知で失敗した。
- **044では4試行とも低輝度探索が不採用**で、A（現行）とB（低輝度探索なし）の指令は同じ。Bだけへの変更では044の指令は変わらない。
- 044のY指令は+3.051～+3.885 mm。既存リーチングの経験的Yオフセット−3.232～−2.924 mmをほぼ打ち消し、一部では元の認識目標Yを越える。これはソースと実TCP記録の両方で確認できる。ただし、元のリーチングが物理的に正しかったことをログだけでは証明できない。
- 全51試行の理想ピンホール数値検証、および直立・左右20°×誤差正負の6条件では、現在の符号は画像上の誤差を減少させる向き。これは**固定185 mm・剛体・正しい境界という仮定下の予測**であり、実機での補正後測定ではない。
- 実行した49補正の指令と実TCP Y移動の差は最大0.001010 mm（SDK保存桁の範囲）。アームが逆方向へ動いた／指令量と異なる大移動をした証拠はない。
- 全試行のTCP投影は表示座標(605.817, 833.707) px。RGBは1280×720なので、画像最下行から114.707 px下へ書籍端を外挿している。固定爪、把持高さの実境界、補正後の位置関係は画像に写っていない。
- 本書籍には白地・青色の縁・曲がったカバー・隣接書との暗い隙間がある。文字を継ぎ目として誤採用したという確証はない。一方、マスク端、白地/青縁の色境界、暗い隙間の中心は同じ位置ではない。

## 1. 停止状態・バックアップ

状態は44件確定、成功43、失敗1、総試行51、リトライ7、Pendingなし。044の復元確認待ちは**未確認のまま保全**した。`pauses`に2026-12-17 21:55:45.115959+09:00、trial044、restoration_confirmed=false、next_trial_reserved=falseが記録されている。この時刻は保存された正常中断記録であり、物理停止完了時刻を推測したものではない。

22:01:46および22:01:58のホスト/proc読み取りでsupervisor/worker/OCR workerなし、ロックinode41427479の保持なし。停止指令、シグナル、ロック取得・解除は一切していない。

バックアップ：

`{backup['backup']}`

| コピー対象 | ファイル数 | bytes |
| --- | ---: | ---: |
| experiment（画像・全結果・journal・CSV・固定条件・261ファイルの保存済みソース等を含む） | 11,189 | 6,461,937,205 |
| runtime（ランチャー・固定Storageソース・固定YAML等） | 6 | 90,503 |
| 合計ペイロード | 11,195 | 6,462,027,708 |

コピー前、コピー後、元データ再読込の相対パス・サイズ・SHA-256が全一致。別途3個の監査ファイル`FILE_MANIFEST.json`、`VERIFICATION.json`、`DISCONTINUATION.json`をバックアップ内に追加した。コピー元への中止マーカー追加はしていない。中止理由と44件時点の集計、当時の固定条件、正常中断記録をDISCONTINUATION.jsonに保存した。記録作成日時と物理停止日時は区別した。044の失敗、過去の039失敗、復元確認待ちを変更・削除していない。

固定183ファイルは保存ソースと実行参照先で全一致。補足した保存ローカルソース261ファイルも全一致。モデル本体の複製は本バックアップ対象ではなく、実験開始時manifestのモデルSHA記録を保全した。

## 2. 対象書籍と重複排除

ISBN **9784789016278**、登録名「英語論文のミス100」、実測登録幅 **18.1 mm**、計画book_index=9、予定trial041～045。masterおよびexperiment.json/experiment_plan.csvの対応を確認した。

`captures/thesis`配下のattempts.csvを全走査し、`original_capture_path`を物理試行の識別子としてバックアップの同じ記録を統合した。さらに選択対象queryが同書籍の認識結果を走査して照合した。OCRが隣接書のタイトルを検出しただけの記録は、対象書籍の試行と数えていない。計50コピーの選択対象認識結果は15試行のコピーに対応する。別形式のresult.jsonも確認し、認識評価のみで実機試行ではない記録はexcluded_recognition_only_records.csvへ分けた。

| 系列 | 対象タスク | 対象試行 | 条件・扱い |
| --- | --- | ---: | --- |
| 今回75 mm正式（テープストッパー記録あり、A固定800） | 041～044 | 10 | 成功3/4、初回成功1/4、電流検知7/10試行 |
| 旧90 mm正式manip_100test | 041～045 | 5 | 成功5/5、初回成功5/5。認識resultのtarget_height_m=0.09。機構の詳細は保存記録だけでは不明、今回の機構状態と同一視しない |
| 039で中止した直前75 mm正式 | 041未到達 | 0 | 039「演習機械振動学」と混同しない |
| その他75 mm正式・pilot・バックアップ | 対象の実施記録なし／上記の重複 | 0追加 | `series_coverage.csv`、`deduplication.csv`参照 |

`target_all_attempts.csv`は15試行を条件別に保持。旧90 mmの詳細開口位置ログなど、存在しない項目は空欄。モータ位置や推定幅から物理的な爪間隔を補完していない。試行ごとのprogram_statusとタスク最終manual_successは別列である。

### 今回10試行の実測記録

{table(cur,[('trial_id','実験'),('attempt_id','試行'),('estimated_book_width_mm','推定幅mm'),('width_error_mm','幅誤差mm'),('reaching_roll_deg','reaching roll°'),('commanded_delta_y_mm','Y指令mm'),('actual_delta_y_mm','実Y移動mm'),('max_abs_j1_A','最大J1 A'),('program_status','試行結果')])}

044は書籍傾きの統一表記では右傾斜約+20.08→+15.47°（左負・右正）。reaching_rollはその逆符号。最終カメラ像では手先のroll追従により対象書籍がほぼ鉛直に見えるため、画像内の小さい傾きと世界側の20°を混同しない。

## 3. 実際の固定版・呼出し経路

`launch.py`はbwrap内で共通StorageソースとDynamixel YAMLの2ファイルを読取り専用の保存版へ重ね、同じ絶対パスをcheckerとworkerへ見せる。その他は共有パスだが、183固定対象および261保存済みローカルソースを今回照合し一致を確認した。これは現在の参照内容の確認であり、停止済みプロセスのメモリを遡って観測したものではない。

解析は`preparation_evidence/source_snapshot`の純粋関数だけをAST抽出して実行した。RealSense、xArm、Dynamixel、ROSをimportしていない。以下のリンクはこの保存版を指す。

| 段階 | 固定版ソース・関数 | 処理・誤差要因 |
| --- | --- | --- |
| ①初期認識マスク | {source('captures/thesis/manip_100test/script/formal75/experiment_recognition.py',153)} → {source('detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',52)} → {source('detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',548)} | SAM3候補とOCR照合、refine_only。75 mmの長手方向目標。候補端が実物の外縁と一致する保証はない |
| ②マスク選択・開始座標 | {source(T,136)} `_select_target_mask`、{source(T,96)} `_initial_registration` | final.png赤点からSAM3候補を選び、ORB4000・ratio0.72・RANSACで初期像に移す。認識indexは1始まり、tracker indexは0始まり。15/15でindex−1一致、選択マスクとrefinedマスクの全画素一致。対象取り違えなし |
| ③追跡マスク更新 | {source(T,218)} `_flow` / {source(T,242)} `_DualFlow.step` | LK25×25・3段・FB<1.7px、partial affine RANSAC3.5px、最低target5/background12。ターゲット250点、背景850点。背景補助最大4フレーム。マスクは画像から再分割せずアフィンwarpを累積するため、TRACKINGでも端の累積ずれや形状誤差は残り得る |
| ④追跡終了 | {source(W,927)}、{source(T,1130)}以降 | 開口完了後stop。停止要求後3組の新しいRGB-Dを読み、flow更新後の99_finalを測定に使用。補正前の画像である。対象15試行の最終状態は全TRACKING |
| ⑤側端直線 | {source(T,388)} `_fit_target_rectangle`、{source(T,479)} `_right_edge_display` | マスク高さ3～97百分位、幅MADで行を選別。左右境界をそれぞれIRLS回帰し、**両側の傾きを平均**した矩形。180°表示で右に見える辺を選ぶ。側端片側だけの線形回帰ではない。カバー曲面・台形・クリッピング・反復warpの影響がある |
| ⑥低輝度探索 | {source(T,600)} `_refine_display_book_edge` | 表示下1/3内、元線±18px、2行刻み、傾き固定の平行移動。詳細は後述 |
| ⑦TCP投影 | {source(T,557)} `_project_tcp_tip_for_display` | camera→TCP行列を反転、TCP offset=(0,0,0)。RealSenseのintrinsicsで投影し180°反転。実固定爪端の位置とは未検証 |
| ⑧符号付き距離 | {source(T,706)} `perp_gap_to_line` | `[u_tcp − (a(v_tcp−359.5)+b)]/sqrt(1+a²)`。右側が正。評価点は1点、画像外。変数名meanでも複数点平均ではない |
| ⑨px→mm | {source(T,708)} | `gap_px × 185/fx`。実測Depthはこの換算に使わない |
| ⑩roll補正 | {source(W,399)} `_plan_tcp_reprojection_y_correction` | `gap_mm / abs(cos(reaching_roll_deg))`。raw_PCA_rollを使わず、実際にreachingへ渡した調整角を度からradへ変換 |
| ⑪基準座標方向 | {source(W,425)} | `R_base_tcp R_tcp_cam [1,0,0]`のY成分の符号。絶対値0.35未満は拒否。成分の大きさそのものでは割らず、roll cosineで近似 |
| ⑫実移動 | {source(W,1018)} | 実TCP姿勢のYだけに指令を加算し同期_moveL、20mm/s・30mm/s²、safe_motion。0.10mm未満は未移動、10mm以上は再認識リトライ。補正最大1回。到達誤差>1.5mmは異常 |

初期目標のhand-eye変換は{source('xarm7/control/robot_base_coordinate.py',120)}、リーチングの経験式は{source(X,663)}。右棚挿入は{source(X,842)}の基準X+87 mmで、Yを追加補正する処理ではない。安全監視、既存1秒待機、把持後同期トルクOFF等は変更していない。

## 4. 低輝度探索と画像比較

探索画像は緑の重畳前のRGB。Gaussian3×3、sigma0.7。候補中心と左右3/5pxの平均を比較し、両隣より暗い度合いの小さい方を使う。縦6ブロックの各中央値、さらにその中央値をscoreとし、`score−0.10|offset|`最大を選ぶ。採用はcontrast≥7、block_support≥2/3、3pxより離れた次候補とのmargin≥2、探索端ではないこと。採用時のみ±0.5px以内の放物線補間。条件が満たされない場合は元線のまま。

この設計は点在する文字を抑制するが、「連続した暗い印刷」「青い縁」「隙間中央」「隣の暗色背表紙」を物理境界から識別する分類器ではない。対象の白地と青縁の境界は片側の色段差であり、両側より暗い継ぎ目条件を満たさない場合がある。041A2と043A2では黒い隙間が広く見え、探索が不採用となっている。044の青い隣接書との境界も全不採用。今回の採用例4件について、文字・ロゴへの明白なジャンプは保存画像から確認できなかった。

A（現行）とB（低輝度なし）は15/15で保存値を**誤差0.0 px**で再現。各行の元マスク端x、矩形Bのx、Aのxは`replayed/*_edge_rows.csv`に保存。`edge_slope_and_current_timing.csv`には両側の独立傾き、y480/TCP高さの線位置、片側だけ回帰した感度試算もある。

C（実際の物理書籍端）は厳密には確定できない。白い背表紙面、青いカバーの縁、曲がって隙間へ入るカバー、隣接本との接触面のどれを固定爪の境界とするか、画像外の把持高さでどう続くかが不明である。**Cの正解座標・Y補正量は欠損にした。** 代わりに、未重畳RGBを目視したROI内で白地→青縁の色変化を独立抽出したC′を感度分析として追加した。C′は実物外縁の正解ではなく、A/Bの精度評価・成功率推定には使えない。ROIと抽出条件はindependent_visual_annotation.jsonに保存した。

{table([r for r in abc if str(r['series'])==str(RUN)],[('trial','実験'),('attempt','試行'),('A_y_mm','A mm'),('B_y_mm','B mm'),('Cprime_y_mm','C′色境界 mm'),('C_physical_y_mm','C物理正解')])}

特に041A3は低輝度探索が+13.728px（垂直距離換算+2.783mm）線を動かし、Y指令を4.254→1.466mmに減らしている。この試行は成功している。低輝度探索を一律に除けば改善するという証拠にはならない。044ではA=Bであり、C′では1.909～2.622mmという異なる値になるが、これを正しい補正量と断定しない。

比較画像：`images/*_contact.jpg`（入力、認識、目標、追跡開始・全保存中間・終了・最終mask・投影）、`*_ABC_overlay.png`（全景）、`*_ABC_crop.png`（拡大）、`*_edge_inspection.png`（元RGB拡大・座標軸）、`*_search_region.png`（実探索範囲）。緑A、青B、紫C′、赤TCP。**実物Cは未確定なので描画していない**。黄色矢印は指令による画像移動の予想方向。補正後の実測画像ではない。画像は見やすさのため180°回転・縮小したのみで、露出補正はしていない。

## 5. TCP投影・方向・補正量

### 座標・符号

保存hand-eyeの`T_cam_tcp`は名前とは別に**camera→TCP**として使用される。認識は `p_base = T_base_tcp T_tcp_camera p_camera`、投影は `p_camera_TCP = inverse(T_tcp_camera) [0,0,0,1]`。保存されている逆行列との積は単位行列に最大2.22e−16で一致。TCP姿勢はmm/rad、回転はSciPy `from_euler('xyz', [roll,pitch,yaw])`。キャリブレーション生成コードのzyx表記はyaw,pitch,rollを順にRz Ry Rxへ掛けるため、このxyz外因性回転と整合する。名前や文字列だけで逆変換ミスと判断しない。

TCP原点のcamera座標は[4.143, −95.114, 177.905] mm、raw投影は[673.183, −114.707] px、表示は[1279−u,719−v]で[605.817,833.707] px。表示の+uはcamera−X。TCP表示点が書籍線より右（gap正）ならcamera+XへTCPを動かすと、剛体の書籍像は表示右へ動き、gapが減る。実際のbaseY方向はhand-eyeとTCP回転から決める。

全51条件でこの符号とcos換算を保存値から再計算。深さ185mmの平面を置き、cameraの平行移動を投影し直す数値検証では51/51で絶対誤差が減少、残差最大0.0175mm。±3mm、reaching roll −20/0/+20°の6条件でも減少（最大残差約0.0303mm）。`geometry_saved_values.csv`と`geometry_synthetic_sign_checks.csv`参照。**レンズ歪み・実物形状・TCP誤差・機構変形を含む実測検証ではない。**

### 既存リーチング校正との干渉

右棚の既存経験式は（y:初期認識baseY mm、r:reaching roll rad）：

```text
calib_trans_y = 0.0056*y + 0.4879
if -300 <= y <= -200:
    calib_trans_y += -1.5*(1-((y+250)/50)^2)
calib_roll_y = (4.1523*r + 0.3206)/cos(r)
reaching_Y = recognized_Y + calib_trans_y + calib_roll_y
then image_correction_Y is added once
```

後段の画像補正はこの経験的校正値を参照せず、TCP原点投影と書籍端を一致させる別基準で動く。**意図した経験的補償を不要な位置ずれとして戻す可能性**があり、今回の目視申告と整合する。ただし経験式が現在のテープ状態でも正しいかは未検証である。

{table(geo,[('trial','実験'),('attempt','試行'),('reaching_empirical_y_offset_mm','既存Y校正mm'),('y_command_mm','後段Y指令mm'),('empirical_offset_plus_command_mm','合計mm'),('y_after_minus_initial_recognition_target_mm','実Y−元認識Y mm')])}

全51試行中46試行で後段指令は既存校正と逆方向。従ってこの構造は対象書籍だけの問題ではない。片方を削除することが正しいとはまだ言えず、適正な固定爪位置でどちらの基準にどれだけ残差があるかを測る必要がある。

### 外挿・深さ・TCP実体

- 最下行からTCP点まで114.707px、表示下1/3のデータから更に外挿。1°の傾き誤差は画像端からの外挿だけで約0.406mm、回帰区間中心からならさらに大きくなる。部分アフィン追跡と両側傾き平均は、片側のカバー曲面を正しい直線にする保証がない。
- 固定185mmはモデル仮定。今回対象書籍の最終mask内で正のDepthがある画素は約3.8～9.9%しかなく、中央値321～719mm、plane平均339.9～792.8mmと大きく不安定。これは本当にその距離に書籍がある証拠ではない。ゼロDepth、外れ値、マスク外景、近距離測定の限界等を切り分ける必要がある。現在のplane値へ機械的に置換すると指令を最大約4.29倍に拡大し得るため推奨しない。
- 初期認識3D点を保存手先姿勢とhand-eyeでリーチング時のcameraへ移すと、対象書籍の予測Zは189.17～191.11mm、全51試行187.03～191.11mm。185との差は数%である。これは**初期認識に依存する予測**であり、最終時点の深度実測ではないが、異常なplane値を無条件採用すべきでない根拠になる。
- 原点offset=(0,0,0)。実行コード内のset_tcp_offsetはコメントで、当時コントローラに設定されていたtool offsetの実読取りログはない。保存TCP pivot結果の数値をそのまま当時の実設定とみなさない。固定爪の先端・側面・厚み・安全隙間とTCP原点の関係を別途測る必要がある。
- テープ対策は可動爪側の過開口抑制であり、固定爪やカメラ位置を何mm変えたとは記録されていない。動作時の荷重、カバーや爪の変形、取付け位置の変化の可能性はあるが、影響量は未確認。
- 挿入はbaseX+87mm。進んだTCPを「現在のcameraから見た点」として計算した感度値もgeometry_saved_values.csvに記録したが、これは挿入後の撮像でも、固定爪の接触位置の正解でもない。現在の原点投影と、前進先での爪・書籍の幾何を区別する必要がある。

## 6. 他書籍との比較

{table(bs,[('book_index','本番号'),('book_title','書籍'),('attempts','試行'),('mean_abs_y_mm','平均|Y|mm'),('max_abs_y_mm','最大|Y|mm'),('std_abs_y_mm','SD|Y|mm'),('signed_mean_y_mm','符号付平均mm'),('edge_refined_attempts','低輝度採用'),('max_abs_edge_shift_mm','最大端移動mm'),('current_events','電流検知試行')])}

計画20冊のうち実施は9冊。残り11冊は0試行で、統計量を0と偽装せず空欄にした（book_statistics_all20.csv）。対象書籍の最大補正3.885mmは全体最大6.519mmより小さく、平均2.170mmも他書籍と桁が違うわけではない。一方、電流検知は本書籍7/10、その他1/41と偏っている。対象の推定幅は登録値より平均0.950mm小さいが、他書籍にも同程度以上の過小推定があり、それだけで失敗を説明できない。

|Y|と電流検知の記述的Pearson相関は全試行0.064、初回のみ−0.127。最大J1との相関は全試行0.197、初回のみ0.027。単純に「補正が大きいほど失敗する」という関係ではない。角度、配架、隣接本、幅、試行順、機構状態が交絡する。初回44件と全51試行は別集計し、リトライを独立した実験として成功率推定していない。

画像では041は隣に「新版ロボットの力学と制御」、043～044は青いMATLAB/Simulink本が隣接し、041A2/043A2には比較的大きい暗い隙間、044は隣接書と接近した配架が見える。距離・圧力・爪の接触相手は画像だけでは定量確定できない。044の電流超過は挿入監視開始約1.27～1.37秒に記録され、Y補正処理そのものの電流エラーではない。

## 7. YAML開口幅係数の違い

共通YAMLはB=−10.2664、隔離環境の固定版はB=−8.7664。A=0.9284、backlash800、gravity=False相当は同じ。host最新版は今回の実行に使用されていない。

```text
calibrated_width = (estimated_width - B)/A
increment = int(20 * asin((calibrated_width+20)/80 - 0.25268) * 651.8986 + 800)
goal = clamp(position_before + increment, 3425, 12415)
```

Bをhost値へ変える仮定では、入力校正幅は一律 **+1.615683mm**、対象10試行の目標位置は**+281～283 counts**になる。旧Bで再計算した目標は10/10で送信記録と完全一致した。

{table(opening,[('trial','実験'),('attempt','試行'),('requested_width_mm','要求mm'),('calibrated_frozen_mm','固定版校正mm'),('calibrated_host_mm','host校正mm'),('goal_frozen','固定版目標'),('goal_host','host仮定目標'),('goal_increase_counts','差counts')])}

この1.616mmは**モデルへ入力する校正幅の差**であり、実際の爪間隔の実測差ではない。Y画像補正式にBは入らないので、B差をY方向の符号反転の原因にはできない。開口余裕や接触位置への影響は別問題として実測が必要。現在位置基準による開口直前位置のばらつきも記録列から確認できるが、物理開口を推測で断定しない。

## 8. 改善候補の比較（提案のみ）

| 候補 | 保存データで評価できたこと | 判断・追加確認 |
| --- | --- | --- |
| A 現行維持 | Aの数値を完全再現。指令追従・符号は整合 | 物理ゼロ基準未確認のまま正式系列を再開始する根拠には不足 |
| B 低輝度探索無効 | A/B全15試行比較。044は変化なし、041A3は+2.788mm増える | 一律無効化を第一選択にしない |
| C 採用条件厳格化 | 例としてsupport=1、margin≥10、|offset|≤5pxをオフライン試算。target_all_attempts.csvに保存 | 正解境界が無いのでこの数値を最適閾値と主張しない。深い影・文字の連続線・大きい隙間・端位置整合性を診断して設計すべき |
| D 不感帯 | 0.5/1/2mmを試算。0.5～1mmなら041A1/A2を未補正にするが、044は変わらない | 微小補正の不要動作を減らせるが、今回の全失敗対策ではない。位置精度・必要隙間の実測から幅を決める |
| E ゲイン | 0.5倍を試算。044は約1.53～1.94mm | 指令は減るが、正しい補正まで不足させる。成功率改善は推定不能 |
| F 実測Depth | final maskの有効率・分位点・plane平均、初期3D点の伝播を比較 | 現状の最終Depthは不安定。plane値への置換は不可。把持境界付近の有効性と座標対応を検証してから |
| G TCP投影再校正 | 行列方向の整合は確認。TCPと固定爪の実位置関係は未確認 | **優先する診断項目**。既存リーチング経験式と両立する誤差ゼロ・必要クリアランスを測る。旧行列やoffsetを今は変更しない |
| H 補正後診断画像 | 現行では無効、実測の前後比較は不可能 | **診断pilotで前後を同条件撮像する方針を推奨**。新たなカメラ起動/停止・停止確認との競合を再発させず、待機時間・露出・安全監視を別途設計・検証する。今回は実装・撮影しない |

### 推奨する順序

1. 物理的に適正な位置で、固定爪先端/側面、TCP原点、書籍外縁の関係を外部視点または校正済み目盛とともに測る。直立・左右傾斜、書架Yの異なる位置、テープ状態を記録する。
2. 同一配架のまま、リーチング終了時とY補正後の同期RGB、実TCP、カメラintrinsics/extrinsics、tool offset、手先姿勢、爪・書籍間隔を取得する。補正前後で悪化した方向・量を数値化する。外部動画を併用し、カメラの自動露出変化や時間差も記録する。
3. mask輪郭・片側境界・暗部候補の全スコア・採用理由・画像外外挿距離・回帰残差を併記し、適正位置における画像誤差のオフセットを調べる。書籍のカバー、反射、隙間、隣接本を区別する。
4. その結果からG（基準の整合）およびC（不確かな測定の拒否/扱い）を先に検討。D/Eは安全なゲイン調整として比較するが、物理基準の誤りを隠すだけの調整にしない。B/Fの一律変更は現時点では勧めない。
5. 将来の修正は実験専用コードだけでモック→診断pilot。安全閾値・停止処理を維持し、旧44件の失敗も含めて保全し、新系列の条件固定はユーザーが結果確認後に別途行う。

## 9. 確定できない事項と再開始前の確認

今回の保存データで確定できるのは、計算入力・採用した線・指令・SDK実TCP移動・挿入時電流・記録された最終成否である。**爪の実位置、実開口幅、接触した対象、配架圧、補正後の画像誤差、テープの荷重時変形、当時のcontroller TCP設定、補正しなかった場合の成功率は未確認**。

追加記録の最小セットは、同一配架の補正前後RGB/動画、固定爪と書籍外縁の物理距離、TCP offsetの読取り、行列・内参・フレーム時刻、開口実測幅とencoder値、隣接本と隙間、テープ状態である。画像外の境界は観測できる視点を別途用意する必要がある。

正式再開始前は、044の復元確認を操作者が物理的に行うこと、基準位置の妥当性と正負・左右傾斜での誤差減少を実測で確認すること、開口校正Bの採用条件を明確にすること、変更する場合は新しい診断pilotと全安全モック・固定条件検査を完了することが必要。**今回は復元確認を代行せず、新系列も準備していない。現状のまま正式100回を開始可能とは判定しない。**

## 10. 成果物・再現方法

主要成果物：

- `target_all_attempts.csv`：重複排除15試行の要求項目（空欄は未記録）。
- `current_all_attempts.csv`：今回全51試行、候補D/E/F等の計算値。
- `series_coverage.csv`, `selected_query_coverage.json`, `deduplication.csv`：探索対象・対象なし・コピーの証跡。
- `ABC_comparison.csv`, `independent_visual_annotation.json`, `replayed/`：端推定とC未確定の扱い。
- `dark_seam_profiles.csv`, `geometry_saved_values.csv`, `geometry_synthetic_sign_checks.csv`, `edge_slope_and_current_timing.csv`：符号・外挿・経験式の干渉・挿入電流の時刻。
- `opening_B_sensitivity.csv`：B差の数値。`source_view_verification.csv`, `extended_source_snapshot_check.csv`：固定版参照確認。
- `book_statistics_all20.csv`, `descriptive_correlations.csv`, `graphs/`, `images/`, `image_inventory.csv`：比較資料。
- `backup_verification.json`, `backup_inputs_before.json`, `DISCONTINUATION.json`：完全バックアップと中止記録。
- `backup.py`は今回の保全用（再実行すると別バックアップを作成するため通常の解析再現では実行しない）。

保存データ解析だけを再現するコマンド（制御コードをimportしない）：

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_diagnosis_20261217/analyze.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_diagnosis_20261217/geometry.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_diagnosis_20261217/visual_compare.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_diagnosis_20261217/supplement.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_diagnosis_20261217/extra_figures.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_diagnosis_20261217/build_report.py
```

解析先ファイルのみ再生成する。全連続フレームは保存されていないため、今回の検証は最終保存フレームでの端推定の厳密再計算と幾何感度分析であり、全追跡処理・実機動作の完全再実行ではない。
'''
(OUT/'REPORT.md').write_text(report)
print('REPORT written',len(report))
