from pathlib import Path
import json,csv
O=Path(__file__).resolve().parent;ROOT=O.parents[1];RUN=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515';SNAP=RUN/'preparation_evidence/source_snapshot';F=SNAP/'captures/thesis/manip_100test/script/formal75'
def read(n):return json.loads((O/n).read_text())
def csvr(n):return list(csv.DictReader((O/n).open(encoding='utf-8-sig')))
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
def n(v):return f'{float(v):+.3f}' if v not in ['',None] else '未記録'
def link(p,line):return f'[{p.name}:{line}]({p}:{line})'
rs=csvr('all_51_attempts.csv');es=csvr('edge_fit_variants_all51.csv');stats=csvr('classification_statistics.csv');env=read('environment_check.json');pres=read('preservation_check.json');su=read('analysis_summary.json')
s=[]
s.append('''# 位置補正の追加解析と正式実験045からの継続準備

2026-12-17。対象系列：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/`。

**既存系列をそのまま継続できるソフトウェア状態を確認した。044の実際の復元確認だけは操作者が行う必要がある。** 元データは完全に残っており、上書き復元・新規系列作成・条件再固定は不要だった。独立した `CONTINUATION_DECISION.json` に中止方針撤回を記録し、元の中止記録とバックアップは保持した。実験開始・実機接続・カメラ起動・サービス起動停止は実施していない。

**位置補正が逆効果となった根本原因は未確定。既存校正と画像補正が逆方向という事実だけでは異常と判断できない。** 逆方向46試行中39試行が成功し、ほぼ相殺／元目標を越える分類でも32試行が成功した。前回報告の「経験的校正と画像補正の干渉」は候補の一つであり、今回の成功対照比較により、それだけを主因とする解釈は支持できない。

対象書籍は電流検知が多いが、物理的に補正前後のずれが増えたことを計測したログはない。以下の成功率は保存済みの実施結果であり、代替アルゴリズムや補正なし条件の成功率を推定したものではない。

## 1. 全51試行と初回44試行

`all_51_attempts.csv`に依頼された全項目を集約。試行program_statusとタスク最終manual_successを分け、実TCPはmm/rad、reaching_rollはdeg、左負・右正の書籍傾斜はreaching_rollの逆符号とした。書架Yは初期認識で得たロボット基準目標Yであり、棚の独立実測値ではない。実TCP−初期目標のY差と、補正前後6要素姿勢の両方を保持した。画像外の物理境界の正解座標は作っていない。

既存校正の平行移動成分とroll成分は、固定版の次式を51試行とも保存値と1e-12 mm未満で照合した。

```text
y = 初期認識目標Y [mm], r = reaching_roll [rad]
translation = 0.0056*y + 0.4879
if -300 <= y <= -200:
    translation += -1.5*(1-((y+250)/50)^2)
roll_component = (4.1523*r + 0.3206)/cos(r)
c = translation + roll_component
合計指令オフセット = c + i（iは画像Y補正計算値）
```

分類は次の優先順。**0.5 mmは説明用の分類幅であり、実験の停止条件・不感帯・精度基準を変更するものではない。** 0.1/0.5/1.0 mmの感度集計も別CSVに保存した。

- D：cとiが同符号（ci≥0）。今回、厳密なゼロはない。
- B：逆方向で |c+i|≤0.5 mm（ほぼ相殺）。わずかに目標を越える場合もB。
- A：逆方向、|c+i|>0.5 mm、残差がcと同符号（一部を打消す）。
- C：逆方向、|c+i|>0.5 mm、残差がcと逆符号（元目標を越える）。

主表は計算指令ベース。033A1、035A1は|i|<0.10 mmで実移動なし。CSVのimage_move_executedとexecuted_classで区別し、欠測TCP移動を計測値0で補完していない。静的な合計c+iを物理爪の誤差とも呼ばない。
''')
s.append(table(['母集団','分類','件数','電流検知','試行成功','試行停止','最終成功タスク / 対応タスク'],[[x['population'],x['category'],x['n'],x['current_events'],x['program_successes'],x['program_failures'],x['final_success_tasks']+' / '+x['unique_tasks']] for x in stats]))
s.append('''
全試行表では同じタスクが複数分類に登場する場合があり、対応タスク数を列方向に合算しない。独立タスクの比較は初回44行を主解析とする。試行停止8件はすべて電流閾値検知で、タスクとしての失敗は044の1件。結果は44タスク中43成功であり、「全51試行の成功43」をタスク成功率の分母51に置き換えない。

逆方向46件の内訳は成功39、電流停止7。同方向5件でも成功4、電流停止1。B+Cの成功32件のうち、初回だけでは29件。この分布は、残留する位置誤差を画像で補正する通常挙動とも整合する。元の認識目標に戻ること自体が正しい／誤りという判定基準はない。

## 2. 対象書籍と成功対照

英語論文のミス100：10試行中7電流検知、その他：41試行中1電流検知。初回タスクだけでは対象3/4、その他1/40。対象は最終3/4成功、その他40/40成功。この差は記述上大きいが、対象書籍は4タスクだけで、配架・傾き・幅・カバー・棚位置が交絡している。書籍固有アルゴリズム欠陥の確定や統計的独立性の主張はしない。
''')
s.append(table(['実験/試行','分類','傾き°（左負）','棚Y mm','平行移動校正','roll校正','合計校正','画像Y','合計','J1最大A','試行結果'],[[r['trial_id']+'A'+r['attempt_id'],r['calibration_class'],n(r['book_tilt_left_negative_deg']),n(r['shelf_y_initial_target_mm']),n(r['reaching_translation_calibration_y_mm']),n(r['reaching_roll_calibration_y_mm']),n(r['reaching_total_calibration_y_mm']),n(r['image_y_command_mm']),n(r['combined_calibration_y_mm']),n(r['max_abs_j1_A']),r['program_status']] for r in rs if r['book_index']=='9']))
s.append('''
成功対照の選択基準を `matched_successes_by_criterion.csv` に明示した。044の観測範囲を使い、Yと符号付き傾きは範囲内、棚Yのみ±20 mmの近傍を認めた。各条件は別々の比較であり、すべて同時に一致する対照ではない。
''')
s.append(table(['類似条件','下限','上限','成功試行','書籍','値'],[[x['criterion'],n(x['lower']),n(x['upper']),x['trial']+'A'+x['attempt'],x['book'],n(x['value'])] for x in csvr('matched_successes_by_criterion.csv')]))
s.append('''
- 044と同程度のY指令+3.051～+3.885 mmでも、001・028・038は成功した。同書籍043A2も+3.252 mmで成功している。
- 044と同程度の右傾斜+15.475～+20.085°でも、014・019は成功した。044の最終像がほぼ縦に見えるのは手先roll追従後であり、世界側の傾斜が消えたという意味ではない。
- 小さな補正でも電流停止：018A1 −0.442 mm、041A1 +0.144 mm、041A2 +0.163 mm。単純に大きい補正だけを抑制すれば解決するという根拠はない。
- 041は幅誤差−1.109/−1.265/−0.918 mmで3回目成功、043は−1.064/−0.327 mmで2回目成功。位置・幅・マスク・隣接状態が一緒に変化しており、成功を一要因だけへ帰属できない。

画像比較用の別書籍4例は、044の平均に対しY差/1 mm、符号付き傾き差/5°、棚Y差/50 mmの二乗和で順位付け、書籍重複を避けて024・019・001・039を選んだ。これらのスケールは対照選択用で安全閾値ではない。039は**今回の12/17系列の成功039**で、過去のLOSTで中止した12/16系列039と異なる。

## 3. 外観・マスクの段階比較

対象全10試行と成功対照4試行について、初期RGB/認識mask、00_start、01～05_reaching、99_finalを元画像とmask重畳の左右対で作成した。各段階の右端周辺拡大、全段階一覧、最終近似線/TCP外挿を保存。`image_inventory.csv`に元パス・SHA・crop座標、`stage_mask_features.csv`に特徴点数・mask面積・bbox・保存状態を記録した。縮小一覧だけでなく原解像度pair/cropも参照できる。180°表示変換を全段階で統一し、色・露出の補正は加えていない。

主な目視結果（原RGBと重畳を対で確認）：

|観察項目|保存像で見えること|未確認事項|
|---|---|---|
|白地・青い縁・文字|対象は白い面に上側の青文字、下側の太い黒文字。右縁には細い青/暗色帯が見え、043/044では隣に青いMATLAB書籍がある|自書のカバー外縁、影、隣接青書との接触線を全高さで独立に識別できない|
|カバー形状|上端の丸み、側面の曲がり、白い面と暗い細帯の境界が直線ではない箇所が見える|カバーと本体のズレ量、押されたときの弾性変形、画像外の爪接触面|
|隣接書|041右側は「新版ロボットの力学と制御」、042は「機械学習入門」、043/044は青いMATLAB。041A2や043A2で暗い隙間が広く見える|前後段差は色・遮蔽・影から可能性を示せるだけでmm実測不能|
|照明|追跡開始像が認識像より暗い例があり、中間・最終像は明るくなる。薄い縁や曲面の局所明暗も変わる|露出変化が本件の失敗を引き起こしたという因果証拠はない|
|左右平行性|特に044A1で左右mask傾きが異なる。全高で一つの矩形を仮定すると片側の局所形状を平均してしまう|mask非平行性が実物形状、視点変化、初期分割、累積warpのどれに由来するか分離できない|
|はみ出し・不足|最終maskの輪郭は鋸歯状で、白面・青/暗色帯のどちらを含むかが高さで異なる。044A4などで縁に沿う細い不足/はみ出しの見かけがある|緑mask端を物理外縁の正解と同一視せず、独立GTがないため誤差pxやIoUを断定しない|

041～044の全10例で対象の取り違えは認めなかった。前回の画素照合でも認識選択maskと追跡の元SAM3候補は一致している。今回の保存中間像・最終像はいずれもTRACKINGで、対象を隣の本へ大きく移すような明白な崩壊は見えない。一方、**TRACKINGや特徴点数250は書籍端精度の保証ではない**。044の開始点数190/216/215/205に対して最終はすべて250で、点補充を含むため同一点の全数生存を意味しない。

初期認識が物理外縁まで完全に正しかったという正解ラベルは存在しない。開始と終了で視点・倍率・露出・画角内に見える高さが異なり、保存フレームは間引きである。「追跡中に右端が何mmドリフトした」との確定はできない。ただしLKの部分アフィンwarpはRGBを再分割して端へ吸着させる処理ではないため、初期mask誤差や非剛体カバー・非平面形状のずれを引き継ぐ可能性はある。

青い隣接書や曲面は044だけに限らず、043A2や成功対照019/024にも見える。太字の黒文字を低輝度継ぎ目として明白に誤採用した証拠もない。**044は4試行とも低輝度探索不採用**なので、文字の暗さを継ぎ目へ誤採用したことだけでは044を説明できない。

代表画像：

- [044A1の全段階](images/current_044_A1_stage_contact.jpg)
- [044A4の終了時右端、元RGBとmask](images/current_044_A4_99_final_edge_crop.png)
- [成功019の全段階](images/current_019_A1_stage_contact.jpg)
- [対象・対照の最終比較1](images/review_99_final_0.jpg)、[比較2](images/review_99_final_1.jpg)

## 4. 右端近似4方式と画像外への外挿

ここでのA/B/C/Dは前節の校正相殺分類とは別。前回報告のA/B/C（低輝度有無/物理GT）とも別の記号である。

- A：実際の左右端傾き平均の矩形側端。
- B：同じ幅外れ値除去後の右端のみ、全高。
- C：同じ行集合のうち表示下半分 y≥360 の右端のみ。
- D：同じ行集合のうち表示下1/3 y≥480 の右端のみ。

B/C/Dには同じ6回IRLS直線回帰を用い、支持行12未満は欠損とする。今回は全51×4=204条件を算出できた。各線は x=s*y+b として保存。画像最下行719、TCP高さ833.707、外挿距離114.707 pxで評価した。

**近似方法だけの影響を見る主比較は低輝度探索を全方式で外す。** Aの実行値（探索込み）を別列actual_current_y_mm、全方式へ同じ探索を再適用した感度値をy_same_seam_rule_mmとした。A＋探索の再計算は全51で保存値に1e-7 mm未満で一致した。044ではAの探索が不採用なので主比較A=実行値。
''')
s.append(table(['試行','実行A','右端B','下半分C','下1/3 D','4方式幅'],[[r['trial_id']+'A'+r['attempt_id'],n(r['image_y_command_mm']),*[n(next(x['y_fit_only_mm'] for x in es if (x['trial'],x['attempt'],x['variant'])==(r['trial_id'],r['attempt_id'],v))) for v in 'BCD'],n(next(x['edge_model_range_mm'] for x in csvr('edge_model_spread_per_attempt.csv') if (x['trial'],x['attempt'])==(r['trial_id'],r['attempt_id'])))] for r in rs if r['trial_id']=='044']))
s.append('''
044A1では片側のみ・下側のみへ変えるほどY補正が増える。A2～A4では下側のみが減らす。**右端のみ／下部のみを使えば常に誤差が減るという結果ではない。** 同じ低輝度探索をDへ再適用すると044A2は2.173、A3は2.263、A4は1.236 mmへさらに変わるが、変更後の探索採否まで変わるため、純粋な傾き効果とは区別する。

`edge_fit_variants_all51.csv`に、傾き、傾斜度、画像下端x、TCP高さx、外挿変化px、Y、現行との差、使用行数・範囲、回帰RMSE・中央値絶対残差、共通下1/3でのRMSEを全保存した。短い区間の当てはまりが良くても、外挿の物理精度が高いとは限らない。
''')
s.append(table(['群','件数','4方式Y範囲の平均mm','中央値mm','最大mm'],[[x['group'],x['n'],n(x['mean']),n(x['median']),n(x['max'])] for x in csvr('edge_model_spread_statistics.csv') if x['metric']=='edge_model_range_mm']))
s.append('''
044の平均1.197 mmに対し、同書籍の成功3試行は1.224 mm、他書籍成功40試行は1.082 mm。最大は他書籍成功群の3.896 mmで、044が唯一大きいわけではない。これは回帰方法の感度であり、各方式の正解率・成功率・優劣の証明ではない。画像外の書籍端を観測していない限り、線のばらつきを実誤差と断定できない。

[比較グラフ](graphs/edge_variants.png)、[044A1の線/TCP](images/current_044_A1_edge_variants.png)、[044A4拡大](images/current_044_A4_edge_variants_crop.png)。緑は実行線、青系Aは探索前、紫B・黄C・水色D。画像外は暗い余白と点線で表示した。補正後RGBはプロトコルで無効のため存在せず、これらは補正後の実測像ではない。

## 5. 旧90 mmとの比較

旧対象5試行は2026-12-09 18:40～18:43の041～045。バックアップコピーは別試行に数えず、前回のoriginal_capture_pathによる重複除外結果を継承した。今回は旧90の集計を `old90_target_attempts.csv` として保存した。
''')
s.append(table(['旧90試行','傾き°（左負）','推定幅誤差mm','画像Y mm','最大J1 A','成否'],[[r['trial_id'],n(r['book_tilt_left_negative_deg']),n(r['width_error_mm']),n(r['commanded_delta_y_mm']),n(r['max_abs_j1_A']),r['program_status']] for r in csvr('old90_target_attempts.csv')]))
s.append('''
旧044は右20.805°、Y+2.642 mm、J1最大1.355 Aで成功している。今回044の右15～20°を本の傾きだけで失敗必至とは説明できない。ただし以下は条件差であり、旧成功が現在の同条件成功対照という意味ではない。

|項目|旧90 mm|今回75 mm|
|---|---|---|
|目標高さ|保存認識JSONで0.09 m|固定0.075 m|
|機構|当該試行でテープ/詰め物の詳細記録なし|テープ重ね貼りの機械ストッパーを固定記録|
|校正A/B/BL|12/09 22:13の保存YAMLは0.9284 / −8.7664 / 800|固定値0.9284 / −8.7664 / 800|
|リーチング式|同22:13保存版のmove_to_target_xyz_and_rollは今回固定版とAST一致|今回各試行の成分ログから式一致を確認|
|把持OFF|同日保存HandBookは把持完了後同期OFF|実験専用の同期OFF、保持タイマーなし|
|開口完了|当該5試行の詳細gripper_opening記録なし。後日のソースを当時の実読値の代わりにしない|位置<150 counts・速度絶対値<20・3回連続等の専用判定とログ|
|ソース厳密性|22:13保存版は18:40の試行より後で、試行単位の固定183検査はない|開始時manifestと隔離参照先183全一致|
|画像/位置補正|保存側端計算を前回再現済み、結果Yは上表|1回補正、補正後RGB無効|

旧YAMLとHandBookを根拠に「旧90は現在共通YAMLのB=-10.2664だった」「旧90は必ず3秒非同期保持だった」と推測しない。旧保存版との比較は履歴証拠であり、各旧試行のメモリ内コードを完全に証明するものではない。

## 6. 通常出庫の2回補正（調査のみ）
''')
s.append(f"現在の通常出庫は {link(ROOT/'Retrieval_integration_from_capture_roop.py',899)} の `for pass_index in (1, 2)`。通常trackerは {link(ROOT/'xarm7/control/tracking.py',940)} `measure()` と {link(ROOT/'xarm7/control/tracking.py',1075)} のlive取得を使う。正式固定版は {link(F/'retrieval_100test_worker.py',927)} のstop後1回のみ。\n")
s.append('''
|項目|現在の通常出庫|今回の正式実験|
|---|---|---|
|回数|最大2回の計測/補正、forで必ず2計測へ進む|1計測/補正|
|第1計測|measure()、追跡スレッド内で新しい整列RGB-Dを3組読込み、最後を使用|stop()後に新しい3組を取得し追跡終了|
|第1補正後|同じカメラを動かしたまま追跡を継続。LK/FB/RANSACでmaskをwarp|カメラ追跡停止済み。追加RGB取得無効|
|第2計測|stop()後にさらに新しい3組を取得しmask更新、同じ端推定/TCP投影式|なし|
|maskの性質|SAM3再分割ではない。既存maskの追跡更新|同じ追跡方式で第1回まで|
|終了条件|各回abs(dy)<0.10ならその回をskip。第1回skipでも第2計測あり。最大2回、最終補正後の第3計測なし|abs(dy)<0.10ならskip、以後挿入へ|
|上限|**現在の定数は20.0 mm**。各dyと、開始Yから現在/計画/実到達の累積変位を20で判定（>）。コメントに10 mmとあるが実値を優先|**10.0 mm以上（≥）**で補正/挿入せず既存の新規撮影・再認識リトライ|
|累積の意味|開始Yからの正味変位。往復距離の合計ではない|1回の絶対指令値|
|追跡失敗|LOST/PREDICTED fitでは計測例外、値なし/timeoutは挿入へ進まず例外経路。finallyでtracker停止|固定版の既存追跡失敗・停止/記録経路を維持|
|時間|measure待ちtimeout10秒、stop join8秒、各fresh pairの待ち上限2秒。15fpsの追加3フレームは名目0.2秒相当だが、実追加時間は未測定。移動、演算、待機、保存も増える|現行保存時間のみ。今回データで2回方式の実時間は評価不能|
|安全監視|各moveLをsafe_motionで同期実行、前後の停止要求・ROS状態・SDK戻り値・有限TCP値・到達誤差norm≤1.5 mmなどを確認|既存の電流2.8 A/停止確認/補正後require_stopped等を維持|
|正式導入|現在の共通コードをそのまま取り込むと回数だけでなく上限も変わる|**今回導入しない**。同一系列の途中変更は比較条件を変える|

実行の詳細は通常出庫905/908/955/985/994行、tracker1087/1178行等を参照。第2取得のためにカメラを再起動せず、既存トラッキングストリームを使う。新しいフレームがあることと、誤ったmask端が修正されることは別である。

2回補正の原因別評価：

|原因候補|改善し得る状況|改善しない／悪化し得る状況|
|---|---|---|
|固定Depth換算誤差|正しい端とTCPを使い、換算ゲインだけが多少違えば残差を再計測して減らせる|Depth誤値や面の変化でゲイン過大・符号不整合なら振動/過補正。近距離の無効Depthを無検査採用しない|
|アーム位置決め誤差|再計測が実到達後で物理境界を正しく捉えれば残差補償|今回49実移動の指令との差は最大約0.00101 mmで、このログでは大きなSDK追従誤差は確認できない。物理たわみは別|
|一時的な追跡誤差|次フレームで正しい観測に回復するなら改善可能|同じ累積maskをwarpし続けるのでドリフトが自動で消える保証なし|
|書籍端誤推定|最初の一時誤検出が次で正しくなる場合のみ|一貫して誤った縁/影/隣接本に合わせると誤ったゼロへ収束、またはさらに移動|
|TCP投影校正誤差|原理上、再計測だけでは一定バイアスを除けない|同じ誤投影点へ繰返し合わせる|
|画像外外挿誤差|次像で見える形状が改善し、より正確な線になるなら可能性|同じ形状仮定・同じ画像外評価点ならバイアス残留|
|固定爪とTCP原点の不一致|物理爪を正しい評価点としてモデル化した後の残差には有用|原点違いを繰返しゼロにしても物理固定爪は合わない|

理想化した一次元残差r、一定観測バイアスb、換算ゲインgでは r_next=(1−g)r−g*b。b=0かつ0<g<2なら残差低減を期待できるが、b≠0なら収束先は−bである。これは原理説明であり、今回の成功率・改善量予測ではない。現在の記録には第1補正後RGB/物理誤差がないため、実データで第2回の補正値を算出したことにはしない。

将来必要なら、新しい条件系列または別診断で、共通の現在20 mmを流用せず元の10 mm上限・累積変位・LOST扱いを明示し、補正後観測の有効性、通信/同期遅延、最後の残差、固定爪との実関係を検証してから採用する。今回の045以降には導入しない。

## 7. 継続決定・保全・再開前検証
''')
s.append(table(['項目','結果'],[['元データとbackup','11,189実験ファイル + 6 runtimeファイル = 11,195、6,462,027,708 bytes。相対パス・サイズ・SHA-256全一致'],['復帰方式','元データをそのまま使用。コピー戻しなし、新系列なし'],['過去記録','001～044・044の失敗・全51試行・旧DISCONTINUATIONを保全'],['進捗','44件、43成功、1失敗、51試行、7リトライ'],['Pending / 復元','Pendingなし。044の復元確認待ちを未確認のまま保持'],['次回','045 / book_index9 / repetition5 / 英語論文のミス100'],['固定条件','公式launch.py check成功。183固定ソース全一致、master/実験計画/モデル関連30ファイル一致'],['SAM3 SHA','966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d'],['隔離環境','親/子の183ハッシュ、Python、cwd、mount namespace一致。B=-8.7664。共通B=-10.2664を上書きしていない'],['CUDA','PyTorch2.11.0+cu130、CUDA13.0、4 MiB実割当とGPU演算成功'],['GPU','22:30時点空き4,384 MiB。後日の空き保証ではない'],['SAM3','既存サービスready=true、strict_load spine/end=true、ロード各1。health/model-infoの読取りだけ'],['ディスク','22:30時点空き131,257,901,056 bytes（約122.2 GiB）'],['worker/lock','確認時点でsupervisor/worker/OCRなし、実験lock保持なし。最終状態はfinal_verification.json参照']]))
s.append('''
SAM3のディスク重みSHA一致と、稼働中サービスのパス/strict_load証跡は区別した。サービスのメモリ内重みを独立に全バイト検査したとは主張しない。保存先とruntimeの完全照合には固定manifest、261保存ローカルソース、画像、logs、journal、CSV、計画を含む。

維持した条件：75 mm、A constant・全姿勢800 counts・gravity=False相当、開口校正B=-8.7664、補正1回・上限10 mm、J1 2.8 A、最大4試行、既存再試行・開口完了・同期把持OFF・認識/OCR/追跡・安全監視・評価規則・入力回数・テープ機構記録・補正後RGB無効。D用角度パラメータがmanifestに残っていてもpolicy=constantなのでDを有効化していない。

中止記録はバックアップ内にあり、実験プログラムを起動禁止にするフラグではなかった。従ってプログラムや結果を書換えて「復帰」させる必要はない。新しい継続決定は本ディレクトリの `CONTINUATION_DECISION.json` のみ。元の中止理由を履歴から消していない。

**再開を妨げるソフトウェア整合性問題は見つからなかった。未了なのは操作者による044の停止・退避・ハンド停止・再配架の実確認である。** 現象の根本原因は未解明のままであり、同一条件を継続するという今回のユーザー判断を記録した。ソフトウェアの検査通過を実機安全性や位置補正の有効性の追加実証と扱わない。

## 8. 操作者の確認項目と操作

今後は通常入力を増やさず、可能な範囲で、補正前の固定爪のどの面とどの書籍縁が合っているか、補正指令の符号/量、動いた直後と挿入開始時の関係、カバーの曲がり、隣接本との継ぎ目/影、接触開始位置を実験番号と対応付けて観察する。数mmの印象とエンコーダ/SDKの実測値を区別する。新しい定量診断を行う場合は別途計画し、この系列へ無断で撮影・入力・制御変更を追加しない。

操作は [COMMANDS.md](COMMANDS.md)。044復元待ちがある現在は、最初のresumeはSDK停止状態読取りとSTOP/再配架Enterによる**確認保存のみ**で終了する。確認後に同じresumeをもう一度実行すると045が開始する。STOPは実験停止命令ではなく、操作者の確認入力である。未確認状態を自動で完了扱いにはしていない。

正常終了は成否確定後の再配架プロンプトでq。次回はstatus/checkし、復元待ちがあれば同じ確認のみの起動を先に済ませ、その後resumeする。今回これらのresumeは一切実行していない。

## 9. 成果物と再現

- `all_51_attempts.csv`：全項目、校正分解、相殺分類、試行/最終結果。
- `classification_statistics.csv` / `classification_tolerance_sensitivity.csv`：初回と全試行を分離。
- `matched_successes_by_criterion.csv` / `matched_successes_joint_nearest.csv`：比較成功例の選択基準。
- `edge_fit_variants_all51.csv`：204近似条件、外挿座標、残差、Y指令。
- `edge_model_spread_*.csv`：044/同書成功/他書成功の感度比較。
- `stage_mask_features.csv` / `image_inventory.csv` / `images/`：段階比較、元パスとSHA、拡大画像。
- `graphs/`：校正と画像補正、分類別結果、端近似方式の比較。
- `old90_target_attempts.csv` / `source_provenance.csv`：過去比較と使用ソースSHA。
- `reaching_formula_validation.csv`：51件の校正式再計算照合。
- `CONTINUATION_DECISION.json`：独立した継続決定。
- `preservation_check.json` / `fixed_condition_check.log` / `environment_check.json` / `final_verification.json`：保全と実行環境。

解析の再現（保存データのみ、新analysis内の生成物を再生成）：
```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_followup_resume_20261217/analyze_followup.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_followup_resume_20261217/review_montage.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_followup_resume_20261217/supplement_followup.py
.pro_hand_book_fixed/bin/python -B analysis/retrieval_y_correction_followup_resume_20261217/build_report.py
```
解析は固定版の純粋な画像/数値関数だけをAST抽出し、実機モジュールをimportしていない。今回の再開準備では実験コードを修正しておらず、制御モックを新規実行したとは報告しない。前回準備の224件成功記録とは区別し、今回は51件の数式・204条件の画像再計算、固定checker、CUDA、保全照合を実施した。
''')
(O/'REPORT.md').write_text('\n\n'.join(s)+'\n')
print('report bytes', (O/'REPORT.md').stat().st_size)
