#!/usr/bin/env python3
"""Build Japanese audit documents from saved-data aggregates; no hardware imports."""
import argparse,csv,hashlib,json,statistics,subprocess
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
O=args.output.resolve();ROOT=Path('/home/book/pro_book_SAM3/pro_hand_book_python')
M='captures/thesis/manip_100test';S=M+'/script';B=M+'/backups'
R='captures/thesis/ROC/ret';N='analysis/recognition_offline_current_20261210'
J=json.loads((O/'computed_summary.json').read_text())
H=json.loads((O/'supplemental_verification.json').read_text())
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def put(n,s):
    with (O/n).open('x',encoding='utf-8') as f:f.write(s.strip()+'\n')
def csvput(n,rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def fmt(x):
    if x is None or x=='':return '未取得／未定義'
    if isinstance(x,float):return f'{x:.6f}'
    return str(x).replace('|','／').replace('\n',' ')
def table(head,data):
    return '\n'.join(['| '+' | '.join(fmt(x) for x in head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(fmt(x) for x in r)+' |' for r in data])

conditions=[
dict(experiment='ROC正式100',date_jst='2026-11-03 16:43～23:02（0007のCSV時刻欠損）',target_height='長手75 mm',correction='なし',books='book_id 01～20、各IoU区間1回／冊',n=100,path=R+'/results/trials.csv',status='100確定行、42成功58失敗。0007 metadata未完了',evidence='100 downstream_result.json:target_longitudinal.target_height_m=0.075'),
dict(experiment='ROC旧・中断',date_jst='2026-10-24',target_height='本集計対象外',correction='別世代',books='旧計画',n='50／58',path='captures/thesis/ROC/ret_backup_20261024_232225; ret_backup_before_full_restart_20261102_144511',status='予備・旧版、正式100と混ぜない',evidence='各results/trials.csvのtimestampと件数'),
dict(experiment='認識旧正式remove_islands',date_jst='元評価2026-10-17、加工日時はmanifest参照',target_height='camera Y最小+100 mm（長手高さではない）',correction='実機なし',books='20冊×5シーン',n=100,path='captures/thesis/ret/refined/ft_expE_ck16_per_angle_max_3angle/1~100',status='完了、別世代',evidence='旧find_target_point経路、既存高さ調査・run_info'),
dict(experiment='認識2026-11-30再評価',date_jst='2026-11-30',target_height='camera Y最小+100 mm',correction='実機なし',books='20冊×5シーン',n=100,path='captures/thesis/ret/reevaluation_sam3_latest_20261130_180905',status='完了、12/10版Table Vの直接元データではない',evidence='evaluation_manifest.json:evaluator_command→thesis_ret.py→旧find_target_point'),
dict(experiment='認識12/10版Table V',date_jst='2026-12-10 01:16:09～01:26:19（評価観測範囲）',target_height='長手90 mm',correction='実機なし',books='20冊×5シーン',n=100,path=N,status='100/100完了',evidence='recognition_results.csv:target_height_m; evaluation_manifest.json:settings; full/*/sam3_refined_sam2_width_result.json'),
dict(experiment='実機90・現在採用集合',date_jst='2026-12-09 16:56:27～22:34:30',target_height='長手90 mm',correction='あり、各試行最大1回',books='20冊×5実験',n=100,path=M,status='100確定、111試行、Pendingなし。ただし除外・事後対応付けあり',evidence='results/attempts/book_summary/plan CSVと各result.json照合。幾何110件90 mm、認識失敗1件はworker指定90 mm'),
dict(experiment='実機75・新100実験',date_jst='未実施',target_height='長手75 mm（計画）',correction='あり（計画）',books='20冊×5実験（計画）',n=0,path='新データなし',status='ユーザー確認：未実施、残100実験、成功率未定義',evidence='2026-12-11本会話のユーザー回答'),
dict(experiment='認識75・同一経路の新100評価',date_jst='特定できず',target_height='長手75 mm（方針）',correction='実機なし',books='未確認',n=0,path='特定できず',status='90 mm評価を75 mm結果として転用不可',evidence='対象リポジトリの評価manifest、CSV、保存幾何の検索')]
csvput('experiment_conditions.csv',conditions)

baseline=B+'/test_run_20261209_152105/script/'
rules=[
('出庫成功','指定書籍を完全に書架外へ取り出し所定位置まで保持、操作者Y','事前確認',baseline+'experiment_runtime.py:595',S+'/experiment_runtime.py:624-638','独立画像による全件物理検証ではなく操作者判定'),
('出庫失敗','成功条件を満たさない操作者N。drop/wrong_book等の理由記録','事前確認',baseline+'experiment_runtime.py:598以降',S+'/experiment_runtime.py:634-645','プログラムsuccessとmanual_successは別'),
('最大試行回数','初回を含む4回','事前確認',baseline+'retrieval_100test_worker.py:114,718',S+'/retrieval_100test_worker.py:115,722','電流・空把持で共通枠'),
('最大再試行回数','自動追加3回','事前確認',baseline+'retrieval_100test_worker.py:1138,1257',S+'/retrieval_100test_worker.py:1187,1306','SDK通信関数内部の再送回数とは別'),
('異常電流','挿入中J1絶対電流>2.8 A、1検知で停止・退避・閉鎖・撮影姿勢復帰・新規認識から再試行','事前確認',baseline+'retrieval_100test_worker.py; retry_capture.py',S+'/experiment_arm.py:15; retrieval_100test_worker.py:1150以降','最終4回目で打切り、Y/Nは実験終了時1回'),
('空把持','把持後モータ位置3200～3800（両端含む）、退避・撮影復帰・再認識','事前確認',baseline+'retrieval_100test_worker.py',S+'/retrieval_100test_worker.py:136-137,1240以降','現在採用111試行では0検知'),
('OCR同定失敗','recognition_failed、当該書籍の動作を終了。自動再試行対象でない','事前確認',baseline+'retrieval_100test_worker.py:804以降',S+'/retrieval_100test_worker.py:805-844','認識例外を捕捉し撮影姿勢へ戻る'),
('Depth異常','認識が例外化した場合はrecognition_failedで終了','事前確認（例外処理のみ）',baseline+'retrieval_100test_worker.py:804以降',S+'/experiment_recognition.py:53-67','全Depth異常を必ず検知する規則・自動再撮影規則はない'),
('書籍幅推定失敗','recognition_failed、出庫なし・自動再試行なし','事前確認',baseline+'retrieval_100test_worker.py:804以降',S+'/retrieval_100test_worker.py:805-844','旧098の事後対応付けを事前自動規則として説明不可'),
('特徴点追跡失敗','LOST/PREDICTED等の無効計測は補正・挿入せず停止','事前確認',baseline+'retrieval_100test_worker.py',S+'/retrieval_100test_worker.py:969-984,1530-1534','非有限値も一律自動再試行にしない'),
('補正量上限超過（開始時）','絶対値>10 mmで例外・中断、クリップなし、自動再試行なし','事前確認',baseline+'retrieval_100test_worker.py:503-504',S+'/correction_limit_change.patch','旧066がこの版で中断'),
('補正量上限超過（061再開以降）','絶対値>=10 mmで補正・挿入せず退避し新規認識、電流・空把持と4試行枠を共有','途中追加',S+'/experiment_history_20261209_211111_restart_061.json',S+'/retrieval_100test_worker.py:517-518,994-1043','>から>=へ境界も変更。開始前規則とは記載しない'),
('装置・通信異常','認識段階の例外はrecognition_failed、動作段階・復帰異常は停止／Pending確認','条件付き事前確認',baseline+'retrieval_100test_worker.py; experiment_runtime.py',S+'/retry_capture.py; retrieval_100test_worker.py:1530-1534','低レベルSDK再送と実験再試行を区別。自動除外・別実験置換の規則は未確認'),
('手動中断','SIGINT非常停止、Pendingとして保持し停止確認・手動判定。動作の自動再実行なし','事前確認',baseline+'retrieval_100test_worker.py; experiment_runtime.py',S+'/retrieval_100test_worker.py:447-449; retrieval_100test.py','部分初期化で未確定結果を除外する事前規則は未確認'),
('成否の誤入力','Y/N以外は再入力。誤ったYの事後訂正・次実験を再試行に変更する規則は未確認','事前規則なし／未確認',baseline+'experiment_runtime.py',S+'/experiment_runtime.py:626-645; experiment_history_20261209_222129_correction_098_099.json','098/099は終了後に管理コードと記録を変更'),
('部分再実施・除外','021～025、061～066を退避し再実施','事前規則未確認',B+'/partial_reset_021_025_20261209_173223/reset_verification.json',B+'/partial_reset_061_066_20261209_211111/experiment_history.json','除外後の成功率を無条件の全初回成功率としない')]
rr=[dict(item=a,rule=b,timing=c,preexperiment_evidence=d,implementation=e,limitation=f) for a,b,c,d,e,f in rules]
csvput('retry_rule_audit.csv',rr)

gripper='''# 出庫ハンド寸法の監査

**実験時の左右爪の先端厚さ、根元厚さ、テーパ寸法、爪長、最大開口量を確定できる図面・実測記録は、対象リポジトリでは特定できなかった。数値は推測しない。**

| 項目 | 左爪 | 右爪 | 設計値／実測値の根拠・不足 |
|---|---|---|---|
| 先端厚さ mm | 未取得 | 未取得 | 実験時の爪と紐付く寸法図またはノギス測定が必要 |
| 根元厚さ mm | 未取得 | 未取得 | 先端厚さと別々に測る |
| 厚さ変化・テーパ | 未確認 | 未確認 | 断面形状、テーパ開始位置と長さが必要 |
| 挿入方向の爪長 mm | 未取得 | 未取得 | ロボットの挿入指令距離とは異なる |
| 最大実開口 mm | 未取得 | 共通機構 | 全開時の爪のどの断面で測ったかも必要 |
| 左右の段差・先行爪 | 寸法未確定 | 寸法未確定 | 原著Pratsの左右爪寸法を本装置へ転記しない |

ソース上の `xarm7/control/xarm7.py:195,847` の87 mmはベース+X挿入の指令距離であり、爪の長さでも実際の挿入深さでもない。電流中断時はこの距離を完走したとは限らない。

`Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml:9-19` のclose=3425、range=8190、backlash=800等はモータステップ、校正係数はa=0.9284、b=-8.7664。`HandBook_Retrieval.py:1334-1344` は `(w-b)/a` を用いる。これらから算出した制御用開口値を、実測最大開口や爪厚さとして扱うことはできない。

`Dynamixel_win_pro_hand_book/calibration_results/20261204_*/measurements.csv` は4ファイル各1行。すべて `measured_mm` が空欄で、1件aborted、3件measurement_skipped。15/20 mmはinput_mm、25.58/30.97 mm等は機構式のw_hat_mmであり、ノギス実測値ではない。

検索は対象リポジトリのPDF、STEP/STP、DXF/DWG、STL、SLDPRT、FCStd、README・設定を対象とした。ROS同梱の市販xArmグリッパメッシュは本研究の実装爪との対応がなく、寸法根拠から除外した。ユーザー指定の8頁論文にはハンド写真があるが、上記寸法を確定できる寸法図はない。外部の研究室共有資料全体を網羅したとの主張はしない。

論文掲載の優先順は、(1)左右先端厚さ、(2)最大実開口、(3)挿入方向長さと左右差、(4)根元厚さ・テーパ。実験に使った版の図面または実測日・測定器・測定断面を付した記録を追加する。
'''
put('gripper_specifications.md',gripper)

shelf='''# 密配架状態を保存データで評価できる範囲

登録書籍幅と対象書籍の**推定傾き**は集計できる。一方、爪が通過できる物理的な隙間、接触率、隣接背表紙の真の前後差・相対傾きを、今回の保存データだけで精度保証付きの値として確定することはできない。

実機の保存先にはRGB、整列Depth、intrinsics、対象マスク・対象点群・SAM3の全候補マスクがある。ただし認識失敗098/1では目標高さ・代表深度などの幾何計算結果が欠ける。全100初回のintrinsics・全候補マスク・幾何値の可用性は `shelf_saved_data_inventory.csv` に記録した。認識評価100シーンのGTは対象書籍1冊の `book spine` で、左右隣接書籍の独立GTでも実機100実験のGTでもない。認識評価GTを実機実験番号へ結合しない。

| 評価対象 | 保存データで確認できるもの | 信頼できる物理量として不足するもの |
|---|---|---|
| 左右隙間・目標高さ断面 | 予測マスク間の見かけの画素間隔 | 隣接輪郭の真値、背表紙縁のDepth、爪が通る奥行き全体の空間 |
| 背表紙の前後ばらつき | 保存Depth上の可視面の推定値 | 隣接書籍の対応付け、端での混合Depth・穴埋め誤差と不確かさ |
| 隣接書籍の相対傾き | 対象PCAと候補マスクの傾き | 隣接IDの確定、独立実測、遮蔽・分離誤りの評価 |
| 接触または明瞭な隙間なしの割合 | 画像の定性的な例示 | 実接触の定義・注釈基準・全件判定。黒い継ぎ目は隙間そのものではない |
| 爪挿入可能性 | 成否と電流閾値検知 | 爪の掃引体積、同期接触点・外力、挿入中の書籍の変形 |

仮に同一深度Zの可視輪郭間隔を換算するなら `gap≈Δu×Z/fx`。深度が違う場合は各点を `X=(u-cx)Z/fx, Y=(v-cy)Z/fy` で逆投影し、適切な断面・座標系で比較する。例001/1の保存intrinsicsはfx=912.437194824、fy=912.258056641、cx=651.935302734、cy=373.017761230、Depth scale=0.0010000000474974513 m/count。幅推定用代表深度0.402000019 mでは水平1画素≈0.440578 mmだが、これは爪挿入目標の境界で実測した深度ではなく、隙間測定値として使用していない。

初期Depthは平滑化・穴埋め後で、欠損端の外挿がある。背景の透ける隙間では得られるDepthが書籍面ではない場合もあり、単純な黒画素幅やマスク間隔のmm換算は物理的クリアランスを保証しない。補正の固定185 mmは画像誤差の制御換算用であり、この初期画像の隙間換算に流用できない。

今ある資料での論文記載は「幅10.7～23.9 mmの20種類、認識手法による推定傾き−23.58～+17.15°の書籍を含む、左右に隣接書籍のある配架条件」までとする。推定傾きはカメラXY面内の基準で、重力鉛直に対する真値ではない。「隙間0 mm」「接触率100%」「Pratsより高密度」といった未測定の数値・比較は避ける。

密配架を定量的な適用範囲として主張するには、目標75 mm付近の左右隙間（接触は別カテゴリ）、爪先厚さ、爪が通る奥行き、配架後の状態を同時に記録する。新実験を行う前に、まず既存図面・実測帳の所在を確認する価値が高い。
'''
put('shelf_density_analysis.md',shelf)

comparison=table(['評価項目','位置補正なし','位置補正あり（現在採用集合）'],[
['マスク','人工誤差マスク、GT由来','SAM3＋OCR選択、refine_only'],
['対象','book_id 01～20、各5条件；ISBN対応表は未確認','実験計画の20 ISBN、各5実験'],
['目標高さ','長手75 mm','長手90 mm'],
['IoU','0.90～1.00の20件','実機対応GTなし、IoU不明'],
['実験数','高IoU群20（全体100）','100'],
['初回成功','正式高IoU群16/20=80%（再実施履歴あり）','採用集合95/100=95%；履歴上の最初とは別'],
['再試行','選択された再試行保存先4件等、単一の最大4回規則ではない','自動10回＋事後手動対応付け1回'],
['統制','書籍配置、撮影日、誤差分布、幅・姿勢条件を同一化していない','同左']])
prats=table(['項目','Prats原著で確認した内容','本実装'],[
['同定・識別ラベル','背表紙ラベルの書籍コードをOCR。形式・位置に条件（§4）','背表紙の自然な文字と指定書籍名を照合。専用ラベルは認識入力に不要'],
['書籍端','左端線分を追跡し中心xを利用（§5.1）','SAM3マスクを追跡し長辺を頑健推定、近傍の暗い継ぎ目で端位置を補正'],
['リーチング・視覚制御','横方向の視覚サーボと前進方向の力制御を連成（§5.1）','リーチング中は追跡、到達・開口後に画像を取得して幅方向補正を最大1回'],
['力覚・補正時期','接触後は力覚によって爪を挿入（§5.2）','J1電流閾値で中断・再試行。連続的な手首力覚サーボとは異なる'],
['配架・挿入条件','背表紙は概ね共面、爪挿入を阻む密着を仮定しない。長い左爪から挿入（§5）','傾き・幅推定を使用するが物理的隙間の限界は未測定']])

revision='''# 論文修正案（2026-12-10版を直接照合）

対象PDF：`/home/book/ダウンロード/ja_miwa202612100145.pdf`（8頁、作成2026-12-10 01:44:06 JST）。原本は変更していない。本文抽出は `evidence/paper_20261210.txt`。

## 優先して直す箇所

1. **p.5 IV-CのROC高さ90 mmを75 mmへ訂正**する。正式100件の保存JSONはすべて0.075 m。p.6 Table II/IIIの90 mmは現在の認識再評価・実機の実条件として正しい。75 mmに統一する方針だけで既存結果の表記を変更しない。75 mm実機100実験は未実施。
2. p.7 V-B/V-Dに、ROCの高IoU群16/20=80%と、90 mm採用集合の初回95/100=95%を並べる。ただし高さ・マスク誤差分布・配置・評価規則が異なる参考比較であると併記する。15ポイントを補正単独の因果効果としない。
3. p.6 IV-Eとp.7 V-D、p.8 Table VI、Abstract/Conclusionの97%について、事前規則に沿う正式値としての採用を保留する。現集計97%は再現できるが、事後対応付けと途中除外の根拠が不足する。元番号維持の96%も部分再実施問題を残すため、無条件で正式値に昇格させない。
4. p.6 IV-Eに事前の自動再試行条件を限定して記載し、061再開以降に追加した補正上限再試行と、025/066のPendingを別記する。
5. p.2 II-CのPrats比較は、ラベル利用・連続する視覚／力覚制御と、本研究の自然文字照合・到達後の一回補正の違いを明確にする。「新たなラベル貼付が常に必要」とは断定せず、既存ラベルが条件を満たす施設にも適用可能な原著の前提を正しく述べる。より高密度であるという優越性は未測定。
6. p.5実験条件に書籍幅10.7～23.9 mmと推定傾き範囲を追加する。爪先厚さ・実隙間・最大開口は値を作らず未取得とする。
7. p.7の0.647は最適閾値0.646975566…の丸め表記と明記する。保存IoUを文字どおり0.647以上で判定するとTPは34から33へ変わる。感度80.95%は未丸め閾値の結果。
8. p.7 Table Vの数値は12/10の90 mm保存評価に一致する。IoU閾値到達率100%を実機出庫成功率としない。Title matchはOCR照合成立／対象GT整合という定義を併記する。
9. p.4 III-Bの補正後の残留誤差と、p.7/8のTCP移動量の区別は維持する。固定185 mmをRealSenseの実測深度と説明しない。

## 実験条件に記載する再試行規則案

「出庫成功は，指定書籍を完全に書架外へ取り出し，所定位置まで保持できた場合とし，操作者が判定した．実験開始時の規則では，挿入時の第1関節モータ電流の絶対値が2.8 Aを超えた場合，または把持後のモータ位置から空把持と判定した場合に，退避および撮影姿勢への復帰後，新たに取得したRGB-D画像を用いて認識から再試行した．試行回数は初回を含め最大4回とし，認識失敗および特徴点追跡失敗は自動再試行の対象に含めなかった．」

この文章だけで全期間同一条件を意味させない。旧066の中断後、061からの再実施に補正上限再試行を追加した経緯と、除外規則の未確認を補足資料へ明記する。再実験では開始前に、装置異常・Pending・誤入力訂正・手動再試行・除外と再配置まで定義して固定する必要がある。

## 記録訂正の説明案（3文）

「実験098の初回試行はDepth異常を伴う幅推定失敗により出庫動作に至らなかったが，誤って成功と入力されていた．元の実験番号を維持してこの判定のみを訂正した場合の最終成功率は96/100であり，直後の実験099を098の再試行へ事後的に対応付けて099を再実施した現行集計では97/100となる．後者の対応付けを認める事前規則を確認できないため，97/100は履歴を明示した参考集計とし，事前規則に従う正式評価値とは区別する．」

この短い訂正文とは別に、021～025・061～066の部分再実施と旧025/066未確定の履歴を補足表へ掲載する。Depth異常の上流原因を今回確定したとは書かない。

## 補正効果についての記載案

「位置補正を行わない人工誤差マスク実験では，IoUが0.90以上の20実験のうち16実験で出庫に成功した．一方，提案認識手法と到達後の位置補正を用いた90 mm条件の採用済み実験集合では，初回95/100の成功が記録された．ただし，両実験は目標高さ，マスク誤差の性質および配架条件が異なるため，この差を位置補正単独の効果とは解釈できない．」

「採用集合では110試行で補正量が算出され，105試行で補正動作が実行された．その実測TCP移動量の絶対値は平均1.333 mm，最大3.922 mmであり，到達後に補正要求が生じたことを示す．この値は補正後の残留位置誤差ではない．」

## 正式成功率の採用判断

現在の証拠では、事前規則に準拠した唯一の最終成功率を確定できない。97%を正式値として維持する根拠は不足し、96%への置換だけでも途中除外問題は解決しない。最初の実行を保つ監査集合には94成功・4失敗・2未確定があり、未確定2件を任意に成功／失敗へ割り当てない。75 mm実機実験は未実施であり、そこで事前規則を固定した100実験を正式評価にする方針が最も明確である。ただしこれは今後の実験設計案であり、本調査では実施していない。
'''
put('paper_revision_suggestions.md',revision)

books=rows(O/'book_dimensions.csv')
binrows=[r for r in J['roc'] if r['kind']=='iou_bin']
cstats=[r for r in J['correction'] if r['kind']=='statistics']
cbin=[r for r in J['correction'] if r['kind']=='measured_bin']
hist=rows(O/'historical_geometry_summary.csv')
inc=[r for r in J['inclination'] if r['metric']=='camera_xy_inclination_deg']
incbins=[r for r in J['inclination_bins'] if r['scope']=='retained_first_attempts']
records=rows(O/'experiment_record_audit.csv')
report='''# 書籍出庫論文の査読対策監査

調査日：2026-12-11（JST）。対象：`/home/book/pro_book_SAM3/pro_hand_book_python`。

## 最初に：13項目への回答

1. **ROCのIoU 0.90以上は16/20＝80%で一致**。全体42成功58失敗、AUC 0.771346、最適閾値0.646975566。元CSVと保存二値マスクを照合した。
2. **90 mmの現在採用された100実験は初回95%、最終97%、111試行**。元番号を維持して誤入力だけを訂正すると初回95%、最終96%、110試行。75 mm実機100実験はユーザー確認により未実施、残100、成功率未定義。
3. 補正要求が発生し実際にTCPが移動したことと、システム全体の出庫結果を示せる。80%と95%の差を補正単独の効果とは断定できない。高さ75対90 mmなどが異なる。
4. Pratsはラベルコード、リーチング中の視覚／力覚制御。本実装は自然文字＋SAM3と、追跡した端・TCP投影に基づく到達後一回の幅方向補正。原著本文の公開版を確認した（§9）。
5. 事前に確認できる自動再試行は異常電流と空把持、初回込み最大4回。認識・追跡失敗を一般的に再試行する規則はない。補正上限再試行は実験途中の追加。
6. **97%を事前規則に従う正式値として採用する根拠は不足**。事後対応付けに加え、途中の部分再実施・未確定試行の除外がある。96%にも後者の問題が残る。
7. 75 mm新実験は未実施。現在の90 mm採用集合内ではCSV・JSON・集計が一致しPendingなし。ただし履歴上の旧025・旧066はPendingのまま除外されている。
8. 20種類の登録実測幅は**10.7～23.9 mm**、平均15.71、中央値14.85、母SD3.8853 mm。最小「なぜあなたは論文が書けないのか」、最大「ScanSnap」。
9. 保存されたカメラXY面内推定傾きは**−23.5751～+17.1480°**。現在採用集合の初回で99件、全試行で110件。重力鉛直に対する実測真値ではない。
10. 爪先厚さは未確認。根元厚さ・爪長・最大実開口も対応する図面／実測値を特定できず、推測しない。
11. 幅・推定傾きまでは定量化可能。物理的隙間・接触率・挿入可能クリアランスは既存画像のみでは確定不能。
12. **PDF p.5 IV-CのROC高さ90 mmは75 mmへ訂正が必要**。Table Vの認識数値は一致。97%の位置付け、再試行規則、部分再実施、密配架条件、閾値丸めを修正する。
13. まず爪寸法図・実測帳と除外規則を確認する。75 mm新実験には事前規則固定が必要。補正の因果効果には条件を揃えた補正有無比較、残留誤差には独立測定が必要。

## 1. 範囲・証拠・保全

実機、カメラ、ROS、xArm、Dynamixel、OCR/SAM3、RANSACを起動・実行していない。既存のプログラム・設定・実験結果・論文は変更していない。出力はこの新規ディレクトリと作業用/tmpに限定した。プロジェクトのハードウェアモジュールはimportせず、標準Pythonと保存PNG読取り用NumPy/Pillowだけを使用した。

PDF `/home/book/ダウンロード/ja_miwa202612100145.pdf`（8頁、作成2026-12-10 01:44:06 JST）を直接参照した。`evidence/paper_20261210.txt` はレイアウト付き抽出。原著Pratsは出版社の書誌情報と著者名・本文を備えた公開版を参照した。図面の探索は対象リポジトリが中心で、研究室共有資料全体を網羅したものではない。

`input_manifest.json` は集計で読んだ893ファイル、`supplemental_input_manifest.json` は保存マスク・ソース・幾何等を記録する。各スクリプト末尾で入力ハッシュを再検証。実機CSVと個別JSONの比較不一致は0。保存マスク200組のIoUを再計算し、ROC100・12/10認識100のCSVと全件一致した。コピー・バックアップを独立試行として二重計上していない。

根拠の優先順位は、実験番号・時刻付き原記録と保存マスク、対応バックアップ、実験開始前ソース／途中変更履歴、現行ソース、過去報告書の順。現行ソースだけを開始前規則の証拠にしていない。過去報告の「正式97%推奨」という判断は本監査では再検討した。

## 2. 実験条件と世代の分離

'''+table(['実験','実施日時JST','高さ','位置補正','対象','数','保存先','完了状況'],[[r['experiment'],r['date_jst'],r['target_height'],r['correction'],r['books'],r['n'],r['path'],r['status']] for r in conditions])+'''

高さは推定した下端からPCA長手軸に沿う設定値であり、真の下端から爪先までの実測値ではない。75/90 mmは同じ定義の設定差。旧camera Y最小+100 mmは別定義。`grip_point.py:6-154` は0.5 percentile下端、通常±3 mm帯、必要に応じ±5/±8 mm等で実点を選ぶので、選択高さは設定値に完全一致するとは限らない。

ROC100件は `downstream_result.json/target_longitudinal` を各CSVの参照先から読み、0007のみ空参照のためルート保存値を例外的に参照した。`0075/0088/0093/0097` は `retry_attempts/` 内の正式参照先を使用した。実機は110幾何JSONが0.09 m、098/1は目標決定前失敗であり、当時workerの明示引数0.09 mを根拠とする。画像内の固定文字列「+75mm」は実行設定の証拠にしない。

`saved_target_height_inventory.csv` には保存幾何3,250ファイルを収録した。一般出庫の75 mmデータも存在するが、12月の該当44件は12/7の一般出庫であり、新しい20冊×5回の正式評価と紐付かない。これを75 mm新実験に転用しない。12/9 15:21以前のtest_runバックアップも現在の100件から分離する。

## 3. ROC再集計

'''+table(['IoU区間','n','成功','失敗','成功率%'],[[r['bin'],r['n'],r['success'],r['failure'],100*r['success_rate']] for r in binrows])+'''

全100件：42成功、58失敗。AUC=0.7713464696。成功を陽性、`IoU >= t`を陽性予測とし、Youden最大のt=0.6469755661501788、J=0.4302134647。TP=34、FN=8、TN=36、FP=22、感度80.9524%、特異度62.0690%、正解率70%。AUCは陽性・陰性IoUの全組合せ順位比較（同値0.5）から計算した。閾値一覧は `roc_threshold_points.csv`。

**丸めの注意**：文字どおりt=0.647で再分類するとTP=33、FN=9、TN=36、FP=22、感度78.5714%、正解率69%。論文の0.647は最適閾値の丸め表示としては一致するが、分類時は未丸め値を使う必要がある。

ラベル監査：正式CSVと現在planの成否は100件一致、metadataは99件一致。**0007はCSV false、metadataはtask_success=null・task_result_recorded=false、CSVのtimestampと参照パスも空欄**。保存metadataには11/3 17:00:34の動作開始、J1=5.135 Aの衝突、退避済み・ハンド復帰未完了がある。失敗ラベルを本監査で変更していない。旧10/24バックアップやbefore_retry_0059計画と現正式CSVにはラベル差があるが、同一実行の誤訂正とは断定しない。番号・両ラベル・時刻・根拠を `experiment_record_audit.csv` に全件記録した。

ROCの高IoU群80%は正式に選択された20行の率であり、予備・中断・再実施を含む「全履歴の初回20件」の率ではない。ROCと実機の自動再試行規則は共通ではない。

## 4. 実機成功率・記録訂正・除外

'''+table(['集計方法','実験数','初回成功','最終成功','試行数','最終率%'],[
['訂正前（誤Yを含む）',100,96,97,110,97],
['元番号維持・098の成否のみ訂正',100,95,96,110,96],
['事後手動対応付け＋新099（現採用集合）',100,95,97,111,97],
['実験開始前規則に厳密準拠','確定不可','確定不可','確定不可','確定不可',None],
['75 mm新100実験',0,None,None,0,None]])+'''

現在採用集合の自動再試行は10回、事後手動対応付け1回、再試行成功は052と098の2実験。直接確認できる失敗は053・069・090で、全て4試行とも挿入中J1電流閾値検知。途中失敗13試行（052で1、失敗3実験で各4）＋098/1の認識失敗1＝14失敗試行、97成功試行。幅誤差が原因との操作者コメントは仮説で、独立した原因確定ではない。空把持0、採用集合の補正上限0、追跡・通信失敗として記録された試行0。「0」はこの集合の記録上の値。

### 098/099訂正の同定

旧098/1：2026-12-09 22:01:14.469117、`recognition_failed`、幅推定no_valid_slices、操作者Y。旧099/1：22:02:04.198523（厳密時刻は下表・元CSV参照）、出庫success・Y。22:21:29の訂正操作で旧098を失敗に訂正、旧099を098/2へ対応付けた。新099は22:34:30.772934、成功。100は22:03:23.568424の元記録を保持。元の認識原本番号099は原本として残る。

記録は `backups/correction_098_099_20261209_222129/original_098_trial`、`original_099_trial` と同バックアップ `project/captures/thesis/manip_100test/results.csv`、`script/experiment_history_20261209_222129_correction_098_099.json`。現在098/2には事後対応付けの履歴が保存されている。同一書籍・撮影姿勢の近さは事前規則による許可の証明ではない。

### 部分再実施を含む「初回」の定義

本報告の「採用集合の初回」は、現在確定している実験ごとのattempt_id=1。**履歴上の最初**は12/9 15:21全初期化後に各番号で最初に実施した試行であり、部分再実施前の原記録を優先し、098/099の事後変更を戻す。12/4等の全初期化前予備試行は別世代として含めない。

'''+table(['イベント','番号','元時刻','元phase','元成否','元初回status','採用後成否'],[[r['event'],r['trial_id'],r.get('original_time'),r.get('original_phase'),r.get('old_manual_success'),r.get('old_first_status'),r.get('new_manual_success')] for r in records if r['event'].startswith('partial_reset')])+'''

旧023・旧065は自動再試行後に成功していたが、採用集合では初回成功に置き換わっている。旧025はrunning、旧066はawaiting_manualのまま。旧066は要求−11.14 mmという中断エラーを保存し、補正・挿入に進んでいない。旧記録を0 mmや通常成功へ補完していない。

履歴上の最初を保持し、098の誤Yのみを訂正した集合は、100番号に対して**94成功・4失敗・2未確定、記録済み112試行**。初回成功確定91、初回失敗確定7、未確定2。未確定を除いた91/98・94/98は選択された分母であり、正式100実験成功率として採用しない。旧066の物理的な出庫未実行は確認できるが、当時の手動最終判定を本監査が新設することはしない。

21～25の再実施理由を明記した事前規則は保存資料から未確認。61～66は旧066の上限停止後、新しい上限再試行規則でやり直した履歴を確認。元の状態をバックアップしていても、統計的な除外の事前正当性が自動的に得られるわけではない。したがって97%を事前規則準拠の正式値と認定しない。96%もこの部分再実施を許す根拠が示される場合に限る。

## 5. 再試行規則の時系列

'''+table(['項目','規則','時期','根拠'],[[r['item'],r['rule'],r['timing'],r['preexperiment_evidence']] for r in rr])+'''

12/9 15:21バックアップworkerのSHA-256は `3aaecb58234c12a4631ea64b31cbecd51a31ebd42d75730c0c345fd71c910ef3` でexperiment.jsonの初期値と一致する。現workerは `5f7b76e95cfedfe4c29a6f8563973efdc2c834c05529cb2a5afdb48ab0f856e7` で21:11の061再開履歴と一致。各ファイルは `worker_snapshot_hashes.csv`、行番号付きソースは `source_evidence.txt`。

撮影姿勢への復帰強化は予備実験中の変更で、開始前15:21バックアップに含まれる。時刻をmtimeだけで確定しない。061再開で補正上限の条件は `>10`中断から`>=10`再認識リトライへ変わった。22:21の098/099訂正時には欠番099の再開を扱う管理コードも変更された。通常のY/N受付はrecognition_failedでもYを拒否しないため、入力形式が正しいことは出庫成功の証明にならない。

## 6. 補正なし・ありの比較

'''+comparison+'''

厳密なアブレーションではない。補正あり実機100件には対応GT/IoUがなく、別に保存された認識100シーンのIoUを実機番号へ流用できないため、補正ありIoU>=0.90群の成功率は算出不能。ROC20 book_idと実機20 ISBNの一対一同定も保存計画からは確定できない。

主張できるのは、高IoU人工マスクでも失敗が残ること、到達後補正要求が多数の試行で生じたこと、および提案システム全体の記録上の成功数。補正により成功率が15ポイント上昇した、位置誤差が1.33 mm改善した、Pratsより密配架で高性能、といった因果・精度・優越性の断定は支持されない。

## 7. 補正量（符号を絶対値へ変換、母SD、欠損非補完）

'''+table(['集合','量','有効n','平均mm','中央値mm','最大mm','母SD mm'],[[r['scope'],r['metric'],r['n'],r['mean'],r['median'],r['max'],r['population_sd']] for r in cstats])+'''

採用全111試行：算出110、補正移動105、要求|ΔY|<0.10 mmで省略5、上限超過0、算出欠損1（098/1）。採用初回100試行：算出99、移動94、省略5、上限0、欠損1。省略5件の実測移動は空欄のまま。

'''+table(['集合','実測|ΔY|区間mm','n','実測取得分母','割合%'],[[r['scope'],r['metric'],r['n'],r['denominator'],100*r['fraction']] for r in cbin])+'''

履歴上の最初を保持した集合では、旧066の10 mm超中断が**1件**あり「実験全履歴で0件」とは言えない。エラーメッセージ−11.14 mmは丸め値で、commanded_delta_y_mmはnullのため平均計算へ代入しない。数値指令取得は全112試行中110、初回100中98。実測取得104／92、省略6／6。全試行の実測絶対量平均1.359878・中央値1.243851・最大3.489837・母SD0.878289 mm、初回は1.308886・1.174683・3.489837・0.873028 mm。全統計と区間は `historical_geometry_summary.csv` / `historical_correction_bins.csv`。

actual_delta_y_mmはロボットコントローラ読戻しTCPのbase Y差であり、外部計測器による独立移動測定でも、補正後の対象端との残留位置誤差でもない。追跡停止後の画像は補正指令前のもので、全試行の補正後残差を直接評価する独立GT・再撮影は確認できなかった。指令−実移動差も残差の代用にはならない。

## 8. 寸法・傾き・密配架

20冊はexperiment_planのISBNをexperiment.jsonとmaster_20260216.jsonへ照合した。30冊ファイル全体を集計していない。登録幅20件は一致。高さ・奥行きはキーがなく、測定日／器具の記録もない。詳細 `book_dimensions.csv`。

'''+table(['番号','書籍名','ISBN','登録実測幅mm'],[[r['book_index'],r['title'],r['isbn'],r['registered_measured_width_mm']] for r in books])+'''

幅：最小10.7、最大23.9、平均15.71、中央値14.85、母標準偏差3.885344 mm。

### 推定傾きと指令roll

傾きは保存JSON `target_longitudinal.book_tilt_camera_xy_deg=atan2(book_up_x,book_up_y)`。PCA軸をcamera +Y側へそろえたXY面内角で、カメラ姿勢の重力基準校正を追加した真の鉛直角ではない。生roll αは+X軸基準であり、worker:855-861はα>90°なら90°−α、α<−90°なら−90°−α、その他0°へ変換し、`adjusted_roll.json` に指令rollを保存する。今回の110件では推定傾きと調整角が丸め誤差程度で一致する。幅計算の2DマスクPCA角と3D傾きは別量。

'''+table(['集合','符号／絶対','n','最小°','最大°','平均°','中央値°','母SD°'],[[r['scope'],r['value_type'],r['n'],r['min'],r['max'],r['mean'],r['median'],r['population_sd']] for r in inc])+'''

最大絶対傾きは055/1「なぜあなたは論文が書けないのか」、−23.575079°。正最大は069/1「現代制御入門」、+17.148003°。採用初回99件の絶対平均6.850°、中央値4.616°、母SD6.375°。098/1の欠損を098/2で埋めない。

'''+table(['採用初回|傾き|区間°','n','初回成功','初回率%','最終率%'],[[r['bin_deg'],r['n'],r['attempt_or_initial_success'],100*r['attempt_or_initial_success_rate'],100*r['final_experiment_success_rate']] for r in incbins])+'''

全採用試行の区間別件数・成否は `book_inclination_bins.csv` のall_retained_attempts（同じ実験の反復を独立実験に扱わない）。履歴上の最初を復元すると傾きは全112試行中111件、初回100中99件で得られ、範囲は同じ。初回絶対平均7.128752°、中央値4.850612°、母SD6.376717°。旧025はコピー未完だが原本geometryを参照した。履歴集合の区間別率はPendingを分離した `historical_inclination_bins.csv`。実測傾きの真値は未取得。

### 論文用条件表

'''+table(['Item','Value','優先度'],[
['Number of book types','20（5反復）','本文'],['Book width (mm)','10.7–23.9；登録実測値','本文'],
['Book height / depth (mm)','未取得','補足・追加実測'],['Estimated book inclination (deg)','−23.58 to +17.15（camera XY、真の鉛直角ではない）','本文'],
['Fingertip thickness (mm)','左右とも未確認','追加確認の優先度高'],['Maximum gripper opening (mm)','実測最大値未確認','追加確認'],['Gap between adjacent books (mm)','物理的隙間未測定','密配架の主張には優先度高']])+'''

ハンド寸法は `gripper_specifications.md`、隙間換算の式・intrinsics・限界は `shelf_density_analysis.md` を参照。幅と傾きは配架状態の一部を表すが、空隙率そのものではない。

## 9. Pratsらとの差異（原著の公開本文を確認）

'''+prats+'''

出典：[原著公開本文](https://www.academia.edu/8357041/The_UJI_librarian_robot) §4、§5、§5.1、§5.2。[出版社の原著書誌](https://link.springer.com/article/10.1007/s11370-008-0028-1)で著者・DOI・誌名・巻頁を照合。公開版は著者稿のページ付けであり、出版社最終PDFのページ番号との一対一照合は行っていない。原著の爪厚さ数値や最小隙間を推測で補完しない。

提案側の根拠：`experiment_tracking.py:98,221-226,387,599-650`、worker:969-1114。端は追跡されたマスク長辺の近傍±18 pxを調べ、傾きを保ったまま継ぎ目位置を補う処理。未注釈RGBの暗さと複数ブロックの一致で採否を決める。初期特徴登録はORB、点追跡はShi–Tomasi＋双方向Lucas–Kanade、部分アフィンRANSAC。本実装の電流閾値監視をPratsの連続力制御と同じものと呼ばない。

## 10. 論文と実装・設定の照合

| 項目 | 実装・保存証拠と判定 |
|---|---|
| 高さ | PDF p.5 ROC90 mmは誤り、75 mm。p.6 Table II/III90 mmは12/10認識／現実機90に一致。75へ統一した結果はまだない |
| OCR回転 | CW90基準0,+30,−30。PDFの時計回り60,90,120°と同じ3方向。OCR_result_0deg/p030/m030、manifest settingsを照合 |
| Depth平滑化・欠損補完 | captureでdisparity→spatial→depth→hole filling。保存100シーンは取得済みfiltered Depthを入力し再適用しない。個々の取得時の全filter値スナップショットは不足 |
| Depth中央値 | refine_only経路は中央値周辺±30 countsのDepth範囲処理。ファイル名median_depthでも全画素中央値平坦化ではない（_depth_and_pca:342,404-438） |
| RANSAC背表紙平面 | あり、8 mm、ransac_n=3、1200反復（同426行）。点追跡RANSACとは別 |
| 幅 | 補正マスク2D PCA、横断slice幅の中央値、代表Depthと方向別焦点距離で換算。PDF式(2)と整合。旧11/30は別幅経路 |
| SAM3 | 12/10評価manifestのSHA=966f8614…、metadata置換記録のep19。ファイル名expE_ck16を根拠にepoch16と書かない。実機各試行のロード済み重みSHAは未保存、全依存の歴史的一致は断定不可 |
| 特徴追跡 | ORB初期登録、Shi–Tomasi点、双方向LK、部分アフィンRANSAC。FB閾値1.7 px、背景推定連続最大4フレーム。PDF Table IIIと整合 |
| 書籍端補正 | マスク長辺推定＋local_dark_seam_consensus、最大±18 px、十分なコントラスト・ブロック支持を要求 |
| TCP再投影／換算 | handeye変換でTCPを投影、画像距離換算d0=185 mm。固定換算距離であり計測深度ではない。tip offset=(0,0,0)は爪先実測寸法を意味しない |
| 補正量 | <0.10 mm省略。開始時>10中断、061以降>=10再試行。移動は各attempt最大1回 |
| 異常電流 | J1絶対値>2.8 A、1検知、PDF値一致。全関節電流の総和や力[N]ではない |
| 爪挿入 | base +X指令87 mm（xarm7.py:195,847）。爪長・完了深さとは別 |
| 再試行 | 初回含む4、追加3。上限超過を対象に含める規則は途中追加 |

### 認識評価の数値

'''+table(['評価','量','n','平均','最小','最大','母SD'],[[r['dataset'],r['metric'],r['n'],r['mean'],r['min'],r['max'],r['population_sd']] for r in J['recognition']])+'''

PDF p.7 Table VのIoU平均0.9395・最小0.8065・中央値0.9427・最大0.9762・母SD0.0267、幅MAE0.83・最大2.69・母SD0.59・Bias−0.58 mm、平均時間6.060 sは12/10評価に一致。全100件OCR照合成立、選択生マスクと対象GTのIoU>=0.5も100件。独立した書籍IDの全件再注釈を行ったわけではない。

11/30の幅MAE1.216516 mm・認識10.991828 sや、10/17元データを飛び地除去した旧正式セットの平均IoU0.924641・幅MAE1.106122 mmと混ぜない。12/10の認識時間は保存RGB-Dが利用可能になってからAPI完了まで、OCR起動・初期化・推論・終了・保存を含み、事前SAM3初期化と撮影を含まない。実機111試行の認識時間平均10.652547 sは撮影等を含む110有効試行で、同じ定義の高速化比較には使えない。

PDF Table IVのSAM3/Mask2Former/SOLOv2のAP・推論時間は今回の認識100シーン指標とは別実験。対象実験に対応する比較学習・評価の生ログを特定できず、本監査では独立検証済みとはしない。

## 11. 採用案・未解決情報・再現

そのまま使える文章案と修正箇所は `paper_revision_suggestions.md`。既存90 mmは履歴を明示した参考値とし、97%を事前規則に沿う正式値と断定しない。75 mm実機新実験は未実施で、成功率を既存90 mmから引き継がない。75 mm認識再評価も特定できず、既存90 mm表の高さだけを75へ書き換えない。

不足情報：021～025再実施理由・事前の除外規則、旧025/066の確定判定根拠、認識失敗の事後手動再試行を許容する実験開始前記録、ROC book_idとISBNの対応、実機GT、爪図面・寸法、隙間／接触／残留位置誤差の独立測定。保存データで解決可能かを先に確認し、解決できなければ新規則での75 mm実験と必要な寸法計測へ進む。

再現は、既存成果物を上書きしない新しい出力先を指定する（実機・認識再実行なし）：

```bash
python3 -B analysis/thesis_reviewer_response_audit_20261211/audit.py --output /tmp/reviewer_reproduce_NEW
python3 -B analysis/thesis_reviewer_response_audit_20261211/verify_saved_evidence.py --output /tmp/reviewer_reproduce_NEW
python3 -B analysis/thesis_reviewer_response_audit_20261211/build_report.py --output /tmp/reviewer_reproduce_NEW
```

`audit.py` はCSV/JSON集計、`verify_saved_evidence.py` は保存マスク・原本幾何・版照合、`build_report.py` は監査判断と表の出力。後者の文章は本調査時点の判断・ユーザーの未実施確認を含むため、新しい実験結果が増えた際は数値の再集計だけでなく文章の再監査が必要。入力ハッシュが変われば過去結果の再現とは扱わない。元データの絶対参照先を維持する必要がある。
'''
# Insert exact original 099 time from snapshot instead of relying on prose memory.
pre=rows(ROOT/(B+'/correction_098_099_20261209_222129/project/captures/thesis/manip_100test/results.csv'))
old99=next(r for r in pre if r['trial_id']=='099')['timestamp']
report=report.replace('22:02:04.198523（厳密時刻は下表・元CSV参照）',old99)
put('REPORT.md',report)

pdf=Path('/home/book/ダウンロード/ja_miwa202612100145.pdf')
ev=O/'evidence';ev.mkdir(exist_ok=True)
if not (ev/'paper_20261210.txt').exists():
    subprocess.run(['pdftotext','-layout',str(pdf),str(ev/'paper_20261210.txt')],check=True)
legacy_path=ROOT/'captures/thesis/ret/refined/ft_expE_ck16_per_angle_max_3angle/1~100/results.csv'
legacy=rows(legacy_path)
legacy_summary=[]
for column,absolute in [('after_iou',False),('after_width_error_mm',True)]:
    values=[abs(float(r[column])) if absolute else float(r[column]) for r in legacy]
    legacy_summary.append(dict(dataset='legacy_refined_remove_islands',source=str(legacy_path),column=column,
        absolute=absolute,n=len(values),mean=statistics.mean(values),median=statistics.median(values),
        min=min(values),max=max(values),population_sd=statistics.pstdev(values)))
assert len(legacy)==100
assert abs(legacy_summary[0]['mean']-0.9246406667125854)<1e-12
assert abs(legacy_summary[1]['mean']-1.1061215832978486)<1e-12
csvput('recognition_legacy_summary.csv',legacy_summary)
extra=[pdf,ROOT/(N+'/evaluation_manifest.json'),ROOT/'captures/thesis/ret/refined/ft_expE_ck16_per_angle_max_3angle/1~100/results.csv']
extra+=list((ROOT/'Dynamixel_win_pro_hand_book/calibration_results').glob('*/measurements.csv'))
put('document_input_manifest.json',json.dumps([dict(path=str(p),size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in extra],ensure_ascii=False,indent=2))
put('literature_sources.json',json.dumps(dict(access_date='2026-12-11',doi='10.1007/s11370-008-0028-1',
    publisher='https://link.springer.com/article/10.1007/s11370-008-0028-1',full_text='https://www.academia.edu/8357041/The_UJI_librarian_robot',
    sections=['4','5','5.1','5.2'],version_limit='著者公開本文を確認。出版社最終PDFの全文ページ照合は未実施'),ensure_ascii=False,indent=2))
print('Created REPORT.md, required condition/rule CSVs and three supporting Markdown documents.')
