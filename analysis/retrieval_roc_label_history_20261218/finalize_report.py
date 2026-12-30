#!/usr/bin/env python3
"""Write supplementary evidence and report without replacing any file."""
from pathlib import Path
import csv, json, hashlib, io
O=Path(__file__).resolve().parent; R=O.parents[1]
extra={}
def read(p):
    p=Path(p);p=p if p.is_absolute() else R/p;b=p.read_bytes()
    extra[str(p)]={'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'size':len(b)}
    return b
def csvrows(p):return list(csv.DictReader(io.StringIO(read(p).decode('utf-8-sig'))))
def writejson(name,obj):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False)
def writecsv(name,rr):
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
for p in ['detection/pro_handbook/thesis/roc_retrieval_continuous.py',
 'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',
 'detection/pro_handbook/sam_py_demo/modules/grip_point.py',
 'analysis/recognition_offline_current_20261210/target_height_investigation/summary.json',
 '/home/book/ダウンロード/ja_miwa202612100145.pdf']:
    read(p)
issues=[
 dict(scope='manuscript lineage',trial_id='0001-0100',kind='unconfirmed',detail='12/05 manuscript figure input, exact reader, and build linkage not found; 0 comparable, 100 unknown',evidence='Nov03 historical full-file SHA verifies existence of current data before Dec05, not manuscript usage'),
 dict(scope='manuscript lineage',trial_id='0001-0100',kind='unconfirmed',detail='12/10 PDF values verified, but original figure source and build linkage unavailable; named Dec10 audit is independently linked to current CSV',evidence='analysis/thesis_reviewer_response_audit_20261211/evidence/paper_20261210.txt:431-436'),
 dict(scope='label adjudication',trial_id='0007',kind='unresolved',detail='formal CSV=false, plan completed=true/false label; metadata success blank/task_success null/task_result_recorded false; operator confirmation and sparse CSV row creation command unavailable',evidence='captures/thesis/ROC/ret/captures/0007/trial_metadata.json:94,99,548-555; results/trials.csv:8'),
 dict(scope='IoU repair',trial_id='0007',kind='non_label_change',detail='Nov03 backup actual_iou and error_parameters blank -> filled from saved masks; success false unchanged',evidence='evidence/nov03_iou_repair_public_tool_results.json:28'),
 dict(scope='pre-motion retry candidates',trial_id='0075;0088;0093;0097',kind='candidate_replacement_not_confirmed_physical_retry',detail='old candidates have robot_motion_executed=false and no label; adopted retry candidates have true and confirmed labels; RGB/GT/artificial hashes differ; exact reason for abandoning candidates not saved',evidence='all_saved_attempts.csv'),
 dict(scope='threshold rounding',trial_id='0036',kind='classification_difference',detail='score=0.6469755661501788; literal 0.647 excludes one positive; sensitivity 78.5714%, accuracy69% vs unrounded 80.9524%,70%',evidence='captures/thesis/ROC/ret/results/trials.csv:37'),
 dict(scope='historic runtime',trial_id='0001-0100',kind='limited_evidence',detail='75mm saved for all100; no-visual-correction supported by saved source route and manuscript, but no immutable complete Nov03 command/runtime snapshot',evidence='physical_records_100.csv; evidence/git_history.json'),
]
writecsv('differences_and_unknowns_summary.csv',issues)
a=csvrows('captures/thesis/ROC/ret/results/trials.csv.bak_20261024_164031')
b=csvrows('captures/thesis/ROC/ret/results/trials.csv.bak_20261024_200556')
old_changes=[dict(trial_id=x['trial_id'],field=k,before=x[k],after=y[k],same_other_fields=all(x[z]==y[z] for z in x if z!=k),
                 old_timestamp=x.get('timestamp'),scope='old Oct24 records, not current Nov03 population')
             for x,y in zip(a,b) for k in x if x[k]!=y[k]]
writecsv('old_generation_row_changes.csv',old_changes)
writejson('evidence/search_scope.json',{
 'local_completed_scopes':['captures/thesis/ROC/ret*/results CSV files and current per-trial metadata/masks',
 'specified Dec11 and Dec18 analyses plus Dec10 target_height_investigation',
 'Git all refs for retrieval ROC data and relevant source files',
 '/home/book/ダウンロード; /home/book/Downloads; /home/book/Documents; /home/book/ドキュメント; /home/book/デスクトップ (filename search)',
 '/home/book/box/Arai-lab-Box/99-Experiment-PC-Sync/pro_BOOK（出版物流）_2025/三輪_認識論文 (filename inventory and CSV reads)',
 'targeted public historical session records in Nov02-Nov03 and filename/marker search in Oct-Nov; no private reasoning exported'],
 'not_claimed':'Not an exhaustive search of all Box storage, other PCs, remote revision history, unpublished manuscripts, or deleted records',
 'found_manuscript':'/home/book/ダウンロード/ja_miwa202612100145.pdf',
 'missing_specific_sources':['Dec05 manuscript and exact Fig6 source CSV + reader/build record','Dec10 original Fig6 source/build record','Dec18 manuscript original (Dec18 local audit is present)','0007 operator y/n or interrupted f input and command that added sparse row','Nov03 full execution command/code snapshot and four rejected candidate reasons']})
report='''一部または全部を確認不能：12月5日原稿 → 12月10日原稿 → 12月18日集計の「各原稿で実際に採用した100試行」の完全な連鎖は確認できない。一方、保存された正式CSVについては、2026年11月3日23:13 JSTの記録 → 12月10日の保存監査 → 12月11日の保存監査 → 12月18日現在で、100件の成否ラベルが一致する。

本調査は既存記録の読取りと新規派生ファイル作成のみ。実機・カメラ接続、再実験、再推論、マスク再生成、既存CSV・原稿・manifestの編集は行っていない。対象は出庫ROCのみで、入庫ROC、通常認識100シーン、提案システムの実機100タスク・113試行は集計対象外。

**優先回答1：12月5日版と現在の同一性**

12月5日版の原稿・図表の入力CSVと読込／ビルド記録を特定できなかったため、その版そのものとの比較は **比較可能0、一致を確認0、変更を確認0、未確認100**。「変更を確認0」は「変更なし」の証明ではない。ただし、12月5日より前の11月3日に現行CSVと同一のファイルが存在していたことは、当日の公開ツール出力に保存されたSHA-256で確認できる。

11月3日の100件バックアップと現行のラベルは **比較可能100、一致100、変更0、ラベル比較未確認0**。変化は0007の `actual_iou` と `error_parameters` の補完だけで、`success=false` は補完前後とも同じ。他99行は全列同一。補完後CSVのSHA-256は `ab801e376f8e2a68ba69d344920cd792b52bf4cb4cd712a8f0e29613ad161043` で、現在の正式CSV、Box上の `三輪_認識論文/trials.csv`、12/10・12/11・12/18保存manifestの値と一致する。**保存時点同士の一致であり、観測されない期間中の一時的編集まで不存在と証明するものではない。**

11月3日23:13:36 JSTのバックアップhashと23:13:57 JSTの補完後hash・差分検証が一次的な時点根拠。ファイル名の `230245` やmtimeだけから時点を決めていない。元記録は `/home/book/.codex/sessions/2026/11/03/rollout-2026-11-03T23-12-37-01a1a1c1-3ac7-7ab3-bc2a-78defb3d5d8a.jsonl:58,77`。公開ツール結果のみを [証拠抜粋](evidence/nov03_iou_repair_public_tool_results.json) の13・28行へ保存した。

12/10名の保存監査 `analysis/recognition_offline_current_20261210/target_height_investigation/summary.json:2` は `created_at_jst=2026-12-10T01:33:25.108574+09:00`。同監査の `input_manifest_before.json` の `captures/thesis/ROC/ret/results/trials.csv` キーが現行hashと一致し、`roc_final_100_heights.csv` の `task_success` は100/100一致。12/11監査の `roc_trial_audit.csv:2-101` の `success` も100/100一致。12/18 `audit_roc.py:7` は同じ正式CSVを読み `actual_iou>=.9` の20件を選択し、`evidence/roc_source_manifest.json` に全体CSVの同じhashを保存している。従って、これら保存監査から現行までのラベル比較はいずれも **100/100一致、変更0、未確認0**。12/18高IoU表の直接の行別対象は20件であり、残り80件の同一性は全体CSVのhash照合による。

99件は計画ID・book_id・IoU区間・seed・実施timestamp・RGB/Depth/GT/人工マスク参照先を照合。0007は正式CSVの日時・参照先が空なので、計画キー、保存metadata、IoU補完の当日記録で対応させた例外1件として明記した。**「100件のラベルの一致」と「100件すべてに同程度の物理試行識別情報がある」は同義ではない。** 現在のファイルhashを過去撮影時のhashとみなしていない。過去manifestで検証可能だった756参照はすべて現在と一致した。

担当者の説明する「暫定」の理由は、どの実験を75 mmへ統一して再実施するか未決定だったという実験方針の経緯である。この説明を各行の未確定／訂正履歴へ置き換えてはいない。ROCが75 mmだったことは保存値で確認できるが、「暫定」と書いた意図を説明する当時の文書と12/5原稿の入力対応は未確認。

**差異・不明点のみ**

| 対象 | 残る差異・不明点 | 根拠 |
|---|---|---|
| 12/5・12/10原稿との接続 | 原稿の入力CSV・図表ビルド記録が未特定。現在の値が一致しても各原稿の全ラベル不変とは断定不可 | `evidence/search_scope.json`; 12/10 PDF抽出 `paper_20261210.txt:431-436` |
| 0007 | 正式CSV false、metadata未確定。誰がいつどの操作で正式行を追加したか未確認 | `ret/results/trials.csv:8`; `ret/captures/0007/trial_metadata.json:94,99,548-555` |
| 0007のIoU | 空欄から0.45205180759670316へ11/3に補完。ラベル変更ではない | `differences.csv`; 当日公開ツール結果28行 |
| 0075・0088・0093・0097 | 動作前候補を再撮影・再生成して採用。旧候補を捨てた具体的理由は未確認 | `all_saved_attempts.csv` の `adopted`, `robot_motion_executed`, 各hash |
| 0036 | 丸め後の0.647を実際に適用すると陽性判定から外れる | `ret/results/trials.csv:37`, `actual_iou=0.6469755661501788`, `success=true` |
| 補正なしの厳密な実行証明 | 当日ロードされたコード全文・完全な実行引数は未保存／未発見 | `evidence/git_history.json`; 下記条件照合 |

表中 `ret/` は `captures/thesis/ROC/ret/`。全100件は [対照CSV](trial_comparison_100.csv)、個別差分は [差異CSV](differences.csv)、未確認を含む一覧は [差異・不明一覧](differences_and_unknowns_summary.csv)。

**優先回答2：0007を失敗として扱う根拠と限界**

根拠は二段階に分かれる。正式集計上の根拠は `results/trials.csv:8` の明示的 `success=false` と `results/experiment_plan.csv:8` の `completed=true, success=false`。11/3夜のバックアップにも既にfalseが存在し、同日IoU補完では成否を変えていない。物理的な停止の根拠は、metadataの `robot_motion_started_at=2026-11-03T17:00:34.699371+09:00`、`collision_detected=true`、`collision_stage=insert`、`collision_current_a=5.135000228881836`、`collision_threshold_a=2.8`、`safe_retreat_completed=true`。独立した `captures/retrieval/20261103_165922_live_roc_retrieval/j1_current_log_20261103_170041.csv:2` も `result=current_threshold`、最大5.135 Aを保存している。

一方、metadataの `success=""` (12行)、`task_success=null` (94行)、`task_result_recorded=false` (99行)、`completed="false"` (11行)、`gripper_restored_after_collision=false` (555行) は残る。通常のY/N入力、再開時のf入力、手動記録コマンド、判定者／確定時刻は見つからない。従って **「正式CSVでは当時から失敗として採用され、挿入停止ログがその扱いを支持する」は言えるが、「操作者の正式な失敗判定入力を確認した」とは言えない。** 本調査はnullを失敗へ変換せず、既存のfalseラベルをそのまま再集計した。

`results/trials_before_mark_0007.csv` は0001〜0006のみで現行先頭6行と全列一致、`experiment_plan_before_mark_0007.csv:8` は未完了・空ラベル。その後の100行バックアップには疎な0007=false行がある。記録上は「未記録からfalse行が追加された」前後状態を確認できるが、追加操作と具体時刻は特定できない。10/24の別試行0007のfalseを根拠にはしていない。

保存コードの通常経路は `roc_live.py:393-412` でy/yes/n/noだけを受理し、metadataへ `task_success`, `completed`, `task_result_recorded`, `completed_at` を書いてから `roc_experiment.py:1507-1530` でplanとCSVを更新する。`roc_retrieval_continuous.py:209-228,250-276` の中断復旧も明示的s/f入力後に同じ確定情報を書く。空入力を失敗へ自動変換する処理ではない。`run_state.json` の100件完了は `roc_retrieval_continuous.py:85-88` がplan.completedを数えた結果であり、0007の手動判定を独立に証明しない。この通常保存経路と現在の疎な0007行は整合しないため、生成元の欠落を留保する。

**採用・旧候補・旧世代の区別**

0075 / 0088 / 0093 / 0097のcanonical metadataは順に11/3 21:54:40、22:46:30、22:53:12、22:58:49の候補で、全て `robot_motion_executed=false`, `task_result_recorded=false`, `task_success=null`。採用先は順に `retry_attempts/20261103_215455_667835`, `20261103_224650_243544`, `20261103_225327_240132`, `20261103_225903_136601`。それぞれの `trial_metadata.json` に動作開始と `completed_at`、ラベルtrue/false/true/falseがあり、CSV行76/89/94/98はその参照先と一致する。

旧候補と採用候補ではRGB・GT・人工マスクhashが各4件とも異なる。同じ保存画像に人工マスクだけを再生成した履歴ではなく、少なくとも保存画像の異なる候補へ進んでいる。旧側には動作開始も挿入電流ログへの参照もなく、採用側は各1本の実挿入ログを持つ。保存された104 metadataは動作あり100、動作なし4であり、採用100件の挿入ログも計100本。したがって **失敗した物理出庫を成功までやり直したこと、又は確定済みラベルを訂正したことの証拠にはならない**。旧候補を再生成した具体的理由、事前の採用規則の文書は未確認で、保存済みデータから推測して補っていない。

`roc_live.py:80-85` はcanonicalが存在するとretryディレクトリを選び、90-94行の `generate_for_bin` と118行の `candidate_attempts=generated.attempts` は人工マスク候補探索回数を保存する。これを物理的な再試行回数と解釈しない。正式に採用されている根拠はCSVの参照先と確定metadataであり、mtimeによる「一番新しいから採用」ではない。

10/24旧50件・58件は現在とRGB/GT/人工マスクhashが **全件不一致**、実施日時も異なる。同番号ラベル一致は34/50、40/58、差は16/50、18/58だが、これは現在の物理試行のラベル訂正数ではない。旧50件と58件は重複する保存世代で、別々の母集団として現行100へ加算しない。`experiment_plan_before_retry_0059.csv` も旧58件系列の計画情報である。さらに古い10/24の3行バックアップ間には0003の `success:true→false` という同一CSV行の変更があるが、現在の11/3系列とは別で、これを12/5以後の変更に数えない。[旧世代照合](pre_restart_physical_trial_comparison.csv)、[旧行変更](old_generation_row_changes.csv) に保存。

**読込規則・版の特定**

現行正式分析関数 `detection/pro_handbook/thesis/roc_experiment.py:1550-1567` は `ret/results/trials.csv` の `actual_iou` と `success` だけを使用し、IoU非空かつsuccessがtrue/false/1/0の行を採用する。metadataの `task_success` や `downstream_result.success` で上書きしない。空欄・null文字列・未確定は対象外で、自動的にfalseにはならない。`downstream_result.success=true` は幾何処理成功であり、出庫成功ラベルではない。

12/10名の監査は `analyze_saved_heights.py:263-281` で同CSVのsuccessを転記し、metadataとの不一致を別欄へ保存する。12/11の `audit.py:266-285` も正式CSVを優先し、planの一致をassertしてmetadata不一致を記録する。12/11スクリプトには `r['success']=='true'` という二値化があるため、一般に未知値が入ればfalseになる実装だが、当該入力では100件全て明示true/falseであり、0007のnullを読んだ結果ではない。12/18の `audit_roc.py:7-17` もCSVを読み、IoU≥.9の20件を抽出する。**12/5および12/10原稿の図表そのものの読込コードは特定できないため、これら監査スクリプトを原稿の作図コードだったとは扱わない。**

本解析 `analyze.py` は未知ラベルをNoneのまま扱い、ラベルのある件数とIoUもある有効件数を別々に記録した。既存の正式analyze関数は出力を書き換えるため実行していない。

**優先回答3：掲載値の独立再現**

現在採用の100件はbook_id 01〜20が各5件、各IoU区間が20件。成功42・失敗58、区間別成功は低い順に3/20=15%、5/20=25%、8/20=40%、10/20=50%、16/20=80%。IoU≥0.90は16/20。元二値マスク100組を画素ごとの積集合／和集合で再計算し、保存IoUと全件一致した。0007も10,366/22,931=0.45205180759670316。マスク再生成や推論はしていない。

成功を陽性、IoU≥tを予測陽性とし、AUCは全正負対の順位比較（同点0.5）とROC台形積分の独立2方式で一致した。**AUC=1879/2436=0.7713464696223317（掲載0.771346／0.771）**。観測IoUの降順に閾値を走査し、Youden J最大が同点なら最も高い閾値を選ぶ。今回の最大観測閾値は一意で、**t=0.6469755661501788、J=262/609=0.4302134646962233**。

丸め前tでは **TP=34, FP=22, TN=36, FN=8**、感度80.95238095%、特異度62.06896552%、正解率70.00%で掲載値を再現する。表示値0.647を文字どおり使うと **TP=33, FP=22, TN=36, FN=9**、感度78.57142857%、特異度62.06896552%、正解率69.00%。変わるのは成功0036だけ。0.647は丸め表示として整合し、計算に使った閾値を0.647だったと記載すると不整合になる。連続な閾値としては `(0.6340563152529265, 0.6469755661501788]` が同じ最適分類を与える。ここでいう「一意」は観測IoUを候補とする選択規則内の一意性である。

11/3補完前バックアップはラベル100件（42/58）を持つがIoU有効は99件（42/57）。そのままではAUC=0.7685881370091896、TP34/FP22/TN35/FN8となり、100件の掲載値は再現しない。0007だけ保存マスクのIoUを用いた**明示的な派生再構成**では現行100件と一致する。元バックアップは編集していない。12/10・12/11保存行と現行は同じ100件・数値を再現する。12/5原稿入力が特定できないため「12/5版ROC」と名付けた推定結果は作っていない。

旧50件はAUC0.6736、旧58件は0.6623067776456599で、現行とは別系列。版ごとの有効件数・欠損・閾値・混同行列は [版別ROC](roc_by_version.csv)、全閾値は [ROC閾値](roc_thresholds_by_version.csv)、区間別は [区間集計](roc_bins_by_version.csv)。同じhashのバックアップ複製は在庫表に残すが独立試行として合算しない。

**75 mmと補正なしの根拠**

正式参照先99件＋0007の明示した例外参照で、保存 `downstream_result.json/target_longitudinal.target_height_m` は **100/100が0.075 m**。`bottom_method=longitudinal_percentile`, `bottom_percentile=0.5` を伴い、書籍長手方向の推定下端からの設定高さである。実際に選択された点の高さ `selected_height_from_bottom_m` と設定値を区別して [実施記録](physical_records_100.csv) に保存した。厳密な物理下端から実点が全てちょうど75 mmであるという主張ではない。

現在の `Retrieval_integration_ROC.py:454-467` は `_depth_and_pca` へheightを明示指定せず、現在の `get_book_points_sam3_refined_median_depth.py:329,474-477` の0.075 mを使う経路。これは現在の既定値の確認であり、当時の75 mmの主要根拠は上記の保存実行結果である。12/10 PDF p.5 IV-C（抽出txt:320-324）は90 mmと記載しており、保存値と不一致。この点は担当者の「記載ミス」とする説明に整合する。

補正なしについては `Retrieval_integration_ROC.py:675-701` のapproach→手幅開口→insert、main:1342-1369の動作呼出し→成否記録の経路に、ReachingBookTrackerやリーチング後の画像追跡・再投影による位置補正がない。11/16 Git保存版 `bcd78868` のこのファイルは現在とbyte-identical（SHA-256 `245614543f11d1adcd0cb2b0a2563497f26cda712791446c8101e308e1578381`）。12/10原稿も同条件を明記する。採用100件は11/3の動作開始記録と各1本の挿入ログを持つ。**補正なしのROC経路を支持する記録だが、11/3当日の不変なプログラム全文・完全な実行引数が無いため、実行バイナリの同一性まで証明したとはしない。** 姿勢調整・hand-eye変換・衝突退避は、ここでいうリーチング後の視覚位置補正とは別。

**指導教員への返信案（3文）**

「保存済み正式CSVは、11月3日の保存ハッシュおよび12月10日・11日・18日の監査記録と照合し、100試行の成否ラベルが一致することを確認しましたが、12月5日原稿の図表入力との直接対応は未確認です。0007は当時から正式CSVで失敗とされ、挿入時の電流超過・退避記録が残る一方、個別metadataの判定確定記録は欠けています。現行100件から掲載ROC値は再現でき、保存された目標高さは全件75 mmでしたが、掲載閾値0.647は丸め表示であり、感度80.95%等は丸め前の0.6469755661501788での結果です。」

**論文用1文**

「保存済み正式CSVの100試行（成功42、失敗58）に基づくROC解析では、AUCは0.771、Youden indexを最大化する閾値は0.646975566（表示値0.647）であり、丸め前の閾値で感度80.95%、特異度62.07%、正解率70.00%を得た。」

この一文は再集計結果だけを述べ、12/5からの判定不変や0007の手動確定を主張しない。0007の記録不整合は上記監査事項として残す。

**次に必要な既存ファイル**

1. 12月5日版の原稿（PDFと、可能ならTeX/Word）およびROC図6a・6bの入力CSV／Excel／notebook。使用パス・版IDまたはSHA-256が分かる作図スクリプトと実行ログ／ビルド記録が必要。現在の同名CSVのコピーだけでは使用事実を特定できない。
2. 12月10日版・12月18日版の同じ図表の入力とビルド記録。12/10 PDFは閲覧できたが行別ラベルは掲載されず、12/18は指定されたローカル集計のみを確認した。
3. 11月3日17:00の0007実行から同日23:13のバックアップ以前に、0007=falseを確定／追加した端末ログ、シェル・Python操作記録、または判定者と時刻のある訂正台帳。`trials_before_mark_0007.csv` の次に作成された7行時点のCSVがあれば最も有用。
4. 補正なしを当時の実行コードまで厳密に確定する必要がある場合、11/3の実行コマンド・環境変数・コードsnapshot。4件の旧候補を棄却した具体理由には該当時刻の端末ログが必要。

本調査の範囲で見つからない一次記録を「存在しない」とは断定しない。検索範囲は `evidence/search_scope.json`。書籍IDと書名／ISBNの厳密な対応表も保存計画からは得られず、20個のbook_idを別実験のISBNへ推定接続していない。

**再現と保全**

新規解析は `analyze.py` と `finalize_report.py`。前者はnumpy/Pillowと標準ライブラリだけで保存ファイルを読み、プロジェクト・ROS・カメラ・推論モジュールをimportしない。出力はスクリプトと同じ新規ディレクトリに限定し、既存出力名があれば停止する。再実行する場合は両スクリプトを `analysis/` 配下の別名ディレクトリへコピーして実行する。

`input_manifest.json` は一次解析で読んだ1,193ファイルを記録し、解析前後のhash不一致0。過去manifestとの照合は756件、不一致0。[検証結果](validation.json) を参照。補足入力と最終再検証は `supplemental_input_manifest.json`, `final_integrity.json` に保存した。既存の実験ファイルは一切修正していない。
'''
with (O/'REPORT.md').open('x',encoding='utf-8') as f:f.write(report)
writejson('supplemental_input_manifest.json',list(extra.values()))
base=json.loads((O/'input_manifest.json').read_text())
changes=[]
for x in base+list(extra.values()):
    p=Path(x['path']);p=p if p.is_absolute() else R/p
    actual=hashlib.sha256(p.read_bytes()).hexdigest()
    if actual!=x['sha256']:changes.append({'path':str(p),'before':x['sha256'],'after':actual})
assert not changes,changes
writejson('final_integrity.json',{'checked_manifest_entries':len(base)+len(extra),'changed_inputs':changes,'existing_source_files_modified_by_analysis':False})
outputs=[{'path':str(p.relative_to(O)),'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(O.rglob('*')) if p.is_file()]
writejson('output_manifest.json',outputs)
print('Report and supplementary evidence written; input changes:',len(changes))
