"""Generate local publication notes and audit report from the computed tables."""
from pathlib import Path
import json
import pandas as pd
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'shelf_density_all_100.csv',dtype={'experiment_id':str}).fillna('');S=pd.read_csv(P/'summary_statistics.csv');E=pd.read_csv(P/'book_presence_evidence.csv',dtype={'experiment_id':str}).fillna('');I=pd.read_csv(P/'image_inventory.csv',dtype={'experiment_id':str});R=pd.read_csv(P/'roc_high_iou_retry_audit.csv',dtype={'trial_id':str});V=json.loads((P/'evidence/validation.json').read_text())
def md(df):
 def fmt(v):
  if isinstance(v,float):return f'{v:.3f}'
  return str(v).replace('|','/').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])
# Individually reviewable automatic ambiguities, including already resolved cases.
cases=[]
for _,r in D.iterrows():
 e=E[E.experiment_id==r.experiment_id];inv=I[I.experiment_id==r.experiment_id].iloc[0];weak=e[(e.presence=='present')&(e.ocr_status!='ocr_strong')];rejected=e[e.automatic_candidate_rejected==True]
 reasons=[]
 if len(weak):reasons.append('OCR weak/ambiguous/unmatched but visually present')
 if inv.mask_count!=r.book_count:reasons.append('raw SAM count differs from registered book count; includes outside-bookend/merged/split candidates')
 if len(rejected):reasons.append('SIFT false positive rejected')
 if reasons:cases.append(dict(experiment_id=r.experiment_id,reasons=';'.join(reasons),weak_ocr_present_ids=';'.join(weak.book_id),rejected_positive_ids=';'.join(rejected.book_id),sam_region_count=inv.mask_count,reviewed_book_count=r.book_count,status='resolved_by_agent_visual_review',comparison_image=f'verification_images/{r.experiment_id}_verified.png',source_rgb=r.rgb_path))
pd.DataFrame(cases).to_csv(P/'recognition_review_cases.csv',index=False,encoding='utf-8-sig')
roc='''# ROC高IoU群と正式100実験の比較

保存済みROC集計で IoU≥0.90 は20件、そのうち16件成功（80.0%）。正式100タスクは初回93件成功（93.0%）、再試行で成功に至った5件を加え最終98件成功（98.0%）。113試行、追加13試行、再試行の発生は7タスク。初回を含む最大4試行＝最大3回の再試行であり、「最大3試行」ではない。

| 評価 | 成功 / 母数 | 比率 | 意味 |
|---|---:|---:|---|
| ROC・人工マスクIoU≥0.90 | 16 / 20 | 80.0% | 記録上1回の物理挿入、位置補正なしの経路 |
| 正式・初回のみ | 93 / 100 | 93.0% | 実認識＋位置補正を含むシステムの初回成績 |
| 正式・最大3回の追加試行込み | 98 / 100 | 98.0% | 同一100タスクの最終成績 |

## 物理的な再試行の監査

[20件の個別証拠](roc_high_iou_retry_audit.csv)にmetadata・downstream・認識保存先・挿入ログのパスを記載した。

- 20件すべてに `robot_motion_executed=true`、開始時刻、完了時刻がある。各タスクの `trial_metadata.json` は1件で、当該20件の `retry_attempts` 子ディレクトリは0件。
- 各認識保存先に `j1_current_log_*.csv` がちょうど1本あり、共有 `captures/j1_current_summary.csv` も各1行を参照する。合計20本＝20回の保存済み挿入記録。把持・引出しのjoint-currentログは17本。0034・0046・0100は挿入電流閾値による失敗、0071は挿入ログがcompletedだが手動判定falseであり、電流閾値失敗と同一扱いにはしない。
- `candidate_attempts` は0017:2、0057:5、0076:4、0100:3、他16件:1。これは人工マスク候補生成回数。`roc_live.py` の `_prepare()` は `generate_for_bin(... max_attempts=...)` の `generated.attempts` を保存する。物理的な出庫回数のフィールドではない。
- `retry_attempts` は既存canonicalディレクトリへの再実行保存先であり、ディレクトリがあるだけでも物理再試行とは断定できない。本対象20件には存在しない。
- 現行 `Retrieval_integration_ROC.py:625–834` の `run_retrieval_motion()` はapproach→insertを1回呼ぶ。閾値超過時は退避・ハンド復帰後にreturnし、再挿入しない。mainの1342–1370行でも1回呼んで結果記録へ進む。`retry_capture_pose` は停止後の退避先であり、出庫を繰り返す指示ではない。共有 `xarm7/control/xarm7.py:872` の監視関数にも、当該呼出し内で2度目の挿入を行う経路は確認されない。
- 実施日は全20件とも2026-11-03。`results/run_state.json` は同日23:02に100件完了。現行ソース・Git履歴は補助証拠であり、当日にロードされたコードの完全なスナップショットとは区別した（履歴は[evidence/roc_git_history.txt](evidence/roc_git_history.txt)）。当該ROC保存ディレクトリに完全な端末コマンド履歴は残っていない。保存されたmetadataと実電流ログを実施履歴の主要証拠とした。

**結論：保存記録が示す範囲では、当該20件に物理的な再試行は含まれず、各1回の挿入として集計することが妥当。未保存・削除された実行まで不存在を証明するものではない。**

## 比較できる範囲

20件すべてのdownstreamは `roc_artificial_mask_override=true`、`sam3_executed=false`、`ocr_executed=false`、`query_matching_executed=false`。IoUは人が作成したGTと人工変形マスクのIoUであり、自然なSAM3予測精度ではない。正式100件は保存SAM3/OCRを伴う実認識であり、自然マスクIoU≥0.90によって抽出した集団でもない。

| 項目 | ROC高IoU群 | 正式100タスク |
|---|---|---|
| 選択基準 | 人工マスクとGTのIoU≥0.90、20件 | 事前の20書籍×5タスク、全100件 |
| 書籍ラベル | book_id 01–20が各1件 | 固定マスター20冊が各5件 |
| 書籍の厳密な対応 | downstream queryはnull。ROCの数字IDだけから今回のISBNへの一致は断定しない | ISBNと固定マスターで対応 |
| マスク・認識 | GT由来人工マスク、SAM3/OCR照合を迂回 | 実SAM3/OCR結果 |
| 配架 | 今回の60/20/20構成との一致を検証していない | A1画像から全冊60、右20、左20を確認 |
| 把持目標高さ | 保存downstream全20件で0.075 m | 固定条件とA1記録で0.075 m |
| 位置補正 | ROC動作経路に追跡後補正なし | 追跡後、規則に基づき最大1回/試行 |
| 追加試行 | 物理的再試行の証拠なし、挿入ログ各1本 | 共有予算最大3回、実績13回 |
| その他 | 当日のハンド機械状態・設定が正式条件と同一とは未確認 | 保存条件にバックラッシュ補償・機械的ストッパー等の記載 |

したがって80.0%と93.0%は異なる評価条件間の**記述的比較**に限定する。「位置補正単独により13パーセントポイント改善」とは断定できない。初回93.0%と最終98.0%は同一100タスクで、5件が追加試行を経て回復した事実を示す。ただし追加試行では再撮影・再認識等も実施されるため、補正単独の寄与や再試行を許可しなかった場合のランダム化比較を表すものではない。

位置補正単独の因果効果を評価するには、同じ書籍・配架・マスク/認識・ハンド条件で、補正有無のみを変える対照実験が必要。今回のデータに新たな実機試験を追加したり、既存結果を書き換えたりはしていない。
'''
(P/'roc_comparison.md').write_text(roc)
paper='''# 論文への反映案（TeX本体は未変更）

以下は今回の保存データ解析に基づく日本語案。充填率は全タスクの初回・動作前画像の状態を表す。追加試行中の配架や局所空隙を表す数値ではない。

**実験条件案**

本実験では20種類の書籍を各5回、計100タスク評価した。各対象書籍について、登録した26冊をすべて配架した条件を3回、対象書籍を右および左に傾斜させた条件を各1回実施した。左右のブックエンド内側間距離は450.0 mmであり、26冊の実測書籍幅の合計は423.0 mmであった。配架条件を定量化するため、各タスクの初回試行で出庫動作前に保存されたRGB画像を用い、保存済み背表紙セグメンテーションおよびOCR結果に、全冊配架画像との外観・特徴点照合と目視確認を併用して配架書籍を事後に同定した。OCRで未検出の書籍を直ちに不在とは扱わなかった。配架書籍の実測幅合計を450.0 mmで除した値を公称充填率と定義した。

全冊配架時の公称充填率は94.0%、公称残り幅は27.0 mmであった。全100タスクの配架書籍数は22～26冊、公称充填率は77.44～94.00%であった。対象書籍の実測幅は10.7～23.9 mm、保存されたPCA角度から求めた鉛直に対する推定傾きは−23.22～+26.67°であった。傾きは画像上で上端が左に傾く方向を負、右を正とした。挿入部分の爪厚は左右それぞれ0.6 mmであった（操作者によるノギス実測値）。把持目標高さは推定書籍下端から長手軸方向75 mm、位置補正は各試行で最大1回とし、事前に定めた失敗条件に対する再試行は最大3回、初回を含む最大4試行とした。

**Experimental Results 案**

保存画像から全100タスクの公称充填率を確定し、全冊配架60タスク、右傾斜20タスク、左傾斜20タスクを確認した。全体の公称充填率は平均91.02%、中央値94.00%、母標準偏差4.41パーセントポイントであった。右傾斜条件および左傾斜条件では、平均充填率はそれぞれ86.543%および86.536%であった。全冊配架条件における初回成功率は55/60（91.67%）、最終成功率は59/60（98.33%）であった。右傾斜条件は初回・最終とも19/20（95.0%）、左傾斜条件は初回19/20（95.0%）、最終20/20（100.0%）であった。全100タスクでは初回93タスクが成功し、再試行で5タスクが成功に至った結果、最終成功率は98/100（98.0%）となった。再試行は7タスクで発生し、追加試行は合計13回、総試行数は113回であった。

**Discussion 案**

最終失敗は、83.62%の公称充填率で対象書籍が右に20.08°傾いた条件と、94.0%の全冊配架条件で対象書籍の推定傾きが+0.51°の条件の各1件であった。同じ対象書籍については、同じ94.0%の全冊配架条件または近い充填率の傾斜条件で成功例も確認された。失敗は高充填率または大傾斜の一方に限定されず、このデータのみから充填率、傾き、書籍幅の独立した影響を推定することは難しい。傾斜条件を作るために書籍を取り除いているため、充填率と傾きは独立に操作されていない。また、同一書籍を5回評価した反復データであり、最終失敗は2件に限られる。このため、条件別成功率は記述統計として示し、統計的有意性や因果関係は主張しない。

公称充填率は実測書籍幅の合計に基づく指標であり、傾斜による水平投影占有幅を直接測定したものではない。公称残り幅は書架全体の差分であり、対象書籍の左右に爪を挿入する局所的な空隙とは異なる。したがって、残り幅と爪厚の比較だけから、挿入可能性や接触の発生を説明することはできない。

位置補正を用いない先行ROC評価の人工マスクIoU≥0.90の20件では16件が成功した（80.0%）。保存されたmetadataと挿入電流ログから、この20件は各1回の物理挿入に対応すると判断した。ただしROC評価ではGT由来の人工マスクを使用し、正式評価とは認識方法、対象の抽出基準、配架条件等が異なる。正式評価の初回成功率93.0%との比較は参考値として扱い、位置補正単独で13パーセントポイント改善したとは結論づけない。

**掲載値と表記**

- 主結果は初回93/100（93.0%）と最終98/100（98.0%）を併記し、再試行成功5件、追加13試行、総113試行を明記する。
- 充填率は平均±母標準偏差91.02±4.41%、範囲77.44～94.00%、中央値94.00%。SDの単位を説明する箇所ではパーセントポイントとする。
- 60/20/20は画像確認後の結果として示し、実施順序固定とは書かない。077・078が傾斜、079・080が全冊配架であった。
- 条件別表は[paper_table.tex](paper_table.tex)。追加の要約統計は[summary_statistics.csv](summary_statistics.csv)。標本SDではなく母SD（ddof=0）を使用した。
- 図は[figures](figures/)の7組（PNG/PDF）。写真はPDF内でもラスター画像、軸・文字・グラフ要素はベクター形式。
- 解析はCodexによる画像確認を含む事後解析であり、独立した複数評価者による盲検判定や一致率の検証を実施したとは記載しない。
- M19の書名の区切り記号のみ提供JSONと固定masterが異なる。ISBNと幅は一致し、実験masterは変更していない。
'''
(P/'paper_revision_suggestions.md').write_text(paper)
st=S[['condition','experiment_count','book_count_min','book_count_max','filling_ratio_percent_min','filling_ratio_percent_max','filling_ratio_percent_mean','filling_ratio_percent_median','filling_ratio_percent_std','first_success_count','final_success_count','total_retries']]
fail=D[D.final_success==0][['experiment_id','target_book','shelf_condition','book_count','filling_ratio_percent','target_book_tilt_deg','target_book_width_mm','retry_count']]
report=f'''# 正式100タスクの書架公称充填率・事後解析

対象：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/`。解析出力：本ディレクトリのみ。実機・カメラ・認識サービスは起動せず、論文TeX本体・既存コード・固定条件・実験結果は未変更。

1. **100/100タスクの充填率を確定**した（保存RGB・OCR/SAM・参照画像・Codex画像確認に基づく）。
2. 残った判定不能は0タスク、追加の人手確認が必要と判断した画像は0件。これは独立した人間による正解付けの完了を意味しない。
3. 全26冊配架60件、右傾斜20件、左傾斜20件。各書籍3/1/1を事後照合できた。件数を合わせるための変更は行っていない。
4. 全体の充填率は最小77.444%、最大94.000%、平均91.016%（中央値94.000%、母SD4.412パーセントポイント）。
5. 配架書籍数は22～26冊（平均25.14冊）。
6. 対象書籍の推定傾きは−23.222～+26.672°。画像上の左傾斜を負、右傾斜を正とする。
7. 全冊配架の最終成功率は59/60＝98.33%（初回55/60＝91.67%）。
8. 右傾斜は最終19/20＝95.0%、左傾斜は20/20＝100.0%（初回はいずれも19/20）。
9. 高充填率ほど失敗が増えるという一貫した傾向は確認できない。失敗2件は83.62%と94.0%。密度・傾きは交絡し、同一書籍反復もあるため因果関係を推定しない。
10. ROC80.0%対初回93.0%は条件の異なる記述的比較としてのみ妥当。位置補正単独の13ポイント改善という結論は不可。
11. 掲載推奨：93/100初回成功、5件が再試行で回復、98/100最終成功、113総試行・13追加試行。充填率の平均±母SD、範囲、条件別の母数と成功数を併記。
12. 実験条件・結果・考察の日本語本文案は[paper_revision_suggestions.md](paper_revision_suggestions.md)。表のTeX断片は[paper_table.tex](paper_table.tex)。

## 入力と実測値の照合

提供されたJSON全文を[inputs/shelf_density_master_20261211.json](inputs/shelf_density_master_20261211.json)として保存した。M01～M20とE01～E06は書籍照合用IDであり実験番号ではない。途中の画像照合用B01～B26は、最終CSVではM01～M20/E01～E06に変換している（B21=E01、…、B26=E06）。指定JSONの追加探索はユーザーの補足指示により終了した。

実験時の `experiment.json.books` と、`master_json/master_20260216.json` の双方に対しISBN・書名・実測幅を照合した。20冊すべてでISBNと幅が一致。**M19のみ書名が提供JSON「2／CFD最前線」、固定master「2|CFD最前線」で文字列不一致**。区切り文字の表記差として報告し、どちらも修正していない。[master_comparison.csv](master_comparison.csv)に40行の比較を保存した。現在のmasterファイルのSHA-256は保存 `experiment_conditions.json.conditions.plan.master_sha256` と一致した。`experiment.json.master_sha256` は整列JSONに基づく意味内容のハッシュで、ファイルのバイトハッシュとは別物であることもソースから確認した。

20冊314.2 mm＋追加6冊108.8 mm＝全26冊423.0 mm。書架内幅450.0 mm、94.0%、残り27.0 mmを再計算した。追加6冊のISBNはnullのまま保持し、推測して補っていない。爪厚左右各0.6 mm、書架幅、追加書籍幅はユーザー実測値として扱う。

## 対象画像と証拠

[image_inventory.csv](image_inventory.csv)の100件はすべて `attempt_id=1`、各保存先の `after_init_rgb.png`（1280×720）。Depthは `after_init_depth.npy`、保存されたraw版は `after_init_depth_raw.npy`。保存OCR、SAM3マスクが全件に存在した。再試行13件の画像は主解析に使用していない。

[capture_provenance_audit.csv](capture_provenance_audit.csv)で全100件について、RGB-D取得時刻がreaching開始より前であること、保存capture request ID、RGB取得時ハッシュ、コピー時manifestのRGB/Depth/OCR/SAMハッシュを確認した。単なるファイル名から「動作前」と推測したものではない。実装上も `experiment_recognition.py` が画像保存を行い、`retrieval_100test_worker.py` の認識後にreachingへ進む。

対象ブックエンド間の登録書籍列の背表紙は全100画像で確認できた。画像左側、左ブックエンドの外には集計対象外の書籍があり、これを数えない。**書籍列が画像内で確認できることと、画像から450 mmを測定できることは異なる**。450 mmはユーザーによる実測値である。保存Depthの存在・整合性は検証したが、充填率の幅計算や局所空隙の測定には使用していない。

## 書籍同定と目視確認の方法

1. 保存 `similarity_scores.json` の各マスクに対する3方向OCR文字列を再利用。NFKC・小文字・記号除去で正規化し、書名/別名との部分文字列類似度を求めた。短すぎる文字列には長さ比のペナルティを与えた。
2. Hungarian割当で1マスク1書籍、26冊各1冊を制約とし、未割当選択肢を許した。左ブックエンド外の領域と書架全体をまとめた巨大領域を除いた。類似度72以上かつ他候補との差12以上をOCR強候補とした。この値は文字列照合スコアであり、確率や正式認識の信頼度ではない。
3. 全26冊が画像で確認できた実験002を参照に、保存SAMマスク内SIFTを他画像へ照合した。ratio<0.70、RANSAC 3 px、8 inliers以上・inlier比0.45以上・縦方向span 60 px以上を補助候補とした。シード0。SIFTは類似背表紙へ誤対応するため、強候補でも不在判定を上書きしない。
4. 全100画像を順に確認し、背表紙の文字・色・模様・隣接関係を全冊参照画像および同じ対象書籍の画像と比較した。書籍の並びは変化しており、固定順序を仮定していない。最終決定を[inputs/visual_review_decisions.csv](inputs/visual_review_decisions.csv)として保存した。
5. OCRで未検出という理由だけの不在判定は0件。不在は登録書籍列全体の画像確認に基づく。全2600セルはpresent/absent/unknownで保持し、不明幅の平均補完はしない。最終confidenceは定性的な`high_after_visual_review`であり、校正された確率ではない。

配架あり2514セル、不在86セル、不明0セル。最終OCR強候補で直接支持された配架ありは{int(((E.presence=='present')&(E.ocr_status=='ocr_strong')).sum())}セル。それ以外の配架ありも外観確認で解決した。自動候補が外れたケースは[book_presence_evidence.csv](book_presence_evidence.csv)に保存。[recognition_review_cases.csv](recognition_review_cases.csv)は解決済みの低OCR・候補競合・生SAM数不一致も画像リンクで追跡できる。生SAM数は対象外書籍や過分割・統合を含むため、登録書籍数と一致する必要はない。

100枚の最終確認画像は `verification_images/NNN_verified.png`。画像上のID位置はOCR/SIFT由来の補助アンカー、下部のP/A/U一覧が目視確認後の存在判定であり、補助アンカーを新たな正解セグメンテーションとは扱わない。`*_ocr_candidates.jpg` とcontact画像は候補確認用で、最終判定ではない。残った人手確認案件は[manual_review_required.csv](manual_review_required.csv)（ヘッダーのみ、0件）。独立評価者間一致率は未評価である。

## 充填率と傾きの定義

`W_i = Σ present width_mm`、`η_i = 100 W_i / 450`、`C_i = 450 − W_i`。全100件で `W_i = 423.0 − Σ absent width_mm` と独立に照合し一致した。認識推定幅ではなく、提供JSONの実測幅を使用した。

これは**公称**充填率・残り幅であり、傾斜した書籍の水平投影幅、書籍間の圧力、対象左右の局所クリアランスを示さない。左右0.6 mmの爪が挿入可能かを、27 mm等の全体残り幅だけから結論づけられない。

傾きは画像上で鉛直0°、上端が右へ傾く方向を正とした。全A1のraw PCA rollは|roll|≥90°の分枝にあり、`tilt = raw_roll mod 180 − 90 = −adjusted_roll_deg`。保存`adjusted_roll.json`との100件の一致を確認した。ソースは `retrieval_100test_worker.py:797–819`。リーチングの回転指令と本報告の右正の画像傾きは符号が反対になる。[tilt_conversion_audit.csv](tilt_conversion_audit.csv)に変換前後を保存した。推定値であり角度治具による真値ではない。

全26冊が存在すればfull_26とし、26冊未満の画像では対象書籍の画像上の傾きと保存角度の符号で右/左を分類した。全冊配架にも−1.38～+6.05°の小傾斜があるため、単純な角度閾値で全冊条件を分類していない。実験077・078は右・左、079・080は全冊配架。044はM07/M08/M13を除去、045はM07/M08/M18を除去しており、左右ペアに同じ除去集合を流用していない。

## 条件別結果

以下のSDは母標準偏差（ddof=0）。全条件で有効件数＝実験数、未確定0件。

{md(st)}

全項目は[summary_statistics.csv](summary_statistics.csv)／[condition_comparison.csv](condition_comparison.csv)。全体の公称残り幅は27.0～101.5 mm、平均40.429 mm。右条件の平均60.555 mm、左条件60.590 mm。対象幅は全条件とも10.7～23.9 mm。[per_book_condition_check.csv](per_book_condition_check.csv)で各書籍3/1/1を検証した。

## 出庫性能との関係

初回成功93/100、最終成功98/100、再試行による回復5件（018・041・043・075・091）。失敗は044・081。7タスクで13回の再試行、総113試行であり、113件を独立タスクの母数にはしない。成功ラベルは既存の手動評価と試行記録をそのまま使用し、電源状態・充填率・処理時間による除外を適用していない。

全冊配架の初回成功55/60（91.67%）に対して傾斜条件を合わせると38/40（95.0%）、最終は59/60（98.33%）と39/40（97.5%）。初回不成功7件の平均充填率90.152%、成功93件は91.081%。最終失敗2件は88.811%、成功98件は91.061%。充填率と再試行数のSpearman相関は{D[['filling_ratio_percent','retry_count']].corr(method='spearman').iloc[0,1]:.4f}（探索的記述値、検定や独立標本の推論は行わない）。

初回不成功群の平均絶対傾き7.42°、初回成功群5.95°。対象幅の平均は16.86 mmと15.62 mm。最終失敗2件の幅は18.1 mmと13.7 mmで、極端に広い/狭い書籍に限定されていない。これらは少数失敗に基づく群平均で、傾き・幅の独立効果を示さない。[exploratory_outcome_summary.csv](exploratory_outcome_summary.csv)に件数と範囲を残した。

{md(fail)}

044は右傾斜20.085°、23冊、83.622%。同じM09の041～043は全冊94%で最終成功、045は左傾斜−8.234°、23冊83.467%で成功した。081は全冊94%、推定+0.510°。同じM17の082・083は全冊94%で成功し、084・085も成功した。両失敗とも4試行でJ1電流閾値検出が記録されているが、公称密度から接触部位・局所空隙・原因を断定しない。[failure_same_book_comparison.csv](failure_same_book_comparison.csv)を参照。

傾斜条件では書籍除去も行われているため、傾斜と公称密度は交絡する。同一20冊の反復評価であり、最終失敗は2件のみ。100件を完全に独立な標本として因果効果や統計的有意性を主張しない。

## ROC比較・図・論文原稿

[roc_comparison.md](roc_comparison.md)に、人工マスク生成回数と物理再試行の区別、20件の電流ログ、当日記録と現行コードの証拠範囲、13ポイント差を補正単独の効果と解釈できない理由を整理した。

7組の白背景・英語図を[figures](figures/)に保存した：実験番号―密度、ヒストグラム、傾き―密度、密度―再試行、密度―初回/最終成否、条件別成功率、同じ対象書籍での全冊/右/左代表画像（073/074/075）。重なる観測は一部の散布図でマーカー面積に集約した。写真PDFは画像を埋め込み、グラフ要素はベクターで保存した。

日本語文章案・掲載推奨値は[paper_revision_suggestions.md](paper_revision_suggestions.md)。論文TeX本体は未編集。

## 保全と再現

[evidence/validation.json](evidence/validation.json)：正式データと専用ソース{V['source_files_checked']:,}ファイルのサイズ・mtimeを照合し、そのうち{V['source_files_hashed']:,}ファイルは開始前SHA-256とも照合した。変更・削除・新規ファイルは対象元ディレクトリ内で0件。ROC証拠ファイル{V['roc_evidence_files_hashed']}件も採取時ハッシュから不変。追加でA1の画像・Depth・OCR/SAMを保存当時のcopy manifestと照合した。バイナリ全件を開始前にハッシュしたという意味ではない。

再現手順は[README.md](README.md)。集計は保存された目視判定を明示的入力とする。目視判断を純粋な自動推論結果と偽らず、再監査で変更する場合は判定表の新しい版と理由を保全してから集計し直す。今回の解析用スクリプトは生産モジュールをimportせず、出力先を本解析ディレクトリに固定した。
'''
(P/'REPORT.md').write_text(report)
readme='''# 再現手順

既存のPython環境からプロジェクトルートで実行。すべて保存済みファイルだけを読み、出力は本解析ディレクトリ内。カメラ・ロボット・サービス・生産モジュールを起動しない。

```bash
python analysis/retrieval_shelf_density_20261218/match_saved.py
python analysis/retrieval_shelf_density_20261218/visual_match.py
python analysis/retrieval_shelf_density_20261218/build_analysis.py
python analysis/retrieval_shelf_density_20261218/audit_roc.py
python analysis/retrieval_shelf_density_20261218/verify_artifacts.py
python analysis/retrieval_shelf_density_20261218/write_reports.py
```

依存：Python 3.10、NumPy、pandas、SciPy、rapidfuzz、Pillow、OpenCV(SIFT)、matplotlib。実際の版はevidence/environment.json。Matplotlibキャッシュは/tmpに保存。

`inputs/shelf_density_master_20261211.json`はユーザー提供JSON。`inputs/visual_review_decisions.csv`は全100件をCodexが確認した配架判定。これらを入力として維持する。目視判断は画像から自動的に再生成されるものではない。`match_saved.py`はB01～B26の内部IDを使い、最終集計はM01～M20/E01～E06に変換する。SIFTの乱数シード0、スレッド2。異なるOpenCV版の特徴点候補は変わり得るが、最終存在判定は確認済み判定表を使用する。

主表：shelf_density_all_100.csv。2600セルの存在表：book_presence_matrix.csv。セル値present/absent/unknown。証拠：book_presence_evidence.csv、removed_books.csv。confidenceは定性的ラベルであり確率ではない。OCRのscore/marginは文字列類似度、正式実験の認識信頼度とは異なる。

verification_images/*_verified.pngが最終100画像。*_ocr_candidates.jpg/contact_*.jpgは候補確認用（最終存在判定ではない）。recognition_review_cases.csvは解決済みの曖昧例を含む。manual_review_required.csvは残った判定不能のみ（今回0件）。

正式100タスクの結果は既存のresults.csv、113試行はattempts.csvから読み取る。初回成功は最終成功かつattempt_count=1。再試行開始前の失敗記録も照合し、途中成功を無視した計数ではない。充填率はA1初期状態のみ。

標準偏差はddof=0。丸め前の倍精度で集計し、CSVは有効数字10桁、表は表示用に丸める。未知書籍の幅の補完・成功率の母数変更・時間による除外は行わない。

verify_artifacts.pyは解析開始前manifestを入力に既存正式データの不変性を照合するため、再実行時に元データが別途変更されていた場合はassertで停止する。解析出力は再生成されるため、独自の追記があれば実行前に別版で保全する。ユーザー提供JSONや実験masterは各スクリプトで上書きしない。
'''
(P/'README.md').write_text(readme)
print('Reports saved; resolved review cases:',len(cases))
