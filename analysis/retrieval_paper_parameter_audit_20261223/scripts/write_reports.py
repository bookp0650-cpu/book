#!/usr/bin/env python3
"""Render local audit reports from verified saved-data calculations."""
from pathlib import Path
import argparse,json,csv

ROOT=Path(__file__).resolve().parents[3]
FORM=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515'
SNAP=FORM/'preparation_evidence/source_snapshot'
OFF=ROOT/'analysis/recognition_offline_75mm_20261211'
COMMON=SNAP/'detection/pro_handbook/sam_py_demo'
PRIVATE=SNAP/'captures/thesis/manip_100test/script/formal75'

def link(path,line,label):return f'[{label}]({path}:{line})'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);out=ap.parse_args().output.resolve()
    summary=json.loads((out/'audit_summary.json').read_text());supp=json.loads((out/'supplement_summary.json').read_text())
    q=COMMON/'OCR/only_one_tilted.py';g=COMMON/'get_book_points.py';m=PRIVATE/'experiment_median.py';w=PRIVATE/'experiment_width.py';c=PRIVATE/'experiment_recognition.py';worker=PRIVATE/'retrieval_100test_worker.py';tracker=PRIVATE/'experiment_tracking.py';pca=COMMON/'modules/pca_vector.py';arm=SNAP/'xarm7/control/xarm7.py'
    first=Path(next(csv.DictReader((FORM/'attempts.csv').open(encoding='utf-8-sig')))['capture_path'])
    documents={}
    documents['REPORT.md']=fr'''# 書籍出庫論文：認識パラメータ監査（2026-12-23 JST）

**最優先の修正は認識評価の傾きの符号です。** 論文全体を「上端が右へ傾く方向を正」に統一すると、V-Cは **−36.66°～＋35.88°** になります。現在の −35.88°～＋36.66° は、保存評価表の逆符号の角度として再現できます。実機A1の −23.22°～＋26.67° は右正のままで再現しました。

## 16項目への回答

| 番号 | 回答 | 判定 |
|---|---|---|
| 1 | RapidFuzz の `rapidfuzz.fuzz.partial_ratio`。呼出側で `int()` によって整数化。 | 確認済み |
| 2 | 短い文字列を長い文字列に部分整列した、正規化Indel類似度。通常の置換コスト1のLevenshtein距離でも、SequenceMatcherの一致率でもない。 | 確認済み |
| 3 | 関数の戻り値は浮動小数0～100、使用する得点は整数0～100。 | 確認済み |
| 4 | 各マスクの3角度の整数得点の最大値が `>40` の場合に候補とする。したがって採用得点は41以上。候補中の最大値を選択。 | 確認済み |
| 5 | 100シーンと113試行で同じ類似度関数・結合・最大値選択・閾値40。全17,118角度得点と213選択結果が一致。実験全体のラッパー／OCR終了管理は同一ファイルではない。 | 確認済み |
| 6 | raw PCA roll αはカメラXY平面の+X基準、`atan2(pc1_y,pc1_x)`。 | 確認済み |
| 7 | 統一すべきθは鉛直基準・右正のカメラXY投影角。現状V-Cの保存集計は逆符号、V-Dは右正。世界重力基準の実測角ではない。 | 確認済み |
| 8 | θ[deg]=(α mod 180)−90。無向軸の正規化でθ∈[−90,90)。水平境界と退化方向には注意。 | 確認済み |
| 9 | 対象113試行すべてでφ=−θ。TCP絶対指令はリーチング前のroll＋φ。 | 確認済み |
| 10 | 式(6)はφを「リーチング前の基準姿勢からの相対roll補正角」とすれば実装に一致。絶対TCP rollという定義なら誤り。式から再計算した補正要求値は113/113一致。 | 確認済み |
| 11 | 認識評価の掲載値は旧符号で再現。右正に統一後は−36.66°（0056）～＋35.88°（0044）。実機初回は−23.22°（075-A1）～＋26.67°（074-A1）。 | 確認済み |
| 12 | B案を具体化したC案を推奨：+X基準角を求め、mod 180の式で鉛直基準・右正へ変換する。 | 確認済みの実装に基づく提案 |
| 13 | 保存scaleは全件 `0.0010000000474974513 m/count`（約0.001）。正式113件は撮影時のget_depth_scale記録、認識評価100件は元撮影metadataと評価時カメラ設定が一致。 | 確認済み |
| 14 | `1.0000000474974513 mm/count`、論文では1 mm/count。 | 確認済み |
| 15 | `30.00000142492354 mm`、論文では30 mm。中央値から±30 countsを包含。 | 確認済み |
| 16 | 表IIを **30 mm (30 counts)** としてよい。本文で1 count=1 mmを説明する。判定自体はZ16のcount単位で実施。 | 確認済み |

## 対象・方法・制約

- 正式対象：`{FORM}`。`attempts.csv`の113行と、各行が指す保存ディレクトリを使用。A1は100件。再試行13、成功98/100、初回成功93/100を元CSVから確認。
- 認識評価：`{OFF}/full` の0001～0100。pilot、90 mm評価、過去の別モデル評価を集計に混ぜていない。
- 正式ソース：`{SNAP}`。主要21ファイルのSHA-256が固定条件manifestとすべて一致。過去報告は対象の探索に使い、結論は保存コード・CSV・JSON・Depthから再確認。
- 数値検証は保存文字列の照合、保存角度の変換、保存Depthの閾値計算のみ。認識再推論、PCA/RANSAC再実行、モデル読込み、サービス操作、機器接続は行っていない。
- 既存のコード・設定・実験データ・manifest・論文TeXは変更していない。検証対象4,142ファイルのSHA-256不変、tracked Git status不変。出力先は本監査の新規ディレクトリ。

【確認済み】対象CSVから再集計した平均IoU=0.9394874779、最小IoU=0.8064501246、幅MAE=0.828254331 mm、幅最大絶対誤差=2.687027706 mm、平均時間=5.652765380 sは指定の表Vの丸め値と一致。保存上の対象選択／GT重なり判定は100/100。これを独立した全100画像の意味的再注釈とは扱わない。詳細は`final_validation.json`。

## 主な根拠

| 項目 | 一次根拠 |
|---|---|
| 類似度関数・閾値・角度ごとの最大 | {link(q,457,'保存 only_one_tilted.py:457–543')} |
| 最終マスク選択・候補なし | {link(g,440,'保存 get_book_points.py:440–475')}、{link(m,618,'保存 experiment_median.py:618–624')} |
| 3D PCA・符号固定 | {link(pca,7,'保存 pca_vector.py:7–36')}、{link(m,461,'保存 experiment_median.py:461–465')} |
| 認識評価の旧符号 | {link(m,144,'保存 experiment_median.py:144–164')}、{link(OFF/'analyze.py',41,'評価 analyze.py:41–46,140')} |
| 相対rollと式(6) | {link(worker,794,'保存 worker:794–804')}、{link(worker,399,'保存 worker:399–451,953–955')}、{link(arm,709,'保存 xarm7.py:709–738')} |
| 撮影時Depth scale | {link(c,44,'保存 experiment_recognition.py:44–103')}、{link(first/'realsense_capture_metadata.json',18,'001-A1の撮影metadata')} |
| Depth判定・点群への変換 | {link(g,217,'保存 get_book_points.py:217–301,2745–2780')}、{link(m,402,'保存 experiment_median.py:402–426')} |
| 保存RGB-D評価の入力 | {link(OFF/'evaluate.py',152,'evaluate.py:152–178')}、{link(ROOT/'captures/thesis/ret/1/0001_metadata.json',4,'元撮影metadata')} |

各根拠の行番号付き抜粋は [evidence_index.md](evidence_index.md)、全入力SHAは [evidence_files_sha256.csv](evidence_files_sha256.csv)。

## 当時と現在の違い

【確認済み】現在の通常 `Retrieval_integration_SAM3.py:1640` は目標高さ0.10 mを明示し、正式workerは0.075 m（703行）。現在の通常プログラムを正式条件の代理にしてはならない。

【確認済み】今回の類似度本体、3D PCA、Depthフィルタの共通ソースは、正式保存ソース・12月11日記録SHA・現行ファイルで一致する。正式専用の幅／中央値ラッパーは共通版とimport経路・ルート計算が異なる。`private_common_function_comparison.csv`のAST差は、関数内の相対importを絶対importへ変えた差であり、同じ対象モジュールを指す。正式OCRは専用子プロセス所有／終了管理を使用する。12月11日とのファイル全体SHAが異なるOCR worker／medianラッパーまで「全実装が同一」とは表現しない。

【確認済み】現行hand-eye JSONには並進成分の変更（`T_tcp_cam`のXが0.004142831...→0.004642831... m）がある。回転行列は一致するが、正式式(6)の照合には当時の保存行列を使用した。現行xarm7.py全体のSHAも異なる一方、対象の`move_to_target_xyz_and_roll`本体は一致。差異一覧は [source_provenance.csv](source_provenance.csv)。

【確認済み】RapidFuzz 3.14.5は12月11日の保存環境と現在の読取りで確認。【推定】正式12月17日も同じPython環境と全得点一致から3.14.5と考えられる。【未確認】正式時点のRapidFuzzバージョンそのものを記録したpip一覧／バイナリhashは見つからない。runtimeは環境パッケージを凍結していないので、断定しない。

## 論文で修正する箇所

1. III-A：類似度を正規化Indelベースのpartial ratio（0～100）と明示し、整数化と`>40`を説明。角度は+X基準の生角と鉛直基準のθを式で結ぶ。
2. III-B：φ=−θを本実験の角度範囲について明示し、「相対roll補正角」と定義。式(6)の形は維持可能。符号付き垂直距離e_px、hand-eyeの符号γ、固定d0=185 mmを保つ。
3. 表II：類似度は `40 (0–100 scale; accepted if >40)`、Depthは `30 mm (30 counts)`。
4. IV-A：Depthの1 count=1 mmを追記。IV-E：θはカメラXY投影上の鉛直基準・右正と統一。
5. V-C：−36.66°～＋35.88°へ符号統一。V-D：−23.22°～＋26.67°、100タスクの初回試行であることを明記。

MELのページ数を考慮した本文案は [paper_revision_ja.tex](paper_revision_ja.tex)、[paper_revision_en.tex](paper_revision_en.tex)。調査経緯やパスは本文案へ含めていない。詳しい式と例は [similarity_audit.md](similarity_audit.md)、[angle_audit.md](angle_audit.md)、[depth_scale_audit.md](depth_scale_audit.md)。

## 未確認事項・追加確認の必要性

- 【未確認】12月17日のRapidFuzzバージョンの直接記録。必要なら当時の環境lock／pip freeze／環境アーカイブを確認する。現在のpip freezeだけでは過去の確定にならない。
- 【未確認】実物の角度真値、重力に対する傾き、Depthの外部距離標準による実測精度、TCP姿勢の外部測定。今回はこれらを検証したとは主張しない。保存SDK readbackとの一致は独立した物理計測ではない。
- 式と単位・符号の論文修正に新しい実機実験は不要。Depthの換算は実験記録で確定でき、一般的なD435i初期値からの推測ではない。実験時にセンサ設定がどういう操作でその値になったかは未確認で、値そのものの確認とは分ける。

## 再現と成果物

新しい出力先を指定して以下を順に実行する。どちらも調査専用スクリプトで、実機制御プログラムはimportしない。

```bash
.pro_hand_book_fixed/bin/python -B analysis/retrieval_paper_parameter_audit_20261223/scripts/audit_saved_parameters.py --output /tmp/retrieval_parameter_audit_repro
.pro_hand_book_fixed/bin/python -B analysis/retrieval_paper_parameter_audit_20261223/scripts/verify_supplement.py --output /tmp/retrieval_parameter_audit_repro
.pro_hand_book_fixed/bin/python -B analysis/retrieval_paper_parameter_audit_20261223/scripts/write_reports.py --output /tmp/retrieval_parameter_audit_repro
.pro_hand_book_fixed/bin/python -B analysis/retrieval_paper_parameter_audit_20261223/scripts/validate_outputs.py --output /tmp/retrieval_parameter_audit_repro
```

`similarity_examples.csv`は抜粋だけでなく全17,118値。`recognition_angles_100.csv`、`retrieval_angles_113.csv`、`angle_conversion_check.csv`、`depth_scale_check.csv`に固定母集団全件を保存。`figures/`は左右・直立近傍を各データセット3枚、計6枚。`verification.json`に入力不変性と照合結果を保存した。
'''
    documents['similarity_audit.md']=fr'''# 書籍名の類似度

## 結論と実行経路

【確認済み】ライブラリは **RapidFuzz**、関数は **`rapidfuzz.fuzz.partial_ratio`**。数学的には部分整列に基づく正規化Indel類似度である。Indelは挿入・削除を各1とする距離で、置換は削除＋挿入に相当する。通常のLevenshtein距離、FuzzyWuzzy、SequenceMatcher、Hungarian割当を正式認識の指標と呼ばない。[RapidFuzzの公式実装](https://raw.githubusercontent.com/rapidfuzz/RapidFuzz/v3.14.5/src/rapidfuzz/fuzz_py.py)でも、partial ratioが整列後のratioを返し、ratioが正規化Indel類似度を使うことを確認した。ローカル3.14.5の`fuzz_py.py:63–179,306–340`と`distance/Indel_py.py`も読取り確認した。

正式：`retrieval_100test_worker.py:699–706` → `experiment_recognition.py:155–168` → `experiment_width.py:77–89` → `experiment_median.py:618–624` → `experiment_ocr_bridge.py`の共通委譲 → `get_book_points.merge_ocr_and_masks` → `only_one_tilted.match_text_to_mask_main` → `match_book_name_by_angle` → `_safe_similarity_score` → `fuzz.partial_ratio`。

認識評価：`evaluate.py:123,152–178` → 共通offline API → 同じ`get_book_points.merge_ocr_and_masks`と`only_one_tilted`。この2つの共通ファイルの12月11日記録SHAは正式snapshotに一致し、現在のファイルとも一致する。書架充填率の事後解析コードはこの経路に含まれない。

【確認済み】12月11日環境記録のRapidFuzzは3.14.5。現在の3.14.5は`rapidfuzz.fuzz_cpp_avx2`を使用し、全保存文字列の得点を再現した。【推定】12月17日も3.14.5。同一実行Pythonのパスと数値一致はあるが、固定条件の`python_package_versions`はNumPy/OpenCV/SciPy/PyYAMLのみでRapidFuzzを含まない。【未確認】12月17日の直接の版記録と当時のC++／Pythonバックエンド選択。

## 値域と閾値の厳密な意味

- `partial_ratio`の戻り値：浮動小数 **[0,100]**。独自の0～1→0～100変換はない。
- 使用得点：`int(...)`による小数部切捨ての整数 **0～100**。四捨五入ではない。
- 角度ごとに整数化した後、マスクごとの最大を取る。
- 候補条件は **`final_score > threshold`、threshold=40**。40は不採用、41から採用。浮動値40.9も整数40になり不採用。
- 複数候補は得点降順の先頭。得点同点では安定sortにより元のマスク順（`mask_1`, `mask_2`, …）が優先される。
- 同一マスクで角度同点なら、0deg→+30deg→−30degの順。実際の元画像からの時計回り角では90°→60°→120°。
- 最大が40以下なら認識結果はなし。共通merge内部で一時的にmask_1へアクセスし得るが、呼出元が空の`results`を検出して`TargetMaskSelectionError`を投げ、正式処理は認識失敗となる。低得点のmask_1を認識成功扱いして継続しない。正式条件は認識失敗の自動再試行を認めない。

根拠：{link(q,457,'only_one_tilted.py:457–543')}、{link(g,450,'get_book_points.py:450–475')}、{link(m,619,'experiment_median.py:619–624')}。全213件の保存thresholdは40、scoring_modeは`max_independent_angle_scores`。legacy combined fallbackは0件。

## 前処理・OCRの結合

| 処理 | 得点計算へ渡す文字列での実装 |
|---|---|
| Unicode NFC/NFKC正規化 | なし |
| 全角・半角の統一 | なし |
| 大文字小文字統一 | なし。大小文字を区別する |
| 空白除去 | 結合後に両端の`str.strip()`のみ。内部空白は残す |
| 記号・句読点除去 | なし |
| OCRの結合 | 同じマスク・同じ角度に対応する文字列を半角空白1文字で`" ".join(parts)` |
| 結合順 | OCR候補配列の走査順。マスク対応付け後のappend順。空間位置で再sortしない |
| 対象名 | 指定`query`文字列1本。別名リスト・ISBNによる文字列照合なし |
| 部分文字列 | 別途生成せず、partial_ratioの内部整列として使用。短い方がOCRならそのOCRがneedleになる |
| 空文字・空白のみ | strip後に片方でも空ならアプリ側で0。ライブラリ単体の両空文字時の挙動とは区別 |
| 文字列長補正 | 正規化Indelと部分整列が持つ長さ依存のみ。独自の長さ罰則なし |
| OCR confidenceでの除外 | タイトル照合段階にはなし。全639個の角度別OCR JSONに`text_rec_score_thresh=0.0` |

【確認済み】上流のOCR重複除去には別の`normalize_text`があり、空白除去とlowerを**重複判定用にだけ**使う。重複候補の優先順位はOCR confidence、同confidenceなら正規化後の文字列長。残す文字列自体は元の文字列で、上表の得点入力を小文字化するわけではない。`paddle_ocr_dual_angle.py:232–325`とworkerの角度ごとのdedup呼出し（163行）が根拠。「前処理が全経路に一切ない」とは書かない。

OCR polygon→マスク対応はIoUと重なりに基づく別処理で、その後の書名得点とは異なる。GPU実装／CPU fallbackもRapidFuzz計算を置き換えない。保存`text_mask_iou_debug.json`から結合文字列を作り直し、17,118件すべての保存文字列に一致した。

`selected_ocr_text`は幾何処理用に選ばれた1つのOCR領域の文字列で、タイトル照合に使った結合文字列とは限らない。例：認識0001の`selected_ocr_text`は「ション」だが、73点の根拠文字列は下表の結合文字列である。

## 3角度の意味

`paddle_ocr_test.rotate270_cw`は名前に反して実体は`cv2.ROTATE_90_CLOCKWISE`（335–337行）。そこへOpenCVの反時計回り0,+30,−30°を加える。したがって元画像に対する **時計回り90,60,120°**。集合として論文の60,90,120°と一致する。保存ラベル0degは元画像を無回転でOCRした意味ではない。

各角度で独立にOCR文字列をマスクへ割当て・結合・採点し、その最大を採用する。3画像のOCR文字列すべてをつないで1回採点する処理ではない。全213件の保存実行情報の追加角度は[0,30,−30]、CW90を基準とする。

## 再計算と例

| データ | マスク候補数 | 角度別得点数 | 得点一致 | マスク選択一致 |
|---|---:|---:|---:|---:|
| 認識評価100 | 2,297 | 6,891 | 6,891/6,891 | 100/100 |
| 正式113 | 3,409 | 10,227 | 10,227/10,227 | 113/113 |

RapidFuzzを呼ぶ再計算と、独立したLCS動的計画法によるIndel／整列の再計算の両方を行った。17,118浮動値の最大差0、整数得点の不一致0。保存データの短い側の最大長は22文字で、短文字列の厳密整列範囲にある。採用スコアは認識54～100、実機56～100。最上位のマスク同点は213件中0件。同点規則・閾値40ちょうどの挙動はコード上の確認で、今回の実験にその境界事例があったという意味ではない。

| データ | 対象名 | 採用角度の結合OCR文字列 | 関数値→整数 | 選択 |
|---|---|---|---|---|
| 認識0001 | 簡単実践ロボットシミュレーション | e 出村公成 南康実践<ロボツトシミユレション | 73.33333333333334→73 | mask_22、CW60° |
| 認識0006 | ScanSnap | これが知りたかった! 口 書類整理がなる スゴ技·便利技が ScanSnap スキャンスナツ | 100→100 | mask_13、CW90° |
| 実機001-A1 | 簡単実践ロボットシミュレーション | e 出村公成 簡単>実践ロボツトシミユレショ | 77.41935483870968→77 | mask_7、CW60° |

100は「全OCR文字列が書名に完全一致」という意味ではない。最適な部分整列で完全一致すれば100になる。全行は[similarity_examples.csv](similarity_examples.csv)、選択照合は[similarity_selection_check.csv](similarity_selection_check.csv)。

## 関数の定義と一致する数式

文字列a,bについて、L(a,b)を最長共通**部分列**長とする（連続部分文字列とは異なる）。

```latex
d_{{\mathrm{{Indel}}}}(a,b)=|a|+|b|-2L(a,b),
\qquad R(a,b)=100\left(1-\frac{{d_{{\mathrm{{Indel}}}}(a,b)}}{{|a|+|b|}}\right).
```

partial ratioでは単純に全文同士のRを計算しない。短い文字列a（長さm）と長い文字列b（長さn）を用い、bの長さmのすべての窓、および両端で窓が切れた長さ1～m−1のprefix/suffixを候補W_m(b)とする。

```latex
W_m(b)=\{{b[i:i+m]\mid 0\le i\le n-m\}}
\cup\{{b[0:k],b[n-k:n]\mid 1\le k<m\}},
\qquad P(a,b)=\max_{{z\in W_m(b)}}R(a,z).
```

m=nの場合はP(a,b),P(b,a)の最大を採用する。この端部処理を省いて「長さmの部分文字列だけ」と書くと実装と一致しない。上式は今回の短文字列の計算内容を表す。任意の長大な文字列について、他バージョン／実装の探索保証まで主張しない。空入力はアプリ側0とする。

論文に必要なのは次の最終段の式までで十分で、Wの詳細を本文へ入れる必要はない。

```latex
s_{{i,a}}=\left\lfloor\operatorname{{partial\_ratio}}(q,t_{{i,a}})\right\rfloor,
\quad s_i=\max_{{a\in\{{60^\circ,90^\circ,120^\circ\}}}}s_{{i,a}},
\quad i^*=\arg\max_{{i:s_i>40}}s_i.
```

実装の浮動小数計算と切捨ては保存値で照合済み。LaTeXの床関数は非負得点の`int()`を表す。

## 短い本文案

**日本語（III-A、2文）**：書籍名との類似度には，部分整列に基づく正規化Indel類似度（RapidFuzzの\texttt{{partial\_ratio}}，0～100）を用い，小数部を切り捨てた．60°，90°，120°の各回転画像における得点の最大値を各書籍の得点とし，40を超える候補のうち最大得点の書籍を選択した．

**English**: Title similarity was computed using the normalized Indel similarity of a partial alignment (RapidFuzz \texttt{{partial\_ratio}}, 0–100), with the fractional part discarded. For each book, the maximum score across the 60°, 90°, and 120° clockwise rotations was used, and the highest-scoring candidate with a score greater than 40 was selected.

**表II**：Parameterは`Title similarity threshold`のまま、Valueは`40 (0–100 scale; accepted if >40)`。本文で明示するなら短く`40 (0–100 scale)`でもよい。
'''
    documents['angle_audit.md']=fr'''# 書籍の傾きと制御角

## 先に確認すべき論文上の不一致

【確認済み】認識評価の`book_inclination.csv`は、`book_tilt_camera_xy_deg=atan2(book_up_x,book_up_y)`を集計していた。最小は0044の−35.883651582456444°、最大は0056の＋36.65592431380514°。現在の論文V-Cを再現するが、**表示画像で左を正、右を負**にした値である。

正式実機の報告用角度は`raw_roll mod 180−90`で右正。したがって数値の由来はどちらも追跡できるが、現在のV-CとV-Dは符号規約が統一されていない。V-Cの範囲を−36.66°～＋35.88°に変更するのが、IV-Eの「上端が右に傾く方向を正」を維持する修正になる。

根拠：{link(m,144,'experiment_median.py:144–164')}、{link(OFF/'analyze.py',41,'analyze.py:41–46,140')}、[認識100件](recognition_angles_100.csv)。画像の左右も0056・0044で確認した。

## PCAと最初の角度

【確認済み】姿勢用PCAは**3次元点群**。非零Depthの中央値帯選別→メートル単位の3D点群→平面RANSACのinlier→中心化したN×3行列のSVD。`vt[0]`をpc1、`vt[1]`をpc2とし、float32化する。pc1_x>0ならpc1を反転し、pc1_x≤0へ固定。pc1×pc2のz<0ならpc2を反転し、それぞれ正規化する。

XYへの射影は(pc1_x,pc1_y)であり、射影の再正規化をせずともatan2の角度は同じ。

```latex
\alpha=\operatorname{{atan2}}(v_y,v_x),\qquad
\theta=\left(\alpha\bmod\pi\right)-\frac{{\pi}}{{2}}.
```

αはカメラ+Xから+Yへ向かう向きを正とする。元画像のu右・v下の軸で見れば時計回り。NumPyの出力はradian、通常範囲[−π,π]。pc1_x≤0の固定により非退化例は[−π,−π/2]または[π/2,π]に入る。XYノルム<1e−8ならroll=0とする防御分岐がある。この退化値から実物のθを定義できるとは扱わない。

根拠：{link(pca,7,'pca_axes_fix_dir:7–36')}、{link(m,402,'_depth_and_pca:402–465')}。保存pc1から倍精度atan2を計算した生角との最大差は9.11×10^−6°。元実装のfloat32 atan2を経た保存角と、JSON成分を倍精度で再計算した角の丸め差を含む。採用角の集計には保存roll_radを使い、PCAは再実行していない。

【確認済み】最終の幅推定には**2次元のrefined mask全画素**のPCAも使う。`modules/sam2_compatible_geometry.py:71–111`がuv共分散と固有ベクトルを求め、長手軸に直交する方向のpixel幅をスライスごとに測る。この2D角度`mask_pca_axis_angle_deg`は姿勢指令へ置換されない。`experiment_width.py:113–157`は3Dのrollと目標点をそのまま返す。初段の3D幅推定と最後に採用する2Dマスク由来幅も区別する。

## 座標系

| 座標 | 定義・対応 |
|---|---|
| カメラX,Y,Z | 元RGB基準でX右、Y下、Z前方。3Dの単位m。保存点群もこの軸 |
| 元RGB u,v | 左上原点、u右、v下。u=fx X/Z+cx、v=fy Y/Z+cy |
| 表示u_d,v_d | u_d=W−1−u、v_d=H−1−v。180°回転で、水平鏡映ではない |
| 正立表示でのカメラ軸 | +Xは画面左、+Yは画面上。保存生RGBの書籍は上下逆で、180°回転で正立する |
| ロボット基準への対応 | R_base←cam=R_base←tcp R_tcp←cam。正式の撮影／リーチング前姿勢では概ねカメラX→ロボット+Y、カメラY→+Z、カメラZ→+X |

RealSenseの軸定義は[公式SDK資料](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)、この実験の軸対応は保存hand-eyeと姿勢で確認。`coordinate_transform_check.csv`の対応成分は約0.99964,0.99963,0.99999。リーチング後はカメラも手先と回転するため固定の軸対応と決めつけず、実装は毎回のTCP姿勢で符号γを計算する。

【確認済み】表示180°回転、保存画像の上下、保存変換行列。【推定】カメラの上下逆取り付けという物理的説明はこれらと整合する。【未確認】取付け状態の独立した実測図面。本報告では重力方向そのものを計測したとは扱わない。

θは厳密にはカメラXY平面の計量的な投影角で、画像ピクセルへの2D PCA角や世界重力角ではない。fxとfyはわずかに異なるため、pixel軸の見かけ角と数学的に完全同一ではない。図は保存pc1のXY成分にfx/fyを適用して描いた方向で、位置依存の透視投影や新規直線フィットではない。180°回転は無向の傾斜自体の左右符号を反転させない。

## 変数一覧

| 値 | 意味・単位・基準 | 変換／用途 |
|---|---|---|
| `pc1_raw` | カメラ3Dの第1主成分、単位ベクトル、x≤0 | PCAから出力 |
| `roll_rad` / raw PCA roll α | カメラXY、+X基準、rad | atan2(v_y,v_x) |
| `raw_pca_book_roll_deg` | 同じαをdegree化 | workerの診断値 |
| `estimated_book_roll_deg` | attempts.csvの認識戻り値、degree | 生角α、報告θではない |
| `book_up_vector` | 長手軸をカメラ+Y向きへ固定、単位ベクトル | 75 mm目標点用 |
| `book_tilt_camera_xy_deg` | atan2(up_x,up_y)、degree | 旧認識集計。右正θと逆符号 |
| `adjusted_roll_rad/deg` | リーチングへ加える相対roll φ | 下記分岐 |
| `recognized_book_roll_deg` | workerで保存した相対φ、degree | reachingと補正計算に共用 |
| `reaching_roll` | ログの呼称、相対φ、degree | 別のPCA角ではない |
| `d_roll_rad` | move_to_targetに渡す相対φ、rad | リーチング前rollへ加算 |
| 指令TCP roll r_cmd | ロボット基準のEuler姿勢成分、rad | r_before+φ。他のpitch/yawは同じ |
| 実TCP roll r_actual | SDK readbackのEuler成分、rad | ±πの折返しを含む。差はwrapして比較 |
| 式(6)のφ | 上と同じ相対roll、数式内rad | cosの分母へ使用 |
| 論文θ | カメラXY、鉛直0、右正、degree又は数式rad | α mod 180−90。対象実験では−φ |

全113件でreaching前rollは−3.121042～−3.121036 rad（約−178.822°）。指令の絶対rollをφと呼ぶと約180°のオフセットを混入する。001-A1の例：α=95.479494°、θ=＋5.479494°、φ=−5.479494°、r_before=−3.12104 rad、r_cmd=−3.2166752194 rad、readback=＋3.06651 rad。同じ姿勢を±πの異なる表現で保存しているため、直接の引算で360°の誤差としない。

## 分岐と全範囲の注意

実装は次の分岐で、任意の生角にmodをかける実装そのものではない。

```latex
\phi_{{\rm deg}}=
\begin{{cases}}
90-\alpha_{{\rm deg}}, & \alpha_{{\rm deg}}>90,\\
-90-\alpha_{{\rm deg}}, & \alpha_{{\rm deg}}<-90,\\
0, & -90\le\alpha_{{\rm deg}}\le90.
\end{{cases}}
```

【確認済み】pc1_x≤0で非退化、水平境界を除く対象範囲ではθ=−φ。直立α=±90°はθ=φ=0。右傾斜20°ならα=110°,φ=−20°、左傾斜20°ならα=−110°,φ=＋20°。PCAの符号固定を外してα=80°を渡すと分岐はφ=0だがmod式はθ=−10°となり同値ではない。α=＋180°ではθ=−90°,φ=−90°でθ=−φが数値として成立しない（水平の±90°は同じ無向軸）。α=−180°ではθ=−90°,φ=＋90°。したがって「全ての実数角でθ=−φ」とは書かない。[境界表](angle_boundary_examples.csv)。

## 保存値からの極値

| 母集団 | 番号 | 生α [deg] | 右正θ [deg] | 旧認識出力 [deg] |
|---|---|---:|---:|---:|
| 認識100：最小θ | 0056 | −126.6559270628 | −36.6559270628 | ＋36.6559243138 |
| 認識100：最大θ | 0044 | ＋125.8836512338 | ＋35.8836512338 | −35.8836515825 |
| 正式100のA1：最小θ | 075-A1 | −113.2223451542 | −23.2223451542 | — |
| 正式100のA1：最大θ | 074-A1 | ＋116.6724991002 | ＋26.6724991002 | — |

旧認識値と−θの微小差は、保存float32 raw rollと正規化された倍精度book_upによるatan2の丸め差。2桁表示の違いの原因ではなく、掲載範囲の違いは符号による。

全113試行の極値も今回はA1と同じだったが、集計母集団を分けて計算した。`results.csv`の最終試行をA1として使っていない。

| 113試行の検証 | 一致数・最大差 |
|---|---|
| θ+保存adjusted | 113/113、7.16×10^−15° |
| 保存adjustedとrecognized | 113/113、0° |
| 指令TCP roll−リーチング前rollとφ | 113/113、0° |
| 補正計算の保存φとadjusted | 113/113、0° |
| 符号の不一致 | 0件 |
| 生角とattempts.csv | 113/113、0° |
| 指令TCPとreadback（wrap） | 最大5.18×10^−5°。外部姿勢計測ではない |
| 式(6)から補正要求値を再計算 | 113/113、0 mm |

## 式(6)との対応

```latex
\Delta s=\operatorname{{sgn}}(\gamma)
\frac{{d_0 e_{{\rm px}}}}{{f_x|\cos\phi|}},\qquad \phi=-\theta.
```

{link(tracker,706,'tracking:706–708')}が背表紙側端への符号付き**垂線距離**（pixel）をd0/fxでmmへ換算し、{link(worker,415,'worker:415–439')}が|cosφ|で割り、hand-eyeから求めたカメラ+XのロボットY成分γの符号を掛ける。φは認識時の相対指令で、追跡終了時の画像直線角を再計算して代入していない。γは113件で0.905276～0.999997、保存変換行列からの再計算最大差7.77×10^−16。

cosの役割は、書籍長手方向に垂直なずれを補正移動方向の変位へ換算する傾斜補正。これは実装の幾何近似であり、固定d0、fx単独換算、γの大きさで割らず符号だけ使う点を含む。追跡姿勢・透視効果まで含む一般的な厳密3D式として証明したものではない。|cosφ|<0.5や|γ|<0.35は実装で停止する。

【確認済み】式の形は実装に一致。ただしΔsは計算された補正**要求量**。補正上限等で止めた試行も113件に含むので、113回すべての補正移動完了を意味しない。φ=−θなのでcosφ=cosθだが、定義を曖昧にする理由にはならない。

## 本文修正方針

**C案（B案に変換・符号を追記）を推奨。** A案は2D画像PCAや実測鉛直角を想起させやすく、B案だけでは符号規約が残る。

**III-A（日本語）**：背表紙点群の第1主成分をカメラXY平面に射影し，+X軸基準の角度αを求めた．書籍の傾きはθ=(α mod π)−π/2とし，鉛直方向を0，上端が右へ傾く方向を正とした．

**III-B（日本語）**：式(6)のφは，リーチング前の基準姿勢からの相対roll補正角であり，本実験の角度範囲ではφ=−θである．|cosφ|は背表紙に垂直なずれを補正方向の変位へ換算するために用いる．

**IV-E**：書籍の傾きθはカメラXY投影上の鉛直方向を0°とし，上端が右へ傾く方向を正とした．

**V-C / V-D**：認識評価100シーンのθは−36.66°～＋35.88°．実機実験100タスクの初回試行のθは−23.22°～＋26.67°．いずれも推定角。

**English**: The first principal component of the spine point cloud was projected onto the camera XY plane to obtain its angle α from the +X axis. The book tilt was defined as θ=(α mod π)−π/2, with zero denoting the vertical direction and positive values indicating a rightward lean of the book top. In Eq. (6), φ is the relative roll correction from the pre-reaching reference orientation; φ=−θ over the experimental angle range.

## 図

全て元の保存RGBを180°回転して表示。黄線は画像鉛直、水色は保存pc1のXY方向。認識評価のφは同じ式を適用した参照値で、実機で送った角度ではない。正確に0°の真値例ではなく、直立**近傍**の最小|θ|例を選んだ。

- [認識0027 直立近傍](figures/recognition_0027_near_vertical.png)、[0056 左](figures/recognition_0056_left.png)、[0044 右](figures/recognition_0044_right.png)
- [実機046-A1 直立近傍](figures/retrieval_046_near_vertical.png)、[075-A1 左](figures/retrieval_075_left.png)、[074-A1 右](figures/retrieval_074_right.png)
'''
    documents['depth_scale_audit.md']=fr'''# Depth scaleと30 counts

## 保存記録で確定できる換算

【確認済み】認識評価100件と正式113件の保存scaleは全て同じ。

| 項目 | 保存値からの計算 | 論文での表記 |
|---|---:|---|
| s [m/count] | 0.0010000000474974513 | 0.001 |
| 1 count [mm] | 1.0000000474974513 | 1 mm |
| 30 counts [mm] | 30.00000142492354 | 30 mm |

末尾の差は保存された浮動小数scaleの表現に由来する。距離センサの精度がnm単位という意味ではない。

```latex
1\ {{\rm count}}=1000s\ {{\rm mm}},\qquad
\tau_d=30\times1000s\ {{\rm mm}}\simeq30\ {{\rm mm}}.
```

## scaleの来歴

**正式113件【確認済み】**：{link(c,44,'experiment_recognition.py:44–103')}はcolor BGR8とdepth Z16を1280×720,6 fpsで有効にし、10フレームを捨て、Depthをcolorへalign、保存前フィルタを実施する。その後`profile.get_device().first_depth_sensor().get_depth_scale()`を73–75行で取得し、camera_intrinsicsと撮影metadataへ保存、同じ値を認識へ渡す。各試行の`realsense_capture_metadata.json`にはD435I、uint16、`meter per Z16 count`、上のscaleが記録される。113/113でcamera_params、camera_intrinsics、撮影metadataが一致。

**認識100件【確認済み】**：{link(OFF/'evaluate.py',152,'evaluate.py:152–178')}が`captures/thesis/ret/camera_intrinsics.json`からscaleを読み、元の`NNNN_depth_filtered.npy`をコピーして認識に渡した。100件すべてで評価時camera_params、コピーcamera_intrinsics、元`NNNN_metadata.json`のscaleが一致。元撮影metadata例：{link(ROOT/'captures/thesis/ret/1/0001_metadata.json',3,'0001_metadata.json:3–7')}。元撮影日時は2026-10-05、評価実行日は2026-12-11であり、撮影と評価の日付を混同しない。

**depth_units設定【確認済みの探索範囲】**：対象の実行経路では`rs.option.depth_units`へのset_optionはない。実際の取得値を読む設計である。センサがこの設定になった過去の設定操作、装置外の設定履歴は【未確認】。D435iの一般的な工場既定値は今回の結論の根拠にしていない。

## ファイルと処理段階の単位

| 保存物／段階 | 形式・単位・注意 |
|---|---|
| 元評価入力 `NNNN_depth_filtered.npy` | uint16,1280×720、device counts、color整列・撮影時filter済み |
| 正式 `after_init_depth.npy` | uint16,720×1280配列、color整列・spatial/hole filling等処理後のcounts |
| `after_init_depth_raw.npy` | 認識入口の上記配列の保存コピー。213/213でafter_init_depthと一致。「raw」は未整列・未フィルタのsensor rawを保証しない |
| `refine_only_median_depth_filter_depth_masked.npy` | uint16 counts、選択マスク外／中央値帯外を0。距離換算なし |
| `pointcloud_sent_to_pca.ply` | カメラXYZ、m。中央値帯選別とRANSAC後。ASCII出力の丸めあり |
| `point_3d`などJSON | m。生Z16 countに保存scaleを掛けてからXYZ化 |
| 色付けDepth PNG | 表示用の正規化画像。countsやmmを直接読めない |

raw depthとaligned depthは座標対応の違いであり、alignでcountの物理単位をmmへ変えるわけではない。保存／読み込みではnp.save/np.loadのみで単位変換しない。距離換算は{link(g,2764,'get_book_points.py:2764–2779')}の`z = depth.astype(float64) * depth_scale`、`x=(u-cx)/fx*z`, `y=(v-cy)/fy*z`で行う。

## 閾値の実体

対象関数は保存`get_book_points.save_masked_and_cropped`（217行）。引数`z_tolerance_raw=30`。正式の`experiment_width`→`experiment_median._depth_and_pca`は`depth_merge_tolerance_raw=30`を`z_tolerance_raw=int(...)`として渡す（{link(m,402,'402–413行')}）。この変数名にmergeとあっても、今回調査したDepth中央値帯の使用箇所を別に確認した。

対象モードは全213件`refine_only`。`depth_reference_mask01`を指定せず、**refined書籍マスク全体の非零Depth**を参照する。関数の一般コメントにOCR領域中央値と書かれていても、この呼出経路ではOCR領域を中央値計算に指定していない。

{link(g,261,'261–288行')}の処理は

```python
selected_nonzero = depth_masked[depth_masked > 0]
ref_values = selected_nonzero
z_med = int(np.median(ref_values))
z_min_keep = z_med - 30
z_max_keep = z_med + 30
keep = (depth_masked >= z_min_keep) & (depth_masked <= z_max_keep)
```

したがって境界を含む**30以下**。帯幅全体は60 countsで、30 countsは中央値から片側の許容差。0は点群化時も除外される。中央値が半整数ならintで0.5 count下へ切捨てる仕様だが、今回213件の中央値はすべて整数で、この差は生じていない。

この中央値帯は全画素を中央値に置換する処理ではない。`depth_flattening_result.enabled=false`で、残った画素の元のcountsを維持する。`depth_flattening_result.json`のmedian欄nullはscaleや中央値選別未実施の意味ではなく、呼出し側が`median_depth_raw`を参照するのに実際のinfoキーは`z_median_raw`であるためである（m:445–446付近／g:297）。今回の中央値は保存入力から独立に計算した。

## 平滑化・補完との順序

正式撮影：align→depth-to-disparity→spatial(magnitude=2,alpha=0.5,delta=20)→disparity-to-depth→hole filling→uint16保存→書籍マスク→中央値±30 counts→3D化→RANSAC(8 mm)→PCA。decimationはオブジェクトを作るがprocessしていない。temporal filterはこの関数にない。根拠：{link(g,71,'get_book_points.py:71–93')}。spatialのdelta=20、RANSACの0.008 m、中央値帯30 countsは別パラメータ。

認識評価：保存済みfiltered Depthをそのまま使い、RealSense filterを再適用しない（`evaluation_manifest.settings.no_extra_realsense_filter=true`、evaluate.py:128–131）。両者は同じ中央値帯を使うが、実機は撮影時にfilter、評価はfilter済み画像の再利用という段階差がある。`measured_only`経路を今回の実験に当てはめない。

## 数値照合

全213件の保存Depthとrefined maskから、中央値と包含帯を独立に再計算した。保存masked Depthとの配列一致は **213/213、相違画素0**。入力dtypeは全件uint16。元評価入力と評価時入力は100/100一致。scaleの例外・閾値による出力の不一致は見つからなかった。

保存目標点のuvでDepthを読み、Z=count×scaleと比較したところ **213/213で差0 m**。逆算したZ/countも同じscaleに一致。これは同じ係数を用いて作られた結果の**内部整合性**であり、独立した距離標準による実測検証ではない。

例：正式001-A1の目標点Zは0.4310000204714015 m、元Depthは431 counts。431×0.0010000000474974513が一致する。全一覧は[depth_scale_check.csv](depth_scale_check.csv)。

## 論文修正案と必要な確認

**表II Value**：`30 mm (30 counts)`。単位換算済みの物理量として30 mmと記載して問題ない。

**IV-A（日本語）**：Depth値の1 countは1 mmに対応し，中央値からの許容差を30 mm（30 counts）とした．

**English**: One depth count corresponded to 1 mm; the allowable deviation from the median depth was 30 mm (30 counts).

**III-Aを厳密化する場合**：補正後の書籍マスク内の非零Depthの中央値を整数化し，そこからの偏差が30 counts以下の非零画素を採用した．ページ制限が厳しければ、全対象で中央値が整数だったため既存の中央値説明とIV-Aの追記で足りる。

【未確認】外部測距による絶対深度精度と、撮影前に誰がdepth_unitsを設定したか。単位を説明するための追加接続は不要。より強い履歴証拠が必要なら当時のRealSense設定エクスポート／撮影ログを確認する。現在のカメラへ接続して値を読むことは過去の設定の証明にはならず、今回は実施していない。

**τdとd0は別。** τdは認識点群のDepth外れ値を除く許容差30 mm。d0=185 mmはリーチング後のpixel誤差換算に使う固定仮定距離で、センサのDepth scaleでも、中央値帯でもない。
'''
    documents['paper_revision_ja.tex']=r'''% III-A: 類似度
書籍名との類似度には，部分整列に基づく正規化Indel類似度
（RapidFuzzの\texttt{partial\_ratio}，0--100）を用い，小数部を切り捨てた．
時計回り$60^\circ$，$90^\circ$，$120^\circ$の各回転画像における得点の最大値を
各書籍の得点とし，40を超える候補のうち最大得点の書籍を選択した．

% III-A: 傾き
背表紙点群の第1主成分$\boldsymbol v$をカメラ$XY$平面に射影し，
$+X$軸基準の角度$\alpha=\operatorname{atan2}(v_y,v_x)$を求めた．
書籍の傾きを$\theta=(\alpha\bmod\pi)-\pi/2$と定義し，
鉛直方向を0，上端が右へ傾く方向を正とした．

% III-B: 式(6)の説明
式(6)の$\phi$はリーチング前の基準姿勢からの相対roll補正角であり，
本実験の角度範囲では$\phi=-\theta$である．
$|\cos\phi|$は背表紙に垂直なずれを補正方向の変位へ換算するために用いる．

% IV-A: Depth単位
Depth値の1 countは1 mmに対応し，中央値からの許容差を30 mm（30 counts）とした．

% IV-E: 角度定義
書籍の傾き$\theta$はカメラ$XY$投影上の鉛直方向を$0^\circ$とし，
上端が右へ傾く方向を正とした．

% V-C
認識評価100シーンの推定傾き$\theta$は$-36.66^\circ$から$+35.88^\circ$であった．

% V-D
実機実験100タスクの初回試行における推定傾き$\theta$は
$-23.22^\circ$から$+26.67^\circ$であった．

% Table II: Value欄
% Title similarity threshold: $40$ (0--100 scale; accepted if $>40$)
% Depth deviation threshold: $30\,\mathrm{mm}$ (30 counts)
'''
    documents['paper_revision_en.tex']=r'''% III-A: Title similarity
Title similarity was computed using the normalized Indel similarity of a partial alignment
(RapidFuzz \texttt{partial\_ratio}, 0--100), with the fractional part discarded.
For each book, the maximum score across the $60^\circ$, $90^\circ$, and $120^\circ$
clockwise rotations was used, and the highest-scoring candidate with a score greater than 40 was selected.

% III-A: Book tilt
The first principal component $\boldsymbol v$ of the spine point cloud was projected onto
the camera $XY$ plane to obtain its angle $\alpha=\operatorname{atan2}(v_y,v_x)$ from the $+X$ axis.
The book tilt was defined as $\theta=(\alpha\bmod\pi)-\pi/2$, with zero denoting
the vertical direction and positive values indicating a rightward lean of the book top.

% III-B: Eq. (6)
In Eq.~(6), $\phi$ is the relative roll correction from the pre-reaching reference orientation;
$\phi=-\theta$ over the experimental angle range.
The factor $|\cos\phi|$ converts the displacement perpendicular to the spine into the displacement
along the correction direction.

% IV-A: Depth units
One depth count corresponded to 1 mm; the allowable deviation from the median depth
was 30 mm (30 counts).

% IV-E: Angle convention
Book tilt $\theta$ was measured from the vertical direction in the camera $XY$ projection,
with positive values indicating a rightward lean of the book top.

% V-C
The estimated book tilt ranged from $-36.66^\circ$ to $+35.88^\circ$ across the 100 recognition scenes.

% V-D
For the initial attempts of the 100 retrieval tasks, the estimated book tilt ranged
from $-23.22^\circ$ to $+26.67^\circ$.

% Table II: Value entries
% Title similarity threshold: $40$ (0--100 scale; accepted if $>40$)
% Depth deviation threshold: $30\,\mathrm{mm}$ (30 counts)
'''
    # Avoid Python escape interpretation in Markdown math stored above.
    for name,text in documents.items():
        # f-string templates use escaped LaTeX backslashes; reject control bytes.
        bad=[ord(ch) for ch in text if ord(ch)<32 and ch not in '\n\t\r']
        if bad:raise ValueError((name,bad))
        (out/name).write_text(text,encoding='utf-8')
    specs=[('類似度本体',q,457,556),('OCR最大得点の入口',q,606,640),('最終選択',g,440,475),
        ('OCR回転とdedup',COMMON/'OCR/paddle_ocr_worker.py',131,165),('OCR前処理',COMMON/'OCR/paddle_ocr_dual_angle.py',232,258),
        ('PCA符号',pca,7,36),('3D姿勢',m,402,465),('報告前の旧角度',m,144,179),
        ('相対角分岐',worker,794,819),('補正式',worker,399,451),('補正式への引数',worker,945,955),
        ('TCP指令',arm,709,739),('pixel誤差換算',tracker,699,716),('Depth単位',c,44,105),('Depth帯',g,261,301),
        ('Depth filter',g,71,93),('countからm',g,2745,2780),('評価時入力',OFF/'evaluate.py',152,178),
        ('旧認識集計',OFF/'analyze.py',140,140),('元撮影単位',ROOT/'captures/thesis/ret/1/0001_metadata.json',1,10),
        ('現在の通常高さ',ROOT/'Retrieval_integration_SAM3.py',1634,1641)]
    evidence=['# 根拠の行番号付き抜粋','', '当時のソースは正式snapshotを優先。現行コードは明示した項目のみ。','']
    for title,path,start,end in specs:
        lines=path.read_text(encoding='utf-8-sig').splitlines()
        evidence += [f'## {title}', '',link(path,start,str(path)), '', '```text']
        evidence += [f'{i}: {lines[i-1]}' for i in range(start,min(end,len(lines))+1)]
        evidence += ['```','']
    (out/'evidence_index.md').write_text('\n'.join(evidence),encoding='utf-8')
    print('Wrote',len(documents)+1,'reports and evidence index')

if __name__=='__main__':main()
