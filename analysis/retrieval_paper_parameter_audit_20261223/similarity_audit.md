# 書籍名の類似度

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

根拠：[only_one_tilted.py:457–543](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py:457)、[get_book_points.py:450–475](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:450)、[experiment_median.py:619–624](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:619)。全213件の保存thresholdは40、scoring_modeは`max_independent_angle_scores`。legacy combined fallbackは0件。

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
d_{\mathrm{Indel}}(a,b)=|a|+|b|-2L(a,b),
\qquad R(a,b)=100\left(1-\frac{d_{\mathrm{Indel}}(a,b)}{|a|+|b|}\right).
```

partial ratioでは単純に全文同士のRを計算しない。短い文字列a（長さm）と長い文字列b（長さn）を用い、bの長さmのすべての窓、および両端で窓が切れた長さ1～m−1のprefix/suffixを候補W_m(b)とする。

```latex
W_m(b)=\{b[i:i+m]\mid 0\le i\le n-m\}
\cup\{b[0:k],b[n-k:n]\mid 1\le k<m\},
\qquad P(a,b)=\max_{z\in W_m(b)}R(a,z).
```

m=nの場合はP(a,b),P(b,a)の最大を採用する。この端部処理を省いて「長さmの部分文字列だけ」と書くと実装と一致しない。上式は今回の短文字列の計算内容を表す。任意の長大な文字列について、他バージョン／実装の探索保証まで主張しない。空入力はアプリ側0とする。

論文に必要なのは次の最終段の式までで十分で、Wの詳細を本文へ入れる必要はない。

```latex
s_{i,a}=\left\lfloor\operatorname{partial\_ratio}(q,t_{i,a})\right\rfloor,
\quad s_i=\max_{a\in\{60^\circ,90^\circ,120^\circ\}}s_{i,a},
\quad i^*=\arg\max_{i:s_i>40}s_i.
```

実装の浮動小数計算と切捨ては保存値で照合済み。LaTeXの床関数は非負得点の`int()`を表す。

## 短い本文案

**日本語（III-A、2文）**：書籍名との類似度には，部分整列に基づく正規化Indel類似度（RapidFuzzの\texttt{partial\_ratio}，0～100）を用い，小数部を切り捨てた．60°，90°，120°の各回転画像における得点の最大値を各書籍の得点とし，40を超える候補のうち最大得点の書籍を選択した．

**English**: Title similarity was computed using the normalized Indel similarity of a partial alignment (RapidFuzz \texttt{partial\_ratio}, 0–100), with the fractional part discarded. For each book, the maximum score across the 60°, 90°, and 120° clockwise rotations was used, and the highest-scoring candidate with a score greater than 40 was selected.

**表II**：Parameterは`Title similarity threshold`のまま、Valueは`40 (0–100 scale; accepted if >40)`。本文で明示するなら短く`40 (0–100 scale)`でもよい。
