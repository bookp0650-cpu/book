# 書籍出庫論文：認識パラメータ監査（2026-12-23 JST）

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

- 正式対象：`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515`。`attempts.csv`の113行と、各行が指す保存ディレクトリを使用。A1は100件。再試行13、成功98/100、初回成功93/100を元CSVから確認。
- 認識評価：`/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/full` の0001～0100。pilot、90 mm評価、過去の別モデル評価を集計に混ぜていない。
- 正式ソース：`/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot`。主要21ファイルのSHA-256が固定条件manifestとすべて一致。過去報告は対象の探索に使い、結論は保存コード・CSV・JSON・Depthから再確認。
- 数値検証は保存文字列の照合、保存角度の変換、保存Depthの閾値計算のみ。認識再推論、PCA/RANSAC再実行、モデル読込み、サービス操作、機器接続は行っていない。
- 既存のコード・設定・実験データ・manifest・論文TeXは変更していない。検証対象4,142ファイルのSHA-256不変、tracked Git status不変。出力先は本監査の新規ディレクトリ。

【確認済み】対象CSVから再集計した平均IoU=0.9394874779、最小IoU=0.8064501246、幅MAE=0.828254331 mm、幅最大絶対誤差=2.687027706 mm、平均時間=5.652765380 sは指定の表Vの丸め値と一致。保存上の対象選択／GT重なり判定は100/100。これを独立した全100画像の意味的再注釈とは扱わない。詳細は`final_validation.json`。

## 主な根拠

| 項目 | 一次根拠 |
|---|---|
| 類似度関数・閾値・角度ごとの最大 | [保存 only_one_tilted.py:457–543](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py:457) |
| 最終マスク選択・候補なし | [保存 get_book_points.py:440–475](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:440)、[保存 experiment_median.py:618–624](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:618) |
| 3D PCA・符号固定 | [保存 pca_vector.py:7–36](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/modules/pca_vector.py:7)、[保存 experiment_median.py:461–465](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:461) |
| 認識評価の旧符号 | [保存 experiment_median.py:144–164](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:144)、[評価 analyze.py:41–46,140](/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/analyze.py:41) |
| 相対rollと式(6) | [保存 worker:794–804](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:794)、[保存 worker:399–451,953–955](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:399)、[保存 xarm7.py:709–738](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/xarm7/control/xarm7.py:709) |
| 撮影時Depth scale | [保存 experiment_recognition.py:44–103](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_recognition.py:44)、[001-A1の撮影metadata](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/trials/001_20261217_211541_386617_3d3cbcfa69bf/1/realsense_capture_metadata.json:18) |
| Depth判定・点群への変換 | [保存 get_book_points.py:217–301,2745–2780](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:217)、[保存 experiment_median.py:402–426](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:402) |
| 保存RGB-D評価の入力 | [evaluate.py:152–178](/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/evaluate.py:152)、[元撮影metadata](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/ret/1/0001_metadata.json:4) |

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
