| 指標 | 正式実験で補正移動を行った件数 | 絶対量の平均 [mm] | 絶対量の最大 [mm] | 片爪厚0.6 mmを厳密に超えた件数・割合 |
|---|---:|---:|---:|---:|
| 補正指令量 \(|\Delta s|\)（論文の式(6)） | 111 | 1.722020002 | 6.519207478 | 95 / 111（85.5856%） |
| 実TCP移動量 \(|Y_{after}-Y_{before}|\) | 111 | 1.721438865 | 6.518981000 | 95 / 111（85.5856%） |

正式75 mm系列の確定済み001～100（100タスク、成功98件）に属する初回100試行と再試行13回を全件対象とした。補正完了111件（初回98件・再試行13件）を主集計とし、閾値未満の省略2件はゼロとして加えていない。両指標とも主集計内の有効件数111、欠測0である。割合は丸め前の値で判定し、各指標の有効件数を分母とした。

本文用案：

> 正式実験の全113試行のうち、補正移動を行った111試行における式(6)の補正指令量の絶対値は、平均1.722 mm、最大6.519 mmであり、片爪の挿入部厚さ0.6 mmを超えた試行は95件（85.6%）であった。補正直前・直後のTCP座標差から求めた書架幅方向の実移動量の絶対値は、平均1.721 mm、最大6.519 mmであった。これらは補正指令量およびTCP移動量の統計であり、爪先と書籍端の物理的なずれや補正後の残留誤差を表すものではない。

## 対象と固定版の同定

調査日：2026-12-18（JST）。プロジェクトルートは `/home/book/pro_book_SAM3/pro_hand_book_python/`。以下の `captures/...` とソース行番号はこのルートからの相対パスを示す。

- データ：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/`
- 隔離起動：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py`
- 専用コード：`captures/thesis/manip_100test/script/formal75/`

最初に隔離 `launch.py`、`snapshot_provenance.json`、`experiment_conditions.json` のソース一覧・ハッシュを読んだ。隔離環境は全コードの独立コピーではなく、同じ絶対パスの専用エントリーポイント `formal75/retrieval_100test.py` を `.pro_hand_book_fixed/bin/python -B` で起動し、bubblewrapの読み取り専用bindで次の2ファイルを差し替える構成である。その他の依存ファイルは固定条件のSHA-256と一致するものを使う。

| 論理パス | 隔離環境が参照する実体 | SHA-256 |
|---|---|---|
| `detection/pro_handbook/sam_py_demo/Storage_SAM3_image_merge.py` | runtimeの `frozen/Storage_SAM3_image_merge.py` | `fbde8836d709e9a99f87ab87128186255b9efaa4ec7207970f9930d4af9c81ca` |
| `Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml` | runtimeの `frozen/Dynamixel_config.yaml` | `0c50860603b80415d4bf5a85e432a9eb55ad13d247bfd4fbe7909070e50be287` |

固定条件ファイルのSHA-256は `5323abd1d4d4dfcc046464c1fe44505283da10cb5200ba707efc48cce447da72`。隔離launcher定数、`experiment_start.json`、21:15および22:44の2起動記録のハッシュと一致した。差し替えを含む**183/183ファイルが固定条件ハッシュと一致**し、`experiment.json` のworkerハッシュおよび固定計画CSVのハッシュも一致した。全一覧は [source_hashes.csv](source_hashes.csv)。モデルの再ロードや動作確認は行っていない。

主に参照した固定版は以下である。

| ファイル（formal75内） | SHA-256 |
|---|---|
| `retrieval_100test.py` | `6aadf3e7ea4924521fd90a6b8a66556c1e86f5d657e67b376dab7ff4c968239a` |
| `retrieval_100test_worker.py` | `ef0132cec3395da22d9d72e69930975e1033b495e2b27aa18aa8ca5c5503bb36` |
| `experiment_runtime.py` | `ee9d442c603da5a542b821f139e046deb4813fd4ec312b5db3fd5cd65d48d3d4` |
| `experiment_tracking.py` | `bd005be25e58afa1178331907751729bf5372a5831114d772cc0fd11b23e9431` |

正式条件の `target_height_m=0.075` は書籍下端基準のPCA長手軸に沿う指定高さであり、全113試行の `details.requested_target_height_m` も0.075だった。補正は各試行の挿入前に最大1回。再試行は新しい撮影・認識から始まる別試行であり、同一試行で補正を反復する制御ではない。現在の通常出庫コードや、`baseline/legacy_capture_loop_20261209.py` の条件を集計の根拠には使っていない。

## 量の定義と式(6)との対応

| 量 | 保存先・キー | 単位・座標系・意味 |
|---|---|---|
| 画像上の符号付き垂直距離 \(e_{px}\) | `tracking/reference_error_mm.json: signed_mean_perpendicular_distance_px`、補正JSON/CSVの `error_px` | px。180度回転表示画像のTCP投影点と推定書籍右端直線の距離。`coordinate_frame=arm_mounted_camera_display_pixels` |
| 固定距離換算値 \(d_0e_{px}/f_x\) | 同JSONの `signed_mean_perpendicular_distance_mm`、補正JSONの `signed_tcp_to_book_perpendicular_mm` | mm相当。`fixed_depth_mm=185.0`。RealSenseの当該点実測Depthではない |
| 書架幅方向の符号付き補正指令 \(\Delta s\) | `tracking/reprojection_y_correction.json: delta_robot_y_mm` / `commanded_delta_y_mm`、CSVの `commanded_delta_y_mm` | mm。ロボット基準座標系の+Yを正とする指令 |
| 実TCP移動量 | 同JSONの `pose_after_mm_rad[1] - pose_before_mm_rad[1]`、`actual_delta_robot_y_mm` / `actual_delta_y_mm`、CSVの `actual_delta_y_mm` | mm。SDKで取得した補正前後のTCPの基準座標Y差。外部計測器による実空間の独立測定ではない |

固定版workerの399～455行は次を実装する。

\[
\Delta s=\operatorname{sgn}(\gamma)\frac{185\,e_{px}}{f_x|\cos\phi|},\qquad
\gamma=\boldsymbol e_Y^T R_{base\leftarrow TCP}R_{TCP\leftarrow camera}\boldsymbol e_X.
\]

`reaching_adjusted_roll_deg` が \(\phi\)、`camera_plus_x_in_robot_y` が \(\gamma\) である。生のPCA roll角を直接使わない。カメラX軸の基準Y成分は方向の符号と整合性チェックに使い、指令の大きさにその成分を掛けたり割ったりはしない。全113件について、画像直線・TCP投影点からのpx距離、185 mm換算、roll余弦、手眼回転行列からの \(\gamma\)、指令量を標準ライブラリだけで再計算し保存値と照合した。

書架幅方向はこの実装では基準Y軸である。worker 1019～1020行で計画時TCP姿勢をコピーし、`target_pose[1] += planned_dy` のみを行う。`xarm7/control/xarm7.py` の `_moveL` は `relative=False` の基準座標系絶対位置指令であり、姿勢・X/Zは維持する。実移動の評価方向も \(\boldsymbol e_Y=(0,1,0)\) とした。全件の \(\gamma\) は0.905276050～0.999996647で、正かつ整合性閾値0.35以上だった。これは実装上の軸対応の確認であり、書架設置の外部測量ではない。

論文式番号は保存PDF `/home/book/ダウンロード/ja_miwa202612100145.pdf` の式(6)を直接確認した。今回参照した式は上記指令量に対応する。式番号の参照範囲はこのPDFであり、最新原稿の同一番号までは未確認。PDF内の旧実験数値を今回の集計に混ぜていない。[式確認用抽出](paper_equation_reference.txt)、[PDFハッシュ](paper_reference_sha256.json)。

`raw_signed_gap_*` はエッジ微調整前の別量であり、主指令には `signed_mean_perpendicular_distance_*` が使われる。また `tcp_tip_to_book_right_horizontal_px` は水平距離で、垂直距離と同一ではない。TCP投影の `tcp_tip_offset_tcp_mm=[0,0,0]` はTCP原点を表し、左右それぞれの爪先の実測位置を示すものではない。

## 実行確認と座標の取得範囲

worker 1022～1069行で、移動コールの直前に `before_pose(_sample_tcp_for_experiment(arm))` を保存し、同期 `_moveL(... asynchronous=False)` を実行した直後に `get_tcp_pose()` を呼び、`after_pose()` で保存する。その後に挿入段階へ進む。間にリーチング・挿入・退避の指令は入らない。実行失敗時に取得した座標を完了群へ紛れ込ませないよう、状態も合わせて確認した。

`get_tcp_pose` → `_get_tcp_pose` は `arm.get_position(is_radian=True)` の戻り座標を使用し、取得コードが非0なら例外とする。`experiment_runtime.py` 950～964行で `actual = values[1] - before` を計算するため、`Actual correction` は指令のコピーではない。111件すべてで座標差とJSON・CSV・ジャーナルの実移動量が一致し、指令と実移動が完全に同値の件数は0だった。

完了111件は `completed`、正の同期移動時間、有効な前後6次元座標、計画目標Yとの差1.5 mm以内をすべて満たす。固定コードでは `completed` は移動コールが実施され、戻り値がFalseまたは非0整数でなく、安全停止記録がない場合に設定される。**SDK戻り値の数値そのもの・`motion_called`フラグは保存されていない**ため、111件の生の戻り値を直接再確認したという意味ではない。固定コードの分岐と永続化された完了状態・移動時間・実測座標による確認である。

計画時Yと移動直前Yの差は全111件で0。補正前後の非Y成分の最大絶対変化はX=0.000367 mm、Z=0.000176 mm、姿勢各成分=0.000001 radであり、挿入や退避を含む座標差ではないことと整合する。SDK報告値の桁数から実空間の絶対精度を主張しない。

閾値の比較演算は、上限が `abs(delta_y_mm) >= 10.0` で中止、最小値が `abs(planned_dy) >= 0.10` で移動である。したがって0.10 mmちょうどは実行側、10 mmちょうどは中止側。固定版workerの454行付近および1018行を確認した。

| 状態分類 | 件数 | 採否 |
|---|---:|---|
| 補正完了 | 111 | 主集計に採用 |
| 閾値未満で省略 | 2 | 除外。実移動は欠測、0補完しない |
| 上限以上で中止 | 0 | 該当なし |
| 指令のみ・完了未確認 | 0 | 該当なし |
| 実行失敗 | 0 | 該当なし |
| 不明 | 0 | 該当なし |

省略は **033/A1：指令−0.08856103747776534 mm、035/A1：指令+0.07036894674715113 mm**。どちらも補正後座標・実移動量がなく、`skipped_below_threshold` と一致する。照合値111件との差異は0件。

補正後に挿入電流閾値を検知した15試行も、補正自体は完了しているので採用した。主集計には最終的に失敗したタスク044・081の計8試行も含む。タスク成否による選別は行っていない。

## 詳細統計

各試行で絶対値を取ってから平均・母標準偏差（ddof=0）を算出した。比較対象は左爪・右爪の各挿入部のノギス実測厚さ0.6 mm（ユーザー提示値）、すなわち**片爪**であり、2枚合計1.2 mmではない。

| 指標 | 指令量の絶対値 | 実TCP移動量の絶対値 |
|---|---:|---:|
| 有効数 / 主集計内欠測数 | 111 / 0 | 111 / 0 |
| 平均 [mm] | 1.722020002279324 | 1.721438864864865 |
| 最大 [mm] | 6.519207478364364 | 6.518981000000053 |
| 最小 [mm] | 0.143537215927914 | 0.143342000000018 |
| 中央値 [mm] | 1.509828700736567 | 1.509673999999961 |
| 母標準偏差 [mm] | 1.028839062838750 | 1.028709048219569 |
| 0.6 mmを厳密に超える数 | 95 | 95 |
| 割合（%） | 85.5855855856 | 85.5855855856 |
| 0.6 mmに等しい数 | 0 | 0 |
| 平均 / 片爪厚 | 2.870033337倍 | 2.869064775倍 |
| 最大 / 片爪厚 | 10.865345797倍 | 10.864968333倍 |

両指標の最大は **032/A1（初回）、対象書籍「よくわかる最新プラスチックの仕組みとはたらき」、タスク成功**。符号付きでは指令−6.519207478364364 mm、実移動−6.518981000000053 mm。前後Yは−542.339478 → −548.858459 mmだった。CSVは元値の精度を保持しており、表の表示丸め値を0.6 mm判定に使用していない。閾値から最も近い値でも指令0.009270830 mm、実移動0.009545 mm離れており、表示丸めによる境界の曖昧さはない。

両方が有効な111件の \(|\Delta s-\Delta Y_{TCP}|\) は、平均 **0.000581225161 mm**、最大 **0.001009832336 mm（029/A1）**。符号方向の不一致は0件。これは指令とSDK報告変位の一致度であり、爪先位置の誤差や画像の残留誤差ではない。

## 突合、重複排除、既存の |Y| 集計

`results.csv` の確定済み100タスク、100個の `trials/*/result.json` ジャーナル、`attempts.csv` の113主キー（実験番号・試行番号）の集合が一致することを確認した。各タスクの試行番号は1から連続し、最終試行だけではなく全試行を取得した。

各主キーを `original_capture_path`、コピー先 `capture_path`、113個の一意な `capture_request_id`、撮影時刻・ファイル名の実験番号/A番号で突合した。原本 `raw_captures` と `trials/.../<attempt>/` の補正JSON、画像計測JSON、tracking summary、attempt result、recognition captureの5種×113組=565組をSHA-256で比較し、各 `copy_manifest_<attempt>.json` とも一致した。これらは同じ試行のコピーであり、1件として数えた。[duplicate_sources.csv](duplicate_sources.csv) に対応を保存した。

別経路として、CSVのパス一覧を使わず同系列 `raw_captures/*/tracking/reprojection_y_correction.json` を全探索した。原本113件と主キー113件は一致し、独立に取り出した完了111件の前後Y差の集合も主集計と完全一致した。ジャーナルと原本の一致は重複保存の整合性検証であり、独立した計測機器による検証ではない。画像計測と回転変換からの指令再計算も113件すべて一致した。

`experiment_runtime.py:111～120` の既存 `metric_summary` は、`abs_actual_delta_y_mm` の非欠測値を集計する。`print_summary` の `|Y|` はロボットY座標そのものの絶対値でも指令量の絶対値でもなく、**実TCP補正移動量の絶対値**である。

| 既存summaryの経路 | 行数 | 実移動有効数 | 平均 [mm] | 最大 [mm] | 母標準偏差 [mm] |
|---|---:|---:|---:|---:|---:|
| `all_attempts` | 113 | 111 | 1.721438864864865 | 6.518981000000053 | 1.028709048219569 |
| `final_attempts` | 100 | 98 | 1.707143704081633 | 6.518981000000053 | 1.004552310246055 |

今回の実移動主集計は `all_attempts` と一致する。`final_attempts` は再試行前の13試行を取り除いた経路であり、今回の要件の分母ではない。その有効数98は成功98タスクと同じ数字だが、意味は「最終試行100件のうち実移動非欠測98件」であり、成功だけの集計ではない。既存関数自体は状態別採否をせず非欠測値を拾うが、今回のデータでは111件すべて補正完了であることを別途確認した。

旧90 mm、pilot、中止系列、バックアップから試行を取り出していない。隔離固定版の由来にバックアップパスが記録されていることと、バックアップ内の試行を集計対象にすることは別である。保存文字列に残る `pilot_v2: no additional post-correction RGB acquisition` は無効化理由のラベルであり、この正式系列の試行をpilotとして除外する根拠にはしていない。

## 解釈の限界と再現

正式条件と全試行の記録で、追加の補正後RGB撮影は `disabled_by_protocol`。本集計には補正後の残留画像誤差の計測がない。したがって「誤差が平均1.72 mm減少した」「爪先の物理的ずれが0.6 mm以下に収まった」などとは結論づけない。指令量、SDKのTCP移動量、爪先と書籍端の物理的なずれ、補正後の残留誤差は別量である。

成果物：

- [attempts_113.csv](attempts_113.csv)：全113試行、採否理由、状態、符号付き・絶対値、前後姿勢、撮影ID、時刻、タスク成否、出典パス・CSV行番号。
- [summary.csv](summary.csv)：指令量と実移動量の全要求統計、最大試行情報。
- [reproduce.py](reproduce.py)：標準ライブラリのみのオフライン数値再集計・整合性検証スクリプト。実験モジュールをimportしない。
- [validation.json](validation.json)、[pair_comparison.json](pair_comparison.json)：検証結果と符号付き差の比較。
- [source_evidence.txt](source_evidence.txt)、[source_hashes.csv](source_hashes.csv)：固定版コードの行番号付き根拠と全ハッシュ。
- [input_sha256.json](input_sha256.json)、[preservation_check.json](preservation_check.json)：入力ハッシュと不変性確認。

プロジェクトルートから再現するコマンド：

```bash
python -B analysis/retrieval_correction_amount_audit_20261218/reproduce.py
```

既存出力を上書きせず、新しい日時付き調査ディレクトリにCSVと検証JSONを生成する。出力先指定時も空ディレクトリ以外は拒否する。スクリプトは数値・突合結果を再生成し、本REPORTの文章編集やPDF抽出は実行しない。

保存結果・隔離環境・formal75内の24,526ファイルについて集計実行前後のサイズとmtimeを照合し一致した。実際に読んだ入力と固定ソース1,539ファイルはSHA-256も前後一致した。すべての画像バイナリをハッシュしたという意味ではない。実機・カメラ・ROS・認識サービスの接続/起動、実験エントリーポイントの実行、機器接続し得るモジュールのimport、既存コード・設定・結果・原稿の変更は行っていない。
