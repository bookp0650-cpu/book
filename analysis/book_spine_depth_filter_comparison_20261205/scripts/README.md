# Offline comparison scripts

既存の統合/ロボット/カメラ制御モジュールをimportしない。カメラの列挙、pipeline開始、アクチュエータ通信のコードはない。`replay_sdk.py`だけはpyrealsense2の仮想software_deviceを使用する。

実施順序:

1. `prepare_masks.py`: 保存RGBを既存SAM3 HTTPサービスへ1回送信。新しいマスクを保存。本調査では既に完了しており、再現時は推論を再実行せず `captures/container_masks/` の固定結果をコピーする。
2. `prepare_inputs.py`: 原本のパス/ハッシュ/metadataを記録。数値だけの関数をASTで `geometry_pure_snapshot.py` に抽出。既存モジュールのimportなし。
3. `replay_sdk.py`: 保存align後Depthをsoftware_deviceへ渡してA/B/A_cleanを保存。Aは元保存結果と完全一致をassertする。
4. `compare.py`: C/D/E/F、全条件の共通幾何・統計・比較図を生成。
5. `validate_and_stability.py`: 制約テスト、過去結果との照合、時間変動、入力/ソース保全確認。
6. `summarize.py`: 由来情報の注記、時間標準偏差、集計図、代表点群。
7. `build_report.py`: 集計CSVからREPORT.md生成。
8. `final_check.py`: 出力形状・行数・値・参照リンク・原本の最終確認。

Python: プロジェクトの `.pro_hand_book_fixed/bin/python`。実行時は `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。SDK仮想デバイスでもudev初期化が必要なため、サンドボックス内では動作しない環境がある。本調査は許可されたホスト実行で保存配列のみを処理した。

再現はこのディレクトリに上書きせず、repo/analysis配下の**新しい兄弟ディレクトリ**を用いる。scriptsをそこへコピーし、figures/captures/evidenceを作成し、固定container_masksもコピーしてから上記2〜8を順次実行する。ROOTは各スクリプトの位置から決まり、入力原本は読み取り専用として扱う。prepare_masks/replay_sdk/compareは既存出力ディレクトリがあれば停止する。既存結果を削除して再実行しない。

## Numerical contract

- Z16はraw count、scale[m/count]は保存metadata。計算の距離ゲートは0.1–2.0 m、表示は0.1–1.0 m TURBO。
- `geometry_comparison`のtargetはcamera座標mm、centroidはm、pc1/normalは単位ベクトル、rollはdeg。
- depth percentile列の単位はmm。ratio列は0–1、百分率ではない。
- `book_XX.npz`はbbox_yxyxのcrop（終端exclusive）、各条件Depth、各条件_originを含む。原画像サイズとマスクはinput.npzにある。
- origin: 0=無効/外側、1=正常な入力由来（平滑化後を含む）、2=入力で無効だった位置への正常な新規補完、3=出力異常。historical controlの1は実測ではなく保存入力由来。
- input_measured、valid_measured_origin、filledは真のalign後入力があるときのみ意味を持つ。通常出庫controlは元の補完割合が不明なので空欄。input_valid/valid_input_origin/newly_filledは追加操作の記述。
- filter_msはSDKで画像全体、C/D/Eで1マスク分。共通異常値検査とI/O・起動・推論は含まない。geometry_msは中央値選別から数値幾何まで。
- `geometry_ok`は計算成立のみ。`spatial_quality_pass`と時間条件は別。2時点の品質デモは本番の連続品質判定ではない。
- normal_retrievalという前回フォルダ名でも、主比較のsceneはコンテナ。書架controlはkind=already_filtered_control。
