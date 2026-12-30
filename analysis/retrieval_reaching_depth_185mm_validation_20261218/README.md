# Reaching-depth audit reproduction

保存記録を読むだけの解析。既存コード・設定・固定manifest・実験結果・論文を変更しない。実験モジュールをimportしない。launch.py、worker、カメラ、ロボット、ROS、認識サービスを起動しない。

依存: Python 3、NumPy、SciPy、OpenCV、Matplotlib（インストールや環境変更は行っていない）。実行環境のversionはsummary.json:environment。MatplotlibはAggで、この成果物内のmplconfigにのみcacheを書く。

プロジェクトrootから:

```bash
python analysis/retrieval_reaching_depth_185mm_validation_20261218/reproduce.py --pilot
python analysis/retrieval_reaching_depth_185mm_validation_20261218/reproduce.py
python analysis/retrieval_reaching_depth_185mm_validation_20261218/collect_evidence.py
python analysis/retrieval_reaching_depth_185mm_validation_20261218/build_documents.py
python analysis/retrieval_reaching_depth_185mm_validation_20261218/verify_results.py
```

pilotは最初5試行のみの入出力確認で、正式集計に混入しない。全実行では183固定ソースのSHAを照合し、100 task/113 attemptと一意性・確定状態を検証。trials側capture_pathのみ読む。解析の再実行はこの分析用ディレクトリ内の派生成果物だけを更新する。新たな監査版を作る場合は日時付きの新規analysisディレクトリに4本のスクリプトをコピーして実行し、既存成果物を残す。

主要ファイル:

- REPORT.md: 依頼①～⑩、全統計、感度分析、限界と由来。
- reaching_offset_analysis.md / tcp_camera_geometry.md: 静的経路、変換式、物理爪先との区別。
- paper_revision_suggestions.md: 掲載文案・実験者に確認する事項。
- depth_estimation_all_113.csv: 113試行、pose/point/planeの配列はJSON表記、単位は列名に記載。
- depth_statistics.csv: 幾何量A～Eと補足量、3群、ddof=0、percentile線形。空欄は該当しない量または欠測。
- correction_sensitivity.csv: 113×6比較条件。比較条件A～Eは幾何量A～Eとは別。Cは幾何量B、参考条件は幾何量A。
- correction_sensitivity_summary.csv: 3群×6条件、閾値は丸め前に厳密に>で比較。
- independent_depth_regions.csv: 113×5領域。candidateは品質不合格値を含む監査用、representative_depth_mmは全て空欄。
- depth_correlations.csv / depth_strata.csv: 記述的関連のみ、独立・因果の推論をしない。
- figures/: 白背景英語、単位付きPNG/PDF各8枚。主に全113件を表示。
- source_hashes.csv / input_integrity.csv / verification.json / output_sha256.csv: 来歴・非変更・数値照合。
- evidence/: 行番号付き原文抜粋、Git/rgのargvとstdout/stderr、証拠ファイルハッシュ。

独立検証のverify_results.pyは、手書きRzRyRxでTCP姿勢を組み、base座標でray–plane交点を解く別表現を使ってA～Eを照合する。hardware-freeの数値チェックであり物理校正の正しさは保証しない。
