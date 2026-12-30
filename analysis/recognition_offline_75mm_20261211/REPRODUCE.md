# 再現実行

既存結果に上書きせず、新しいanalysis直下ディレクトリで再実行する。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_75mm_20261211/reproduce.py --output-root analysis/recognition_offline_75mm_REPRO_NEW
```

GPUを使用できるホストで実行する。既存GPU計算プロセス・実機実験・ROS処理・専用18765ポートの使用を検出した場合は中止する。元入力・モデル・共通認識ソースのハッシュ変化も中止する。実機の起動や既存プロセス終了は行わない。

実行順はprepare.py→environment.py→専用SAM3起動・ready確認→evaluate.py --phase pilot→evaluate.py --phase full→analyze.py→precision_controls.py→finalize.py→validate_artifacts.py。SAM3は`detection/pro_handbook/sam3_runtime/.venv/bin/python`、認識親プロセスは`.pro_hand_book_fixed/bin/python`。OCRは共通認識処理がシーンごとに既存のPaddle環境で起動・終了する。

本評価で実行した主要コマンド：

```bash
python3 -B analysis/recognition_offline_75mm_20261211/prepare.py
python3 -B analysis/recognition_offline_75mm_20261211/environment.py
env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 detection/pro_handbook/sam3_runtime/.venv/bin/python -B -u analysis/recognition_offline_75mm_20261211/start_isolated_service.py
.pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_75mm_20261211/evaluate.py --phase pilot
.pro_hand_book_fixed/bin/python -B -u analysis/recognition_offline_75mm_20261211/evaluate.py --phase full
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_75mm_20261211/analyze.py
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_75mm_20261211/precision_controls.py
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_75mm_20261211/finalize.py
.pro_hand_book_fixed/bin/python -B analysis/recognition_offline_75mm_20261211/validate_artifacts.py
```

上の個別コマンドは実施記録であり、既存成果物へ再実行しない。再現には冒頭のreproduce.pyと新規出力先を使う。
