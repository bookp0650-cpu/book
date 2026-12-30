# 再現手順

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
