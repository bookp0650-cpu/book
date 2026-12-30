# 解析スクリプト

既存プロジェクトモジュールはimportしない。camera_inventory.py / capture_depth.py / exact_warmup_capture.py はRealSenseだけにアクセスする。Viewer起動中や他のカメラ使用プロセスと同時実行しない。

- camera_inventory.py: 読取りのみの機種・option・profile記録。出力はexclusive create。
- capture_depth.py: --condition に未使用の相対ディレクトリを指定。初回B/C/D以降は非同期保存。--bagは記録の再生。--optionはカメラ設定だけでfinally復元する。物理実験の再実行は依頼範囲内でのみ行う。
- exact_warmup_capture.py: 本番と同じ10枚破棄。既存出力がある場合は停止し、上書きしない。
- replay_filter_ablation.py: 保存配列からSDK software_deviceのみ構成。通常列が実機結果と一致したことを検証。デバイスノードを直接開かない。
- analyze_depth.py / validate_artifacts.py / plot_exact_reproduction.py / build_report.py: 保存データのみ解析。今回生成した解析CSV・図・レポートを再生成する。元capturesは読取りのみ（今回新規生成したcapturesの診断用追加ファイルは除く）。
- viewer_ui.py: X11経由のViewer画面操作補助。撮影時に実画面を確認して座標指定した。一般的な自動GUI操作プログラムではなく、画面配置が違う場合に再利用しない。

取得例（条件名は新規名にする）:

```bash
python scripts/capture_depth.py --condition parameter_sweep/NEW_NAME --mode production --fps 6
```

解析用ROOTはスクリプト位置から固定される。既存実験・設定・ロボット制御コードへの書込み処理はない。保存フレームの実時刻・露光・frame numberはmetadata.jsonを参照。未加工Depthと処理後Depth、診断ROIと認識マスクを混同しない。
