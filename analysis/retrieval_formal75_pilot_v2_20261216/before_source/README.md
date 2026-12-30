# 正式75 mm出庫・事前確認の共通専用コード

親script、共通制御、旧12/11固定条件は変更しない。専用入口はこのディレクトリの `retrieval_100test.py`。

- 把持：速度停止検知→位置取得→ROC方式の同期トルクOFF。3秒保持タイマーなし。
- OCR：12/11のbook処理条件を維持。自身のworkerの終了を確認できないまま次を起動しない。
- 補正後RGB：到達・停止確認後、挿入前の新規取得。失敗は挿入を停止しPendingへ。
- 再配架のq：結果を保存し、再配架未確認のまま正常終了へ進む。
- cleanup：全ステップを試み、失敗をlogs/shutdownへ記録。失敗時は非ゼロ終了。q/完了の表示はOCR終了確認後。
- モデル／辞書：12/11に保存された30資材のSHAを準備・起動前に照合。
- ログ：指定results-root内。共有ODS/J1集計へ追記しない。

新規正式保存先：`captures/thesis/manip_100test_75mm_formal_20261215/`
事前確認保存先：`captures/thesis/manip_100test_75mm_pilot_20261215/`

双方を既存の `--prepare --results-root ...` で新規固定する。認識・動作・計画は同じで、結果・番号・排他ロックは各rootで独立する。pilotは1～3件終了後の再配架入力でqにより終了する。正式rootは未実施001のまま残る。両方を同時起動しない。

旧12/11保存先のmanifestは更新しない。複雑な再固定機構や検査回避は不要。
運用コマンド・準備検証報告：`analysis/retrieval_formal75_prepare_20261215/REPORT.md`。

起動コマンドはハードウェア初期化を伴い、最初のEnter以前にも移動する。今回の準備作業では実行しない。
q後の再開では既存のSTOP・再配架確認だけを行って一度終了する。もう一度同じ入口・同じrootで実行すると次番号へ進む。`--resume`引数はない。

保存記録のみの確認：

```sh
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root captures/thesis/manip_100test_75mm_pilot_20261215
```

ハードウェア非接続テスト：

```sh
PYTHONDONTWRITEBYTECODE=1 .pro_hand_book_fixed/bin/python -B analysis/retrieval_formal75_prepare_20261215/run_offline_tests.py
```
