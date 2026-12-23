# 正式75 mm出庫専用コード

2026-12-15の専用実装。親の `script/`、共通制御、既存の固定条件は変更しない。
このディレクトリの `retrieval_100test.py` が専用入口。旧入口は従来動作のまま。

- 把持：速度停止検知→位置取得→同期トルクOFF。3秒保持タイマーなし。
- OCR：12月11日のbook処理条件を維持し、専用クライアントが自身のworkerを管理。
- 補正後RGB：補正完了・停止確認後、挿入前に取得。失敗は挿入を停止しPendingへ。
- 再配架確認の `q`：結果保存後に正常終了。再配架確認済みにはしない。
- ログ：指定results-root内。共有ODS/J1集計へ追記しない。

現在の正式保存先は旧条件で固定済みのため、新コードによる起動は条件検査で拒否する。
**今回の作業では再固定・実機初期化・実験開始を行っていない。**
`--refreeze` は従来の管理コード変更専用であり、今回の差分を通す目的で使用しない。

準備・検証結果と今後の再固定手順：
`analysis/retrieval_formal75_implementation_20261215/REPORT.md`

再固定後に用いる入口（このコマンドは実機を初期化し、Enter以前に移動する）：

```sh
.pro_hand_book_fixed/bin/python -B captures/thesis/manip_100test/script/formal75/retrieval_100test.py --results-root captures/thesis/manip_100test_75mm_20261211
```

q終了後の次回は、同じ入口で既存のSTOP・再配架確認を行う。この復元確認だけで一度終了する。
再度同じ入口を実行すると次の未確定番号（020後なら021）から開始する。

ハードウェア非接続テスト：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B analysis/retrieval_formal75_implementation_20261215/run_offline_tests.py
```
