# 操作コマンド

## 環境と保存先（新しい端末では毎回実行）

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
RESTART_ENTRY=captures/thesis/manip_100test/script/formal75/retrieval_100test.py
RESTART_ROOT=captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452
```

## 進捗確認（実機接続なし）

```bash
python -B "$RESTART_ENTRY" --status --results-root "$RESTART_ROOT"
```

## 開始（操作者が実行。実機接続・初期化・動作を伴う）

必要な録画を開始し、実機の停止・退避・配架状態を確認してから実行する。今回の準備では物理的な復元は確認していない。旧001のPendingは旧保存先に保全し、新しい実験の成否集計に含めない。

```bash
python -B "$RESTART_ENTRY" --results-root "$RESTART_ROOT"
```

## 途中正常終了

成否確定後の再配架プロンプト `Enter：次の実験へ / q：保存して正常終了` に `q` を入力し、終了処理完了まで待つ。シェルコマンドではない。Ctrl+Cは正常終了操作とは異なる。

## 再開

新しい端末では先頭の環境設定を実行してから、同じ保存先を指定する。

```bash
python -B "$RESTART_ENTRY" --status --results-root "$RESTART_ROOT"
python -B "$RESTART_ENTRY" --results-root "$RESTART_ROOT"
```

復元確認待ち・Pendingがあれば既存の停止確認とレビューに従う。実際に確認できた場合だけ回答し、記録を推測で確定しない。確認だけで終了した場合は同じ開始コマンドをもう一度実行する。初期化や再prepareは不要。
