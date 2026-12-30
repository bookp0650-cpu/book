① 環境の有効化（新しい端末では毎回）

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
FORMAL_A_ISOLATED=captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452_runtime/launch.py
```

② 進捗と固定条件の確認（実機接続なし）

```bash
python -B "$FORMAL_A_ISOLATED" status
python -B "$FORMAL_A_ISOLATED" check
```

③ 実験039から再開（操作者が実機状態・必要な録画を確認後に実行）

```bash
python -B "$FORMAL_A_ISOLATED" resume
```

既存のretrieval_100test.pyを、元の保存先を指定して起動する。開始Enter、Y/N、必要時の失敗理由、再配架Enterなど既存の入力を維持。今回このresumeコマンドは実行していない。039はハードコードではなく、既存管理機能が保存記録から選択する。

④ 途中正常終了

成否確定後の再配架プロンプトで `q` を入力し、終了処理完了を待つ。シェルに入力するコマンドではない。Ctrl+Cは通常の途中終了操作とは異なる。

⑤ 翌日以降の再開

①を実行後、次を実行する。毎回同じラッパー・同じ保存先を使用する。

```bash
python -B "$FORMAL_A_ISOLATED" status
python -B "$FORMAL_A_ISOLATED" check
python -B "$FORMAL_A_ISOLATED" resume
```

復元確認待ちやPendingがあれば既存の確認手順を行う。実際に確認できた場合だけ回答する。確認だけで終了した場合は、同じresumeコマンドを再実行する。既存の確定済み実験は再実施しない。再prepare・再固定は不要。

直接retrieval_100test.pyを起動するとホスト側の最新入庫ファイルが見えるため、従来どおりSHA不一致で停止する。以後この実験には本ラッパーを使用する。起動前検査に新たな不一致が出た場合は停止し、manifest編集や共有ファイル復元で回避しない。
