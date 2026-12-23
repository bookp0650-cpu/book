① 環境有効化（新しい端末では毎回）
```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
FORMAL_A_RUN=captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py
```

② 進捗・固定条件確認（実機接続なし）
```bash
python -B "$FORMAL_A_RUN" status
python -B "$FORMAL_A_RUN" check
```
44件、43成功、1失敗、51試行、7リトライ、Pendingなし、復元待ち044、次回045「英語論文のミス100」を確認する。違う場合は開始しない。

③ 044の復元確認（操作者が実際に確認した後のみ）
```bash
python -B "$FORMAL_A_RUN" resume
```
この1回目は、現在の「復元確認待ち044」を処理する。SDKによる実機の停止状態読取りを伴うため、今回のオフライン準備では実行していない。
実際の停止・退避・ハンド停止を確認し、求められたときに `STOP` と入力する。書籍・配架を実際に戻し、再配架プロンプトで Enter を入力する。確認できない状態でSTOPやEnterを入力しない。
`restoration saved only; run again to resume motion` と表示されて終了する。この処理は044を再試行せず、成否も変更しない。

④ 045から継続（③の完了後、操作者が実行）
```bash
python -B "$FORMAL_A_RUN" status
python -B "$FORMAL_A_RUN" check
python -B "$FORMAL_A_RUN" resume
```
復元待ちなし、次回045を確認する。最後のコマンドが実験workerと実機処理を開始する。同じ正式保存先を継続し、001へ戻らない。通常の開始Enter、Y/N、必要な失敗理由、再配架Enterを使用する。

⑤ 途中正常終了
成否確定後の「書籍を再配架してください / Enter：次の実験へ / q：保存して正常終了」で **q** を入力し、終了処理完了を待つ。qはシェルコマンドではない。qでは結果は確定したまま、最後の実験の復元確認は未確認として残る。Ctrl+Cはqと同じ扱いではない。

⑥ 翌日以降
①を実行後：
```bash
python -B "$FORMAL_A_RUN" status
python -B "$FORMAL_A_RUN" check
python -B "$FORMAL_A_RUN" resume
```
復元待ちがあれば③と同様に実確認・STOP・再配架Enterで確認のみ保存し、一度終了する。その後、再び次を実行する：
```bash
python -B "$FORMAL_A_RUN" resume
```
Pendingがある場合は既存のPending確認手順が優先される。状態の直接編集、未確認の成否入力、過去実験の任意再実施は行わない。
