① 環境の有効化（新しい端末では毎回）
```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
FORMAL_A_RUN=captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515_runtime/launch.py
```

② 進捗確認（実機接続なし）
```bash
python -B "$FORMAL_A_RUN" status
```

③ 固定条件確認（実機接続・モデル初期化なし。ディスクSHA照合）
```bash
python -B "$FORMAL_A_RUN" check
```

④ 正式100回実験開始（操作者が実機状態を確認後に実行）
```bash
python -B "$FORMAL_A_RUN" resume
```
初回は保存記録から001「簡単実践ロボットシミュレーション」が選ばれる。001をハードコードして毎回やり直すランチャーではない。

旧系列039は失敗確定済みで、復元確認フラグはfalseのまま保全している。新系列の保存状態が0件であることは物理的な復元の証拠ではない。開始前に実際の停止・退避・ハンド停止・再配架を操作者が確認する。今回の準備では実機接続や退避、非常停止解除、確認フラグ変更を行っていない。旧系列を起動して040を実施しない。

⑤ 途中正常終了
成否確定後の再配架プロンプトで `q` を入力し、終了完了を待つ。これはシェルコマンドではない。開始Enter、Y/N、失敗理由、再配架Enterの従来フローを維持。Ctrl+Cは正常終了qとは異なる。

⑥ 翌日以降の再開
①で環境を有効化した後、以下を実行する。
```bash
python -B "$FORMAL_A_RUN" status
python -B "$FORMAL_A_RUN" check
python -B "$FORMAL_A_RUN" resume
```
Pendingまたは復元確認待ちがあれば既存の確認手順に従い、実際に確認できた内容だけ回答する。確認のみで終了した場合は同じresumeコマンドを再実行する。再prepare、manifest編集、初期化は不要。

重要: この新系列は旧固定条件と同一の校正B=-8.7664を使用する。現在の共通YAML B=-10.2664は変更せず、新規隔離環境だけに保存版YAMLをmountしている。共通入庫ソースも現行版を維持する。正式実験は専用ランチャーから起動すること。直接retrieval_100test.pyを起動すると現在の共通ソース/YAMLとの差異により条件検査が失敗する。
