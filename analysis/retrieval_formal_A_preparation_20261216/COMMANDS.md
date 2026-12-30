① 仮想環境の有効化（新しい端末では毎回実行）

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
source .pro_hand_book_fixed/bin/activate
FORMAL_A_ENTRY=captures/thesis/manip_100test/script/formal75/retrieval_100test.py
FORMAL_A_ROOT=captures/thesis/manip_100test_75mm_formal_A_20261216
```

② 実験進捗確認（保存記録だけを読む）

```bash
python -B "$FORMAL_A_ENTRY" --status --results-root "$FORMAL_A_ROOT"
```

③ 正式100回実験開始（操作者が実機状態を確認後に実行）

```bash
python -B "$FORMAL_A_ENTRY" --results-root "$FORMAL_A_ROOT"
```

このコマンドは実機接続・初期化・動作を伴う。今回は実行していない。開始時Enter、成否Y/N、失敗理由、再配架後Enterという既存入力を維持。旧実験の復元待ち記録は別管理であり、消去・完了扱いにしていない。新しい保存先の準備だけでは実機の停止・退避・配架の確認にならない。

④ 途中正常終了

成否判定が確定した後の再配架プロンプト「Enter：次の実験へ / q：保存して正常終了」で入力する。

```text
q
```

シェルコマンドではない。終了処理完了表示まで待つ。qでは最後の実験の復元未確認を残し、次番号を予約しない。Ctrl+Cはこの正常終了操作と異なる。

⑤ 中断後の再開

翌日は①の後、次を実行する。

```bash
python -B "$FORMAL_A_ENTRY" --status --results-root "$FORMAL_A_ROOT"
python -B "$FORMAL_A_ENTRY" --results-root "$FORMAL_A_ROOT"
```

復元確認待ちがあれば、既存の停止確認と操作者による`STOP`・再配架確認を行い、その回は確認だけで終了する。表示に従い、実際に確認できた場合だけ回答する。その後、同じ開始コマンドを再実行する。

```bash
python -B "$FORMAL_A_ENTRY" --results-root "$FORMAL_A_ROOT"
```

Pendingがある場合は既存の停止確認・保存済み試行レビューが優先され、その回はレビューだけで終了する。成否を推測せず、証拠不足ならPendingを維持する。確定済み実験は再実施されず、未完了の次番号から継続する。初期化・再prepare・refreezeは不要。

⑥ 実験結果の確認（worker終了後、保存記録だけを読む）

```bash
python -B "$FORMAL_A_ENTRY" --status --results-root "$FORMAL_A_ROOT"
python -B captures/thesis/manip_100test/script/formal75/inspect_saved_run.py --results-root "$FORMAL_A_ROOT"
```

各試行のA案補正量・目標/到達位置などは次の読取りコマンドで確認できる。

```bash
python -B - <<'PY'
import json
from pathlib import Path
root = Path('captures/thesis/manip_100test_75mm_formal_A_20261216')
for p in sorted((root / 'raw_captures').glob('*/gripper_opening.json')):
    r = json.loads(p.read_text())
    b = r.get('backlash', {})
    print(p.parent.name, 'policy=', b.get('policy'), 'theta=', b.get('theta_deg'),
          'requested_mm=', r.get('requested_width_mm'),
          'backlash_counts=', b.get('effective_backlash_counts'),
          'goal=', r.get('target_position'), 'arrived=', r.get('final_position'),
          'status=', r.get('status'))
PY
```

結果は`results.csv`、試行は`attempts.csv`、集計は`summary.json`、画像/詳細は`trials/`・`raw_captures/`、電流・OCR・終了記録は`logs/`。未開始時に結果CSV・画像・終了ログが未作成なのは正常。
