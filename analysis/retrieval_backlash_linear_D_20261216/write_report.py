from pathlib import Path
import csv,json,re
OUT=Path(__file__).resolve().parent
pres=json.loads((OUT/'preservation_after_summary.json').read_text())
assert not pres['changed'] and not pres['missing'] and not pres['added'],pres
log=(OUT/'tests_final.log').read_text()
assert re.search(r'Ran 221 tests',log) and '\nOK\n' in log
rows=list(csv.DictReader((OUT/'formal_011_015_validation.csv').open(encoding='utf-8-sig')))
table='\n'.join(f"| {r['trial_id']}-A{r['attempt']} | {float(r['theta_deg']):+.6f} | {r['A_goal']} | {r['D_goal']} | {r['D_effective_counts']} | 一致 |" for r in rows)
text='''# D案（−10～−15°線形補間）実装・オフライン検証報告

2026-12-16。対象: `captures/thesis/manip_100test/script/formal75/`。

**実装とオフライン検証は完了。既存202件＋追加19件＝221件のモックテストが全件成功。保存26試行はA/Dとも解析結果と全件一致。実機での開口精度・接触・成功率の改善は未検証。新規pilot・正式保存先の作成、条件の再固定、機器接続、サービス操作は実施していない。**

## 1. 変更ファイルと理由

変更は専用ディレクトリ内の9ファイル。共通コードには変更なし。

| ファイル | 内容 |
|---|---|
| experiment_backlash.py（新規） | D/Aの定数、純粋な補間計算、角度・姿勢・棚方向・取付プロファイルの整合検査 |
| experiment_hand.py | 既存設定から名目BLを取得し、検証済み実効countsを専用open_verifiedへ渡す。gravityは厳密にbool Falseのみ |
| experiment_opening.py | 従来増分から除去量を1回減算し、その後に既存clamp。追加ログ・端末表示 |
| retrieval_100test_worker.py | 毎認識後の角度検査と、毎開口前の実姿勢・当該リーチング証跡の受渡し |
| experiment_conditions.py | 今後の条件収集に補正方式・定数・姿勢/機構プロファイルを含める。既存の固定検査は維持 |
| test_backlash.py（新規） | 19件の追加テスト |
| test_opening.py | 既存統合モックに実際の角度・姿勢コンテキストを渡す |
| test_retrieval_100test.py | モック姿勢を保存データの基準RPYへ合わせ、実装どおり相対roll加算と診断記録を模擬。再認識ごとに角度を指定可能にする |
| README.md | 設定、ログ、適用範囲、旧manifestでの起動拒否、未検証事項を説明 |

差分全体: [source_changes.diff](source_changes.diff)。変更前専用ソース: `source_before/`。
各ファイルの変更前後SHA-256: [changed_sources.json](changed_sources.json)。元から存在する作業ツリーの変更は復元・整理していない。

## 2. 変更前後の処理フロー

変更前: 再撮影・認識 → リーチング → 現在位置取得 → 名目BLを全量含む相対目標をclamp → 1回送信 → 位置/速度による開口完了確認 → トラッキング終了 → Y補正 → 既存1秒待機 → 挿入・電流監視 → 把持・同期トルクOFF → 出庫。

変更後: 再撮影・認識 → **PCA軸とリーチング角の整合検査** → リーチング → **開口直前の実TCP姿勢と基準/相対指令を照合 → D/Aの実効BLを確定** → 現在位置取得 → **従来増分から名目BL−実効BLを減算** → 既存clamp → **同一の補正後目標を1回送信し完了確認** → 以降は変更前と同じ。

角度不正はリーチング前の既存haltへ進む。姿勢・補正設定の不整合は開口のトルクON/位置指令前に失敗を記録し、workerの既存haltへ進む。通信・開口未完了等の停止経路も維持。開口失敗を自動リトライ理由へ追加していない。

## 3. 実装箇所・設定

`experiment_backlash.py`:

```python
BACKLASH_POLICY = 'linear_D'
BACKLASH_START_ANGLE_DEG = -10.0
BACKLASH_END_ANGLE_DEG = -15.0
```

`schedule()`がcountsを算出、`evaluate()`が角度/姿勢を検査する。`prepare()`は不正コンテキストをエラーとして返し、`open_verified()`がログ保存後、機器指令前に拒否する。共通ハンドモジュールのGRIPPER_BLを変更せず、既存設定の値を読み取って使用する。ハードウェアモジュールのmonkey patch、gravityへの小数値/countsの流用はない。

## 4. 角度の取得元・符号・適用範囲

- 入力は**リーチングで実際に使用する相対角** `recognized_book_roll_deg`。`theta_deg=-recognized_book_roll_deg`。左負、右正。
- `raw_PCA_roll`自体や絶対TCP rollの符号では切り替えない。保存ソースのPCA軸向き固定・既存の±90°分岐と、既存解析の画像180°表示に関する確認を参照した。画像/認識処理は変更していない。
- `axis_theta=(raw_pca_roll_deg % 180)-90`とthetaを照合する。PCAの180°反転を軸として処理しつつ、既存リーチング分岐が0へ落とす未対応の向きでは不一致として停止する。認識アルゴリズムを新しい分岐へ変更していない。
- 認識角はdegree、SDK姿勢は`[mm,mm,mm,rad,rad,rad]`。有限数・範囲を検査。欠損/NaN/inf/文字列/bool、混同によるPCA不整合は拒否。数値だけから全ての単位間違いを識別できるとは主張しない。
- 対象は右棚、左爪可動・右爪固定。プロファイルは`formal75_right_shelf_capture_20261216`。保存26試行の基準RPY `[-3.121040,0.001007,3.140004] rad`（基準roll約−178.82242°）を使用。
- リーチング診断の開始姿勢、指令姿勢、棚方向、SDK戻り値と、workerが開口直前に取得した実姿勢を照合する。指令rollが「開始roll＋認識相対roll」であること、pitch/yawが変わっていないことも検査する。±180°の折返しはwrapして比較。
- 実姿勢と指令・基準姿勢の許容差は、既存`retry_capture.ORIENTATION_TOLERANCE_DEG=1.0`をそのまま参照。**既存停止閾値は緩和していない**。この追加検査の1°は物理的バックラッシモデルの検証精度を意味しない。
- `HAND_MOUNTING`は設定上の宣言であり爪取付を自動検出しない。`MECHANISM_STATE='packing_added_reported_transition_and_dimensions_unverified'`は詰め物追加の申告と、追加時期・寸法未確認を明示する。過去データを機構同一と断定しない。

## 5. 補正・目標位置の計算

```text
k = clip((theta_deg - end) / (start - end), 0, 1)
effective = round(GRIPPER_BL * k)           # Python round、整数counts
removed = GRIPPER_BL - effective
calibrated = (requested_width - B) / A
baseline_d_step = int(G * asin((calibrated + 20)/80 - theta_zero) * R + GRIPPER_BL)
d_step = baseline_d_step - removed
goal = clip(initial_position + d_step, GRIPPER_CLOSE, GRIPPER_FULL_OPEN)
```

補正箇所は専用`open_verified`の増分計算1か所。旧式のint丸め位置と要求幅、A/B、機構式、現在位置基準を保持する。clamp済み旧目標から減算する実装にはしていない。

| theta ° | +20 | +10 | 0 | −5 | −10 | −11 | −12 | −13 | −14 | −15 | −20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 名目BL=800時の実効counts |800|800|800|800|800|640|480|320|160|0|0|

補間域の感度は160 counts/deg（名目BL=800時）。±1°で最大160、±2°で最大320 counts変化しうる。整数丸めにより1 count刻みとなる。[angle_sensitivity.csv](angle_sensitivity.csv)に境界・小数角を保存。

送信、到達誤差、正常移動範囲、距離依存タイムアウト、ログは同じ`goal`を使用。開口中の再計算・再送信なし。名目全量は旧gravity=False、0は旧gravity=Trueの目標計算と一致することを、共通関数のASTをモック上で実行してclamp込みで検証した。

## 6. 初回・自動再試行・安全監視

認識角度とリーチング証跡は毎試行の局所値を渡す。モックで初回−11° → 電流超過 → −12° → 空把持 → −13° → 補正上限超過 → −14°の4試行を通し、実効BLが640/480/320/160に更新され、各試行1回だけ指令された。撮影姿勢復帰・再撮影・再認識の既存経路を使用した。

位置誤差**150 counts未満**、速度絶対値**20未満**、**3連続**、既存の動作開始確認、距離依存期限、通信/監視異常、失敗時のトルクOFFと非常停止を維持。送信から待機・失敗処理・finallyまでのコードは変更前と文字列一致。

[unchanged_control_checks.json](unchanged_control_checks.json)で把持関数、アーム/電流監視、位置補正、再試行復帰、管理/Pending/評価/訂正処理の不変を検査。75 mm、2.8 A、空把持3200～3800、最大4試行、補正上限/下限、挿入前1秒待機、同期OFF、追加RGB撮影無効、OCR/SAM3、通常入力回数、q終了は維持。

## 7. 保存26試行との照合

[offline_26_attempts.csv](offline_26_attempts.csv) / [offline_validation.json](offline_validation.json)

正式18、pilot_v2 1、pilot_v2_restart 7の計26試行。バックアップを重複計上せず、元の試行に保存された幅・初期位置・設定を使用。

- A: 保存された実送信目標と26/26一致。
- D: 既存`policy_all_attempts.csv`のD案目標と26/26一致。
- A/D計52ケースで専用`open_verified`を模擬モータ上で実行し、単一送信と同じ目標に対する完了確認を検証。
- 過去ログに独立した「開口直前実TCP姿勢」の記録はないため、姿勢照合には保存済み`actual_tcp_pose_after_motion`を使用した。新規実装の開口直前測定と完全に同じ時点の記録とは断定しない。
- 模擬モータの位置・速度はテスト用生成値であり、D案で物理的に到達/出庫した証拠ではない。

新しいログ形式の例: [MOCK_opening_formal015_A1_D.json](MOCK_opening_formal015_A1_D.json)（実機結果ではない）。

## 8. 正式011～015の目標比較

| 試行 | theta ° | 現行A counts | D counts | D実効BL counts | 既存解析との照合 |
|---|---:|---:|---:|---:|---|
__TABLE__

[formal_011_015_validation.csv](formal_011_015_validation.csv)。変更後の成功率は算出・推定していない。

## 9. テスト・追加ログ・再現方法

変更前202件合格。変更後221件（既存202＋追加19）全件合格。ログ: [tests_before.log](tests_before.log)、[tests_final.log](tests_final.log)。専用Python 39ファイルの構文検査も合格。

境界、右/直立互換、単調性、丸め、設定BL変更、±1/±2°、不正角/設定/姿勢、clamp、二重補正拒否、単一送信、0 countsとgravity=Trueの一致、指令直後の速度0、未到達停止、通信/監視/期限異常、4試行と再認識、ログ保存、既存管理/終了/安全テストを含む。

既存テストの判定条件は緩和していない。統合モックの仮のRPY=0を実験基準姿勢へ変更し、相対角加算とリーチング証跡を実装に合わせた。既存202件すべてを再実行した。

新しい`gripper_opening.json`は既存キーを保持し、以下を追加する。

- `backlash`: policy/version、raw PCA、recognized roll、theta、直前実TCP、基準/指令姿勢と差、開始/終了角、k、nominal/effective/removed counts、棚/取付/機構状態、検査エラー。
- `baseline_delta_counts`、`baseline_target_before_clamp`、`baseline_target_position`、`target_before_clamp`、`target_after_clamp`、`corrected_target_position`、`target_clamped`。
- 要求/校正幅、開口前/送信/完了位置、速度、時刻、所要時間、全時系列、完了/異常理由は従来キーを維持。`gravity=False`は互換用フラグであり、実効補正は`backlash`に記録。

端末には方式・theta・k・3種類のcounts・要求/校正幅・旧/新目標を表示。通常の入力追加なし。幅はアルゴリズムの入力/換算値であり実測爪間隔ではない。

```bash
cd /home/book/pro_book_SAM3/pro_hand_book_python
source .pro_hand_book_fixed/bin/activate
python -B -m unittest discover -s captures/thesis/manip_100test/script/formal75 -p 'test_*.py'
python -B analysis/retrieval_backlash_linear_D_20261216/offline_validation.py
python -B analysis/retrieval_backlash_linear_D_20261216/verify_conditions.py
python -B analysis/retrieval_backlash_linear_D_20261216/source_audit.py
```

いずれも機器/モデルの初期化なし。検証スクリプトの出力先は本analysisディレクトリか一時ディレクトリ。

## 10. 共通コード・既存データ・固定条件の保全

保全対象: `captures/thesis/`全体（今回編集対象formal75を除く）、既存`analysis/`全体（本新規成果物ディレクトリを除く）、Git管理下のプログラム/設定、およびHand/xArm配下の未追跡プログラム/設定も含む。

**__FILES__ファイル、__BYTES__ bytesについて変更前後SHA-256/サイズが一致。変更0、欠落0、追加0。** 旧90 mm、旧75 mm、pilot、中止正式、バックアップ、既存解析、固定manifest/実験計画を含む。[preservation_before_summary.json](preservation_before_summary.json) / [preservation_after_summary.json](preservation_after_summary.json)。全明細は`preservation_before.json`、`preservation_after.json`。

現在の条件をディスク読取りのみで収集し、正式20261216とpilot_v2_restartの保存条件に照合。変更は**source_sha256とformal75_privateのみ**。モデル30ファイルのSHA、SAM3、OCR、master、計画、評価規則、動作/認識条件の他項目は保存条件と一致。[conditions_and_syntax.json](conditions_and_syntax.json) / [current_conditions_readonly.json](current_conditions_readonly.json)。後者は分析用スナップショットで、実験条件の新規固定ではない。

両既存保存先で`validate_prepared()`が`Frozen experiment conditions/source/model changed`を出し、起動拒否することを検証。計画への書込みも呼ばれていない。manifestの上書き、検査無効化、再固定、新規pilot/正式ディレクトリ作成は未実施。

ホスト側の読み取り確認で実験/OCR workerなし、19個の実験ロックファイルの保持なし。ロックファイルは削除していない。確認記録: `process_lock_before.json`、`process_lock_after.json`。

## 11. 旧方式Aへ戻す方法

実験開始前に専用`experiment_backlash.py`の`BACKLASH_POLICY='constant'`へ変更する。角度検査・開口完了確認・ログ・安全監視は維持し、補正countsと目標計算が旧Aへ戻る。YAMLや共通Handを変更しない。

設定変更もソースハッシュ変更なので、旧manifestのまま続行しない。新しい実験条件の固定と独立保存先の準備は別途指示後に行う。今回は戻す操作も実施していない。

## 12. 残る懸念

D案の線形関係、−10/−15°境界、補正0の妥当性、現行A/Bと実爪間隔の対応は実測未確認。詰め物の追加時点・厚み・固定状態が不明で、過去成否から現在機構での改善を推定できない。

モータ位置の到達は爪間隔の正確さを保証しない。D案は現在位置基準、校正係数、機構式を維持するため、それらの誤差を解消したわけではない。既存成功例にも指令変更が及ぶ。幅が不足する可能性、摩擦・ヒステリシス・姿勢変更順序への依存も未検証。

基準姿勢/取付設定と実機の一致はソフトだけで証明できない。異なる棚方向・pitch/yaw・爪取付への一般化は禁止。実機角度誤差が1°以内でもD補間域では指令感度が残る。

## 13. 次の実測検証

1. 機構の緩み、詰め物の寸法/固定、爪の変形・平行度・摺動と遊びを点検し、機構版ID/日時を確定する。
2. 同じ取付・基準姿勢で、0°、右傾斜、左−5/−10/−11～−15/−20°、複数要求幅について実爪間隔を測る。モータ初期/目標/到達位置、実TCP姿勢、測定器・測定部位を同期記録。
3. AとDを同条件で比較し、開→閉/閉→開、姿勢変更方向、反復によるヒステリシスを測る。詰め物変更前後を混ぜない。
4. 安全な実測で妥当性を確認後、別途許可された新規pilotで初回/全再試行、位置補正、挿入電流、保持、退避、q終了を確認する。既存失敗を成功へ変更せず、旧データとは独立保存。
5. pilot評価後に正式採用を判断し、新規条件固定・新規正式001開始を準備する。今回は実機コマンドや起動操作を実行していない。
'''
text=text.replace('__TABLE__',table).replace('__FILES__',f"{pres['files']:,}").replace('__BYTES__',f"{pres['bytes']:,}")
(OUT/'REPORT.md').write_text(text)
print(OUT/'REPORT.md')
