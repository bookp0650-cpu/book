"""Render the Japanese audit report from analysis outputs, without changing source data."""
from pathlib import Path
import pandas as pd
import json

P=Path(__file__).resolve().parent
s=pd.read_csv(P/'timing_statistics.csv')
a=pd.read_csv(P/'attempt_power_mapping.csv',dtype={'trial_id':str})
q=pd.read_csv(P/'non_timing_attempts.csv',dtype={'trial_id':str})
e=pd.read_csv(P/'experiment_timing_and_power.csv',dtype={'trial_id':str})
es=pd.read_csv(P/'experiment_timing_statistics.csv')
v=json.loads((P/'validation.json').read_text())
names={'recognition_time_s':'認識', 'tracking_time_s':'追跡',
 'correction_calculation_time_s':'補正計算', 'tracking_to_correction_time_s':'追跡〜補正計算',
 'correction_motion_time_s':'補正動作', 'retrieval_total_time_s':'試行総時間'}
def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(x).replace('|','\\|') for x in row)+' |' for row in rows])
def stattable(frame, labels):
    rows=[]
    for _,r in frame.iterrows():
        metric=r.get('metric','experiment_total_time_s'); mult=1000 if metric=='correction_calculation_time_s' else 1
        rows.append([names.get(metric,'実験総時間')+(' [ms]' if mult==1000 else ' [s]'),labels.get(r.condition,r.condition),int(r.n)]+
                    [f'{r[k]*mult:.6f}' if pd.notna(r[k]) else '—' for k in ['mean','median','std_population','min','max','p95']])
    return table(['項目','条件','有効n','平均','中央値','母標準偏差','最小','最大','P95'],rows)
labels={'A_all':'① 全試行 A','AC':'② AC（履歴から推定）','BATTERY':'③ バッテリー',
        'B_causal_confirmed_only':'B 原因確定のみ除外','B_exposure_sensitivity':'B* 使用履歴による感度分析',
        'TRANSITION_UNCERTAIN':'復帰時刻不確か','UNKNOWN_PRE':'初期状態未確認'}
main=stattable(s[s.condition.isin(['A_all','AC','BATTERY'])],labels)
bs=stattable(s[s.condition.isin(['A_all','B_exposure_sensitivity'])],labels)
ests=stattable(es,labels)
focus=[]
for _,r in a[a.trial_id.isin(['045','046','047','048','049','050'])].iterrows():
    qq=q[(q.trial_id==r.trial_id)&(q.attempt_id==r.attempt_id)].iloc[0]
    focus.append([r.trial_id,int(r.attempt_id),r.timestamp,r.book_title,
                  f'{r.recognition_time_s:.3f}',f'{r.retrieval_total_time_s:.3f}',
                  f'{qq.sam3_inference_seconds:.3f}',f'{qq.ocr_inference_seconds:.3f}',r.retrieval_total_time_s_power_state])
ft=table(['実験','試行','実施日時 JST','書籍','認識 s','試行総時間 s','SAM3推論 s','OCR s','試行全体の電源分類'],focus)
high=pd.read_csv(P/'high_time_attempts.csv',dtype={'trial_id':str})
maxrows=[]
for m in names:
    r=high[(high.metric==m)&(high.rank_desc==1)].iloc[0]
    maxrows.append([names[m],r.trial_id,int(r.attempt_id),r.attempt_timestamp,r.book_title,f'{r.value_s:.9f}',r.power_state])
maxima=table(['項目','実験','試行','実施日時 JST','書籍','最大値 s','電源分類'],maxrows)

text=f'''# 正式100実験：電源状態と処理時間の追加監査

対象日：2026年12月17日。時刻はすべて日本標準時（UTC+09:00）。
対象：`captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/` のみ。
調査・保存データ解析のみ。実機接続、再認識、サービス起動停止、元データ・コード・設定・評価規則の変更は行っていない。

## 結論

独立したUPower履歴に放電が記録されており、バッテリー使用は確認できる。最初の放電記録は **22:03:34**、最後は **22:48:19**、最初の充電記録は **22:50:19**。ACを抜いた物理的な瞬間は記録されておらず、復帰も **22:48:19より後〜22:50:19まで** の範囲までしか絞れない。22:03:34を「抜けた正確な時刻」、22:50:19を「接続した正確な時刻」と表記しない。

**045-A1・046-A1は全計測区間が放電履歴の範囲内。047-A1は認識・試行総時間の一部が放電範囲内で、残りが復帰時刻の不確かな範囲に入る。** 認識時間は44.741、41.909、35.868秒で、SAM3/OCRの保存時間にも増加がある。電源状態との対応を独立ログで裏付けられる一方、CPU/GPUクロック・電力上限・性能制限理由の当時計測がなく、性能制限という機序や個々の増分の原因は未確定。

**論文の主集計には全試行Aを採用**し、電源別集計と、使用履歴に基づく限定した感度分析B*を併記することを提案する。原因確定を厳密な除外条件とするBでは除外できる区間がなく、Aと同値。長時間だけを根拠とした除外はゼロ。主成功率は **98/100=98%**、総試行113、再試行13を保持する。

## 1. 証拠と特定可能な範囲

| 調査対象 | 取得・確認結果 | 判断できないこと |
| --- | --- | --- |
| UPower `/var/lib/upower/history-*.dat` 4ファイル | charge/rate/time-empty/time-fullを複製保存。放電は主に120秒間隔、22:48:19にも放電。充電の初記録はrate/time-full/time-emptyの22:50:19 | ACアダプタONLINEの連続履歴ではない。状態間の短い未記録切替は検出できない |
| system journal | 20:45〜23:40をJSONで全件保存。対象窓520エントリ、1つのboot ID | ACのonline/offlineイベント、power profile切替、CPU/GPU性能制限の実測履歴は見つからない |
| UPower / power-profiles-daemon / nvidia-powerd / logind | 現ブートのユニットログを保存。サービス開始は前日 | 現在の設定を過去状態に代用しない |
| syslog / kern.log | 対象日の20〜23時の行を別ファイルへ保存。ACPI workqueue警告、NVIDIA関連DBus受信拒否がある | ACPI警告はCPU周波数制限の証拠ではない。DBusのFRLという名前だけでGPU計算性能制限を確定できない |
| `/var/log/nvidia` / `/var/log/nvtopps` | 取得時は空ディレクトリ | 保存されたGPUクロック、電力、P-state時系列なし |
| gpu-managerログ | 複製保存。電源切替の時系列を得られない | 計測時のGPU性能状態は復元不能 |
| boot履歴 / `last -x` | 12/16 16:01から同一ブート。実験中の再起動・シャットダウン・サスペンド記録なし | 「記録なし」とあらゆる事象の不在証明は区別する |
| 実験journal、launches、pauses | 044後の停止、045からの再開、100件確定を確認 | 電源が原因で停止したと結びつける根拠はない |

UPowerで直前に確認できる外部電源相当の記録は **12/16 16:29:11 fully-charged**。次の放電記録まで長い空白がある。履歴がない区間をACと決めず、001〜044の51試行は `UNKNOWN_PRE` とする。操作者の「一度ACが抜けた」という申告は尊重するが、正確な切替時刻を補う独立ログには置き換えない。満充電で値が変わらなかった可能性もあるが、それだけで電源状態を断定しない。

本調査のBATTERY/ACは、同一状態の複数サンプル間を連続状態とみなす区間分類である。BATTERYはdischarging、ACはchargingから外部給電を推定する。完全な連続観測や物理コネクタの直接観測ではない。電源時刻は秒単位、試行時刻はマイクロ秒表記だが、その桁数が電源境界の精度を意味しない。

journalの実時間−単調時計の差の変動幅は {v['journal_realtime_minus_monotonic_range_s']:.9f}秒。記録内に大きな時計ジャンプは見られない。同一ホストのタイムゾーン付き実験時刻と、UPowerのepochをJSTへ変換して照合した。

### 実験の停止・再開との区別

- 044の最後の試行は21:55:10開始。`pauses/5bbd87dedf35448ba6d13b6b4e24e8a8.json` に **21:55:45.115959** の停止記録がある。
- 再起動要求は `launches/9d678a8f76d0417da05851a0be2a90c7.json` の **22:44:36.161352**。045-A1は22:45:09開始。
- 最初の放電記録22:03:34は、この既知の解析・再開待ち時間にある。停止を電源故障によるものと分類しない。再開時には放電中だった。
- 045〜100に電源を理由とする中断・再実施の保存記録はなく、045〜047は各1試行で成功。044の失敗も全体集計に保持した。

## 2. 試行・計測区間への対応

| 区分 | 実験・試行 | 試行数 | 意味 |
| --- | --- | --- | --- |
| 初期電源未確認 | 001〜044、各実験の全試行 | 51 | ACともバッテリーとも確定しない |
| 全区間バッテリー | 045-A1、046-A1 | 2 | 全6項目の外側境界が放電範囲内 |
| 復帰境界不確か | 047-A1〜050-A1 | 4 | 047には放電中の認識が含まれる。048〜049は全体が復帰不確かな120秒に入る。050は認識・総時間だけ境界に重なる |
| 全区間AC相当 | 051〜100、各実験の全試行 | 56 | 充電履歴で囲まれた時間内 |

050-A1の認識は22:50:14.346〜22:50:25.559で復帰不確かな区間に重なるが、追跡・補正は22:50:25以降なのでACに分類する。そのため認識/総時間のAC有効数は56、追跡/補正は57となる。3条件だけでは未確認・境界区間が落ちるため、CSVにはこれらの区分も明示した。

047の認識は **22:47:46.076〜22:48:21.945**。最後の放電記録22:48:19をまたぐが、実際の復帰時刻をまたいだことまでは確定できない。047の追跡・補正は22:48:21.945以降で、放電範囲との確実な重なりはない。**実際のAC切替をまたいだと確定できる計測区間は0件**。候補は `actual_switch_crossing=possible` とし、確定と混同しない。048の処理時間が通常水準に戻ったことから復帰時刻を逆算しない。

{ft}

認識・SAM3・OCRは包摂する区間を含むため、上表の時間を単純加算しない。SAM3/OCRの値もプログラム内の経過時間で、独立したGPUカーネル計測やクロック計測ではない。045〜048はOCR `gpu_verified=true`、`cached_worker=false` の保存記録があり、045だけのキャッシュ条件変更を遅延の唯一の原因とする根拠はない。

## 3. 計測定義

固定manifestのハッシュと一致する `formal75/retrieval_100test_worker.py`、`experiment_runtime.py`、追跡コードを静的に確認した。元CSVと実験journal、各`attempt_result.json`の6時間項目の一致も確認した。

| 項目 | 実装上の計測範囲 | 電源照合の時刻 |
| --- | --- | --- |
| recognition_time_s | RGB-D取得を含む認識関数呼出し〜復帰。SAM3、OCR、幾何処理等を含む | requested_at〜returned_atを外側境界に使用。ログ処理のごく小さな余分がある |
| tracking_time_s | tracker.start直前〜tracker.stop復帰。リーチング、ハンド開口、最終画像処理・保存待ちを含む | 個別perf_counterの絶対時刻未保存。認識復帰〜insertingを保守的な外側境界に使用 |
| correction_calculation_time_s | TCP姿勢取得とY補正計画の計算 | post-reaching撮影〜insertingを外側境界に使用 |
| tracking_to_correction_time_s | 追跡開始〜補正計算完了 | 認識復帰〜insertingを外側境界に使用。追跡時間との二重加算不可 |
| correction_motion_time_s | 同期_moveLの呼出し〜正常復帰 | post-reaching撮影〜insertingを外側境界に使用 |
| attempts.csvのretrieval_total_time_s | TrialLogの開始〜最終end_motion。成功時は解放・ハンド操作・撮影姿勢への復帰まで含む | 予約の壁時計時刻＋保存された単調時計の所要時間から近似。予約前処理の差は未計測 |
| results.csvのretrieval_total_time_s | 初回開始〜最終試行のend_motion。再試行間の処理も含む | 実験開始時刻＋experiment_total_time_sの近似 |

追跡時間は特徴点アルゴリズムだけのCPU演算時間ではない。補正計算は1ms前後で、桁だけを見て時間増加を強調しない。補正動作の未計測2件は033-A1、035-A1の`skipped_below_threshold`であり、ゼロ補完しない。実移動がなかった区間を故障として除外するものではない。

総時間には固定sleepや復帰動作が含まれる。Y/N判定、再配架待ち、044後の長い中断は含まれない。最終成功の手前だけまでの純粋な引抜き時間とも異なる。実験単位の総時間は`results.csv`を採用し、最終試行の時間や113試行の平均を「1冊あたり」の主時間として代用しない。

## 4. ①全試行・②AC・③バッテリーの集計

母標準偏差はddof=0、P95はNumPyのlinear補間。欠損を各項目の分母から外し、有効件数を併記。補正計算のみ表ではms、CSVでは全項目秒。全条件を再計算するスクリプトを同梱した。

{main}

ACと全区間バッテリーを比較すると、認識平均は **11.162→43.325秒（約{43.32506548249512/11.162419:.2f}倍）**、試行総時間は34.232→66.494秒。追跡平均は6.554→6.629秒、補正動作は0.479→0.483秒。認識以外が同程度であることは、認識側への遅延集中と整合する。ただしバッテリー全区間は2試行だけであり、書籍・配架・実施順・再開直後という条件が交絡する。平均差を電源の因果効果として推定したり、有意差や一般的倍率を主張したりしない。

## 5. A/B比較と除外候補

**B（原因確定のみ除外）**：CPU/GPUの性能制限が個別区間に作用したことを独立記録で確定できないため除外0。全6項目のn・平均・中央値・母標準偏差・最小・最大・P95はAと同じ。`timing_statistics.csv` に `B_causal_confirmed_only` として明示。

**B*（バッテリー使用履歴に基づく感度分析）**：因果確定とは別に、独立した電源履歴と重なる測定を除いた記述的比較も保存した。045-A1・046-A1は6項目すべて、047-A1は認識・試行総時間のみを除外。長さを条件にしていないため、045/046の通常に近い追跡・動作時間も同じ基準で除く。047の追跡・補正、048〜050は不確かであるため除外しない。これは純粋なAC集計ではなく、初期電源未確認・境界区間を含む。

{bs}

EXCLUSION_COUNTS_PLACEHOLDER

## 6. 再試行を含めた1実験あたりの総時間

{ests}

全100実験の平均39.558秒、中央値34.922秒、母標準偏差15.663秒、P95 65.513秒。B*は97実験、平均38.799秒で、主平均との差は約0.759秒（約1.9%）。正式成功率の分母はB*に連動させず100のまま。

## 7. 長時間試行の抽出

全6項目について `Q3 + 1.5×IQR` を超える値を「時間の上側フラグ」として抽出し、各項目の上位5件も別フラグ付きで同じCSVへ保存した。母集団は全113試行の当該項目の有効値。閾値は `high_time_thresholds.csv`。これは電源異常や除外の判定規則ではない。追跡時間は通常の散らばりが小さく、約6.63秒もフラグになる点に注意する。

{maxima}

認識・試行総時間の上位3件は045-A1、046-A1、047-A1。一方、追跡最大006-A1、補正計算最大044-A3、補正動作最大032-A1は電源状態未確認で、電源原因とは判断しない。実験単位の最大は再試行を含む081（120.445秒、AC分類）であり、総時間が長いこと自体はバッテリーの証拠にならない。全候補の実験番号・試行番号・日時・書籍は `high_time_attempts.csv` に収録。

## 8. 処理時間以外への影響

主評価の集計対象は変えていない。正式100実験の成功98、失敗2、113試行、再試行13、再試行があった実験7、初回成功93。全実験・全試行に対する成否・補正量等の元集計を維持する。

045〜047は全て初回成功、異常電流検知0、空把持0、追跡状態TRACKING、書籍端参照計測あり。最終対象特徴点数は249/250/250。補正指令は+0.668/+2.309/+1.663 mm、書籍幅の推定−登録実測幅は−0.601/−1.508/−0.654 mm。保存された値から、電源に起因する追跡破綻や出庫失敗を確認できない。

ただし「影響なし」の証明ではない。計算遅延がフレーム処理頻度や対象の動きとの対応に影響する可能性は残る。対象特徴点は補充され得るため、開始数・終了数の比で残存率を主張しない。補正量は残留誤差ではなく、補正後画像による独立した精度評価もない。姿勢・書籍・配架・再開の交絡があり、誤差差分を電源原因として解釈しない。

`non_timing_attempts.csv` は全113試行の補正量、幅誤差、追跡状態・特徴点、最終フレーム待ち時間、SAM3/OCR保存時間を保持。`non_timing_state_comparison.csv` は全体を残したうえでの記述的な層別比較で、公式の評価母集団は変更していない。`same_book_timing_comparison.csv` には「英語論文のミス100」「人工知能概論」の比較を収録。同じ書籍でも同じ配架・姿勢の対照試験ではない。

## 9. 論文での採用案

1. 主結果は事前規則による100実験の成功率98%、再試行を含む実験総時間の全100件集計を示す。時間の内訳は全113試行の各項目のnを添える。
2. 全試行の時系列図に放電履歴と復帰不確かな区間を重ね、045〜047の対応を示す。001〜044はACと誤記しない。
3. 電源別の記述統計を補助表に載せ、バッテリー全区間はn=2、047は部分的な使用、復帰境界・初期状態不明があることを明記する。
4. B*は事後的な感度分析と明示し、Aを隠したりB*だけを「正常な性能」として掲載したりしない。独立した電源履歴に基づく基準であり、時間閾値ではないことを記載する。
5. 「バッテリー使用と認識遅延が時間的に一致した」と記述する。「CPU/GPU性能制限が原因であった」「電源以外の精度には影響しなかった」とは断定しない。純粋なAC条件の演算性能を別に主張するには、別実験でAC状態・クロック・電力・負荷を連続記録した対照計測が必要であり、今回の100件を置換しない。

英語記述案：

> All 100 experiments were retained under the predefined success criterion, yielding a retrieval success rate of 98%. The mean cycle time, including retries, was 39.558 s. Independent UPower records documented battery discharge during experiments 045 and 046 and during part of the recognition interval of experiment 047. Recognition times increased during these attempts, whereas the exact AC reconnection time was only bounded between 22:48:19 and 22:50:19 JST. No historical CPU/GPU clock or power-limit measurements were available to establish throttling as the cause. We therefore report the complete dataset as the primary analysis and provide power-stratified descriptive statistics and an exposure-based sensitivity analysis separately.

## 10. 成果物と再現

- `figures/timing_experiment_order.{{png,pdf,svg}}`：全113試行、実験番号順。再試行は横に0.17ずつずらし、計測区間の電源状態で色分け。
- `figures/timing_chronological.{{png,pdf,svg}}`：全時系列。橙は放電履歴で囲まれた期間、紫は復帰時刻不確か、青は充電履歴。点は観測、線は見やすさのための接続であり未観測時間の補間値ではない。
- `figures/timing_recovery_zoom.{{png,pdf,svg}}`：045〜050付近の拡大。計算時間のみms、他は秒。
- `figures/power_history.{{png,pdf,svg}}`：独立したバッテリー残量記録。
- `attempt_power_mapping.csv`：全試行の日時・書籍・時間・各項目の電源分類。
- `measurement_intervals.csv`：678計測区間、境界の根拠、確定/可能な切替重なり、欠損理由。
- `battery_and_transition_attempts.csv`：045〜050の対象試行。`BATTERY`と不確かな区間を区別。
- `timing_statistics.csv`：A、AC、BATTERY、未確認、復帰境界、B、B*の全統計。
- `experiment_timing_and_power.csv` / `experiment_timing_statistics.csv`：再試行を含む100実験。
- `exclusion_candidates.csv`：除外候補と独立した根拠。主集計除外はfalse。
- `high_time_attempts.csv` / `high_time_thresholds.csv`：上側フラグおよび上位5件。
- `upower_history.csv` / `power_intervals.csv` / `os_power_related_events.csv`：独立証拠と時刻対応。
- `evidence/`：UPower複製、journal、syslog/kernel抽出、boot履歴、調査コマンド、計測ソース保存、変更前manifest。
- `validation.json` / `preservation_verification.json`：母集団・整合性・元ファイル保全の検証結果。

再実行は、この解析ディレクトリ内の成果物だけを更新する。元の実験コードはimportしない。

```bash
MPLCONFIGDIR=/tmp/power-audit-matplotlib python -B analysis/retrieval_power_timing_audit_20261217/analyze.py
python -B analysis/retrieval_power_timing_audit_20261217/write_report.py
```
'''
c=pd.read_csv(P/'exclusion_candidates.csv')
paragraph=f'`exclusion_candidates.csv` は{len(c)}行。B*で除くのは **{int(c.exclude_from_B_exposure_sensitivity.sum())}計測区間**（045/046の6項目×2=12、047の2項目=2）。主集計および原因確定Bからの除外は全行false。復帰時刻の不確かなだけの区間はB*でも保持する。'
text=text.replace('EXCLUSION_COUNTS_PLACEHOLDER',paragraph)
(P/'REPORT.md').write_text(text,encoding='utf-8')
print('Wrote',P/'REPORT.md')
