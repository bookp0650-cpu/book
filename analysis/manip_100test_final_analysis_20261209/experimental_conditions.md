# 実験条件と根拠

|条件|保存値／現行コード値|根拠|
|---|---|---|
|対象|20冊，各5回，100実験|experiment_plan.csv，experiment.json，マスターISBN照合|
|認識用RGB-D|RealSense D435I，1280×720，6 fps，BGR8／Z16，ウォームアップ10フレーム，color整列・depthフィルタ|script/experiment_recognition.py，realsense_capture_metadata.json|
|追跡用RGB-D|1280×720，15 fps|script/experiment_tracking.py TrackerConfig|
|目標高さ|0.09 m|worker.py 認識関数呼出し|
|挿入監視|J1絶対電流2.8 A，1回検知，20 msサンプリング設定，10 s timeout|各insert_diagnostics|
|空把持|把持後位置3200～3800 inclusive|worker.py EMPTY_GRASP_POSITION_MIN/MAX，grasp判定|
|ハンド停止検出|速度閾値20，位置閾値150；空把持範囲判定とは別|保存grasp_result|
|最大試行|初回を含め4回，追加最大3回；電流・空把持・061以降補正上限で共通枠|worker.py MAX_CURRENT_INSERT_ATTEMPTS|
|Y補正|abs要求≥10 mmで上限，abs要求<0.10 mmで移動省略，20 mm/s，30 mm/s²，Y到達差許容1.5 mm|worker.py 定数と補正処理|
|換算距離|固定185 mm；書籍rollのcosで補正，カメラX→ロボットY符号，整列係数絶対値下限0.35|tracking.py TCP再投影／worker.py correction計算|
|追跡|初期ORB照合，LK flow，アフィンRANSAC；対象250／背景850特徴点上限，対象inlier≥5，背景≥12，初期照合≥12|experiment_tracking.py|
|背景予測|最大4フレーム；終了時新規3フレーム，edge refine半径18 px／最小contrast7|TrackerConfig|
|再試行|既存退避後，ハンド状態確認・初回撮影TCPへ復帰，到達を検証して新RGB-D・SAM3・OCR・幅推定を再実行|retry_capture.py，worker.py，capture_provenance|
|手動入力|最終Y/N，失敗理由，再配架／停止確認；途中自動リトライにY/Nなし|experiment_runtime.py collect_manual/confirm_restored|
|成功定義|指定書籍を完全に書架外へ取り出し，所定位置まで保持できた場合に操作者がY|experiment_runtime.py:624|

成功入力はprogram_statusで自動拒否される実装ではないため，098のような誤入力が可能だった．本解析では訂正済み正式記録を採用した．各定数は現行ソースと保存診断の整合を確認した値であり，保存されていない全時点の実行環境を復元したものではない．

`script/experiment_history_20261209_211111_restart_061.json` は061から補正上限リトライを有効化したことを記録する．001～060は上限時停止，061～100は退避・復帰・新規認識で共通4試行枠を使う．正式データの上限到達は0件である．旧066はバックアップのみの参考例である．

`script/experiment_history_20261209_222129_correction_098_099.json` と098の `record_correction.json` は元099/1→098/2の事後手動対応付けと欠番進捗修正を記録する．元入力・番号・保存パスはそこに保持されている．今回新099は確定済みであり，全100実験が完了した．worker・arm・認識wrapper・追跡・retry_captureは061再開履歴のSHA-256と一致し，runtime・managerは後続の098/099訂正履歴と一致した．詳細は `source_history_checks.csv` を参照する．

認識方法やハンド実装の全依存ファイルが実験時点でスナップショット化されているとは限らない．ソースコードの現在値と保存診断，履歴の明示的変更を区別した．安全条件・認識・動作コードの変更や実機検証は今回行っていない．
