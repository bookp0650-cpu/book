# CSV項目と解釈

主表はall_18_attempts.csv。UTF-8 BOM。空欄=未記録または非該当、0を補完しない。表示用一覧はALL_ATTEMPTS.md。位置countsは多回転モータのエンコーダ位置であり爪幅ではない。

| CSV列 | 意味・単位 |
|---|---|
| trial_id / attempt / book_title / book_id | 実験番号、試行番号、対象名、ISBN |
| master_book_width_mm | 固定master book_width登録値。実測日・器具・部位未確認 |
| estimated_book_width_mm | 認識の返却値mm、offline_recognition_resultのpred_book_width_mmとも一致 |
| estimated_minus_master_mm | 推定−master、符号付きmm |
| requested_opening_mm | 開口関数への要求、推定幅と一致 |
| calibrated_model_input_mm | (要求−B)/A、物理測定でない |
| pre_position_counts / pre_minus_close_counts | 指令計算用の直前位置、設定閉位置3425との差 |
| computed_increment_counts / commanded_increment_counts | 保存式のint結果、実際の目標−開始。本18試行ではclampなしで同値 |
| sent_target_counts / final_position_counts / final_minus_target_counts | 実送信目標、完了位置、完了−目標 |
| opening_time_s / final_velocity_raw | 開口指令から完了までの秒、完了速度raw値 |
| grasp_end_position_counts | 対象把持の終了位置。015の再試行用閉動作を代用しない |
| estimated_book_roll_deg | 認識のraw roll角度 |
| axis_angle_mod180_deg / axis_tilt_from_vertical_deg | raw rollを180°周期へ正規化、その値−90°。比較用派生値で制御入力を変更しない |
| reaching_adjusted_roll_deg | 保存されたリーチング補正roll、前項とは別定義 |
| commanded_y_correction_mm / actual_y_correction_mm | Y指令、補正後TCP_Y−補正前TCP_Y |
| max_j1_abs_A | insert_diagnosticsのJ1絶対最大、insert_resultと一致 |
| first_over_2p8_elapsed_s / first_over_2p8_A | 最初の閾値超過、時間原点は非同期挿入呼出し復帰後の監視開始 |
| current_monitor_duration_s | 最後の電流サンプルのelapsed_s |
| retry_reason_entering_attempt | 当該試行が再試行として始まった原因。初回は空欄 |
| retry_reason_for_next_attempt | 次試行が存在する場合の当該失敗理由。最終試行は空欄 |
| attempt_program_status | success または current_threshold。タスクの操作者Y/Nと区別 |
| task_manual_success / task_failure_reason | タスクの最終確定値。同一タスクの各行に同じ値を記載 |
| opening_success / command_count / clipped | 開口完了フラグ、位置指令数、範囲clampの有無 |
| recomputed_target_counts / target_formula_error_counts | 保存ASTからの再計算、送信−再計算 |
| fixed_close_target_counts / target_minus_fixed_close_counts | 同じ幅と式で開始を3425に固定した反実仮想、送信−反実仮想 |
| theory_model_width_at_final_relative_start_mm | 現行式の逆関数Wmodel(完了;開始位置)。相対変位の整合を表す理論値 |
| theory_model_width_at_goal_relative_close_mm | Wmodel(実目標;3425)。基準仮定を置いた理論値 |
| theory_model_width_at_fixed_close_goal_mm | Wmodel(閉基準仮想目標;3425) |
| theory_model_width_start_shift_mm | 前2項の差。開始位置差だけの影響 |
| theory_affine_width_start_shift_mm | 上項×A。未検証の係数モデル換算であり実測でない |
| theory_affine_width_at_final_relative_close_mm | A*Wmodel(完了;3425)+B。物理開口の保証値に使わない |
| theory_affine_motor_tracking_error_mm | A*[Wmodel(完了;3425)−Wmodel(送信;3425)] |
| same_width_outer_theta_goal_counts | 同じwc、閉位置基準でtheta0をasinの外に置いた反実仮想 |
| inside_vs_outside_theta_counts | 現行閉基準仮想目標−上項 |
| ver2_with_current_yaml_target_counts | ver2の校正式・幾何式・基準で同じ要求を再計算。動作指令・推奨値ではない |
| physical_measured_jaw_gap_mm | 全件空欄。物理的実測なし |
| physical_gap_reason / raw_capture_path / evidence_journal | 未取得理由、元画像群、試行journalの参照 |

全てのtheory列は計算値。Wmodel(P;Pref)=80*[sin((P−Pref−BL)/(G*R))+theta0]−20。数式が実機のリンク/爪に適合することや、バックラッシュを800 countsとすることを検証した値ではない。

opening_samples.csvは保存samplesの各行をそのまま展開し実験/試行/目標/結果を追加。elapsed_sは読取り前、read_completed_elapsed_sは読取り終了時。位置と速度は逐次取得。

joint_current_samples.csvは7関節の保存値を展開。group_statistics.csvのstd_populationは母標準偏差（ddof=0）、retry3は015の再試行のみ。fixed_width_start_sensitivity.csvは要求幅を固定して開始位置の効果だけを計算。
