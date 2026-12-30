"""Experiment-only insertion diagnostics; motion and safety code copied unchanged.
Base SHA256: 801f16893c9f7fe20e21d8e9757269050fa5922eb4c0221f1cb4b8680f76f22f
"""
from xarm7.control.xarm7 import XArm7 as BaseXArm7, TCP_VEL_1, TCP_ACC_2


class XArm7(BaseXArm7):
    def moveL_to_insert_right_with_current_monitor(
        self,
        side: str,
        retry_capture_pose,
        retry_capture_y_mm: float,
        velocity: float = TCP_VEL_1,
        acceleration: float = TCP_ACC_2,
        j1_threshold: float = 2.8,
        required_count: int = 1,
        sample_interval: float = 0.02,
        timeout: float = 10.0,
        retry_y_offset_mm: float = 0.0,
        retry_move_speed: float = 120.0,
        retry_move_acceleration: float = 80.0,
        log_dir=None, 
        roll_deg=None,
        condition=None,
    ):
        """
        左右の書架への挿入中にJ1電流を監視する。

        condition:
            実験条件のdict（冊数・圧・ずらし量など）。
            時系列CSVの先頭と j1_current_summary_v2.csv に記録する。

        電流閾値を検知した場合:
            1. 挿入動作を停止
            2. X方向だけ撮影姿勢のX位置まで退避
            3. 撮影姿勢のX/Z/Roll/Pitch/Yawを維持
            4. Yだけを1回目の認識で得たロボット座標Yへ変更
            5. 再認識位置へ移動

        Parameters
        ----------
        side:
            "right" または "left"

        retry_capture_pose:
            1回目の認識前に保存した撮影姿勢。
            [x, y, z, roll, pitch, yaw]
            位置はmm、角度はrad。

        retry_capture_y_mm:
            1回目の認識で得たp_robot_mm[1]。
            ロボット座標系のY座標[mm]。

        retry_y_offset_mm:
            認識結果のY座標へ追加する補正値[mm]。
            最初は0.0でよい。

        Returns
        -------
        dict
            正常完了:
                {
                    "ok": True,
                    "reason": "completed",
                    "max_j1_current_abs": 最大J1絶対電流
                }

            電流閾値超過:
                {
                    "ok": False,
                    "reason": "current_threshold",
                    "j1_current": 電流値,
                    "j1_current_abs": 電流絶対値,
                    "max_j1_current_abs": 最大J1絶対電流,
                    "retry_target_pose": 再撮影姿勢
                }

            タイムアウト:
                {
                    "ok": False,
                    "reason": "timeout",
                    "max_j1_current_abs": 最大J1絶対電流
                }
        """
        import math
        import time

        arm = self.arm

        # 実験条件（列の順番を固定するため、キーの順で記録する）
        cond = dict(condition) if condition else {}
        
        # 電流ログ用リスト
        diagnostics = {'joint_samples': [], 'events': [], 'j1_threshold_A': j1_threshold,
                       'required_count': required_count, 'sample_interval_s': sample_interval,
                       'timeout_s': timeout, 'result': None, 'current_threshold_detected': None}
        self._experiment_insert_diagnostics = diagnostics
        current_log = []   

        # ==================================================
        # 電流ログ保存
        # ==================================================
        def save_current_log(result_reason):
            diagnostics['result'] = result_reason
            if log_dir is None:
                return None

            import csv
            from pathlib import Path as _Path
            from datetime import datetime as _datetime

            log_dir_path = _Path(log_dir)
            log_dir_path.mkdir(parents=True, exist_ok=True)

            ts = _datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = log_dir_path / f"j1_current_log_{ts}.csv"

            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["roll_deg", "result", "max_j1_current_abs"])
                writer.writerow([
                    roll_deg,
                    result_reason,
                    max_j1_current_abs,
                ])
                writer.writerow(["j1_threshold"] + list(cond.keys()))
                writer.writerow([j1_threshold] + list(cond.values()))
                writer.writerow([])
                writer.writerow(["elapsed_sec", "j1_current_raw", "j1_current_abs"])
                for row in current_log:
                    writer.writerow(row)

            print(f"[CURRENT LOG] saved: {csv_path}")
            
            # ==================================================
            # サマリーCSVへ追記
            # ==================================================
            summary_path = _Path(
                "/home/book/pro_book_SAM3/pro_hand_book_python/captures/j1_current_summary.csv"
            )
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_exists = summary_path.exists()

            with summary_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not summary_exists:
                    writer.writerow([
                        "timestamp",
                        "roll_deg",
                        "result",
                        "max_j1_current_abs",
                        "detail_csv_path",
                    ])
                writer.writerow([
                    ts,
                    roll_deg,
                    result_reason,
                    max_j1_current_abs,
                    str(csv_path),
                ])

            print(f"[SUMMARY LOG] appended: {summary_path}")

            # ==================================================
            # 条件つきサマリーCSV（v2）へ追記
            # 既存の j1_current_summary.csv は列を変えずにそのまま残す
            # ==================================================
            summary_v2_path = _Path(
                "/home/book/pro_book_SAM3/pro_hand_book_python/captures/j1_current_summary_v2.csv"
            )
            v2_exists = summary_v2_path.exists()
            with summary_v2_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not v2_exists:
                    writer.writerow(
                        ["timestamp", "roll_deg", "result",
                         "max_j1_current_abs", "j1_threshold"]
                        + list(cond.keys())
                        + ["detail_csv_path"]
                    )
                writer.writerow(
                    [ts, roll_deg, result_reason,
                     max_j1_current_abs, j1_threshold]
                    + list(cond.values())
                    + [str(csv_path)]
                )
            print(f"[SUMMARY LOG v2] appended: {summary_v2_path}")
            
            return csv_path

        # ==================================================
        # 入力値確認
        # ==================================================
        if side not in ("right", "left"):
            raise ValueError(
                f"sideは'right'または'left'にしてください: side={side}"
            )

        if arm is None or not arm.connected:
            raise RuntimeError("xArmに接続されていません")

        if required_count < 1:
            raise ValueError(
                "required_countは1以上にしてください"
            )

        if retry_capture_pose is None:
            raise ValueError(
                "retry_capture_poseが設定されていません"
            )

        if len(retry_capture_pose) != 6:
            raise ValueError(
                "retry_capture_poseは"
                "[x, y, z, roll, pitch, yaw]の"
                "6要素にしてください"
            )

        capture_pose = [
            float(value)
            for value in retry_capture_pose
        ]

        if not all(
            math.isfinite(value)
            for value in capture_pose
        ):
            raise ValueError(
                f"retry_capture_poseに不正な値があります: "
                f"{retry_capture_pose}"
            )

        retry_capture_y_mm = float(
            retry_capture_y_mm
        )

        retry_y_offset_mm = float(
            retry_y_offset_mm
        )

        if not math.isfinite(retry_capture_y_mm):
            raise ValueError(
                "retry_capture_y_mmが不正です: "
                f"{retry_capture_y_mm}"
            )

        if not math.isfinite(retry_y_offset_mm):
            raise ValueError(
                "retry_y_offset_mmが不正です: "
                f"{retry_y_offset_mm}"
            )

        # ==================================================
        # xArm SDK戻り値確認
        # ==================================================
        def check_result(label, result):
            if result is None:
                return

            if isinstance(result, int):
                code = result

            elif isinstance(result, (tuple, list)):
                if len(result) == 0:
                    code = 0
                else:
                    code = int(result[0])

            else:
                code = 0

            if code != 0:
                raise RuntimeError(
                    f"{label}失敗: "
                    f"code={code}, result={result}"
                )

        # ==================================================
        # J1電流取得
        # ==================================================
        def get_j1_current():
            currents = arm.currents

            if currents is None or len(currents) < 7:
                raise RuntimeError(
                    "関節電流を取得できません: "
                    f"{currents}"
                )

            j1 = float(currents[0])

            if not math.isfinite(j1):
                raise RuntimeError(
                    f"J1電流値が不正です: {j1}"
                )

            diagnostics['current_threshold_detected'] = False
            diagnostics['joint_samples'].append({
                'elapsed_s': elapsed, 'currents_A': [
                    float(v) if math.isfinite(float(v)) else None for v in currents[:7]]})
            return j1

        # ==================================================
        # 動作停止
        # ==================================================
        def stop_motion():
            result = arm.set_state(4)

            check_result(
                "挿入停止",
                result,
            )

            diagnostics['events'].append({'operation': 'stop_motion', 'status': 'sdk_accepted', 'sdk_return': result})
            time.sleep(0.2)

        # ==================================================
        # STOP状態から位置制御へ復帰
        # ==================================================
        def restart_position_control():
            check_result(
                "motion_enable",
                arm.motion_enable(enable=True),
            )

            check_result(
                "set_mode",
                arm.set_mode(0),
            )

            check_result(
                "set_state",
                arm.set_state(0),
            )

            time.sleep(0.2)

            if arm.error_code != 0:
                raise RuntimeError(
                    "停止後にxArmエラーが発生しました: "
                    f"error_code={arm.error_code}"
                )

        # ==================================================
        # 1回目に認識した本の正面へ移動
        # ==================================================
        def move_to_retry_recognition_pose():
            """
            電流閾値検知後、撮影姿勢のX/Z/RPYを維持し、
            Yだけを1回目に認識した本の位置へ変更する。

            XとYは1回のMoveLで同時に移動する。
            """
            restart_position_control()

            current_pose = self.get_tcp_pose(
                is_radian=True
            )

            current_pose = [
                float(value)
                for value in current_pose
            ]

            # TCP補正後に保存した撮影姿勢を基準にする
            retry_target_pose = list(capture_pose)

            # Yだけ1回目の認識結果へ変更
            retry_target_pose[1] = (
                retry_capture_y_mm
                + retry_y_offset_mm
            )

            dx_mm = (
                retry_target_pose[0]
                - current_pose[0]
            )

            dy_mm = (
                retry_target_pose[1]
                - current_pose[1]
            )

            dz_mm = (
                retry_target_pose[2]
                - current_pose[2]
            )

            print("")
            print("========== RETRY RECOGNITION MOVE ==========")

            print(
                "[CURRENT POSE] "
                f"X={current_pose[0]:.2f} mm, "
                f"Y={current_pose[1]:.2f} mm, "
                f"Z={current_pose[2]:.2f} mm, "
                f"Roll={math.degrees(current_pose[3]):.2f} deg, "
                f"Pitch={math.degrees(current_pose[4]):.2f} deg, "
                f"Yaw={math.degrees(current_pose[5]):.2f} deg"
            )

            print(
                "[RETRY TARGET] "
                f"X={retry_target_pose[0]:.2f} mm, "
                f"Y={retry_target_pose[1]:.2f} mm, "
                f"Z={retry_target_pose[2]:.2f} mm, "
                f"Roll={math.degrees(retry_target_pose[3]):.2f} deg, "
                f"Pitch={math.degrees(retry_target_pose[4]):.2f} deg, "
                f"Yaw={math.degrees(retry_target_pose[5]):.2f} deg"
            )

            print(
                "[RETRY MOVE XYZ] "
                f"dX={dx_mm:+.2f} mm, "
                f"dY={dy_mm:+.2f} mm, "
                f"dZ={dz_mm:+.2f} mm"
            )

            print(
                "[RETRY MOVE PARAM] "
                f"speed={retry_move_speed:.1f} mm/s, "
                f"acceleration={retry_move_acceleration:.1f} mm/s^2"
            )

            # XとYを同時に動かして再認識姿勢へ移動
            result = self._moveL(
                retry_target_pose,
                velocity=retry_move_speed,
                acceleration=retry_move_acceleration,
                asynchronous=False,
            )

            check_result(
                "本正面への再認識姿勢移動",
                result,
            )

            time.sleep(0.2)

            after_pose = self.get_tcp_pose(
                is_radian=True
            )

            print(
                "[RETRY AFTER POSE] "
                f"X={after_pose[0]:.2f} mm, "
                f"Y={after_pose[1]:.2f} mm, "
                f"Z={after_pose[2]:.2f} mm, "
                f"Roll={math.degrees(after_pose[3]):.2f} deg, "
                f"Pitch={math.degrees(after_pose[4]):.2f} deg, "
                f"Yaw={math.degrees(after_pose[5]):.2f} deg"
            )

            print(
                "[RETRY MOVE] "
                "X・Y同時移動による再認識姿勢への移動完了"
            )

            print("============================================")
            print("")

            diagnostics['events'].append({'operation': 'retry_retreat', 'status': 'returned',
                'target_pose_mm_rad': retry_target_pose, 'actual_pose_mm_rad': list(after_pose)})
            return retry_target_pose
        # ==================================================
        # 電流レポート設定
        # ==================================================
        check_result(
            "電流レポート設定",
            arm.set_report_tau_or_i(1),
        )

        time.sleep(0.2)

        # ==================================================
        # 左右に応じた挿入動作を非同期で開始
        # ==================================================
        if side == "right":
            result = self.moveL_to_insert_right(
                velocity=velocity,
                acceleration=acceleration,
                asynchronous=True,
            )

            insertion_label = "右側書架への挿入"

        else:
            result = self.moveL_to_insert_left(
                velocity=velocity,
                acceleration=acceleration,
                asynchronous=True,
            )

            insertion_label = "左側書架への挿入"

        check_result(
            insertion_label,
            result,
        )

        start_time = time.monotonic()
        trigger_count = 0
        moving_detected = False

        # 挿入開始から終了までのJ1絶対電流の最大値
        max_j1_current_abs = 0.0

        while True:
            elapsed = (
                time.monotonic()
                - start_time
            )

            if not arm.connected:
                raise RuntimeError(
                    "xArmとの接続が切断されました"
                )

            if arm.error_code != 0:
                stop_motion()

                raise RuntimeError(
                    "挿入中にxArmエラーが発生しました: "
                    f"error_code={arm.error_code}"
                )

            # ==================================================
            # J1電流監視
            # ==================================================
            j1_current = get_j1_current()

            # 左右で電流の符号が逆になる可能性があるため、
            # 絶対値で閾値判定する。
            j1_current_abs = abs(j1_current)

            # 挿入中の最大J1絶対電流を更新
            max_j1_current_abs = max(
                max_j1_current_abs,
                float(j1_current_abs),
            )
            
            # 時系列ログに記録
            current_log.append(
                (elapsed, j1_current, j1_current_abs)
            )

            if j1_current_abs > j1_threshold:
                trigger_count += 1
            else:
                trigger_count = 0

            if trigger_count >= required_count:
                diagnostics['current_threshold_detected'] = True
                print(
                    "[INSERT] J1電流閾値超過: "
                    f"side={side}, "
                    f"raw_current={j1_current:+.3f}, "
                    f"abs_current={j1_current_abs:.3f}, "
                    f"threshold={j1_threshold:.3f}"
                )

                # 挿入動作を停止
                stop_motion()

                # 元の撮影姿勢を基準に、
                # Yだけ1回目の認識結果へ変更する
                retry_target_pose = (
                    move_to_retry_recognition_pose()
                )

                save_current_log("current_threshold")

                return {
                    "ok": False,
                    "reason": "current_threshold",
                    "j1_current": float(j1_current),
                    "j1_current_abs": float(j1_current_abs),
                    "max_j1_current_abs": float(
                        max_j1_current_abs
                    ),
                    "retry_target_pose": retry_target_pose,
                    "retry_target_y_mm": retry_target_pose[1],
                }

            # ==================================================
            # 移動完了確認
            # ==================================================
            moving_result = arm.get_is_moving()

            if isinstance(moving_result, bool):
                moving = moving_result

            elif (
                isinstance(moving_result, (tuple, list))
                and len(moving_result) >= 2
            ):
                check_result(
                    "get_is_moving",
                    moving_result,
                )

                moving = bool(
                    moving_result[1]
                )

            else:
                moving = None

            if moving is True:
                moving_detected = True

            if (
                moving_detected
                and moving is False
            ):
                
                save_current_log("completed")

                return {
                    "ok": True,
                    "reason": "completed",
                    "max_j1_current_abs": float(
                        max_j1_current_abs
                    ),
                }

            # 短い動作でmoving=Trueを取得できなかった場合
            if (
                elapsed >= 1.0
                and not moving_detected
                and moving is False
            ):

                save_current_log("completed")

                return {
                    "ok": True,
                    "reason": "completed",
                    "max_j1_current_abs": float(
                        max_j1_current_abs
                    ),
                }

            if elapsed >= timeout:
                stop_motion()

                save_current_log("timeout")

                return {
                    "ok": False,
                    "reason": "timeout",
                    "max_j1_current_abs": float(
                        max_j1_current_abs
                    ),
                }

            time.sleep(sample_interval)
