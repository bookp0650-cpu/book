from xarm.wrapper import XArmAPI
import numpy as np
import math
from pathlib import Path
import time
from xarm7.control.util import convert
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
import rclpy
from xarm7_moveit_msgs.action import MoveTCP

class MoveTCPClient:
    def __init__(self, node):
        self._node = node
        self._client = ActionClient(node, MoveTCP, '/move_tcp')

    def wait(self):
        self._client.wait_for_server()

    def move_tcp(self, dx: float):
        goal = MoveTCP.Goal()
        goal.dx = float(dx)
        return self._client.send_goal_async(goal)


PKG_DIR = Path(__file__).resolve().parent

#XARM_HOST = "192.168.1.208" # AC controller
XARM_HOST = "192.168.2.197" # DC controller

# initial TCP_pose when 1st perception (pos[mm], rpy[deg])
INIT_TCP_POSE_A5 = [
    104.2,
    -156.2,
    558.8,
    -90.0,
    0.0,
    180.0,
] # TCP offset 修正前，使用不可

BARCODE_Q_A5 = [
    -76.5,
    -104.0,
    86.9,
    19.5,
    22.4,
    36.4,
    155.0
]  # deg, バーコード読み取り用
# INIT_Q_A5 = [
#     -22.9,
#     84.3,
#     -163.1,
#     56.3,
#     -154.6,
#     42.5,
#     -177.5
# ]#なんだっけ？？2号館上から3段目,上下機構400mm  
# INIT_Q_A5 = [
#     -217.5,
#     -20.0,
#     -240.6,
#     52.6,
#     -155.2,
#     -45.9,
#     -114.2
# ] # 2号館上から3段目,上下機構400mm  逆側（進行方向左側）書籍
# INIT_Q_A5 = [
#     -27.1,
#     96.0,
#     -189.7,
#     10.6,
#     -190.0,
#     73.7,
#     -150.4
# ]   #deg, 閉架書架 1H17


#INIT_Q_A5 = [
#    -81.1,
#    -80.7,
#    5.7,
#    9.1,
#    -81.7,
#    9.9,
#    177.3
#]   #deg, 閉架書架 1H13

#INIT_Q_A5 = [
#   -72.5,
#    -76.4,
#    2.6,
#    17.0,
#    -76.2,
#    18.7,
#    168.1
#]  # deg, 2号館

#INIT_Q_A5 = [
#    -68.6,
#    -71.7,
#    1.8,
#    26.1,
#    -69.8,
#    23.5,
#    159.8,
#]  # deg, 10度傾いているカメラ

#INIT_Q_A5 = [
#     -86.3,
#     -101.6,
#     65.6,
#     25.4,
#     16.1,
#     35.0,
#     141.1
#]  # deg, 開架B18（4,3)

CAPTURE_RIGHT = [
   86,
   -55.5,
   173.8,
   65.6,
   38.9,
   9.4,
   43.9
] 



CAPTURE_LEFT = [
   108.1,
   -53.3,
   178.9,
   58.8,
   11.5,
   2.6,
   275.8
] 


INIT_Q_DEG = [

    0.0,
  -4.3,
  95.7,
  164.6,
  263.1,
  96.7,
  210.0

]



PLACING_FOR_TEST_Q = [
    -81.1,
    56.2,
    13.9,
    72.3,
    -150.4,
    44.6,
    189.4
] # deg


CAPTURE_RIGHT_STRAGE = [
    88.2,
    -55.2,
    171.3,
    65.1,
    40.1,
    11.6,
    44.4,
]

DISTANCE_BOOKSHELF = np.radians(60.0)
INSERT_CONTAINER = -330

TCP_VEL_1 = 180
TCP_ACC_1 = 180

TCP_VEL_2 = 40
TCP_ACC_2 = 40

# J_VEL_0 = 1.0
# J_ACC_0 = 1.0

J_VEL_1 = 1.0
J_ACC_1 = 2.0

# defined position for retrieval
SECOND_POSE_DX = 177.5
#SECOND_POSE_DX = 227.5
INSERT_DX = 87.0
INSERT_DZ = 87.0
LAST_BOOK_EXTRA_Z_MM = 8.0  # 左端の最後の1冊のみ。挿入角度は維持
RETRIEVAL_DX = SECOND_POSE_DX + INSERT_DX
PASS_POLL_DY = 500.0
PASS_POLL_DX = -60.0
SECOND_POSE_OFFSETT = 72
Z_OFFSET = 0.0

# defined position for storage
# storage 全部で 420mm 前後
STORAGE_INSERT = 290
SPACER_INSERT_DX = 100
INSERT_BOOK_TIP_DX = 80
# INSERT_BOOK_FULL_DX = STORAGE_INSERT - SPACER_INSERT_DX - INSERT_BOOK_TIP_DX
PLACE_BOOK_DZ = -5.0
INSERT_BOOK_FULL_DX = 100

def _wrap_to_pi(rad: float) -> float:
        """角度差を [-pi, pi] に正規化（回転の無駄な大回りを避ける）"""
        return float((rad + np.pi) % (2.0 * np.pi) - np.pi)


class JointCurrentLogger:
    """
    把持・取り出し中の全関節電流をバックグラウンドで記録する。

    xArm本体の保護停止（エラー31など）でプログラムが強制終了されても
    データが残るよう、1サンプルごとにCSVへ書き込んでflushする。
    """

    SUMMARY_PATH = (
        "/home/book/pro_book_SAM3/pro_hand_book_python/captures/"
        "joint_current_summary.csv"
    )

    def __init__(self, xarm_api, log_dir, roll_deg=None,
                 sample_interval: float = 0.02):
        import threading
        from datetime import datetime as _datetime

        self.arm = xarm_api
        self.roll_deg = roll_deg
        self.sample_interval = sample_interval
        self.phase = "start"
        self.ts = _datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = None
        if log_dir is not None:
            log_dir_path = Path(log_dir)
            log_dir_path.mkdir(parents=True, exist_ok=True)
            self.csv_path = log_dir_path / f"joint_current_log_{self.ts}.csv"
        self.max_abs = [0.0] * 7
        self.max_phase = [""] * 7
        self.first_error = None  # (elapsed, phase, error_code)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read_settings(self):
        """衝突感度・TCP荷重（読むだけで設定は変えない）"""
        try:
            sensitivity = self.arm.collision_sensitivity
        except Exception as e:
            sensitivity = f"error:{e}"
        try:
            tcp_load = self.arm.tcp_load
        except Exception as e:
            tcp_load = f"error:{e}"
        return sensitivity, tcp_load

    def start(self):
        self.sensitivity, self.tcp_load = self._read_settings()
        print(
            "[JOINT LOG] start: "
            f"collision_sensitivity={self.sensitivity}, "
            f"tcp_load={self.tcp_load}"
        )
        self._thread.start()
        return self

    def set_phase(self, phase: str):
        self.phase = phase

    def _run(self):
        import csv

        f = None
        writer = None
        if self.csv_path is not None:
            f = self.csv_path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(f)
            writer.writerow(["roll_deg", "collision_sensitivity", "tcp_load"])
            writer.writerow([self.roll_deg, self.sensitivity, self.tcp_load])
            writer.writerow([])
            writer.writerow(
                ["elapsed_sec", "phase", "state", "error_code", "warn_code"]
                + [f"J{i}_current" for i in range(1, 8)]
            )
            f.flush()

        start_time = time.monotonic()
        try:
            while not self._stop_event.is_set():
                elapsed = time.monotonic() - start_time
                currents = self.arm.currents
                if currents is None or len(currents) < 7:
                    currents = [float("nan")] * 7
                currents = [float(c) for c in currents[:7]]
                state = self.arm.state
                error_code = self.arm.error_code
                warn_code = self.arm.warn_code

                for i, c in enumerate(currents):
                    if math.isfinite(c) and abs(c) > self.max_abs[i]:
                        self.max_abs[i] = abs(c)
                        self.max_phase[i] = self.phase

                if error_code != 0 and self.first_error is None:
                    self.first_error = (elapsed, self.phase, error_code)
                    print(
                        "[JOINT LOG] xArm error detected: "
                        f"code={error_code}, phase={self.phase}, "
                        f"currents={[round(c, 3) for c in currents]}"
                    )

                if writer is not None:
                    writer.writerow(
                        [f"{elapsed:.3f}", self.phase, state,
                         error_code, warn_code] + currents
                    )
                    f.flush()

                time.sleep(self.sample_interval)
        finally:
            if f is not None:
                f.close()

    def stop(self, result: str):
        """記録を止めて、要約CSVへ1行追記する"""
        import csv

        self._stop_event.set()
        self._thread.join(timeout=1.0)

        summary_path = Path(self.SUMMARY_PATH)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_exists = summary_path.exists()
        err_elapsed, err_phase, err_code = (
            self.first_error if self.first_error else ("", "", 0)
        )
        with summary_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not summary_exists:
                writer.writerow(
                    ["timestamp", "roll_deg", "result",
                     "collision_sensitivity", "tcp_load",
                     "error_code", "error_phase", "error_elapsed_sec"]
                    + [f"J{i}_max_abs" for i in range(1, 8)]
                    + [f"J{i}_max_phase" for i in range(1, 8)]
                    + ["detail_csv_path"]
                )
            writer.writerow(
                [self.ts, self.roll_deg, result,
                 self.sensitivity, self.tcp_load,
                 err_code, err_phase, err_elapsed]
                + [round(v, 4) for v in self.max_abs]
                + self.max_phase
                + [str(self.csv_path)]
            )
        print(f"[JOINT LOG] saved: {self.csv_path}")
        print(f"[JOINT SUMMARY] appended: {summary_path}")


class XArm7:
    """
    UR向けのRTDEベース関数群を xArm7 + xarm_python_sdk 用に書き直し

    - UR movej  -> set_servo_angle (joint space)
    - UR movel  -> set_position   (cartesian space straight-line)
    """

    def __init__(self, node, host: str = XARM_HOST, is_radian: bool = True,
                 initialize_controller: bool = True):
        self.node = node
        self.move_tcp = MoveTCPClient(node)
        print("wentinit")
        """
        :param host: xArm コントロールボックスの IP
        :param is_radian: xArmAPI の角度単位。True なら rad, False なら deg
        """
        self.host = host
        self.arm = XArmAPI(host, is_radian=is_radian)
        self.is_radian = is_radian
        if not initialize_controller:
            # Storage ROC must observe a protection stop without clearing or
            # rearming it. Existing callers retain their initialization path.
            return

        #clean error and warn
        if self.arm.warn_code != 0:
            self.arm.clean_warn()
        if self.arm.error_code != 0:
            self.arm.clean_error()

        # self.arm.set_tcp_offset([-226.96, -19.125, 54.0, 0.0, 0.0, 0.0]) # manual setting
        # self.arm.set_tcp_offset([-226.96, -35.0, 54.0, 0.0, 0.0, 0.0]) # adjusted for book hand
        # self.arm.set_tcp_load(1.924, [41.86, -9.61, 67.48]) # preset : by Ufactory Studio error here

        self.arm.motion_enable(enable=True)
        self.arm.set_mode(0) # mode 0: position mode

        self.arm.set_state(state=0)

        self.is_radian = is_radian

    # ========= low-level helper =========

    def disconnect(self):
        self.arm.disconnect()

    def _get_tcp_pose(self, is_radian: bool = True):
        """xArm の現在TCP姿勢を [x,y,z,roll,pitch,yaw] で返す"""
        code, pose = self.arm.get_position(is_radian=is_radian)
        if code != 0:
            raise RuntimeError(f"get_position failed, code={code}")
        return pose[:6]
    
    def _get_joint_angle(self, is_radian: bool = True):
        code, angles = self.arm.get_servo_angle(is_radian=is_radian)  # angles: list（7軸なら7要素）
        if code != 0:
            raise RuntimeError(f"get_servo_angle failed, code={code}")

        if not isinstance(angles, (list, tuple, np.ndarray)):
            raise RuntimeError(
                f"invalid servo angle response: {angles!r}"
            )

        if len(angles) < 7:
            raise RuntimeError(
                f"servo angle response has too few elements: {angles!r}"
            )

        return list(angles[:7])
        

    def _moveJ(self, joints, velocity, acceleration, asynchronous: bool = False):
        """URの moveJ 相当: joint space point-to-point"""
        wait = not asynchronous
        # joints は rad 単位で渡す想定
        return self.arm.set_servo_angle(
            angle=joints,
            speed=velocity,
            mvacc=acceleration,
            is_radian=True,
            wait=wait,
        )

    def _moveL(self, pose, velocity, acceleration, asynchronous: bool = False):
        """URの moveL 相当: TCP直線補間"""
        wait = not asynchronous
        x, y, z, roll, pitch, yaw = pose
        return self.arm.set_position(
            x=x,
            y=y,
            z=z,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            speed=velocity,
            mvacc=acceleration,
            is_radian=True,   # rpy は rad
            wait=wait,
            relative=False,
        )

    # ========= public helper =========

    def get_tcp_pose(self, is_radian: bool = True):
        """現在のTCP姿勢を取得 (デバッグ用)"""
        return self._get_tcp_pose(is_radian=is_radian)
    
    def get_joint_angle(self, is_radian: bool = True):
        """現在の関節角を取得 (デバッグ用)"""
        return self._get_joint_angle(is_radian=is_radian)

    # ========= UR版 moveJ_* の移植 =========


    def moveJ_to_capture_right(self,
                        velocity: float = J_VEL_1,
                        acceleration: float = J_ACC_1,
                        asynchronous: bool = False):
        joints_deg = CAPTURE_RIGHT
        joints_rad = convert.deg_to_rad(joints_deg)
        return self._moveJ(joints_rad, velocity, acceleration, asynchronous)
    
    def moveJ_to_capture_left(self,
                        velocity: float = J_VEL_1,
                        acceleration: float = J_ACC_1,
                        asynchronous: bool = False):
        joints_deg = CAPTURE_LEFT
        joints_rad = convert.deg_to_rad(joints_deg)
        return self._moveJ(joints_rad, velocity, acceleration, asynchronous)

    def moveJ_to_capture_right_strage(self,
                        velocity: float = J_VEL_1,
                        acceleration: float = J_ACC_1,
                        asynchronous: bool = False):
        joints_deg = CAPTURE_RIGHT_STRAGE
        joints_rad = convert.deg_to_rad(joints_deg)
        return self._moveJ(joints_rad, velocity, acceleration, asynchronous)
    


    def moveL_tcp_z_offset(self,
                        dz_mm: float,
                        velocity: float = 150,
                        acceleration: float = 100,
                        asynchronous: bool = False):
        """
        棚段ごとのTCP Z微調整（相対移動）。
        dz_mm: mm単位の相対オフセット
        """

        dz_mm = float(dz_mm)

        print(f"[TCP Z OFFSET] dz = {dz_mm:.2f} mm")

        return self.moveL_relative(
            [0.0, 0.0, dz_mm, 0.0, 0.0, 0.0],
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )



    
    def moveJ_to_init_Q_DEG(self,
                        velocity: float = J_VEL_1,
                        acceleration: float = J_ACC_1,
                        asynchronous: bool = False):
        """UR版 moveJ_to_init_Q"""
        joints_deg = INIT_Q_DEG 
        joints_rad = convert.deg_to_rad(joints_deg)
        return self._moveJ(joints_rad, velocity, acceleration, asynchronous)

    def moveJ_to_barcode(self,
                        velocity: float = J_VEL_1,
                        acceleration: float = J_ACC_1,
                        asynchronous: bool = False):
        joints_deg = BARCODE_Q_A5
        joints_rad = convert.deg_to_rad(joints_deg)
        return self._moveJ(joints_rad, velocity, acceleration, asynchronous)
    # def moveJ_to_init_Q_offset(self,
    #                            velocity: float = J_VEL_1,
    #                            acceleration: float = J_ACC_1,
    #                            asynchronous: bool = False):
    #     """元のコメントアウトされていた offset版を一応移植"""
    #     joints_deg = INIT_Q_A5_OFFSET
    #     joints_rad = convert.deg_to_rad(joints_deg)
    #     return self._moveJ(joints_rad, velocity, acceleration, asynchronous)

    # ========= UR版 moveL_* の移植 =========

    def moveL_to_init_pose(self,
                           pose=None,
                           velocity: float = TCP_VEL_1,
                           acceleration: float = TCP_ACC_1,
                           asynchronous: bool = False):
        """
        初期TCP姿勢へ直線移動。
        UR版では pose=INIT_TCP_POSE_A5 をそのまま渡していたが、
        ここでは pos[mm], rpy[deg] -> pos[mm], rpy[rad] に変換して使う。
        """
        if pose is None:
            pos = INIT_TCP_POSE_A5[:3]
            rpy_deg = INIT_TCP_POSE_A5[3:]
            rpy_rad = convert.deg_to_rad(rpy_deg)
            pose = list(pos) + list(rpy_rad)
            #print("djoint=",pose)
        return self._moveL(pose, velocity, acceleration, asynchronous)

    def moveL_relative(self,
                   next_pose_relative: list,
                   velocity: float = TCP_VEL_1,
                   acceleration: float = TCP_ACC_1,
                   asynchronous: bool = False): # TODO 公式のrelative関数使用したほうが良いかと
        """
        現在TCP姿勢 + 差分(next_pose_relative) に moveL
        next_pose_relative = [dx, dy, dz, droll, dpitch, dyaw]
        """
        curr_pose = self._get_tcp_pose(is_radian=True)
        print(curr_pose)
        next_pose = [a + b for a, b in zip(curr_pose, next_pose_relative)]
        print(next_pose)
        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    
    def moveJ_relative(
                self,
                djoints: list[float],
                velocity: float = J_VEL_1,
                acceleration: float= J_ACC_1,
                asynchronous: bool = False,
                ):
        """現在関節角 + 差分(djoints) に moveJ（rad）"""
        print("djoint=",djoints)
        curr_angle = self._get_joint_angle(is_radian=True)
        target = [c + d for c, d in zip(curr_angle, djoints)]
        return self._moveJ(target, velocity, acceleration, asynchronous)

    @staticmethod
    def culc_pos_relative_from_dy(dy: float):
        """
        画像座標→カメラ座標の結果から算出した，ハンドの y 方向移動量。
        UR版 culc_pos_relative_from_dy の移植。
        """
        pose_relative = [0.0, dy, 0.0, 0.0, 0.0, 0.0]
        return pose_relative

    def moveL_to_retrieval_pose(self,
                                dy: float,
                                d_roll: float,
                                velocity: float = TCP_VEL_1,
                                acceleration: float = TCP_ACC_1,
                                asynchronous: bool = False):
        """
        UR版 moveL_to_retrieval_pose の移植。
        - y方向に dy だけ平行移動
        - roll に d_roll (rad) だけ加算
        """
        curr_pose = self._get_tcp_pose(is_radian=True)

        # 位置成分の更新
        pos_relative = [0.0, dy, 0.0, 0.0, 0.0, 0.0]
        print('pos_relative : ', pos_relative)
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]

        # RPY の roll を加算 (curr_pose[3:] はすでに rpy(rad) 前提)
        next_pose[3] += d_roll

        return self._moveL(next_pose, velocity, acceleration, asynchronous)

    def moveL_rot_relative(self,
                       d_roll: float,
                       velocity: float = TCP_VEL_1,
                       acceleration: float = TCP_ACC_1,
                       asynchronous: bool = False):
        """
        roll だけを d_roll (rad) 変化させる moveL。
        UR版 moveL_rot_relative の移植。
        """
        curr_pose = self._get_tcp_pose(is_radian=True)
        next_pose = list(curr_pose)
        next_pose[3] += d_roll
        return self._moveL(next_pose, velocity, acceleration, asynchronous)

    def moveL_to_2nd_pos(self,
                         velocity: float = TCP_VEL_1,
                         acceleration: float = TCP_ACC_1,
                         asynchronous: bool = False):
        """
        SECOND_POSE_DX だけ x 方向に寄る。
        UR版 moveL_to_2nd_pos の移植。
        """
        curr_pose = self._get_tcp_pose(is_radian=True)
        next_pose = list(curr_pose)
        next_pose[0] += SECOND_POSE_DX
        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    
    def move_to_target_xyz_and_roll(
        self,
        p_robot_mm: np.ndarray,
        d_roll_rad: float,
        side: str,
        sleep_s: float = 0.02,
        velocity: float = TCP_VEL_1,
        acceleration: float = TCP_ACC_1,
        pos_tol_mm: float = 1.0,
        diagnostic_callback=None,
    ):
        p_robot_mm = np.asarray(p_robot_mm, dtype=np.float64).reshape(3)
        y = p_robot_mm[1]
        x_offset_mm = -15

        calib_y_offset_mm = 0
        calib_x_offset_mm = 0
        calib_rotate_y_offset = 0.0
        #
        # if side == "right":
        #     calib_trans_y_offset = 2e-5 * y**2 + 0.0307 * y + 7.9037
        #     calib_x_offset_mm = 1e-4 * y**2 + 0.0999 * y + 26.224
        #     if -330 <= y :
        #         du = -2.3984 * d_roll_rad - 0.9173
        #         calib_rotate_y_offset = du / np.cos(d_roll_rad)
        #     calib_y_offset_mm = calib_trans_y_offset + calib_rotate_y_offset

        if side == "right":
            calib_trans_y_offset = 0.0056*y + 0.4879
            calib_x_offset_mm = 7e-5*y**2 + 0.0691*y + 18.852

            # -300 ～ -200 mm の範囲だけ追加補正
            if -300 <= y <= -200:
                correction = -1.5 * (1 - ((y + 250) / 50)**2)
                calib_trans_y_offset += correction

            du = 4.1523 * d_roll_rad + 0.3206
            calib_rotate_y_offset = du / np.cos(d_roll_rad)
            calib_y_offset_mm = calib_trans_y_offset + calib_rotate_y_offset


        elif side == "left":
            pass
        else:
            raise ValueError("side must be 'right' or 'left'")

        curr = self.get_tcp_pose(is_radian=True)



        target_pose = [
            float(p_robot_mm[0] + x_offset_mm + calib_x_offset_mm),
            float(p_robot_mm[1] + calib_y_offset_mm ),#+ 1.5),
            float(p_robot_mm[2]),
            float(curr[3] + d_roll_rad ),
            float(curr[4]),
            float(curr[5]),
        ]


        print("\n========== ABS TARGET MOVE ==========")
        print("[target pose]")
        print(
            f"X={target_pose[0]:.2f} mm, "
            f"Y={target_pose[1]:.2f} mm, "
            f"Z={target_pose[2]:.2f} mm, "
            f"roll={target_pose[3]:.4f}, "
            f"pitch={target_pose[4]:.4f}, "
            f"yaw={target_pose[5]:.4f}"
        )

        ret = self._moveL(
            target_pose,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=False,
        )

        time.sleep(sleep_s)

        after = self.get_tcp_pose(is_radian=True)
        after_xyz = np.array(after[:3], dtype=np.float64)
        target_xyz = np.array(target_pose[:3], dtype=np.float64)

        err_xyz = target_xyz - after_xyz
        err_norm = float(np.linalg.norm(err_xyz))

        print("[after pose]")
        print(
            f"X={after[0]:.2f} mm, "
            f"Y={after[1]:.2f} mm, "
            f"Z={after[2]:.2f} mm, "
            f"roll={after[3]:.4f}, "
            f"pitch={after[4]:.4f}, "
            f"yaw={after[5]:.4f}"
        )

        print("[position error]")
        print(
            f"dX={err_xyz[0]:.2f} mm, "
            f"dY={err_xyz[1]:.2f} mm, "
            f"dZ={err_xyz[2]:.2f} mm, "
            f"|e|={err_norm:.2f} mm"
        )

        if err_norm <= pos_tol_mm:
            print(f"[OK] reached target within {pos_tol_mm:.2f} mm")
        else:
            print(f"[WARN] target error is larger than tolerance: {err_norm:.2f} mm")

        print("=====================================\n")

        if diagnostic_callback is not None:
            orientation_error_rad = np.arctan2(
                np.sin(
                    np.asarray(target_pose[3:], dtype=np.float64)
                    - np.asarray(after[3:], dtype=np.float64)
                ),
                np.cos(
                    np.asarray(target_pose[3:], dtype=np.float64)
                    - np.asarray(after[3:], dtype=np.float64)
                ),
            )
            try:
                diagnostic_callback(
                    {
                        "final_grasp_target_pose": list(target_pose),
                        "commanded_tcp_pose": list(target_pose),
                        "actual_tcp_pose_after_motion": [
                            float(value) for value in after
                        ],
                        "command_minus_actual": {
                            "position_mm": err_xyz.tolist(),
                            "position_norm_mm": err_norm,
                            "orientation_rad": orientation_error_rad.tolist(),
                            "orientation_deg": np.degrees(
                                orientation_error_rad
                            ).tolist(),
                        },
                        "approach_pose_before_motion": [
                            float(value) for value in curr
                        ],
                        "approach_offsets_mm": {
                            "fixed_x": float(x_offset_mm),
                            "right_translation_x": float(calib_x_offset_mm),
                            "right_translation_y_plus_roll": float(
                                calib_y_offset_mm
                            ),
                            "right_roll_y_component": float(
                                calib_rotate_y_offset
                            ),
                        },
                        "approach_side": side,
                        "approach_sdk_return": ret,
                    }
                )
            except Exception as exc:
                print(
                    "[ROC POSITION DIAGNOSTICS] post-motion logging failed: "
                    f"{exc}"
                )

        return ret



    def moveL_to_2nd_pos_with_offset(self,
                                     velocity: float = TCP_VEL_1,
                                     acceleration: float = TCP_ACC_1,
                                     asynchronous: bool = False):
        """
        x 方向に SECOND_POSE_DX, z 方向に Z_OFFSET を加える版。
        """
        curr_pose = self._get_tcp_pose(is_radian=True)
        next_pose = list(curr_pose)
        next_pose[0] += SECOND_POSE_DX
        next_pose[2] += Z_OFFSET
        return self._moveL(next_pose, velocity, acceleration, asynchronous)

    def moveL_to_insert_right(self,
                        velocity: float = TCP_VEL_1,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):

        next_pose_relative = [INSERT_DX, 0.0, 0.0, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )

    def moveL_to_insert_left(self,
                        velocity: float = TCP_VEL_1,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        """
        INSERT_DX だけ x 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        next_pose_relative = [-INSERT_DX, 0.0, 0.0, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )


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
        insert_dx_mm: float = INSERT_DX,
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
        current_log = []   

        # ==================================================
        # 電流ログ保存
        # ==================================================
        def save_current_log(result_reason):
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
        insert_dx_mm = float(insert_dx_mm)

        if not math.isfinite(insert_dx_mm) or insert_dx_mm <= 0:
            raise ValueError("Invalid insert_dx_mm")

        if side == "right":
            dx = insert_dx_mm
            insertion_label = "右側書架への挿入"

        else:
            dx = -insert_dx_mm
            insertion_label = "左側書架への挿入"

        print(
            f"[HAND INSERT] "
            f"side={side}, dX={dx:+.2f} mm"
        )

        result = self.moveL_relative(
            [dx, 0.0, 0.0, 0.0, 0.0, 0.0],
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=True,
        )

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


    def moveL_z_offset(self,
                        z_offset: float,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        """
        INSERT_DX だけ x 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        next_pose_relative = [0.0, 0.0, z_offset, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )

    def moveL_y_offset(self,
                        y_offset: float,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = True):
        """
        INSERT_DX だけ x 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        next_pose_relative = [0.0, y_offset,0.0, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )

    def start_joint_current_log(self, log_dir, roll_deg=None,
                                sample_interval: float = 0.02):
        """把持・取り出し中の全関節電流の記録を開始する"""
        return JointCurrentLogger(
            self.arm, log_dir, roll_deg, sample_interval
        ).start()

    def moveL_post_grasp_right(self,
                         velocity: float = TCP_VEL_1,
                         acceleration: float = TCP_ACC_1,
                         asynchronous: bool = False):

        curr_pose = self._get_tcp_pose(is_radian=True)
        next_pose = list(curr_pose)
        next_pose[0] -= RETRIEVAL_DX
        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    
    def moveL_post_grasp_left(self,
                         velocity: float = TCP_VEL_1,
                         acceleration: float = TCP_ACC_1,
                         asynchronous: bool = False):

        curr_pose = self._get_tcp_pose(is_radian=True)
        next_pose = list(curr_pose)
        next_pose[0] += RETRIEVAL_DX
        return self._moveL(next_pose, velocity, acceleration, asynchronous)


    def pass_poll(self,
                  target_pose: list,
                  velocity: float = TCP_VEL_2,
                  acceleration: float = TCP_ACC_1,
                  asynchronous: bool = False):
        """
        INSERT_DZ だけ Z 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        curr_pose = self.get_tcp_pose(is_radian=True)
        next_pose_relative = [t - c for t, c in zip(target_pose, curr_pose)]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        ) 
    def distant_hand(self,
                            velocity: float = J_VEL_1,
                            acceleration: float = J_ACC_1,
                            asynchronous: bool = False):
            """
            Joint6だけ回転
            """
            djoint = [0.0, 0.0, 0.0, 0.0, 0.0, DISTANCE_BOOKSHELF, 0.0]
            return self.moveJ_relative(
                djoint,
                velocity=velocity,
                acceleration=acceleration,
                asynchronous=asynchronous,
            )
    def rotate_hand(self,
                            velocity: float = J_VEL_1,
                            acceleration: float = J_ACC_1,
                            asynchronous: bool = False):
            """
            Joint7だけ回転
            """
            djoint = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, DISTANCE_BOOKSHELF]
            return self.moveJ_relative(
                djoint,
                velocity=velocity,
                acceleration=acceleration,
                asynchronous=asynchronous,
            )
    #進行方向左側の書架のみ，もしかしたら両方使えるかも
    def switch_gripper_pose(self,
                        joints_deg: list,
                        velocity: float = 0.5,
                        acceleration: float = 1.0,
                        asynchronous: bool = False
                        ):
        curr_joint = self.get_joint_angle(is_radian=True)
        target_rad = convert.deg_to_rad(joints_deg)
        djoint = [t - c for t, c in zip(target_rad, curr_joint)]
        return self.moveJ_relative(djoint, velocity, acceleration, asynchronous)
    
    
    
    def insert_container(self,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        """
        INSERT_DZ だけ Z 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        next_pose_relative = [0.0, 0.0, INSERT_CONTAINER, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )
            
    def distant_container(self,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        """
        INSERT_DZ だけ Z 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        next_pose_relative = [0.0, 0.0, -INSERT_CONTAINER, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )
    def container_offset(self,
                        container_offset : float,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        """
        TCPの +X 方向へ前後にスライド
        INSERT_DZ だけ Z 方向に直線移動。
        UR版 moveL_to_insert の移植。
        """
        next_pose_relative = [container_offset, 0.0, 0.0, 0.0, 0.0, 0.0]
        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )
    
   
# Storage -----------------------------------------------------------------------------------------------------------------------------
    def moveL_to_storage_insert_z(
        self,
        velocity: float = TCP_VEL_1,
        acceleration: float = TCP_ACC_2,
        asynchronous: bool = False,
        *,
        last_book: bool = False,
    ):
        if type(last_book) is not bool:
            raise TypeError("last_book must be bool")
        insert_dz = INSERT_DZ + (LAST_BOOK_EXTRA_Z_MM if last_book else 0.0)
        if not math.isfinite(insert_dz) or insert_dz <= 0:
            raise ValueError("Invalid insertion depth")
        insert_dx = insert_dz * (4.0 / 15.0)

        next_pose_relative = [
            +insert_dx,
            0.0,
            -insert_dz,
            0.0,
            0.0,
            0.0,
        ]

        print(
            f"[STORAGE INSERT XZ] last_book={last_book} "
            f"dX={insert_dx:+.2f} mm, "
            f"dZ={-insert_dz:+.2f} mm"
        )

        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )


    def moveL_to_storage_retract_z(
        self,
        velocity: float = 250,
        acceleration: float = 100,
        asynchronous: bool = False,
    ):
        """
        入庫用引き抜き。
        Z方向へ INSERT_DZ + 50 mm 戻し、
        そのZ移動量の4/15だけ -X方向へ同時移動する。
        """

        retract_dz = INSERT_DZ + 90.0
        retract_dx = retract_dz * (4.0 / 15.0)

        next_pose_relative = [
            -retract_dx,
            0.0,
            +retract_dz,
            0.0,
            0.0,
            0.0,
        ]

        print(
            f"[STORAGE RETRACT XZ] "
            f"dX={-retract_dx:+.2f} mm, "
            f"dZ={retract_dz:+.2f} mm"
        )

        return self.moveL_relative(
            next_pose_relative,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )

    def moveL_to_storage_insert_z_with_current_monitor(
            self,
            retry_capture_pose,
            retry_reaching_x_mm: float,
            velocity: float = TCP_VEL_1,
            acceleration: float = TCP_ACC_2,
            j1_threshold: float = 2.8,
            j2_threshold: float = 5.6,
            required_count: int = 1,
            sample_interval: float = 0.02,
            timeout: float = 10.0,
            retry_x_offset_mm: float = 0.0,
            retry_move_speed: float = 120.0,
            retry_move_acceleration: float = 80.0,
            log_dir=None,
            roll_deg=None,
            j2_drop_threshold: float = 1.0,
            j4_drop_threshold: float = 0.8,
        *,
        last_book: bool = False,
        retry_cancelled=None,
    ):
        """
        入庫用 -Z 挿入 + J1/J2上限・J2/J4低下監視

        電流閾値超過時:
          1. 挿入停止
          2. position modeへ復帰
          3. コンテナ撮影姿勢をベースにする
          4. Xだけ認識後のリーチングXへ置換
          5. その姿勢へMoveLで退避

        retry target:
            X     = retry_reaching_x_mm
            Y     = capture_pose Y
            Z     = capture_pose Z
            Roll  = capture_pose Roll
            Pitch = capture_pose Pitch
            Yaw   = capture_pose Yaw
        """

        import math
        import time

        arm = self.arm

        current_log = []
        start_time = None
        log_origin = time.monotonic()
        result_reason = "exception"
        result_detail = ""
        baseline = None

        def record_current(event, currents=None, *, error_code=None, moving=None):
            # Cached SDK report only; no additional controller requests.
            if log_dir is None:
                return
            try:
                values = list(arm.currents if currents is None else currents)
                values = [float(v) for v in values[:7]]
                values += [None] * (7 - len(values))
            except Exception:
                values = [None] * 7
            now = time.monotonic()
            current_log.append([
                now - log_origin,
                None if start_time is None else now - start_time,
                event, getattr(arm, "state", None),
                getattr(arm, "error_code", None) if error_code is None else error_code,
                getattr(arm, "warn_code", None),
                moving, j1_threshold, j2_threshold, required_count, sample_interval,
                *values,
                *[None if v is None else abs(v) for v in values],
                *[None if baseline is None or v is None or baseline[n] is None
                  else v - baseline[n] for n, v in enumerate(values)],
                j2_drop_threshold, j4_drop_threshold,
                None if baseline is None or values[1] is None else baseline[1] - values[1],
                None if baseline is None or values[3] is None else baseline[3] - values[3],
            ])

        def save_current_log():
            if log_dir is None:
                return
            import csv
            from datetime import datetime
            log_dir_path = Path(log_dir)
            log_dir_path.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            csv_path = log_dir_path / f"joint_current_log_{ts}.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "elapsed_log_sec", "elapsed_insert_sec", "event", "state",
                    "error_code", "warn_code", "moving", "j1_threshold_A",
                    "j2_threshold_A", "required_count", "sample_interval_sec",
                    *[f"j{n}_current_A" for n in range(1, 8)],
                    *[f"j{n}_abs_A" for n in range(1, 8)],
                    *[f"j{n}_delta_A" for n in range(1, 8)],
                    "j2_drop_threshold_A", "j4_drop_threshold_A",
                    "j2_drop_A", "j4_drop_A",
                    "roll_deg", "result", "detail",
                ])
                for row in current_log:
                    writer.writerow([*row, roll_deg, result_reason, result_detail])
            print(f"[CURRENT LOG] saved: {csv_path} ({len(current_log)} rows)")

        # ==================================================
        # 入力確認
        # ==================================================
        if arm is None or not arm.connected:
            raise RuntimeError(
                "xArmに接続されていません"
            )

        for name, value in (
                ("j1_threshold", j1_threshold),
                ("j2_threshold", j2_threshold),
                ("j2_drop_threshold", j2_drop_threshold),
                ("j4_drop_threshold", j4_drop_threshold),
                ("sample_interval", sample_interval),
                ("timeout", timeout),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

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
                "[x, y, z, roll, pitch, yaw]"
                "の6要素にしてください"
            )

        capture_pose = [
            float(v)
            for v in retry_capture_pose
        ]

        if not all(
                math.isfinite(v)
                for v in capture_pose
        ):
            raise ValueError(
                f"retry_capture_poseが不正です: "
                f"{retry_capture_pose}"
            )

        retry_reaching_x_mm = float(
            retry_reaching_x_mm
        )

        retry_x_offset_mm = float(
            retry_x_offset_mm
        )

        if not math.isfinite(
                retry_reaching_x_mm
        ):
            raise ValueError(
                "retry_reaching_x_mmが不正です: "
                f"{retry_reaching_x_mm}"
            )

        # ==================================================
        # SDK戻り値確認
        # ==================================================
        def check_result(
                label,
                result,
        ):
            if result is None:
                return

            if isinstance(result, int):
                code = result

            elif isinstance(
                    result,
                    (tuple, list),
            ):
                if len(result) == 0:
                    code = 0
                else:
                    code = int(
                        result[0]
                    )

            else:
                code = 0

            if code != 0:
                raise RuntimeError(
                    f"{label}失敗: "
                    f"code={code}, "
                    f"result={result}"
                )

        # ==================================================
        # J1電流
        # ==================================================
        def get_joint_currents():
            raw = arm.currents
            if raw is None or len(raw) < 7:
                raise RuntimeError(f"関節電流を取得できません: {raw}")
            currents = [float(v) for v in raw[:7]]
            if not all(math.isfinite(v) for v in currents):
                raise RuntimeError(f"関節電流値が不正です: {currents}")
            return currents

        # ==================================================
        # 停止
        # ==================================================
        def stop_motion():
            record_current("stop_command")
            result = arm.set_state(4)

            check_result(
                "入庫挿入停止",
                result,
            )

            time.sleep(0.2)

        # ==================================================
        # STOP解除
        # ==================================================
        def require_retry_clear():
            if (not arm.connected or (retry_cancelled is not None and retry_cancelled())):
                raise RuntimeError("Retry cancelled or disconnected")
            err, warn = self.get_err_warn()
            if err or warn:
                raise RuntimeError(f"Retry prohibited: err={err}, warn={warn}")

        def restart_position_control():
            require_retry_clear()
            if self.get_state() != 4:
                raise RuntimeError("Expected commanded stop was not confirmed")
            check_result(
                "motion_enable",
                arm.motion_enable(
                    enable=True
                ),
            )

            require_retry_clear()
            check_result(
                "set_mode",
                arm.set_mode(0),
            )

            require_retry_clear()
            check_result(
                "set_state",
                arm.set_state(0),
            )

            time.sleep(0.2)

            if arm.error_code != 0:
                raise RuntimeError(
                    "停止後にxArmエラー: "
                    f"error_code={arm.error_code}"
                )

        # ==================================================
        # 入庫retry姿勢
        # ==================================================
        def move_to_retry_recognition_pose():

            if arm.error_code != 0 or not arm.connected:
                raise RuntimeError("Controller error: automatic retreat prohibited")
            restart_position_control()

            current_pose = [
                float(v)
                for v in self.get_tcp_pose(
                    is_radian=True
                )
            ]

            # ★ コンテナ撮影姿勢をベース
            retry_target_pose = list(
                capture_pose
            )

            # ★ Xだけリーチング時の値に置換
            retry_target_pose[0] = (
                    retry_reaching_x_mm
                    + retry_x_offset_mm
            )

            print("")
            print(
                "========== STORAGE RETRY =========="
            )

            print(
                "[CURRENT] "
                f"X={current_pose[0]:.2f}, "
                f"Y={current_pose[1]:.2f}, "
                f"Z={current_pose[2]:.2f}"
            )

            print(
                "[CAPTURE BASE] "
                f"X={capture_pose[0]:.2f}, "
                f"Y={capture_pose[1]:.2f}, "
                f"Z={capture_pose[2]:.2f}"
            )

            print(
                "[REACHING X] "
                f"{retry_reaching_x_mm:.2f} mm"
            )

            print(
                "[RETRY TARGET] "
                f"X={retry_target_pose[0]:.2f}, "
                f"Y={retry_target_pose[1]:.2f}, "
                f"Z={retry_target_pose[2]:.2f}"
            )

            require_retry_clear()
            if self.get_state() != 2:
                raise RuntimeError("Retry requires idle arm")
            result = self._moveL(
                retry_target_pose,
                velocity=retry_move_speed,
                acceleration=retry_move_acceleration,
                asynchronous=False,
            )

            check_result(
                "入庫retry姿勢移動",
                result,
            )

            time.sleep(0.2)

            return retry_target_pose

        try:
            # ==================================================
            # 電流レポート
            # ==================================================
            check_result(
                "電流レポート設定",
                arm.set_report_tau_or_i(1),
            )

            time.sleep(0.2)

            # ==================================================
            # -Z挿入開始
            # ==================================================
            # ログ保存の有無によらず、挿入前の基準電流を必ず取得
            baseline = get_joint_currents()
            print(f"[STORAGE INSERT] J2 baseline={baseline[1]:+.3f} A", flush=True)
            if arm.error_code != 0 or arm.state in (3, 4, 5):
                raise RuntimeError("xArmが停止状態または異常状態です")
            record_current("baseline", baseline)
            start_time = time.monotonic()
            record_current("insert_command")
            result = (
                self.moveL_to_storage_insert_z(
                    last_book=last_book,
                    velocity=velocity,
                    acceleration=acceleration,
                    asynchronous=True,
                )
            )

            check_result(
                "入庫Z挿入",
                result,
            )

            record_current("insert_command_return")
            monitor_start_time = time.monotonic()

            j1_trigger_count = 0
            j2_trigger_count = 0
            j2_drop_count = 0
            j4_drop_count = 0
            moving_detected = False

            max_j1_current_abs = 0.0
            max_j2_current_abs = 0.0

            # ==================================================
            # 電流監視
            # ==================================================
            while True:

                elapsed = (
                        time.monotonic()
                        - monitor_start_time
                )

                if not arm.connected:
                    raise RuntimeError(
                        "xArmとの接続が切断されました"
                    )

                error_code_before_stop = arm.error_code
                if error_code_before_stop != 0:
                    record_current("controller_error", error_code=error_code_before_stop)
                    stop_motion()
                    raise RuntimeError(
                        "入庫挿入中にxArmエラー: "
                        f"error_code={error_code_before_stop}"
                    )

                if arm.state in (3, 4, 5):
                    record_current("controller_stopped")
                    raise RuntimeError(f"xArm stopped externally: state={arm.state}")

                currents = get_joint_currents()
                j1_current, j2_current, j4_current = currents[0], currents[1], currents[3]
                j2_drop = baseline[1] - j2_current
                j4_drop = baseline[3] - j4_current
                record_current("sample", currents, error_code=error_code_before_stop)

                j1_current_abs = abs(j1_current)
                j2_current_abs = abs(j2_current)

                max_j1_current_abs = max(
                    max_j1_current_abs,
                    j1_current_abs,
                )

                max_j2_current_abs = max(
                    max_j2_current_abs,
                    j2_current_abs,
                )

                # J1
                if j1_current_abs > j1_threshold:
                    j1_trigger_count += 1
                else:
                    j1_trigger_count = 0

                # J2
                if j2_current_abs > j2_threshold:
                    j2_trigger_count += 1
                else:
                    j2_trigger_count = 0

                j1_triggered = (
                        j1_trigger_count
                        >= required_count
                )

                j2_triggered = (
                        j2_trigger_count
                        >= required_count
                )

                # ==================================================
                # 電流超過
                # ==================================================
                j2_drop_count = j2_drop_count + 1 if j2_drop >= j2_drop_threshold else 0
                j4_drop_count = j4_drop_count + 1 if j4_drop >= j4_drop_threshold else 0

                triggers = []
                if j1_triggered:
                    triggers.append("J1")
                if j2_triggered:
                    triggers.append("J2")
                if j2_drop_count >= required_count:
                    triggers.append("J2_DROP")
                if j4_drop_count >= required_count:
                    triggers.append("J4_DROP")

                if triggers:
                    trigger_joint = "+".join(triggers)

                    print(
                        "[STORAGE INSERT] "
                        f"{trigger_joint} 電流閾値超過"
                    )

                    print(
                        f"J1 raw={j1_current:+.3f}, "
                        f"abs={j1_current_abs:.3f}, "
                        f"threshold={j1_threshold:.3f}"
                    )

                    print(
                        f"J2 raw={j2_current:+.3f}, "
                        f"abs={j2_current_abs:.3f}, "
                        f"threshold={j2_threshold:.3f}"
                    )

                    print(f"J2 drop={j2_drop:+.3f}, threshold={j2_drop_threshold:.3f}")
                    print(f"J4 drop={j4_drop:+.3f}, threshold={j4_drop_threshold:.3f}")
                    result_detail = f"{trigger_joint}: J2 drop={j2_drop:.3f}, J4 drop={j4_drop:.3f}"
                    record_current(f"threshold_{trigger_joint}", currents)
                    # 本体側の停止・異常を検知した場合は自動復帰しない
                    if arm.error_code != 0 or arm.state in (3, 4, 5):
                        raise RuntimeError("Controller stopped before software current stop")
                    require_retry_clear()
                    if self.get_state() not in (1, 2):
                        raise RuntimeError("Unexpected state before software stop")
                    result_reason = "current_threshold"
                    stop_motion()

                    retry_target_pose = (
                        move_to_retry_recognition_pose()
                    )

                    return {
                        "ok": False,
                        "reason": "current_threshold",

                        # どの関節で止まったか
                        "trigger_joint": trigger_joint,
                        "j2_drop_A": float(j2_drop),
                        "j4_drop_A": float(j4_drop),
                        "j4_current": float(j4_current),

                        # J1
                        "j1_current": float(
                            j1_current
                        ),
                        "j1_current_abs": float(
                            j1_current_abs
                        ),
                        "max_j1_current_abs": float(
                            max_j1_current_abs
                        ),

                        # J2
                        "j2_current": float(
                            j2_current
                        ),
                        "j2_current_abs": float(
                            j2_current_abs
                        ),
                        "max_j2_current_abs": float(
                            max_j2_current_abs
                        ),

                        "retry_target_pose": (
                            retry_target_pose
                        ),
                        "retry_target_x_mm": float(
                            retry_target_pose[0]
                        ),
                    }

                # ==================================================
                # 動作完了確認
                # ==================================================
                moving_result = (
                    arm.get_is_moving()
                )

                if isinstance(
                        moving_result,
                        bool,
                ):
                    moving = (
                        moving_result
                    )

                elif (
                        isinstance(
                            moving_result,
                            (tuple, list),
                        )
                        and len(
                    moving_result
                ) >= 2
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

                if arm.error_code != 0 or arm.state in (3, 4, 5):
                    record_current("controller_stopped", moving=moving)
                    raise RuntimeError("Controller stopped during insertion")

                if moving is True:
                    moving_detected = True

                if (
                        moving_detected
                        and moving is False
                ):
                    result_reason = "completed"
                    record_current("motion_completed", moving=False)
                    return {
                        "ok": True,
                        "reason": "completed",
                        "max_j1_current_abs": float(
                            max_j1_current_abs
                        ),
                        "max_j2_current_abs": float(
                            max_j2_current_abs
                        ),
                    }

                # 短い移動でmoving=Trueを
                # 取り逃した場合
                if (
                        elapsed >= 1.0
                        and not moving_detected
                        and moving is False
                ):
                    result_reason = "completed"
                    record_current("motion_completed", moving=False)
                    return {
                        "ok": True,
                        "reason": "completed",
                        "max_j1_current_abs": float(
                            max_j1_current_abs
                        ),
                        "max_j2_current_abs": float(
                            max_j2_current_abs
                        ),
                    }

                if elapsed >= timeout:
                    result_reason = "timeout"
                    record_current("timeout")
                    stop_motion()

                    return {
                        "ok": False,
                        "reason": "timeout",
                        "max_j1_current_abs": float(
                            max_j1_current_abs
                        ),
                        "max_j2_current_abs": float(
                            max_j2_current_abs
                        ),
                    }

                time.sleep(
                    sample_interval
                )
        except BaseException as exc:
            result_reason = "exception"
            result_detail = f"{type(exc).__name__}: {exc}"
            record_current("exception")
            if start_time is not None and arm.connected:
                try:
                    stop_motion()
                except Exception as stop_exc:
                    print(f"[STORAGE STOP ERROR] {stop_exc}")
            raise
        finally:
            try:
                save_current_log()
            except Exception as exc:
                # Logging failure must not mask the original motion exception.
                print(f"[CURRENT LOG ERROR] {type(exc).__name__}: {exc}")

    def moveL_to_storage_pose(self,
                                dy: float,
                                d_roll: float = 0,
                                velocity: float = TCP_VEL_1,
                                acceleration: float = TCP_ACC_1,
                                asynchronous: bool = False):
        """
        UR版 moveL_to_retrieval_pose の移植。
        - y方向に dy だけ平行移動
        - roll に d_roll (rad) だけ加算
        """
        curr_pose = self._get_tcp_pose(is_radian=True)

        # 位置成分の更新
        pos_relative = [0.0, dy, 0.0, 0.0, 0.0, 0.0]
        print('pos_relative : ', pos_relative)
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]

        # RPY の roll を加算 (curr_pose[3:] はすでに rpy(rad) 前提)
        next_pose[3] += d_roll

        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    

    def moveL_to_slide(self, dy: float,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        """
        y方向に dy だけ平行移動
        """
        curr_pose = self._get_tcp_pose(is_radian=True)

        # 位置成分の更新
        pos_relative = [0.0, dy, 0.0, 0.0, 0.0, 0.0]
        print('pos_relative : ', pos_relative)
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]

        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    

    def moveL_to_insert_spacer(self,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):


        curr_pose = self._get_tcp_pose(is_radian=True)
        pos_relative = [SPACER_INSERT_DX, 0.0, 0.0, 0.0, 0.0, 0.0]
        print('pos_relative : ', pos_relative)
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]

        # RPY の roll を加算 (curr_pose[3:] はすでに rpy(rad) 前提)

        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    

    def move_L_to_insert_book_tip(self,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):


        curr_pose = self._get_tcp_pose(is_radian=True)
        pos_relative = [INSERT_BOOK_TIP_DX, 0.0, 0.0, 0.0, 0.0, 0.0]
        print('pos_relative : ', pos_relative)
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]

        # RPY の roll を加算 (curr_pose[3:] はすでに rpy(rad) 前提)

        return self._moveL(next_pose, velocity, acceleration, asynchronous)
    

    def moveL_to_insert_book_full(self,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        curr_pose = self._get_tcp_pose(is_radian=True)
        pos_relative = [INSERT_BOOK_FULL_DX, 0.0, 0.0, 0.0, 0.0, 0.0]
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]
        return self._moveL(next_pose, velocity, acceleration, asynchronous)

    def moveL_to_place_book(self,
                        velocity: float = TCP_VEL_2,
                        acceleration: float = TCP_ACC_2,
                        asynchronous: bool = False):
        curr_pose = self._get_tcp_pose(is_radian=True)
        pos_relative = [0.0, 0.0, PLACE_BOOK_DZ, 0.0, 0.0, 0.0]
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]

        return self._moveL(next_pose, velocity, acceleration, asynchronous)

    def moveL_to_post_storage(self,
                        velocity: float = TCP_VEL_1,
                        acceleration: float = TCP_ACC_1,
                        asynchronous: bool = False):
        """0911 storage retreat: -290 mm X and +5 mm Z, preserving RPY."""
        curr_pose = self._get_tcp_pose(is_radian=True)
        pos_relative = [
            -STORAGE_INSERT,
            0.0,
            -PLACE_BOOK_DZ,
            0.0,
            0.0,
            0.0,
        ]
        next_pose = [a + b for a, b in zip(curr_pose, pos_relative)]
        return self._moveL(next_pose, velocity, acceleration, asynchronous)

    
    def move_to_target_rpy_only(
        self,
        *,
        target_pose_mm_rad: np.ndarray | list,  # [x,y,z,roll,pitch,yaw] xyz[mm], rpy[rad]
        sleep_s: float = 0.02,
        wrap_angle: bool = True,
    ):
        """
        現在の xyz は維持したまま、roll/pitch/yaw だけ target に合わせる
        """
        arm = self
        target = np.asarray(target_pose_mm_rad, dtype=np.float64).reshape(6)

        curr = arm.get_tcp_pose(is_radian=True)  # [mm,mm,mm, roll,pitch,yaw] (想定)
        curr_rpy = np.array(curr[3:6], dtype=np.float64)
        target_rpy = target[3:6]

        drpy = target_rpy - curr_rpy
        if wrap_angle:
            drpy = np.array([_wrap_to_pi(v) for v in drpy], dtype=np.float64)

        print("drpy (deg) =", np.degrees(drpy))

        # xyzは0、rpyだけ動かす（moveL_relative は [dx,dy,dz,droll,dpitch,dyaw]）
        arm.moveL_relative(
            [0.0, 0.0, 0.0, float(drpy[0]), float(drpy[1]), float(drpy[2])],
            asynchronous=False,

        )
        time.sleep(sleep_s)


    def move_to_target_xyz_only(
        self,
        *,
        target_pose_mm_rad: np.ndarray | list,  # [x,y,z,roll,pitch,yaw] xyz[mm], rpy[rad]
        sleep_s: float = 0.02,
    ):
        """
        現在の roll/pitch/yaw は維持したまま、xyz だけ target に合わせる
        """
        arm = self
        target = np.asarray(target_pose_mm_rad, dtype=np.float64).reshape(6)

        curr = arm.get_tcp_pose(is_radian=True)  # [mm,mm,mm, roll,pitch,yaw] (想定)
        curr_xyz = np.array(curr[:3], dtype=np.float64)
        target_xyz = target[:3]

        dxyz = target_xyz - curr_xyz  # [mm]
        print("dxyz =", dxyz)

        # rpyは0、xyzだけ動かす
        arm.moveL_relative(
            [float(dxyz[0]), float(dxyz[1]), float(dxyz[2]), 0.0, 0.0, 0.0],
            asynchronous=False,
        )
        time.sleep(sleep_s)

    
   
# for test --------------------------------------------------------------------------------------------------------
    def moveJ_to_place_for_test(self,
                           velocity: float = J_VEL_1,
                           acceleration: float = J_ACC_1,
                           asynchronous: bool = False):
        """
        テスト用の配置姿勢へ moveJ
        """
        joints_rad = convert.deg_to_rad(PLACING_FOR_TEST_Q)
        return self._moveJ(joints_rad, velocity, acceleration, asynchronous)
    
    def moveL_to_point_m(
        self,
        p_xyz_m,
        *,
        keep_rpy: bool = True,
        rpy_rad=None,                 # keep_rpy=False のとき [roll,pitch,yaw]
        approach_dz_m: float = 0.05,  # まず5cm上へ寄ってから降りる（安全用）
        velocity: float = TCP_VEL_2,
        acceleration: float = TCP_ACC_2,
        asynchronous: bool = False,
    ):
        """
        base座標系の点 p_xyz_m=[x,y,z] (m) へ moveL する（内部で mm に変換して set_position に渡す）。
        """
        # 位置: m -> mm
        x_mm, y_mm, z_mm = p_xyz_m[0], p_xyz_m[1], p_xyz_m[2]   

        # 姿勢: 現在の rpy を維持するか、指定する
        if keep_rpy:
            curr = self._get_tcp_pose(is_radian=True)  # [x,y,z,roll,pitch,yaw] :contentReference[oaicite:3]{index=3}
            roll, pitch, yaw = curr[3], curr[4], curr[5]
        else:
            if rpy_rad is None:
                raise ValueError("rpy_rad must be provided when keep_rpy=False")
            roll, pitch, yaw = map(float, rpy_rad)

        # まず上から寄る（z+dz）→ 目標zへ
        if approach_dz_m is not None and float(approach_dz_m) != 0.0:
            pre_pose = [x_mm, y_mm, z_mm + float(approach_dz_m) * 1000.0, roll, pitch, yaw]
            self._moveL(pre_pose, velocity, acceleration, asynchronous)  # :contentReference[oaicite:4]{index=4}

        pose = [x_mm, y_mm, z_mm, roll, pitch, yaw]
        return self._moveL(pose, velocity, acceleration, asynchronous)  # :contentReference[oaicite:5]{index=5}

    # ========= public generic moveJ =========
    def moveJ(self,
              joints_rad: list,
              velocity: float = J_VEL_1,
              acceleration: float = J_ACC_1,
              asynchronous: bool = False):
        """
        汎用 moveJ（関節角は rad 指定）
        """
        return self._moveJ(
            joints_rad,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=asynchronous,
        )
    # ========= safety / state check =========

    def get_state(self) -> int:
        code, state = self.arm.get_state()
        if code != 0:
            raise RuntimeError(f"get_state failed code={code}")
        return state

    def get_err_warn(self) -> tuple[int, int]:
        """(error_code, warn_code)"""

        code, err_warn = self.arm.get_err_warn_code()

        if code != 0:
            raise RuntimeError(
                f"get_err_warn_code failed code={code}"
            )

        if (
            not isinstance(err_warn, (list, tuple))
            or len(err_warn) < 2
        ):
            raise RuntimeError(
                f"invalid get_err_warn_code response: {err_warn!r}"
            )

        return int(err_warn[0]), int(err_warn[1])

    def ensure_xarm_ok(self, where=""):
        arm = self
        state = arm.get_state()
        err, warn = arm.get_err_warn()

        if state in (4, 5) or err != 0:
            print(
                f"[FATAL] xArm abnormal at {where} | "
                f"state={state}, err={err}, warn={warn}"
            )
            arm.emergency_stop()

        
    def is_motion_enabled(self) -> int:
        code, enabled = self.arm.get_motion_enable()
        if code != 0:
            raise RuntimeError("get_motion_enable failed")
        return enabled
        
    def emergency_stop(self):
        print("[EMERGENCY STOP]")

        try:
            # まず動作停止
            self.arm.set_state(4)  # STOP state
        except Exception as e:
            print("set_state failed:", e)

        try:
            # モーション停止
            self.arm.motion_enable(False)
        except Exception as e:
            print("motion_enable False failed:", e)

        try:
            # もしstop APIがあるなら
            self.arm.stop_lite6()  # ← ない場合は削除
        except Exception:
            pass


    def move_tcp_execute(self, dx: float, executor):

        while not self.move_tcp._client.wait_for_server(timeout_sec=0.1):
            executor.spin_once(timeout_sec=0.1)

        future = self.move_tcp.move_tcp(dx=dx)

        while rclpy.ok() and not future.done():
            executor.spin_once(timeout_sec=0.05)

        goal_handle = future.result()

        if goal_handle is None:
            raise RuntimeError(
                "MoveTCP goal handle is None"
            )

        if not goal_handle.accepted:
            raise RuntimeError("MoveTCP rejected")

        result_future = goal_handle.get_result_async()

        while rclpy.ok() and not result_future.done():
            executor.spin_once(timeout_sec=0.05)

        result = result_future.result().result

        if not result.success:
            raise RuntimeError(f"MoveTCP failed: {result.message}")

        traj = result.trajectory

        # 最終関節角度だけ取得
        final_joint = traj.points[-1].positions

        # moveJモード
        self.arm.set_mode(0)
        self.arm.set_state(0)

        self.moveJ(
            final_joint,
            velocity=0.5,
            acceleration=0.5,
            asynchronous=False
        )

        return True

    def moveJ_to_return_pose_direct(
        self,
        joint_deg=None,
        speed=20,
        mvacc=200,
        wait=True,
    ):
        """
        calibration_valid.py 内だけで使う退避姿勢移動。
        xarm7.py は変更しない。
        joint_deg 単位: deg
        """

        if joint_deg is None:
            joint_deg = INIT_Q_DEG

        print("\n========== RETURN JOINT MOVE ==========")
        print("target joint deg =", joint_deg)
        print("speed =", speed)
        print("mvacc =", mvacc)
        print("=======================================\n")

        # XArm7 が保持している xArm SDK 本体を使用
        sdk_arm = self.arm

        ret = sdk_arm.set_servo_angle(
            angle=joint_deg,
            speed=speed,
            mvacc=mvacc,
            is_radian=False,
            wait=wait,
        )

        print("[return pose ret] =", ret)
        return ret


    # ==========================================================
    # コンテナ最後の1冊専用 固定リーチング
    # ==========================================================
    def move_to_storage_last_book_container(
        self,
        sleep_s: float = 0.02,
        velocity: float = 200.0,
        acceleration: float = 150.0,
        pos_tol_mm: float = 1.0,
    ):
        """
        コンテナ左端に残った最後の1冊に対して、
        教示済みの固定TCP姿勢までリーチングする。
        """

        from scipy.spatial.transform import Rotation

        # ======================================================
        # 固定目標姿勢
        # ======================================================
        target_pose = [
            -244.5,
            399.4,
            -495.5,
            np.deg2rad(-136.4),
            np.deg2rad(-89.1),
            np.deg2rad(49.2),
        ]

        print("\n========== LAST BOOK REACHING ==========")
        print(f"[target pose] {target_pose}")

        # ======================================================
        # 絶対座標MoveL
        # ======================================================
        ret = self._moveL(
            target_pose,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=False,
        )

        if ret != 0:
            raise RuntimeError(
                f"Last book reaching failed: {ret}"
            )

        time.sleep(sleep_s)

        # ======================================================
        # 到達位置確認
        # ======================================================
        after = np.asarray(
            self.get_tcp_pose(is_radian=True),
            dtype=np.float64,
        ).reshape(6)

        if not np.all(np.isfinite(after)):
            raise RuntimeError("Invalid TCP pose")

        err_xyz = np.array(target_pose[:3]) - after[:3]
        err_norm = float(np.linalg.norm(err_xyz))

        target_rot = Rotation.from_euler("xyz", target_pose[3:])
        actual_rot = Rotation.from_euler("xyz", after[3:])

        err_rot = np.degrees(
            (target_rot.inv() * actual_rot).magnitude()
        )

        print(f"[after pose] {after.tolist()}")
        print(f"[position error] {err_norm:.2f} mm")
        print(f"[rotation error] {err_rot:.2f} deg")

        if err_norm > pos_tol_mm or err_rot > 1.0:
            raise RuntimeError(
                "Last book reaching tolerance exceeded"
            )

        print("[OK] Last book reaching completed")
        print("=========================================\n")

        return ret


#コンテナから取り出す場合の挿入
    def move_to_storage_target_xyz_and_roll_container(
        self,
        p_robot_mm: np.ndarray,
        d_roll_rad: float,
        side: str,
        sleep_s: float = 0.02,
        velocity: float = TCP_VEL_1,
        acceleration: float = TCP_ACC_1,
        pos_tol_mm: float = 1.0,
    ):
        """
        入庫専用リーチング。

        出庫用 move_to_target_xyz_and_roll() と同じ構造で、
        入庫用キャリブレーションだけ独立して持つ。

        p_robot_mm:
            認識結果をロボット座標系へ変換した [x, y, z] [mm]

        d_roll_rad:
            認識した傾き [rad]

        side:
            "right" / "left"
        """

        p_robot_mm = np.asarray(
            p_robot_mm,
            dtype=np.float64,
        ).reshape(3)

        # ==================================================
        # 入庫専用キャリブレーション
        # 最初は全部0で実機実験
        # ==================================================
        x_offset_mm = 0.0
        y_offset_mm = 0.0
        z_offset_mm = 12.0
        calib_rad = 0.0

        # ==================================================
        # 現在TCP姿勢
        # ==================================================
        curr = self.get_tcp_pose(
            is_radian=True
        )


        # ==================================================
        # 入庫リーチング目標姿勢
        # ==================================================
        target_pose = [
            float(
                p_robot_mm[0]
                + x_offset_mm
            ),
            float(
                p_robot_mm[1]
                + y_offset_mm
            ),
            float(
                p_robot_mm[2]
                + z_offset_mm
            ),
            float(curr[3]),
            float(np.radians(-79)),
            float(curr[5]+ d_roll_rad +calib_rad),
        ]


        print(
            "\n========== STORAGE ABS TARGET MOVE =========="
        )

        print(
            "[recognition position] "
            f"X={p_robot_mm[0]:.2f} mm, "
            f"Y={p_robot_mm[1]:.2f} mm, "
            f"Z={p_robot_mm[2]:.2f} mm"
        )

        print(
            "[storage calibration] "
            f"dX={x_offset_mm:+.2f} mm, "
            f"dY={y_offset_mm:+.2f} mm, "
            f"dZ={z_offset_mm:+.2f} mm, "
            f"dRoll={np.degrees(calib_rad):+.2f} deg"
        )

        print(
            "[target pose] "
            f"X={target_pose[0]:.2f} mm, "
            f"Y={target_pose[1]:.2f} mm, "
            f"Z={target_pose[2]:.2f} mm, "
            f"roll={target_pose[3]:.4f}, "
            f"pitch={target_pose[4]:.4f}, "
            f"yaw={target_pose[5]:.4f}"
        )


        # ==================================================
        # 絶対座標MoveL
        # 出庫 move_to_target_xyz_and_roll() と同じ方式
        # ==================================================
        ret = self._moveL(
            target_pose,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=False,
        )

        time.sleep(
            sleep_s
        )


        # ==================================================
        # 到達位置確認
        # ==================================================
        after = self.get_tcp_pose(
            is_radian=True
        )

        after_xyz = np.array(
            after[:3],
            dtype=np.float64,
        )

        target_xyz = np.array(
            target_pose[:3],
            dtype=np.float64,
        )

        err_xyz = (
            target_xyz
            - after_xyz
        )

        err_norm = float(
            np.linalg.norm(
                err_xyz
            )
        )


        print(
            "[after pose] "
            f"X={after[0]:.2f} mm, "
            f"Y={after[1]:.2f} mm, "
            f"Z={after[2]:.2f} mm, "
            f"roll={after[3]:.4f}, "
            f"pitch={after[4]:.4f}, "
            f"yaw={after[5]:.4f}"
        )


        print(
            "[position error] "
            f"dX={err_xyz[0]:.2f} mm, "
            f"dY={err_xyz[1]:.2f} mm, "
            f"dZ={err_xyz[2]:.2f} mm, "
            f"|e|={err_norm:.2f} mm"
        )


        if err_norm <= pos_tol_mm:

            print(
                f"[OK] reached target within "
                f"{pos_tol_mm:.2f} mm"
            )

        else:

            print(
                "[WARN] target error is larger "
                f"than tolerance: "
                f"{err_norm:.2f} mm"
            )


        print(
            "=============================================\n"
        )

        return ret


    def move_to_storage_target_xyz_and_roll(
        self,
        p_robot_mm: np.ndarray,
        d_roll_rad: float,
        side: str,
        sleep_s: float = 0.02,
        velocity: float = TCP_VEL_1,
        acceleration: float = TCP_ACC_1,
        pos_tol_mm: float = 1.0,
    ):
        """
        入庫専用リーチング。

        出庫用 move_to_target_xyz_and_roll() と同じ構造で、
        入庫用キャリブレーションだけ独立して持つ。

        p_robot_mm:
            認識結果をロボット座標系へ変換した [x, y, z] [mm]

        d_roll_rad:
            認識した傾き [rad]

        side:
            "right" / "left"
        """

        p_robot_mm = np.asarray(
            p_robot_mm,
            dtype=np.float64,
        ).reshape(3)

        # ==================================================
        # 入庫専用キャリブレーション
        # 最初は全部0で実機実験
        # ==================================================
        x_offset_mm = -120.0
        y_offset_mm = 0.0
        z_offset_mm = 0.0
        calib_rad = 0.0

        # ==================================================
        # 現在TCP姿勢
        # ==================================================
        curr = self.get_tcp_pose(
            is_radian=True
        )


        # ==================================================
        # 入庫リーチング目標姿勢
        # ==================================================
        target_pose = [
            float(
                p_robot_mm[0]
                + x_offset_mm
            ),
            float(
                p_robot_mm[1]
                + y_offset_mm
            ),
            float(
                p_robot_mm[2]
                + z_offset_mm
            ),
            float(curr[3]+ d_roll_rad +calib_rad),
            float(curr[4]),
            float(curr[5]),
        ]


        print(
            "\n========== STORAGE ABS TARGET MOVE =========="
        )

        print(
            "[recognition position] "
            f"X={p_robot_mm[0]:.2f} mm, "
            f"Y={p_robot_mm[1]:.2f} mm, "
            f"Z={p_robot_mm[2]:.2f} mm"
        )

        print(
            "[storage calibration] "
            f"dX={x_offset_mm:+.2f} mm, "
            f"dY={y_offset_mm:+.2f} mm, "
            f"dZ={z_offset_mm:+.2f} mm, "
            f"dRoll={np.degrees(calib_rad):+.2f} deg"
        )

        print(
            "[target pose] "
            f"X={target_pose[0]:.2f} mm, "
            f"Y={target_pose[1]:.2f} mm, "
            f"Z={target_pose[2]:.2f} mm, "
            f"roll={target_pose[3]:.4f}, "
            f"pitch={target_pose[4]:.4f}, "
            f"yaw={target_pose[5]:.4f}"
        )


        # ==================================================
        # 絶対座標MoveL
        # 出庫 move_to_target_xyz_and_roll() と同じ方式
        # ==================================================
        ret = self._moveL(
            target_pose,
            velocity=velocity,
            acceleration=acceleration,
            asynchronous=False,
        )

        time.sleep(
            sleep_s
        )


        # ==================================================
        # 到達位置確認
        # ==================================================
        after = self.get_tcp_pose(
            is_radian=True
        )

        after_xyz = np.array(
            after[:3],
            dtype=np.float64,
        )

        target_xyz = np.array(
            target_pose[:3],
            dtype=np.float64,
        )

        err_xyz = (
            target_xyz
            - after_xyz
        )

        err_norm = float(
            np.linalg.norm(
                err_xyz
            )
        )


        print(
            "[after pose] "
            f"X={after[0]:.2f} mm, "
            f"Y={after[1]:.2f} mm, "
            f"Z={after[2]:.2f} mm, "
            f"roll={after[3]:.4f}, "
            f"pitch={after[4]:.4f}, "
            f"yaw={after[5]:.4f}"
        )


        print(
            "[position error] "
            f"dX={err_xyz[0]:.2f} mm, "
            f"dY={err_xyz[1]:.2f} mm, "
            f"dZ={err_xyz[2]:.2f} mm, "
            f"|e|={err_norm:.2f} mm"
        )


        if err_norm <= pos_tol_mm:

            print(
                f"[OK] reached target within "
                f"{pos_tol_mm:.2f} mm"
            )

        else:

            print(
                "[WARN] target error is larger "
                f"than tolerance: "
                f"{err_norm:.2f} mm"
            )


        print(
            "=============================================\n"
        )

        return ret


def main():
    rclpy.init()

    node = rclpy.create_node("main_node")
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    arm = XArm7(node)
    while not arm.move_tcp._client.wait_for_server(timeout_sec=0.1):
        executor.spin_once(timeout_sec=0.1)

    arm.moveJ_to_init_Q_DEG(asynchronous=False)

    future = arm.move_tcp.move_tcp(dx=-0.05)

    while rclpy.ok() and not future.done():
        executor.spin_once(timeout_sec=0.1)

    goal_handle = future.result()

    if goal_handle is None:
        raise RuntimeError(
            "MoveTCP goal handle is None"
        )

    if not goal_handle.accepted:
        raise RuntimeError("MoveTCP rejected")

    result_future = goal_handle.get_result_async()
    while rclpy.ok() and not result_future.done():
        executor.spin_once(timeout_sec=0.1)

    print("MoveTCP done")

    arm.disconnect()
    rclpy.shutdown()

if __name__ == '__main__':
    main()



    # ここは元の UR コード最後のデモ相当
    # PRE_PLACE_Q_DEG, PLACING_1_POSE, POST_PLACE_POSE を定義していれば:
    # arm.moveJ_to_pre_place(PRE_PLACE_Q_DEG)
    # arm.moveL_to_place_1(PLACING_1_POSE)
    # arm.moveL_to_post_place_1(POST_PLACE_POSE)
    # arm.moveJ_to_init_Q()


