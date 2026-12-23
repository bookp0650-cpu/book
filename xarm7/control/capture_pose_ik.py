import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def solve_capture_joints(arm, q_original, dz):
    """元の撮影姿勢を初期値としてZ補正後の関節角度を計算する。"""

    def fk(q):
        code, pose = arm.get_forward_kinematics(
            np.asarray(q).tolist(),
            input_is_radian=False,
            return_is_radian=False,
        )
        if code != 0:
            raise RuntimeError(f"FK failed: {code}")
        return np.asarray(pose, dtype=float)

    def pose_error(actual, target):
        ra = Rotation.from_euler(
            "xyz", actual[3:], degrees=True
        )
        rt = Rotation.from_euler(
            "xyz", target[3:], degrees=True
        )
        return np.r_[
            actual[:3] - target[:3],
            (rt.inv() * ra).as_rotvec() * 150.0,
        ]

    q = np.asarray(q_original, dtype=float).copy()
    dz = float(dz)

    if not np.isfinite(dz):
        raise ValueError("Invalid TCP Z offset")

    if abs(dz) < 1e-6:
        return q.tolist()

    original_pose = fk(q)
    steps = max(1, int(np.ceil(abs(dz) / 20.0)))

    for z in np.linspace(0, dz, steps + 1)[1:]:
        target = original_pose.copy()
        target[2] += z
        q_prev = q.copy()

        def residual(q_test):
            return np.r_[
                pose_error(fk(q_test), target),
                0.05 * (q_test - q_prev),
            ]

        def jacobian(q_test):
            eps = 0.1
            cols = []

            for j in range(7):
                dq = np.zeros(7)
                dq[j] = eps
                cols.append(
                    (residual(q_test + dq)
                     - residual(q_test - dq))
                    / (2 * eps)
                )

            return np.column_stack(cols)

        result = least_squares(
            residual,
            q_prev,
            jac=jacobian,
            bounds=(q_prev - 15, q_prev + 15),
            max_nfev=30,
            ftol=1e-5,
            xtol=1e-5,
            gtol=1e-5,
        )

        q = result.x

        error = pose_error(fk(q), target)
        pos_err = np.linalg.norm(error[:3])
        rot_err = np.degrees(
            np.linalg.norm(error[3:]) / 150.0
        )

        code, limited = arm.is_joint_limit(
            q.tolist(), is_radian=False
        )

        if (
            not np.all(np.isfinite(q))
            or code != 0
            or limited is not False
            or pos_err > 0.5
            or rot_err > 0.2
        ):
            raise RuntimeError(
                f"IK validation failed: "
                f"z={z:.1f}, "
                f"pos={pos_err:.3f} mm, "
                f"rot={rot_err:.3f} deg, "
                f"code={code}, limit={limited}"
            )

    return q.tolist()
