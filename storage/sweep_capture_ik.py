"""Read-only seeded IK for the initial shelf sweep pose (xArm SDK 1.17.3).
Angles passed to SDK FK are degrees; planned TCP poses use mm and radians.
No motion, state changes, or enabling commands are issued by this module.
"""
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _pose(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (6,) or not np.all(np.isfinite(p)):
        raise RuntimeError('Invalid TCP pose')
    return p.copy()


def _joints(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (7,) or not np.all(np.isfinite(q)):
        raise RuntimeError('Invalid joint angles')
    return q.copy()


def fk_mm_rad(api, q_deg):
    code, raw = api.get_forward_kinematics(_joints(q_deg).tolist(),
        input_is_radian=False, return_is_radian=False)
    if code != 0:
        raise RuntimeError(f'Shelf sweep FK failed: code={code}')
    p = _pose(raw)
    p[3:] = np.deg2rad(p[3:])
    return p


def pose_error(actual, target):
    actual, target = _pose(actual), _pose(target)
    rot = Rotation.from_euler('xyz', target[3:]).inv() * Rotation.from_euler('xyz', actual[3:])
    return actual[:3] - target[:3], rot.as_rotvec()


def assert_pose_close(actual, target, label, *, xyz_tol_mm=1.5, rot_tol_deg=1.0):
    dp, dr = pose_error(actual, target)
    xyz = float(np.linalg.norm(dp)); angle = float(np.rad2deg(np.linalg.norm(dr)))
    if xyz > xyz_tol_mm or angle > rot_tol_deg:
        raise RuntimeError(f'{label}: TCP mismatch {xyz:.3f} mm, {angle:.3f} deg; motion blocked')
    return xyz, angle


def make_sweep_poses(center, step_mm=70.0):
    center = _pose(center)
    step = float(step_mm)
    if not math.isfinite(step) or not 0 < step <= 80.0:
        raise ValueError('Sweep step must be in (0, 80] mm')
    poses = [center.copy() for _ in range(3)]
    poses[0][1] -= step
    poses[2][1] += step
    return poses


def solve_sweep_start(api, center_q_deg, step_mm=70.0):
    """Stay near the taught configuration using incremental FK-based least squares.

    The native IK of SDK 1.17.3 has no seed parameter. Avoid branch jumps by
    solving small Cartesian increments around the preceding joint solution.
    Endpoint accuracy and joint deviation checks do not certify collision clearance.
    """
    q0 = _joints(center_q_deg)
    center = fk_mm_rad(api, q0)
    goal = make_sweep_poses(center, step_mm)[0]
    q = q0.copy()
    n = int(math.ceil(float(step_mm) / 20.0))
    for i in range(1, n + 1):
        target = center.copy()
        target[1] += (goal[1] - center[1]) * i / n
        seed = q.copy()
        # Restrict each solve to a local joint branch and limit total departure.
        lower = np.maximum(seed - 15., q0 - 30.)
        upper = np.minimum(seed + 15., q0 + 30.)
        def residual(candidate):
            dp, dr = pose_error(fk_mm_rad(api, candidate), target)
            return np.r_[dp, dr * 150., (candidate-seed)*0.005]
        sol = least_squares(residual, seed, bounds=(lower, upper),
                            diff_step=1e-4, max_nfev=80, ftol=1e-7, xtol=1e-7)
        q = _joints(sol.x)
        assert_pose_close(fk_mm_rad(api, q), target, f'IK step {i}/{n}', xyz_tol_mm=0.5, rot_tol_deg=0.3)
    assert_pose_close(fk_mm_rad(api, q), goal, 'final IK', xyz_tol_mm=0.5, rot_tol_deg=0.3)
    # The controller may report an unsupported limit-query code on this firmware.
    # Never interpret such a response as proof that the configuration is safe.
    if hasattr(api, 'is_joint_limit'):
        code, limited = api.is_joint_limit(q.tolist(), is_radian=False)
        if code == 0 and limited:
            raise RuntimeError('IK target exceeds controller joint limit')
        if code != 0:
            print(f'[SHELF SWEEP IK] joint limit query unavailable: code={code}; controller/path verification still required')
    return q, center


def main():
    import argparse
    from pathlib import Path
    import yaml
    from xarm.wrapper import XArmAPI
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_path', type=Path)
    parser.add_argument('--ip', default='192.168.2.197')
    parser.add_argument('--step', type=float, default=70.)
    args = parser.parse_args()
    wp = yaml.safe_load(args.yaml_path.read_text(encoding='utf-8'))['waypoints'][-1]
    api = XArmAPI(args.ip)
    try:
        q, center = solve_sweep_start(api, wp['q'], args.step)
        print('Original q (deg):', wp['q'])
        print('New q (deg):', q.tolist())
        print('Joint delta (deg):', (q - np.asarray(wp['q'])).tolist())
        print('FK start (mm/rad):', fk_mm_rad(api, q).tolist())
        for i,p in enumerate(make_sweep_poses(center,args.step),1):
            print(f'planned {i} (mm/rad):',p.tolist())
        print('[IK ONLY] No motion commanded. Collision clearance not verified.')
    finally:
        api.disconnect()


if __name__ == '__main__':
    main()
