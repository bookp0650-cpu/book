#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""xArm7 + RealSense: capture Hand-Eye pairs using a ChArUco board.

Default board: 7 x 5 SQUARES (24 internal corners), square 40 mm,
ArUco marker 20 mm, DICT_6X6_250. Matches the existing reaching/evaluation code.

IMPORTANT: --aruco-dict and --legacy-pattern must match the physical board.
The saved target->camera transform is for the BOARD coordinate system,
not any individual marker.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

# Allow execution from xarm7/calibration/ as well as from the project root.
for parent in Path(__file__).resolve().parents:
    if (parent / "control" / "ar_marker_pose.py").is_file():
        sys.path.insert(0, str(parent))
        break

from control.ar_marker_pose import rs_color_K_dist


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def json_dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def make_charuco_board(squares_x, squares_y, square_len_m, marker_len_m,
                       dict_name, legacy_pattern):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is missing. Install an OpenCV build with ArUco support.")
    aruco = cv2.aruco
    if not hasattr(aruco, dict_name):
        raise ValueError(f"Unsupported ArUco dictionary: {dict_name}")
    if squares_x < 2 or squares_y < 2:
        raise ValueError("Board needs at least 2x2 squares")
    if not (0 < marker_len_m < square_len_m):
        raise ValueError("Marker length must be smaller than square length")

    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    if hasattr(aruco, "CharucoBoard"):
        board = aruco.CharucoBoard(
            (squares_x, squares_y), square_len_m, marker_len_m, dictionary
        )
    elif hasattr(aruco, "CharucoBoard_create"):
        board = aruco.CharucoBoard_create(
            squares_x, squares_y, square_len_m, marker_len_m, dictionary
        )
    else:
        raise RuntimeError("This OpenCV build has no ChArUco board support")

    if legacy_pattern:
        if not hasattr(board, "setLegacyPattern"):
            raise RuntimeError("--legacy-pattern requires OpenCV with setLegacyPattern()")
        board.setLegacyPattern(True)

    return board, dictionary


def make_charuco_detector(board, dictionary, K, dist):
    """Use the modern ChArUco detector, falling back to older OpenCV APIs."""
    aruco = cv2.aruco
    if hasattr(aruco, "CharucoDetector"):
        if hasattr(aruco, "DetectorParameters"):
            detector_params = aruco.DetectorParameters()
        else:
            detector_params = aruco.DetectorParameters_create()
        detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        detector_params.cornerRefinementWinSize = 5
        detector_params.cornerRefinementMaxIterations = 50
        detector_params.cornerRefinementMinAccuracy = 0.01
        if hasattr(aruco, "CharucoParameters"):
            params = aruco.CharucoParameters()
            params.cameraMatrix = np.asarray(K, dtype=np.float64)
            params.distCoeffs = np.asarray(dist, dtype=np.float64)
            return ("modern", aruco.CharucoDetector(board, params, detector_params))
        return ("modern", aruco.CharucoDetector(board))

    if hasattr(aruco, "DetectorParameters"):
        params = aruco.DetectorParameters()
    else:
        params = aruco.DetectorParameters_create()

    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5

    if hasattr(aruco, "ArucoDetector"):
        return ("legacy", aruco.ArucoDetector(dictionary, params))
    return ("legacy", (dictionary, params))


def detect_charuco(gray, detector, board, K, dist):
    """Returns (charuco_corners, charuco_ids, marker_corners, marker_ids)."""
    kind, obj = detector
    if kind == "modern":
        cc, ci, mc, mi = obj.detectBoard(gray)
    else:
        if isinstance(obj, tuple):
            dictionary, params = obj
            mc, mi, _ = cv2.aruco.detectMarkers(
                gray, dictionary, parameters=params
            )
        else:
            mc, mi, _ = obj.detectMarkers(gray)
        cc, ci = None, None
        if mi is not None and len(mi) > 0:
            _, cc, ci = cv2.aruco.interpolateCornersCharuco(
                mc, mi, gray, board,
                cameraMatrix=K, distCoeffs=dist
            )
    return cc, ci, mc, mi


def estimate_board_pose(board, charuco_corners, charuco_ids, K, dist,
                        min_corners):
    """Calculate board->camera (rvec, tvec[m]) plus reprojection RMSE."""
    if charuco_corners is None or charuco_ids is None:
        return None

    ids = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
    if len(ids) < min_corners:
        return None

    # Object coordinates are those of the complete ChArUco BOARD.
    # The ChArUco corner IDs index the board's (squares_x-1)*(squares_y-1)
    # interior chessboard corner locations.
    all_obj = np.asarray(board.getChessboardCorners(), dtype=np.float32)
    if np.any(ids < 0) or np.any(ids >= len(all_obj)):
        return None
    obj_pts = np.ascontiguousarray(all_obj[ids].reshape(-1, 1, 3))
    img_pts = np.ascontiguousarray(
        np.asarray(charuco_corners, dtype=np.float32).reshape(-1, 1, 2)
    )

    try:
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts,
            np.asarray(K, dtype=np.float64),
            np.asarray(dist, dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or float(np.asarray(tvec).reshape(3)[2]) <= 0:
            return None
        reproj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        error_px = np.asarray(reproj).reshape(-1, 2) - img_pts.reshape(-1, 2)
        rmse_px = float(np.sqrt(np.mean(np.sum(error_px ** 2, axis=1))))
    except cv2.error:
        return None

    return (np.asarray(rvec, dtype=np.float64).reshape(3),
            np.asarray(tvec, dtype=np.float64).reshape(3), rmse_px)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xarm-host", type=str, default="192.168.2.197")
    ap.add_argument("--out-dir", type=str, default="xarm7/handeye_pairs")
    ap.add_argument("--num-samples", type=int, default=40)

    # Physical board: 7 columns x 5 rows of SQUARES (24 internal corners).
    ap.add_argument("--squares-x", type=int, default=7)
    ap.add_argument("--squares-y", type=int, default=5)
    ap.add_argument("--square-len-m", type=float, default=0.04)  # 4 cm
    ap.add_argument("--marker-len-m", type=float, default=0.02)  # 2 cm
    ap.add_argument("--aruco-dict", type=str, default="DICT_6X6_250",
                    help="MUST match the dictionary used to print the ChArUco board")
    ap.add_argument("--legacy-pattern", action="store_true",
                    help="Match boards printed with the pre-OpenCV-4.6 pattern")
    ap.add_argument("--min-charuco-corners", type=int, default=8)
    ap.add_argument("--max-reproj-error-px", type=float, default=2.0,
                    help="Do not save when corner reprojection RMSE exceeds this")

    # Same resolution as the reaching/evaluation program that detects this board.
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--preprocess", choices=("gray", "clahe", "adaptive"),
                    default="clahe", help="Press p to cycle modes while running")
    ap.add_argument("--is-radian", action="store_true",
                    help="xArm pose angles in radians (default: degrees)")
    ap.add_argument("--save-images", action="store_true")
    args = ap.parse_args()

    if args.min_charuco_corners < 4:
        ap.error("--min-charuco-corners must be at least 4")

    board, dictionary = make_charuco_board(
        args.squares_x, args.squares_y, args.square_len_m,
        args.marker_len_m, args.aruco_dict, args.legacy_pattern
    )
    total_corners = (args.squares_x - 1) * (args.squares_y - 1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    if args.save_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    from xarm.wrapper import XArmAPI

    pipe = rs.pipeline()
    arm = None
    pipe_started = False
    samples = []
    json_path = None

    try:
        cfg = rs.config()
        cfg.enable_stream(
            rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps
        )
        profile = pipe.start(cfg)
        pipe_started = True
        intr, K, dist = rs_color_K_dist(profile)
        K = np.asarray(K, dtype=np.float64)
        dist = np.asarray(dist, dtype=np.float64)
        detector = make_charuco_detector(board, dictionary, K, dist)

        arm = XArmAPI(args.xarm_host)
        arm.connect()
        # Read-only: do not change xArm motion mode / servo state.

        session_id = now_stamp()
        json_path = out_dir / f"handeye_pairs_{session_id}.json"
        meta = {
            "session_id": session_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "target_type": "charuco_board",
            # Keep legacy metadata keys when possible for downstream readers.
            "marker_len_m": args.marker_len_m,
            "aruco_dict": args.aruco_dict,
            "marker_id_target": None,
            "charuco": {
                "squares_x": args.squares_x,
                "squares_y": args.squares_y,
                "square_len_m": args.square_len_m,
                "marker_len_m": args.marker_len_m,
                "aruco_dict": args.aruco_dict,
                "legacy_pattern": args.legacy_pattern,
                "total_internal_corners": total_corners,
                "preprocess_initial": args.preprocess,
                "min_charuco_corners": args.min_charuco_corners,
                "max_reproj_error_px": args.max_reproj_error_px,
            },
            "realsense": {
                "width": int(intr.width),
                "height": int(intr.height),
                "fx": float(intr.fx),
                "fy": float(intr.fy),
                "ppx": float(intr.ppx),
                "ppy": float(intr.ppy),
                "model": str(intr.model),
                "coeffs": [float(x) for x in intr.coeffs],
                "K": K.tolist(),
                "dist5": dist.reshape(-1).tolist(),
            },
            "xarm": {
                "host": args.xarm_host,
                "is_radian": bool(args.is_radian),
                "pos_unit": "mm",
                "angle_unit": "rad" if args.is_radian else "deg",
                "pose_order": ["x", "y", "z", "roll", "pitch", "yaw"],
                "pose_source": "xarm.wrapper.XArmAPI.get_position",
                "warning": "get_position may include the active TCP offset; verify the tool frame before hand-eye solving",
            },
            "note": (
                "marker.rvec_target2cam/tvec_target2cam_m describe the "
                "ChArUco BOARD->camera pose, not a single ArUco marker. "
                "robot.tcp_pose_base keeps the original JSON format."
            ),
        }

        print("[INFO] --- Capture ChArUco Hand-Eye pairs ---")
        print(f"[INFO] board: {args.squares_x}x{args.squares_y} squares, "
              f"square={args.square_len_m*1000:.1f} mm, "
              f"marker={args.marker_len_m*1000:.1f} mm, "
              f"dictionary={args.aruco_dict}, legacy={args.legacy_pattern}")
        print(f"[INFO] {total_corners} internal corners; need >= {args.min_charuco_corners}, "
              f"reprojection RMSE <= {args.max_reproj_error_px:.2f} px")
        print("[INFO] 's'=save (robot must be stationary), 'p'=switch preprocess, 'q'=quit")
        print("[INFO] JSON:", json_path.resolve())

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        preprocess_mode = args.preprocess

        while True:
            frames = pipe.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                continue
            bgr = np.asanyarray(color.get_data())
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if preprocess_mode == "clahe":
                detection_image = clahe.apply(gray)
            elif preprocess_mode == "adaptive":
                detection_image = cv2.adaptiveThreshold(
                    clahe.apply(gray), 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 31, 7,
                )
            else:
                detection_image = gray
            vis = bgr.copy()

            cc, ci, mc, mi = detect_charuco(detection_image, detector, board, K, dist)
            count = 0 if ci is None else len(ci)
            num_markers = 0 if mi is None else len(mi)
            if mi is not None and len(mi) > 0:
                cv2.aruco.drawDetectedMarkers(vis, mc, mi)
            if ci is not None and count > 0:
                cv2.aruco.drawDetectedCornersCharuco(vis, cc, ci, (0, 255, 0))

            result = estimate_board_pose(
                board, cc, ci, K, dist, args.min_charuco_corners
            )
            good = False
            if result is None:
                status = f"ChArUco not ready: corners={count}/{total_corners}"
            else:
                rvec, tvec, rmse_px = result
                good = rmse_px <= args.max_reproj_error_px
                status = (f"ChArUco: corners={count}/{total_corners}, "
                          f"RMSE={rmse_px:.2f}px "
                          + ("OK" if good else "HIGH"))
                try:
                    cv2.drawFrameAxes(vis, K, dist,
                                      rvec.reshape(3, 1),
                                      tvec.reshape(3, 1), 0.05)
                except cv2.error:
                    pass

            cv2.putText(vis, status, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 230, 0) if good else (0, 0, 255), 2)
            cv2.putText(vis, f"Markers={num_markers} Saved={len(samples)}/{args.num_samples} preprocess={preprocess_mode}",
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 0), 2)
            cv2.imshow("ChArUco handeye (s=save, q=quit)", vis)
            key = cv2.waitKey(10) & 0xFF

            if key == ord("q"):
                break
            if key == ord("p"):
                modes = ("gray", "clahe", "adaptive")
                preprocess_mode = modes[(modes.index(preprocess_mode) + 1) % len(modes)]
                print(f"[INFO] preprocessing switched to {preprocess_mode}")
                continue
            if key != ord("s"):
                continue
            if not good or result is None:
                print(f"[WARN] not saved: {status}")
                continue

            # Robot must be fully stopped when camera and pose are sampled.
            code, pose = arm.get_position(is_radian=args.is_radian)
            if code != 0 or pose is None:
                print(f"[WARN] get_position failed: code={code}, pose={pose}")
                continue

            rvec, tvec, rmse_px = result
            sid = now_stamp()
            img_path = None
            if args.save_images:
                img_path = str(
                    (img_dir / f"rgb_{len(samples):02d}_{sid}.png").resolve()
                )
                if not cv2.imwrite(img_path, bgr):
                    print(f"[WARN] could not write image: {img_path}")
                    img_path = None

            sample = {
                "sample_id": sid,
                "marker": {
                    "id": None,  # Board pose: there is no single marker ID.
                    "type": "charuco_board",
                    "rvec_target2cam": [float(x) for x in rvec],
                    "tvec_target2cam_m": [float(x) for x in tvec],
                    "detected_marker_ids": (
                        [] if mi is None else
                        [int(x) for x in np.asarray(mi).reshape(-1)]
                    ),
                    "charuco_corner_count": int(count),
                    "charuco_corner_ids": [int(x) for x in np.asarray(ci).reshape(-1)],
                    "reproj_rmse_px": rmse_px,
                },
                "robot": {
                    "tcp_pose_base": [float(x) for x in pose],
                },
                "rgb_path": img_path,
            }
            samples.append(sample)
            json_dump(json_path, {"meta": meta, "samples": samples})
            print(f"[SAVE] {len(samples)}/{args.num_samples} "
                  f"corners={count} reproj={rmse_px:.3f}px "
                  f"json={json_path.name}")
            if len(samples) >= args.num_samples:
                print("[INFO] reached num_samples, done")
                break
    finally:
        if json_path is not None and len(samples) > 0:
            try:
                json_dump(json_path, {"meta": meta, "samples": samples})
                print("[INFO] final JSON saved:", json_path.resolve())
            except Exception as e:
                print("[ERROR] final JSON save failed:", e)
        if pipe_started:
            try:
                pipe.stop()
            except Exception:
                pass
        if arm is not None:
            try:
                arm.disconnect()
            except Exception:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
