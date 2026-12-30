"""One new RGB record after correction; no recognition or corrective commands."""
from datetime import datetime
import json
import time
from pathlib import Path
import numpy as np
from experiment_runtime import atomic_json

class PostCorrectionCaptureError(RuntimeError):
    pass


def _pose(arm):
    p = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=float).reshape(6)
    if not np.all(np.isfinite(p)):
        raise PostCorrectionCaptureError('Non-finite actual TCP pose')
    return p


def _monitor_ok(monitor):
    if monitor.is_abnormal():
        raise PostCorrectionCaptureError('Monitor abnormal during post-correction capture')
    state, error, warning = monitor.get_status()
    if state is None or state in (4, 5) or error != 0:
        raise PostCorrectionCaptureError('Monitor not ready during post-correction capture')


def _fresh_rgb(check, timeout_s=5.0):
    # Lazy SDK import: importing this module or running mocks acquires no device.
    import pyrealsense2 as rs
    import cv2
    started = time.perf_counter()
    deadline = started + timeout_s
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
    active = False
    try:
        check()
        profile = pipe.start(cfg)
        active = True
        number = None
        fresh_count = 0
        while fresh_count < 3:
            check()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise PostCorrectionCaptureError('Fresh RGB deadline exceeded')
            # No long application sleep; the existing safety thread remains active.
            try:
                frames = pipe.wait_for_frames(timeout_ms=max(1, min(100, int(remaining*1000))))
            except RuntimeError:
                continue
            frame = frames.get_color_frame()
            if not frame:
                continue
            current_number = int(frame.get_frame_number())
            if number is not None and current_number <= number:
                raise PostCorrectionCaptureError('Repeated/out-of-order RGB frame')
            number = current_number
            fresh_count += 1
        check()
        acquired_at = datetime.now().astimezone().isoformat()
        image = np.asanyarray(frame.get_data()).copy()
        if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
            raise PostCorrectionCaptureError('Invalid fresh RGB shape/dtype')
        intr = frame.get_profile().as_video_stream_profile().get_intrinsics()
        serial = str(profile.get_device().get_info(rs.camera_info.serial_number))
        return image, dict(acquired_at=acquired_at, acquired_monotonic_ns=time.monotonic_ns(),
            frame_id=number, realsense_timestamp_ms=float(frame.get_timestamp()),
            timestamp_domain=str(frame.get_frame_timestamp_domain()), serial_number=serial,
            fresh_frames=fresh_count, camera_intrinsics={
                'width':int(intr.width), 'height':int(intr.height), 'fx':float(intr.fx), 'fy':float(intr.fy),
                'ppx':float(intr.ppx), 'ppy':float(intr.ppy), 'model':str(intr.model),
                'coeffs':[float(v) for v in intr.coeffs]},
            stream={'width':1280,'height':720,'fps':15,'format':'bgr8'},
            definition='Third new frame of a new color pipeline opened after correction and stopped checks')
    finally:
        if active:
            pipe.stop()


def capture_post_correction_rgb(shot_dir, *, arm, monitor, stopped_check,
                                correction_before_pose, planned_delta_y_mm,
                                correction_status, tracker, capture_fn=None, save_fn=None):
    directory = Path(shot_dir)/'post_correction'
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    record = dict(success=False, status='started', started_at=datetime.now().astimezone().isoformat(),
        correction_status=correction_status, purpose='paper record only; no second correction',
        before_rgb=str(Path(shot_dir)/'tracking/raw/99_final_rgb.png'),
        after_rgb=None, planned_delta_y_mm=float(planned_delta_y_mm),
        commanded_delta_y_mm=float(planned_delta_y_mm) if correction_status=='completed' else 0.,
        tcp_before_correction_mm_rad=correction_before_pose)
    image_path=directory/'rgb_after_correction.png'
    try:
        before_pose = np.asarray(correction_before_pose,dtype=float).reshape(6)
        if not np.all(np.isfinite(before_pose)):
            raise PostCorrectionCaptureError('Pre-command actual TCP sample missing or invalid')
        record['tcp_before_correction_mm_rad'] = before_pose.tolist()
        if correction_status not in ('completed','skipped_below_threshold'):
            raise PostCorrectionCaptureError('Correction completion gate not passed')
        if tracker._thread.is_alive():
            raise PostCorrectionCaptureError('Tracking camera still active')
        before_metadata=Path(shot_dir)/'tracking/post_reaching_capture.json'
        if not Path(record['before_rgb']).is_file() or not before_metadata.is_file():
            raise PostCorrectionCaptureError('Before-correction image/provenance missing')
        record['before_capture']=json.loads(before_metadata.read_text())
        if record['before_capture'].get('capture_error'):
            raise PostCorrectionCaptureError('Before-correction fresh capture failed')
        _monitor_ok(monitor);stopped_check()
        pose_before_image=_pose(arm)
        record['tcp_before_image_mm_rad']=pose_before_image.tolist()
        record['tcp_before_image_sampled_at']=datetime.now().astimezone().isoformat()
        image, metadata=(capture_fn or _fresh_rgb)(lambda:_monitor_ok(monitor))
        _monitor_ok(monitor);stopped_check()
        pose_after_image=_pose(arm)
        record['tcp_after_image_mm_rad']=pose_after_image.tolist()
        record['tcp_after_image_sampled_at']=datetime.now().astimezone().isoformat()
        delta=pose_after_image-np.asarray(correction_before_pose,dtype=float)
        delta[3:]=np.arctan2(np.sin(delta[3:]),np.cos(delta[3:]))
        record['actual_tcp_delta_mm_rad']=delta.tolist()
        stationary=pose_after_image-pose_before_image
        stationary[3:]=np.arctan2(np.sin(stationary[3:]),np.cos(stationary[3:]))
        record['tcp_delta_during_image_mm_rad']=stationary.tolist()
        if np.max(np.abs(stationary[:3]))>1.5 or np.max(np.abs(stationary[3:]))>np.deg2rad(1.):
            raise PostCorrectionCaptureError('TCP changed during record capture')
        import cv2
        if not (save_fn or cv2.imwrite)(str(image_path),image):
            raise PostCorrectionCaptureError('RGB image save failed')
        record.update(success=True,status='completed',after_rgb=str(image_path),after_capture=metadata)
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        # Never present a partial/failed image as a valid post-correction record.
        image_path.unlink(missing_ok=True)
        raise
    finally:
        record['additional_capture_time_s']=time.perf_counter()-started
        record['finished_at']=datetime.now().astimezone().isoformat()
        atomic_json(directory/'capture.json',record)
    return record
