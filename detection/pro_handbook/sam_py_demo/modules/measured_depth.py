"""Opt-in measured-only container depth. No project/robot imports or import I/O.

The legacy camera and geometry functions retain their defaults. This module
owns only a RealSense pipeline when MeasuredDepthSession is explicitly entered.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
from collections import deque
from threading import Event, Thread
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace
import cv2
import numpy as np


class DepthQualityError(RuntimeError):
    """No usable grasp may be returned after this exception."""


@dataclass(frozen=True)
class DepthQualityConfig:
    min_m: float = .1
    max_m: float = 2.
    valid_ratio: float = .60
    abnormal_ratio: float = .01
    min_points: int = 500
    inlier_ratio: float = .80
    window_s: float = 1.
    min_frames: int = 3
    median_delta_m: float = .003
    pixel_delta_m: float = .003
    valid_ratio_delta: float = .05
    exposure_relative_delta: float = .05
    max_rgb_depth_delta_ms: float = 40.
    rgb_correlation: float = .97
    rgb_max_displacement_px: float = 2.0
    timeout_s: float = 20.
    max_frame_gap_s: float = .5
    min_common_pixels: int = 500
    min_bin_ratio: float = .20
    min_supported_bins: int = 8
    target_radius_px: int = 8
    min_target_points: int = 20

    def __post_init__(self):
        if not (0 < self.min_m < self.max_m and self.window_s >= 1 and self.min_frames >= 3 and self.timeout_s > 0):
            raise ValueError('invalid measured-only depth quality configuration')


def validate_mode(mode):
    if mode not in ('legacy', 'measured_only'):
        raise ValueError(f'unsupported depth_processing_mode: {mode!r}')


def clean_depth(depth, scale, config=None):
    config = config or DepthQualityConfig()
    if not np.isfinite(scale) or scale <= 0:
        raise DepthQualityError('invalid depth scale')
    a = np.asarray(depth)
    if a.ndim != 2:
        raise DepthQualityError('depth must be a 2D array')
    finite = np.isfinite(a)
    z = a.astype(np.float64) * scale
    valid = finite & (a > 0) & (a != 65535) & (z >= config.min_m) & (z <= config.max_m)
    abnormal = (~finite) | ((a != 0) & ~valid)
    return np.where(valid, a, 0), valid, abnormal


def spatial_quality(depth, mask, scale, config=None):
    c = config or DepthQualityConfig()
    clean, valid, abnormal = clean_depth(depth, scale, c)
    mask = np.asarray(mask, bool)
    if mask.shape != clean.shape or not mask.any():
        raise DepthQualityError('empty or mismatched book spine mask')
    values = clean[mask & valid]
    median = int(np.median(values)) if len(values) else None
    selected = mask & valid
    if median is not None:
        selected &= (clean >= median - 30) & (clean <= median + 30)
    y, x = np.where(mask)
    uv = np.column_stack((x, y)).astype(float)
    axis = np.linalg.eigh(np.cov(uv.T))[1][:, -1] if len(uv) >= 3 else np.array([0., 1.])
    longitudinal = uv @ axis
    edges = np.linspace(longitudinal.min(), longitudinal.max() + 1e-6, 11)
    total = np.histogram(longitudinal, edges)[0]
    counts = np.histogram(longitudinal[selected[y, x]], edges)[0]
    bins = counts / np.maximum(total, 1)
    info = dict(mask_pixels=int(mask.sum()), valid_pixels=int((mask & valid).sum()),
                valid_ratio=float((mask & valid).sum() / mask.sum()),
                abnormal_pixels=int((mask & abnormal).sum()),
                abnormal_ratio=float((mask & abnormal).sum() / mask.sum()),
                median_raw=median, median_m=None if median is None else float(np.median(values) * scale),
                median_selected_points=int(selected.sum()), longitudinal_bin_valid_ratios=bins.tolist(),
                supported_bins=int((bins >= c.min_bin_ratio).sum()))
    info['passed'] = bool(info['valid_ratio'] >= c.valid_ratio and info['abnormal_ratio'] <= c.abnormal_ratio
                          and info['median_selected_points'] >= c.min_points and info['supported_bins'] >= c.min_supported_bins
                          and bins[0] >= c.min_bin_ratio and bins[-1] >= c.min_bin_ratio)
    return info


def rgb_correspondence(reference, image, mask, config=None):
    c = config or DepthQualityConfig()
    if reference.shape != image.shape or reference.shape[:2] != mask.shape or not np.any(mask):
        return dict(passed=False, reason='RGB/mask shape mismatch')
    y, x = np.where(mask)
    sy = slice(max(0, y.min()-16), min(mask.shape[0], y.max()+17))
    sx = slice(max(0, x.min()-16), min(mask.shape[1], x.max()+17))
    a = cv2.cvtColor(reference[sy, sx], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(image[sy, sx], cv2.COLOR_BGR2GRAY)
    support = cv2.dilate(mask[sy, sx].astype(np.uint8), np.ones((5, 5), np.uint8))*255
    if a.size < 100 or float(np.std(a[support > 0])) < 5:
        return dict(passed=False, reason='insufficient RGB texture')
    try:
        corr, warp = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-5), support, 5)
        h, w = a.shape
        corners = np.array([[0, 0, 1], [w-1, 0, 1], [0, h-1, 1], [w-1, h-1, 1]], float)
        displacement = float(np.max(np.linalg.norm(corners @ warp.T - corners[:, :2], axis=1)))
        return dict(passed=bool(corr >= c.rgb_correlation and displacement <= c.rgb_max_displacement_px),
                    correlation=float(corr), max_displacement_px=displacement, affine=warp.tolist())
    except cv2.error as exc:
        return dict(passed=False, reason=f'RGB registration failed: {exc}')


def frame_metadata_valid(meta, config=None):
    c = config or DepthQualityConfig()
    try:
        delta = abs(meta['depth_timestamp_ms'] - meta['rgb_timestamp_ms'])
        return bool(meta['depth_domain'] == meta['rgb_domain']
                    and np.all(np.isfinite([meta['depth_timestamp_ms'], meta['rgb_timestamp_ms'], meta['exposure_us']]))
                    and meta['exposure_us'] > 0 and delta <= c.max_rgb_depth_delta_ms)
    except (KeyError, TypeError):
        return False


def temporal_quality(frames, mask, scale, config=None):
    c = config or DepthQualityConfig()
    info = dict(passed=False, frames=len(frames))
    if len(frames) < c.min_frames:
        return dict(info, reason='too few distinct frames')
    metas = [f['meta'] for f in frames]
    if not all(frame_metadata_valid(m, c) for m in metas):
        return dict(info, reason='missing exposure or RGB-D timestamp mismatch')
    times = np.array([m['depth_timestamp_ms'] for m in metas], float)
    numbers = np.array([m['depth_frame_number'] for m in metas])
    if len({m['depth_domain'] for m in metas}) != 1 or np.any(np.diff(numbers) <= 0) or np.any(np.diff(times) <= 0):
        return dict(info, reason='duplicate/nonmonotonic depth frames or timestamp domain change')
    span = float((times[-1]-times[0])/1000)
    info['span_s'] = span
    if span < c.window_s or np.max(np.diff(times))/1000 > c.max_frame_gap_s:
        return dict(info, reason='insufficient contiguous time span')
    qualities = [spatial_quality(f['aligned'], mask, scale, c) for f in frames]
    if not all(q['passed'] for q in qualities):
        return dict(info, reason='spatial quality failed', spatial=qualities)
    exposures = np.array([m['exposure_us'] for m in metas], float)
    exposure_delta = float(np.ptp(exposures)/exposures.min())
    med_delta = float(np.ptp([q['median_m'] for q in qualities]))
    ratio_delta = float(np.ptp([q['valid_ratio'] for q in qualities]))
    # All pairs, not just adjacent frames: prevent a slow drift passing each step.
    max_pixel_delta = 0.; min_common = mask.size
    # Only pixels inside the same mask participate in any pair.
    roi = np.asarray(mask, dtype=bool)
    samples = [clean_depth(f['aligned'][roi].reshape(1,-1), scale, c)[:2] for f in frames]
    for i, (aa, va) in enumerate(samples):
        for bb, vb in samples[i+1:]:
            common = va & vb
            min_common = min(min_common, int(common.sum()))
            if common.sum() < c.min_common_pixels:
                return dict(info, reason='insufficient common measured pixels', min_common_pixels=min_common)
            max_pixel_delta = max(max_pixel_delta, float(np.median(np.abs(aa[common].astype(float)-bb[common].astype(float)))*scale))
    info.update(median_delta_m=med_delta, pixel_delta_m=max_pixel_delta, valid_ratio_delta=ratio_delta,
                exposure_relative_delta=exposure_delta, min_common_pixels=min_common)
    info['passed'] = bool(med_delta <= c.median_delta_m and max_pixel_delta <= c.pixel_delta_m
                          and ratio_delta <= c.valid_ratio_delta and exposure_delta <= c.exposure_relative_delta)
    info['reason'] = 'ok' if info['passed'] else 'temporal variation'
    return info


def guard_points(points, inliers=None, config=None):
    c = config or DepthQualityConfig(); p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < c.min_points or not np.isfinite(p).all() or np.any((p[:, 2] < c.min_m) | (p[:, 2] > c.max_m)):
        raise DepthQualityError('invalid/insufficient measured pointcloud')
    if inliers is not None and (np.count_nonzero(inliers) < c.min_points or np.mean(inliers) < c.inlier_ratio):
        raise DepthQualityError('insufficient RANSAC measured support')


def guard_target(target, target_uv, inlier_uv, config=None):
    c = config or DepthQualityConfig(); p = np.asarray(target, float)
    if p.shape != (3,) or not np.isfinite(p).all() or not c.min_m <= p[2] <= c.max_m:
        raise DepthQualityError('invalid measured target')
    support = int(np.count_nonzero(np.linalg.norm(np.asarray(inlier_uv)-np.asarray(target_uv), axis=1) <= c.target_radius_px))
    if support < c.min_target_points:
        raise DepthQualityError('insufficient measured support around grasp point')
    return support


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


class MeasuredDepthSession:
    """Camera-only bounded capture; no option writes, reset, motion, or filtering."""
    def __init__(self, shot_dir, *, config=None, serial=None):
        self.path = Path(shot_dir)
        self.config = config or DepthQualityConfig()
        self.serial = serial
        self.pipe = None
        self.log = []
        self.reference = None
        self.accepted = None
        self.selected_mask = None
        self._collector = None
        self._stop = Event()
        self._pending = deque(maxlen=9)  # 6 fps, bounded recent history
        self._capture_error = None

    def _collect(self):
        try:
            deadline = time.monotonic()+self.config.timeout_s
            while not self._stop.is_set() and time.monotonic()<deadline:
                self._pending.append(self._next(deadline))
        except InterruptedError as exc:
            if not self._stop.is_set(): self._capture_error = exc
        except BaseException as exc:
            self._capture_error = exc

    def _finish_collection(self):
        self._stop.set()
        if self._collector is not None:
            self._collector.join()
            self._collector = None


    def __enter__(self):
        import pyrealsense2 as rs
        self.rs = rs
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 6)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 6)
        self.pipe = rs.pipeline()
        try:
            profile = self.pipe.start(cfg)
            self.started = time.monotonic()
            self.scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
            self.align = rs.align(rs.stream.color)
            device = profile.get_device()
            self.device = {str(k):device.get_info(k) for k in [rs.camera_info.name, rs.camera_info.serial_number, rs.camera_info.firmware_version] if device.supports(k)}
            write_json(self.path/'measured_depth_config.json', asdict(self.config))
            return self
        except BaseException:
            if self.pipe is not None:
                try:self.pipe.stop()
                except RuntimeError:pass
            self.pipe = None
            raise

    def __exit__(self, typ, exc, tb):
        try:
            self._finish_collection()
            self._pending.clear()
            if exc is not None:self.fail(exc)
        finally:
            if self.pipe is not None:
                self.pipe.stop(); self.pipe = None
        return False

    def fail(self, exc):
        failure = dict(success=False, depth_processing_mode='measured_only', reason=str(exc), error_type=type(exc).__name__, history=self.log)
        write_json(self.path/'depth_quality_result.json', failure)
        # A partial geometry candidate must never look like a completed result.
        for name in ['offline_recognition_result.json', 'sam3_refined_sam2_width_result.json']:
            write_json(self.path/name, {k:v for k,v in failure.items() if k != 'history'})

    def _next(self, deadline):
        if time.monotonic() >= deadline:
            raise DepthQualityError('measured-only capture timed out')
        while True:
            if self._collector is not None and self._stop.is_set():
                raise InterruptedError("collection stopped")
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise DepthQualityError('camera frame deadline exceeded')
            timeout_ms = max(1, min(1000, int(remaining*1000)))
            try:
                frames = self.pipe.wait_for_frames(timeout_ms)
                break
            except RuntimeError:
                # The first 6-FPS frame can take >1 s. A poll timeout is not
                # the whole acquisition deadline, and cannot bypass that limit.
                continue
        raw = frames.get_depth_frame(); rgb = frames.get_color_frame()
        if not raw or not rgb:raise DepthQualityError('missing RGB or depth frame')
        aligned = self.align.process(frames).get_depth_frame()
        rs = self.rs
        exposure = float(raw.get_frame_metadata(rs.frame_metadata_value.actual_exposure)) if raw.supports_frame_metadata(rs.frame_metadata_value.actual_exposure) else None
        intr = aligned.profile.as_video_stream_profile().get_intrinsics()
        camera = {k:getattr(intr,k) for k in ['width','height','fx','fy','ppx','ppy']}
        camera.update(model=str(intr.model), coeffs=list(intr.coeffs), depth_scale=self.scale)
        meta = dict(depth_frame_number=raw.get_frame_number(), rgb_frame_number=rgb.get_frame_number(),
                    depth_timestamp_ms=raw.get_timestamp(), rgb_timestamp_ms=rgb.get_timestamp(),
                    depth_domain=str(raw.get_frame_timestamp_domain()), rgb_domain=str(rgb.get_frame_timestamp_domain()),
                    exposure_us=exposure, elapsed_s=time.monotonic()-self.started, camera=camera)
        ri = raw.profile.as_video_stream_profile().get_intrinsics()
        meta['native_depth_intrinsics'] = {k:getattr(ri,k) for k in ['width','height','fx','fy','ppx','ppy']}
        result = dict(rgb=np.asanyarray(rgb.get_data()).copy(), raw=np.asanyarray(raw.get_data()).copy(), aligned=np.asanyarray(aligned.get_data()).copy(), meta=meta)
        if result['rgb'].shape != (720,1280,3) or result['aligned'].shape != (720,1280):
            raise DepthQualityError('unexpected camera image shape')
        self.intr = intr
        return result

    def _save_frame(self, frame, folder):
        folder.mkdir(parents=True, exist_ok=False)
        clean, valid, _ = clean_depth(frame['aligned'], self.scale, self.config)
        cv2.imwrite(str(folder/'rgb.png'), frame['rgb'])
        np.save(folder/'01_sensor_depth.npy', frame['raw'])
        np.save(folder/'02_aligned_depth.npy', frame['aligned'])
        np.save(folder/'03_validated_depth.npy', clean)
        np.save(folder/'04_depth_validity.npy', valid)
        cv2.imwrite(str(folder/'04_depth_validity.png'), valid.astype(np.uint8)*255)
        write_json(folder/'frame_metadata.json', frame['meta'])

    def _save_primary(self, frame):
        clean, _, _ = clean_depth(frame['aligned'], self.scale, self.config)
        cv2.imwrite(str(self.path/'after_init_rgb.png'), frame['rgb'])
        np.save(self.path/'after_init_depth.npy', clean)
        write_json(self.path/'camera_intrinsics.json', frame['meta']['camera'])
        write_json(self.path/'camera_params.json', frame['meta']['camera'])
        write_json(self.path/'realsense_capture_metadata.json', dict(depth_processing_mode='measured_only', device=self.device, frame=frame['meta'], streams=dict(width=1280,height=720,fps=6), filters=[]))

    def prepare_reference(self):
        """Exposure/sync readiness only; never claims book depth acceptance."""
        deadline=time.monotonic()+self.config.timeout_s; window=[]; last=-1
        while time.monotonic()<deadline:
            frame=self._next(deadline); m=frame['meta']
            if not self.log:self._save_frame(frame,self.path/'measured_depth_startup')
            self.log.append(dict(stage='reference', **m))
            if m['depth_frame_number']<=last:continue
            last=m['depth_frame_number']
            if not frame_metadata_valid(m,self.config):window=[];continue
            window.append(frame)
            while len(window)>self.config.min_frames and (m['depth_timestamp_ms']-window[1]['meta']['depth_timestamp_ms'])/1000>=self.config.window_s:window.pop(0)
            ex=np.array([f['meta']['exposure_us'] for f in window])
            ts=np.array([f['meta']['depth_timestamp_ms'] for f in window])
            if len(window)>=self.config.min_frames and (ts[-1]-ts[0])/1000>=self.config.window_s and np.all(np.diff(ts)>0) and np.max(np.diff(ts))/1000<=self.config.max_frame_gap_s and np.ptp(ex)/ex.min()<=self.config.exposure_relative_delta:
                self.reference=frame
                self._save_frame(frame,self.path/'measured_depth_reference')
                self._save_primary(frame)
                reference_intr = self.intr
                self._stop.clear()
                worker = Thread(target=self._collect, name="container_rgbd")
                worker.start()
                self._collector = worker
                print(f"[DEPTH TIME] reference={time.monotonic()-self.started:.3f}s",flush=True)
                return frame['rgb'], clean_depth(frame['aligned'],self.scale,self.config)[0], reference_intr, self.scale
        raise DepthQualityError('exposure/sync reference timeout')

    def select(self, mask, reference_rgb):
        if self.reference is None:raise DepthQualityError('missing reference frame')
        if not np.array_equal(reference_rgb,self.reference['rgb']):raise DepthQualityError('recognition RGB does not match camera reference')
        selection_start = time.monotonic()
        self._finish_collection()
        if self._capture_error is not None:
            raise DepthQualityError("background RGB-D capture failed") from self._capture_error
        while len(self._pending) > max(self.config.min_frames, int(np.ceil(6*self.config.window_s))):
            self._pending.popleft()
        buffered = len(self._pending)
        print(f"[DEPTH TIME] buffered={buffered} frames",flush=True)
        mask=np.asarray(mask,bool);self.selected_mask=mask.copy()
        cv2.imwrite(str(self.path/'05_target_book_spine_mask.png'),mask.astype(np.uint8)*255)
        deadline=time.monotonic()+self.config.timeout_s; window=[]; last=self.reference['meta']['depth_frame_number']
        while time.monotonic()<deadline:
            from_buffer = bool(self._pending)
            frame = self._pending.popleft() if from_buffer else self._next(deadline)
            m=frame['meta']
            record=dict(stage='book_quality', **m)
            if m['depth_frame_number']<=last:
                record['rejected']='duplicate/stale depth';self.log.append(record);continue
            last=m['depth_frame_number']
            if not frame_metadata_valid(m,self.config):
                record['rejected']='RGB-depth sync or metadata';self.log.append(record);window=[];continue
            correspondence=rgb_correspondence(reference_rgb,frame['rgb'],mask,self.config)
            record['rgb_correspondence']=correspondence
            if not correspondence['passed']:
                self.log.append(record)
                # Do not silently track/deform an old semantic mask.
                raise DepthQualityError('RGB moved or mask correspondence could not be verified; rerun recognition')
            q=spatial_quality(frame['aligned'],mask,self.scale,self.config);record['spatial']=q
            if not q['passed']:window=[];self.log.append(record);continue
            window.append(frame)
            while len(window)>self.config.min_frames and (m['depth_timestamp_ms']-window[1]['meta']['depth_timestamp_ms'])/1000>=self.config.window_s:window.pop(0)
            # Buffered frames may contribute to the window, never accept one as final.
            if from_buffer:
                record['buffered'] = True
                self.log.append(record)
                continue
            quality=temporal_quality(window,mask,self.scale,self.config);record['temporal']=quality;self.log.append(record)
            if quality['passed']:
                self.accepted=frame
                validated = time.monotonic()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    jobs = [pool.submit(self._save_frame, f, self.path/'measured_depth_window'/f'frame_{i:02d}')
                            for i,f in enumerate(window)]
                    jobs.append(pool.submit(self._save_frame, frame, self.path/'measured_depth_accepted'))
                    self._save_primary(frame)
                    for job in jobs:
                        job.result()
                print(f"[DEPTH TIME] select={validated-selection_start:.3f}s save={time.monotonic()-validated:.3f}s",flush=True)
                write_json(self.path/'depth_quality_result.json',dict(success=False,status='depth_passed_geometry_pending',depth_processing_mode='measured_only',temporal=quality,history=self.log))
                return frame['rgb'],clean_depth(frame['aligned'],self.scale,self.config)[0]
        raise DepthQualityError('target book depth quality timeout')

    def complete(self, result):
        if self.accepted is None:raise DepthQualityError('no accepted temporal depth window')
        target=np.asarray(result['point_3d'],float);width=float(result['pred_book_width_mm']);roll=float(result['roll_rad'])
        if not np.isfinite(target).all() or not np.isfinite([width,roll]).all() or not self.config.min_m<=target[2]<=self.config.max_m or not 2.<=width<=150.:
            raise DepthQualityError('invalid final grasp geometry/width')
        data=json.loads((self.path/'depth_quality_result.json').read_text())
        data.update(success=True,status='accepted',accepted_elapsed_s=self.accepted['meta']['elapsed_s'],completed_elapsed_s=time.monotonic()-self.started)
        write_json(self.path/'depth_quality_result.json',data)
