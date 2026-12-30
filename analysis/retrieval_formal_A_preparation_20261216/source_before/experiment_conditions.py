"""Hardware-free preparation and immutable conditions for the 75 mm experiment.

This records existing algorithms/rules; it does not implement motion or retries.
"""
import ast
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
from zoneinfo import ZoneInfo
from experiment_backlash import settings as backlash_settings

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[4]
LEGACY_ROOT = PROJECT_ROOT / 'captures/thesis/manip_100test'
DEFAULT_RESULTS_ROOT = LEGACY_ROOT.with_name('manip_100test_75mm_pilot_v2_20261216')
TARGET_HEIGHT_M = 0.075
CONDITIONS_FILE = 'experiment_conditions.json'


def now_jst():
    return datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(timespec='microseconds')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_destination(root):
    root = Path(root).resolve()
    old = LEGACY_ROOT.resolve()
    if root == old or root.is_relative_to(old) or old.is_relative_to(root):
        raise RuntimeError('The legacy 90 mm tree is read-only; use an independent 75 mm results root')
    return root


def literal_assignments(path):
    values = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
    return values


def source_files():
    files = {p for p in SCRIPT_DIR.glob('*.py') if not p.name.startswith('test_')}
    files.add(SCRIPT_DIR / 'FORMAL_EVALUATION_RULES.md')
    files.add(SCRIPT_DIR / 'README.md')
    files.update((SCRIPT_DIR / 'baseline').glob('*'))
    files.update((PROJECT_ROOT / 'detection/pro_handbook/sam_py_demo').glob('*.py'))
    for folder in ('detection/pro_handbook/sam_py_demo/modules',
                   'detection/pro_handbook/sam_py_demo/OCR',
                   'detection/pro_handbook/sam3_runtime/service',
                   'xarm7/control', 'Dynamixel_win_pro_hand_book'):
        files.update((PROJECT_ROOT / folder).glob('*.py'))
    for name in ('Retrieval_integration.yaml',
                 'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_sam2_width.py',
                 'detection/pro_handbook/sam_py_demo/get_book_points_sam3_refined_median_depth.py',
                 'detection/pro_handbook/sam_py_demo/get_book_points_no_mask_merge_no_side_filter.py',
                 'detection/pro_handbook/sam3_runtime/integration_service_manager.py',
                 'detection/pro_handbook/sam3_runtime/scripts/start_service.sh',
                 'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml',
                 'xarm7/handeye_pairs/handeye_T_tcp_cam_20261026_233751.json'):
        files.add(PROJECT_ROOT / name)
    return sorted(files)


def retry_rules():
    return {
        'maximum_attempts_including_initial': 4, 'maximum_additional_attempts': 3,
        'shared_automatic_retry_reasons': ['current_threshold', 'empty_grasp', 'correction_limit_exceeded'],
        'current_threshold': 'Insertion J1 abs(current)>2.8 A, required_count=1; existing retreat/close/capture-return then fresh recognition',
        'empty_grasp': 'Post-grasp motor position 3200..3800 inclusive; existing retreat/close/capture-return then fresh recognition',
        'correction_limit_exceeded': 'abs(requested delta Y)>=10 mm: no correction/insertion; retreat/close/capture-return then fresh recognition',
        'recognition_failure': 'recognition_failed; no automatic recognition retry',
        'depth_failure': 'If recognition raises, recognition_failed; no general depth-anomaly retry rule',
        'tracking_failure': 'Invalid LOST/PREDICTED/nonfinite measurement stops correction/insertion; no general automatic retry',
        'device_or_communication_failure': 'Existing stage-dependent exception/stop/recovery handling; SDK retransmission is not an experiment retry',
        'manual_interrupt': 'Existing emergency stop and Pending review; no automatic physical replay',
        'incorrect_success_input': 'Known program failure rejects Y; unknown outcome remains Pending; locked evidence-backed correction retains original records',
        'success_definition': 'Normal program completion then operator Y: specified book fully removed and retained to the prescribed position',
        'prohibited': ['Post-hoc manual recognition retry', 'Trial reassignment', 'Partial reset/exclusion', 'Replacing an interrupted trial'],
        'unresolved_outcomes': 'Remain Pending until evidence-backed adjudication; no silent exclusion or first-attempt replay',
        'formal_rules_sha256': sha256(SCRIPT_DIR / 'FORMAL_EVALUATION_RULES.md'),
        'source': 'retrieval_100test_worker.py, retry_capture.py, experiment_runtime.py',
    }


def verified_recognition_models():
    # Saved Dec11 hashes; disk reads only, no model/framework initialization.
    expected = json.loads((SCRIPT_DIR / 'baseline/recognition_models.json').read_text())
    actual = {path: sha256(Path(path)) for path in expected}
    if actual != expected:
        raise RuntimeError('SAM3/OCR model or dictionary differs from the Dec11 recognition snapshot')
    return actual


def collect_conditions():
    # Only YAML, AST, metadata and disk hashes are read. No robotics/model imports.
    import yaml
    hand_config = yaml.safe_load((PROJECT_ROOT / 'Dynamixel_win_pro_hand_book/config/Dynamixel_config.yaml').read_text())
    if hand_config['thresh']['vel'] != 20 or hand_config['thresh']['pos'] != 150:
        raise RuntimeError('Existing opening/stop thresholds must remain 20 / 150')
    opening_limits = literal_assignments(SCRIPT_DIR / 'experiment_opening.py')
    if any(opening_limits.get(k) != v for k, v in {
        'POLL_INTERVAL_S': .05, 'STABLE_SAMPLES': 3,
        'VELOCITY_UNIT_RPM': .229, 'COUNTS_PER_REVOLUTION': 4096}.items()):
        raise RuntimeError('Opening policy constants do not match recorded conditions')
    config = yaml.safe_load((PROJECT_ROOT / 'Retrieval_integration.yaml').read_text())
    master = Path(config['books']['master_file'])
    if not master.is_absolute():
        master = PROJECT_ROOT / master
    books = json.loads(master.read_text())
    if len(books) != 20:
        raise RuntimeError('Exactly 20 registered books are required; shared config is not modified')
    worker = SCRIPT_DIR / 'retrieval_100test_worker.py'
    tree = ast.parse(worker.read_text())
    heights = [ast.literal_eval(k.value) for n in ast.walk(tree)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == 'run_capture_and_pca_sam3_refined_sam2_width'
               for k in n.keywords if k.arg == 'target_height_m']
    if heights != [TARGET_HEIGHT_M]:
        raise RuntimeError(f'Unexpected worker target height calls: {heights}')
    limits = literal_assignments(worker)
    settings = runpy.run_path(str(PROJECT_ROOT / 'detection/pro_handbook/sam3_runtime/service/settings.py'))
    model = Path(settings['MODEL_PATH'])
    if not model.is_absolute():
        model = PROJECT_ROOT / model
    model_hash = sha256(model)
    if model_hash != settings['BOOK_SPINE_EXPECTED_SHA256']:
        raise RuntimeError('Configured SAM3 checkpoint differs from the existing expected SHA-256')
    recognition_model_hashes = verified_recognition_models()
    files = source_files()
    sources = {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in files}
    environment = {}
    for p in files:
        if p.suffix != '.py':
            continue
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('get', 'getenv', 'setdefault') and n.args:
                key = n.args[0]
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.startswith(('BOOK_', 'SAM3_', 'SAM2_', 'OCR_', 'PP_')):
                    environment[key.value] = os.environ.get(key.value)
    # Existing worker/lifecycle assignments, not new runtime overrides.
    environment.update(BOOK_OCR_RELOAD_EACH_SEQUENCE='1', BOOK_OCR_DEVICE='gpu', BOOK_OCR_GPU_SAFE='1')
    environment['BOOK_SEGMENTATION_BACKEND'] = os.environ.get('BOOK_SEGMENTATION_BACKEND', 'sam3')
    environment['SAM3_ENDPOINT'] = os.environ.get('SAM3_ENDPOINT', 'http://127.0.0.1:8765')
    versions = {}
    for name in ('numpy', 'opencv-python', 'scipy', 'PyYAML'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        'formal75_private': {
            'hand': 'synchronous torque OFF after velocity-stop and final position read; no hold timer',
            'ocr': 'Dec11 normal book pipeline; owned-child termination verified before replacement',
            'post_correction_rgb': {'enabled': False, 'status': 'disabled_by_protocol',
                'safety': 'post-correction monitor and require_stopped retained'},
            'gripper_opening': {
                'goal': 'original calibrated relative increment minus nominal-effective backlash BEFORE original clamp; one write; no retry/reconnect',
                'backlash_compensation': backlash_settings(),
                'completion': 'position error < 150 counts AND abs(velocity) < 20 raw counts, 3 consecutive samples after motion observed or zero-distance command',
                'poll_interval_s': 0.05, 'stable_samples': 3,
                'position_threshold_counts': 150, 'velocity_threshold_raw': 20,
                'timeout_policy': '(abs(goal-start)+2*150)/(20*0.229*4096/60)+3*0.05 seconds; conservative deadline, not predicted duration',
                'placement': 'after reaching and opening command, before tracker.stop and Y correction',
                'failure': 'emergency halt; no insertion, command retry or automatic trial retry',
                'evidence': 'gripper_opening.json; encoder counts, not physical jaw-width measurement'},
            'pause': 'q after committed decision; restoration remains unconfirmed',
            'logs': 'results-root/logs; no shared ODS/current-summary append',
            'shutdown': 'attempt every cleanup step; persist failures; nonzero exit; completion notice after OCR shutdown',
        },
        'target_height_m': TARGET_HEIGHT_M,
        'target_definition': 'metres along the PCA book longitudinal axis from the estimated 0.5-percentile bottom; not camera Y',
        'selected_point_height': 'Separate saved target_longitudinal.selected_height_from_bottom_m; existing tolerance/fallback unchanged',
        'model': {'path': str(model.resolve()), 'disk_sha256': model_hash,
                  'expected_sha256': settings['BOOK_SPINE_EXPECTED_SHA256'],
                  'proof_scope': 'Configured on-disk checkpoint; not proof of a pre-existing service in-memory checkpoint'},
        'recognition': {'sam_device': 'gpu', 'mask_refinement_mode': 'refine_only',
                        'mask_width_mode': 'slice_minmax_median', 'depth_processing_mode': 'legacy', 'ocr_threshold': 40,
                        'ocr_clockwise_angles_deg': [60, 90, 120],
                        'capture': {'width': 1280, 'height': 720, 'fps': 6, 'warmup_frames': 10},
                        'depth_pipeline': 'disparity, spatial, depth, hole_filling; unchanged source hashes below',
                        'depth_filter': {'decimation_applied': False, 'spatial_magnitude': 2.0,
                                         'spatial_alpha': 0.5, 'spatial_delta': 20.0,
                                         'hole_filling': 'RealSense default'},
                        'depth_median_band_counts': 30, 'ransac_distance_m': 0.008, 'ransac_n': 3, 'ransac_iterations': 1200,
                        'model_service_settings': {k: settings[k] for k in ('PROMPT', 'SCORE_THRESHOLD', 'PROCESSOR_CONFIDENCE_THRESHOLD', 'MIN_AREA', 'NMS_IOU_THRESHOLD')}},
        'position_correction': {k: v for k, v in limits.items() if k.startswith('REPROJECTION_')},
        'reference_distance_mm': literal_assignments(SCRIPT_DIR / 'experiment_tracking.py')['DISTANCE_CONVERSION_DEPTH_MM'],
        'abnormal_current': {'joint': 1, 'absolute_A': 2.8, 'comparison': '>', 'required_count': 1},
        'empty_grasp': {k: limits[k] for k in ('EMPTY_GRASP_POSITION_MIN', 'EMPTY_GRASP_POSITION_MAX')},
        'insertion_command_mm': 87, 'retry_rules': retry_rules(),
        'plan': {'books': books, 'book_count': 20, 'repetitions': 5, 'trials': 100,
                 'order': 'master order, five consecutive trials per book', 'master_path': str(master.resolve()), 'master_sha256': sha256(master)},
        'recognition_model_sha256': recognition_model_hashes,
        'source_sha256': sources,
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, text=True).strip(),
        'environment': dict(sorted(environment.items())), 'python_package_versions': versions,
    }


def validate_prepared(root):
    root = check_destination(root)
    path = root / CONDITIONS_FILE
    if not path.exists():
        raise RuntimeError('75 mm conditions are not prepared; run --prepare with a new independent results root')
    saved = json.loads(path.read_text())
    actual = collect_conditions()
    if saved.get('schema_version') != 1 or saved.get('conditions') != actual:
        raise RuntimeError('Frozen experiment conditions/source/model changed; refusing to mix results (do not edit the frozen manifest)')
    from experiment_runtime import write_experiment_plan
    # This must already exist; never silently recreate a missing frozen plan.
    plan = root / 'experiment_plan.csv'
    if not plan.exists() or sha256(plan) != saved['plan_sha256']:
        raise RuntimeError('Frozen experiment plan changed or is missing')
    write_experiment_plan(root, actual['plan']['books'])
    return saved


def prepare(session):
    from experiment_runtime import atomic_json
    root = check_destination(session.root)
    path = root / CONDITIONS_FILE
    if path.exists():
        return validate_prepared(root)
    if any(p.name != '.experiment.lock' for p in root.iterdir()):
        raise RuntimeError('Preparation requires an empty independent root; existing records are never adopted or reset')
    conditions = collect_conditions()
    session.register_master(conditions['plan']['books'], conditions['retry_rules']['maximum_attempts_including_initial'])
    value = {'schema_version': 1, 'prepared_at': now_jst(), 'experiment_started_at': None,
             'conditions': conditions, 'plan_sha256': sha256(root / 'experiment_plan.csv')}
    atomic_json(path, value)
    return value


def refreeze(session):
    """Archive preparation, never reset trials; allowed only before any launch."""
    import shutil
    import uuid
    from experiment_runtime import atomic_json
    root = check_destination(session.root)
    if session._lock is None:
        raise RuntimeError('Exclusive experiment lock required')
    session.load()
    if (session.rows or session.attempt_rows or session.manifests
            or any((root / name).exists() for name in ('trials', 'raw_captures', 'launches', 'experiment_start.json', 'adjudications'))):
        raise RuntimeError('Refreeze is forbidden after reservation, launch or administrative decisions; no reset performed')
    path = root / CONDITIONS_FILE
    previous = json.loads(path.read_text())
    actual = collect_conditions()
    protected = set(previous['conditions']) - {'source_sha256', 'retry_rules'}
    if any(previous['conditions'][key] != actual[key] for key in protected):
        raise RuntimeError('Physical/recognition/model/environment conditions changed; refreeze refused')
    allowed = {str(p.relative_to(PROJECT_ROOT)) for p in (
        SCRIPT_DIR / 'experiment_runtime.py', SCRIPT_DIR / 'experiment_adjudication.py',
        SCRIPT_DIR / 'retrieval_100test.py', SCRIPT_DIR / 'retrieval_100test_worker.py',
        SCRIPT_DIR / 'experiment_conditions.py', SCRIPT_DIR / 'FORMAL_EVALUATION_RULES.md')}
    old_sources, new_sources = previous['conditions']['source_sha256'], actual['source_sha256']
    changed = {p for p in old_sources.keys() | new_sources.keys() if old_sources.get(p) != new_sources.get(p)}
    if changed - allowed:
        raise RuntimeError(f'Non-management source changed: {sorted(changed - allowed)}')
    if sha256(root / 'experiment_plan.csv') != previous['plan_sha256']:
        raise RuntimeError('Plan changed; refusing refreeze')
    archive = root / 'preparations' / uuid.uuid4().hex
    archive.mkdir(parents=True, exist_ok=False)
    records = {}
    for name in (CONDITIONS_FILE, 'experiment.json', 'experiment_plan.csv', 'book_summary.csv'):
        shutil.copy2(root / name, archive / name)
        records[name] = sha256(root / name)
        if records[name] != sha256(archive / name):
            raise RuntimeError('Preparation archive verification failed')
    atomic_json(archive / 'archive_manifest.json', records)
    value = {'schema_version': 1, 'prepared_at': now_jst(), 'experiment_started_at': None,
             'previous_preparation_sha256': records[CONDITIONS_FILE],
             'previous_preparation_directory': str(archive),
             'conditions': actual, 'plan_sha256': previous['plan_sha256']}
    metadata = json.loads((root / 'experiment.json').read_text())
    metadata['worker_sha256'] = sha256(SCRIPT_DIR / 'retrieval_100test_worker.py')
    metadata['script_sha256'] = {p.name: sha256(p) for p in sorted(SCRIPT_DIR.glob('*.py'))}
    atomic_json(root / 'experiment.json', metadata)
    atomic_json(path, value)
    return validate_prepared(root)


def record_launch(root):
    from experiment_runtime import atomic_json
    root = check_destination(root)
    value = {'launch_requested_at': now_jst(), 'target_height_m': TARGET_HEIGHT_M,
             'conditions_sha256': sha256(root / CONDITIONS_FILE),
             'time_definition': 'Supervisor about to launch worker, before model/hardware initialization; physical trial timestamps are in trial journals'}
    start = root / 'experiment_start.json'
    if not start.exists():
        atomic_json(start, value)
    import uuid
    atomic_json(root / 'launches' / (uuid.uuid4().hex + '.json'), value)


def record_service_state(root, service):
    """Record the existing lifecycle result, without querying or restarting it."""
    import uuid
    from experiment_runtime import atomic_json
    atomic_json(Path(root) / 'launches' / ('sam3_' + uuid.uuid4().hex + '.json'), {
        'recorded_at': now_jst(), 'health_payload': service.health_payload,
        'used_preexisting_ready_service': service.used_preexisting_ready_service,
        'started_by_this_process': service.started_by_this_process,
        'proof_scope': 'Health reports paths; it does not independently hash in-memory weights',
    })
