#!/usr/bin/env python3
"""100-trial retrieval experiment entry point; --status never loads hardware APIs."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[4]
sys.path.insert(0, str(SCRIPT_DIR))
from experiment_runtime import (ExperimentHalt, ExperimentPaused, Session, atomic_json, print_summary,
                                require_stopped, summary_for)
import experiment_conditions as conditions


def stopped_probe():
    """Recovery only: direct SDK reads; never instantiate motion-initializing XArm7."""
    sys.path.insert(0, str(PROJECT_ROOT))
    import yaml
    from xarm.wrapper import XArmAPI
    config = yaml.safe_load((PROJECT_ROOT / 'Retrieval_integration.yaml').read_text())
    api = XArmAPI(config['robot']['xarm']['host'], is_radian=True)
    try:
        require_stopped(api)
    finally:
        api.disconnect()


def review_pending(session, probe=stopped_probe):
    session.load()
    if not session.pending:
        return False
    manifest, = session.pending
    probe()
    print('未確定の実験を確認します。実機の初期化・再試行・移動は行いません。')
    print('既存の停止・退避処理が完了し、アームとハンドが停止していることを確認してください。')
    if session.input_fn('確認できた場合のみ STOP と入力: ').strip() != 'STOP':
        raise ExperimentHalt('Stopped/recovery confirmation unfinished; trial remains pending')
    session.stopped_check = probe
    session.prepare_stopped_review(manifest)
    session.collect_manual(manifest)
    session.confirm_restored(manifest)
    return True


def run_worker(session):
    conditions.validate_prepared(session.root)
    session.preflight()
    conditions.record_launch(session.root)
    env = os.environ.copy()
    env['BOOK_100TEST_RESULTS_ROOT'] = str(session.root)
    env['BOOK_100TEST_LOCK_FD'] = str(session._lock.fileno())
    worker = subprocess.Popen(
        [sys.executable, str(SCRIPT_DIR / 'retrieval_100test_worker.py')],
        cwd=PROJECT_ROOT, env=env, pass_fds=(session._lock.fileno(),))
    interrupted = False
    try:
        return worker.wait()
    except KeyboardInterrupt:
        interrupted = True
        if worker.poll() is None:
            # The copied integration's existing SIGINT handler emergency-stops.
            worker.send_signal(signal.SIGINT)
        worker.wait()
        return 130
    finally:
        if interrupted:
            print('[EXPERIMENT] operator interruption; no further worker is launched')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true', help='Read saved status only; no hardware imports')
    parser.add_argument('--review-pending', action='store_true',
                        help='Review a saved unfinished trial after stopped-state verification; then exit')
    parser.add_argument('--prepare', action='store_true',
                        help='Freeze 75 mm conditions and the plan without hardware/model initialization')
    parser.add_argument('--refreeze', action='store_true', help='Archive previous preparation and refreeze only an unstarted experiment')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--correct-result', metavar='TRIAL_ID', help='Correct a completed decision with retained evidence; no hardware')
    action.add_argument('--resolve-pending', metavar='TRIAL_ID', help='Resolve an archived Pending outcome from evidence; no hardware')
    parser.add_argument('--attempt-id', type=int)
    parser.add_argument('--decision', choices=['Y', 'N'])
    parser.add_argument('--reason')
    parser.add_argument('--evidence', type=Path, action='append', default=[])
    parser.add_argument('--category', choices=['operator_observation', 'external_interruption'], default='operator_observation')
    parser.add_argument('--results-root', type=Path, default=conditions.DEFAULT_RESULTS_ROOT,
                        help='Independent 75 mm experiment root; legacy 90 mm root is status-only')
    args = parser.parse_args(argv)
    session = Session(args.results_root)
    try:
        admin = args.correct_result or args.resolve_pending
        if sum(bool(x) for x in (args.status, args.prepare, args.refreeze, args.review_pending, admin)) > 1:
            raise RuntimeError('Choose only one status/preparation/review/administrative action')
        if admin and (args.attempt_id is None or args.decision is None or not args.reason or not args.evidence):
            raise RuntimeError('Administrative decisions require --attempt-id, --decision, --reason and --evidence')
        if not admin and (args.attempt_id is not None or args.decision or args.reason or args.evidence or args.category != 'operator_observation'):
            raise RuntimeError('Decision arguments require an administrative action; refusing to launch hardware')
        if args.prepare and (args.status or args.review_pending):
            raise RuntimeError('--prepare cannot be combined with status or pending review')
        if args.status:
            session.load()
            print_summary(summary_for(session.rows, session.attempt_rows))
            print('Pending:', [(m['trial_id'], m['phase']) for m in session.pending])
            print('復元確認待ち:', session.needs_restoration['trial_id'] if session.needs_restoration else 'なし')
            print('実施済み実験数:', len(session.rows))
            print('成功回数:', sum(int(r['manual_success']) for r in session.rows))
            print('失敗回数:', sum(int(r['manual_success']) == 0 for r in session.rows))
            if not session.complete and not session.pending:
                plan = session.next_plan
                print('次回実験番号:', plan['trial_id'])
                print('次回対象書籍:', plan.get('book_title', '未登録'))
            condition_path = session.root / conditions.CONDITIONS_FILE
            if condition_path.exists():
                import json
                saved = json.loads(condition_path.read_text())
                print('目標高さ [m]:', saved['conditions']['target_height_m'])
                print('実験開始記録:', 'あり' if (session.root / 'experiment_start.json').exists() else '未開始')
            return 0
        conditions.check_destination(session.root)
        if args.prepare and session.root.exists() and not (session.root / conditions.CONDITIONS_FILE).exists():
            if any(p.name != '.experiment.lock' for p in session.root.iterdir()):
                raise RuntimeError('Preparation requires an empty independent root; no existing data is changed')
        with session:
            if admin:
                from experiment_adjudication import administrative_decision
                event = administrative_decision(session, admin, args.attempt_id,
                    int(args.decision == 'Y'), args.reason, args.evidence,
                    resolve_pending=bool(args.resolve_pending), category=args.category)
                print('[ADMINISTRATIVE DECISION]', event['event_id'], 'no hardware initialized')
                return 0
            if args.refreeze:
                saved = conditions.refreeze(session)
                print('[REFROZEN]', saved['prepared_at'], 'no hardware/model initialization')
                return 0
            if args.prepare:
                saved = conditions.prepare(session)
                print('[PREPARED] target_height_m =', saved['conditions']['target_height_m'])
                print('[PREPARED] results root:', session.root)
                print('[PREPARED] hardware/model initialization: none; experiment not started')
                return 0
            session.recover_decisions()
            if session.pending:
                review_pending(session)
                print('[EXPERIMENT] saved review only; run the command again to resume motion')
                return 0
            if session.needs_restoration:
                stopped_probe()
                if session.input_fn('停止・退避およびハンド停止を確認できた場合のみ STOP と入力: ').strip() != 'STOP':
                    raise ExperimentHalt('Stopped/restoration confirmation unfinished')
                session.stopped_check = stopped_probe
                session.confirm_restored(session.needs_restoration)
                print('[EXPERIMENT] restoration saved only; run again to resume motion')
                return 0
            if args.review_pending:
                print('[EXPERIMENT] no unfinished experiment or restoration')
                return 0
            if session.complete:
                print('[EXPERIMENT] 100 valid operator decisions already recorded; finished')
                return 0
            code = run_worker(session)
            session.load()
            if code not in (0, 2, 130) and session.pending:
                # Fatal safety exits preserve their original stop/retreat/exit
                # behavior. Only the operator review runs in this process.
                session.recover_decisions()
                if session.pending:
                    review_pending(session)
            if code != 0:
                print(f'[EXPERIMENT] worker stopped (code={code}); no automatic restart')
            return code
    except ExperimentPaused:
        print('[EXPERIMENT] saved and paused; restoration remains unconfirmed')
        return 0
    except (ExperimentHalt, EOFError, KeyboardInterrupt, Exception) as exc:
        print(f'[EXPERIMENT STOP] {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
