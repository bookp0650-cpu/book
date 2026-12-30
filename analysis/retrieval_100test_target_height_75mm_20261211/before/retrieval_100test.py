#!/usr/bin/env python3
"""100-trial retrieval experiment entry point; --status never loads hardware APIs."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]
sys.path.insert(0, str(SCRIPT_DIR))
from experiment_runtime import (ExperimentHalt, Session, atomic_json, print_summary,
                                require_stopped, summary_for)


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
    session.preflight()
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
    parser.add_argument('--results-root', type=Path, default=SCRIPT_DIR.parent,
                        help='Explicit independent experiment root (default: formal manip_100test)')
    args = parser.parse_args(argv)
    session = Session(args.results_root)
    try:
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
            return 0
        with session:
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
    except (ExperimentHalt, EOFError, KeyboardInterrupt, Exception) as exc:
        print(f'[EXPERIMENT STOP] {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
