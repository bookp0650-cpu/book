"""Offline, lock-protected backup and reset. Never imports or calls hardware APIs."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo
from experiment_runtime import Session, atomic_json

STATE_NAMES={'trials','results.csv','attempts.csv','experiment_plan.csv','book_summary.csv',
             'summary.json','experiment.json','.experiment.lock'}
WORKERS={'retrieval_100test.py','retrieval_100test_worker.py','Retrieval_integration_from_capture_roop.py'}

def running_experiments():
    result=subprocess.run(['ps','-eo','pid=,comm=,args='],capture_output=True,text=True,check=True)
    found=[]
    for line in result.stdout.splitlines():
        parts=line.strip().split(None,2)
        if len(parts)!=3 or not parts[1].startswith(('python','retrieval')):continue
        try:args=shlex.split(parts[2])
        except ValueError:raise RuntimeError('Cannot parse process inventory')
        if any(Path(arg).name in WORKERS for arg in args):found.append(line.strip())
    return found

def inventory(root,names):
    result={}
    for name in sorted(names):
        p=root/name
        if p.is_symlink():raise RuntimeError(f'Refusing symlink state: {p}')
        for f in sorted(p.rglob('*')) if p.is_dir() else [p]:
            if f.is_symlink():raise RuntimeError(f'Refusing symlink state: {f}')
            if f.is_file():
                result[str(f.relative_to(root))]={'size':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
    return result

def backup_reset(root,books,*,process_probe=running_experiments,now=None):
    root=Path(root).resolve()
    active=process_probe()
    if active:raise RuntimeError('Experiment process still running; no backup/reset performed: '+repr(active))
    unknown={p.name for p in root.iterdir()}-STATE_NAMES-{'script','backups'}
    if unknown:raise RuntimeError('Review unclassified files before reset: '+repr(unknown))
    saved=json.loads((root/'experiment.json').read_text())
    if books!=saved['books'] or len(books)!=20 or saved['max_attempts']!=4:
        raise RuntimeError('Master or retry limit mismatch')
    # Do not replace/unlink this inode: other launchers must share this same lock.
    with (root/'.experiment.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if process_probe():raise RuntimeError('Experiment started during preflight')
        names={p.name for p in root.iterdir()} & STATE_NAMES
        before=inventory(root,names)
        script_source=inventory(root,{'script'})
        stamp=(now or datetime.now(ZoneInfo('Asia/Tokyo'))).strftime('%Y%m%d_%H%M%S')
        destination=root/'backups'/f'test_run_{stamp}'
        destination.mkdir(parents=True,exist_ok=False)
        for name in sorted(names):
            source=root/name
            if source.is_dir():shutil.copytree(source,destination/name)
            else:shutil.copy2(source,destination/name)
        # Include the requested report and current implementation/test evidence.
        shutil.copytree(root/'script',destination/'script')
        shutil.copy2(root/'script/log_validation_report.md',destination/'log_validation_report.md')
        if inventory(destination,{'script'})!=script_source or inventory(root,{'script'})!=script_source:
            raise RuntimeError('Script/report backup verification failed; reset cancelled')
        if (destination/'log_validation_report.md').read_bytes()!=(root/'script/log_validation_report.md').read_bytes():
            raise RuntimeError('Report backup verification failed')
        copied=inventory(destination,names)
        if copied!=before or inventory(root,names)!=before:
            raise RuntimeError('Backup or source changed; reset cancelled')
        atomic_json(destination/'backup_manifest.json',{'timezone':'Asia/Tokyo','state_files':before,
            'state_file_count':len(before),'script_files':script_source,'process_check':[],'lock_exclusive':True,'verified':True})
        # Build and validate the zero state before touching the current experiment.
        with tempfile.TemporaryDirectory(prefix='manip_100test_zero_') as tmp:
            fresh=Session(Path(tmp));fresh.register_master(books,4);fresh.preflight()
            fresh.load()
            assert not fresh.rows and not fresh.attempt_rows and not fresh.pending
            assert fresh.books[0]['book_name']==books[0]['book_name']
            if process_probe() or inventory(root,names)!=before or inventory(root,{'script'})!=script_source:
                raise RuntimeError('State/process changed before reset; original state retained')
            # Preserve the original tree as well as its verified copy. Rename avoids
            # partial deletion; all old path strings remain untouched in the backup.
            if (root/'trials').exists():
                (root/'trials').rename(destination/'original_trials')
            (root/'trials').mkdir()
            for name in sorted(STATE_NAMES-{'trials','.experiment.lock'}):
                staged=root/f'.reset-{name}'
                shutil.copy2(Path(tmp)/name,staged)
                staged.replace(root/name)
        status=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('retrieval_100test.py')),
            '--status','--results-root',str(root)],capture_output=True,text=True,check=True)
        (destination/'reset_status.txt').write_text(status.stdout)
        after=Session(root);after.load()
        assert not after.rows and not after.attempt_rows and not after.pending and not after.needs_restoration
        assert inventory(destination,names)==before, 'Backup changed after reset'
        atomic_json(destination/'reset_verification.json',{'completed_trials':0,'success_count':0,
            'failure_count':0,'total_attempt_count':0,'total_retry_count':0,'pending':[],
            'next_trial_id':'001','next_book_title':after.books[0]['book_name'],
            'backup_state_reverified':inventory(destination,names)==before})
        # Keep the archived reports/scripts byte-identical to the pre-reset snapshot.
        # The new reset evidence lives separately in this backup directory.
        assert inventory(root,{'script'})==script_source
        assert inventory(destination,{'script'})==script_source
        return destination,status.stdout

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    args=parser.parse_args()
    import yaml
    project=Path(__file__).resolve().parents[4]
    config=yaml.safe_load((project/'Retrieval_integration.yaml').read_text())
    master=Path(config['books']['master_file'])
    if not master.is_absolute():master=project/master
    books=json.loads(master.read_text())
    target,status=backup_reset(args.root,books)
    print('Backup:',target);print(status)

if __name__=='__main__':main()
