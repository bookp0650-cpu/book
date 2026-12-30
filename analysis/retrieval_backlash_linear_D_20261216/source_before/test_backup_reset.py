"""Reset tests use temporary mock artifacts and never access live experiment state."""
from datetime import datetime
import contextlib
import fcntl
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import backup_reset as maintenance
import experiment_runtime as rt

class Reset(unittest.TestCase):
    def prepare(self,root):
        books=[{'book_name': '簡単実践ロボットシミュレーション' if i==0 else f'book{i}'} for i in range(20)]
        s=rt.Session(root,input_fn=lambda p:'Y' if '[Y/N]' in p else '',stopped_check=lambda:None)
        s.register_master(books,4);rt.configure(s)
        log=rt.TrialLog(books[0]['book_name'],1,root.parent/'source')
        log.shot_dir.mkdir(parents=True);(log.shot_dir/'rgb.bin').write_bytes(b'original')
        log.row['retrieval_status']='success';log.end_motion();log.finish()
        (root/'.experiment.lock').touch();(root/'script').mkdir()
        (root/'script/log_validation_report.md').write_text('mock report')
        return books,log

    def test_backup_hashes_zero_status_and_protected_files(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'experiment';books,log=self.prepare(root)
            (root/'backups/older').mkdir(parents=True);(root/'backups/older/file').write_text('keep')
            (root/'script/__pycache__').mkdir()
            (root/'script/__pycache__/mock.pyc').write_bytes(b'mock bytecode')
            original_scripts=maintenance.inventory(root,{'script'})
            lock_inode=(root/'.experiment.lock').stat().st_ino
            dest,status=maintenance.backup_reset(root,books,process_probe=lambda:[],now=datetime(2026,12,4,12,0,0))
            self.assertIn('次回実験番号: 001',status)
            self.assertIn('次回対象書籍: 簡単実践ロボットシミュレーション',status)
            check=json.loads((dest/'backup_manifest.json').read_text())
            self.assertTrue(check['verified'])
            self.assertEqual(maintenance.inventory(dest,maintenance.STATE_NAMES),check['state_files'])
            self.assertTrue(json.loads((dest/'reset_verification.json').read_text())['backup_state_reverified'])
            self.assertEqual((root/'.experiment.lock').stat().st_ino,lock_inode)
            self.assertEqual((log.shot_dir/'rgb.bin').read_bytes(),b'original')
            self.assertEqual((root/'backups/older/file').read_text(),'keep')
            self.assertTrue((root/'script/log_validation_report.md').read_text().startswith('mock report'))
            self.assertEqual((root/'script/log_validation_report.md').read_bytes(),(dest/'log_validation_report.md').read_bytes())
            self.assertTrue((dest/'original_trials').exists())
            self.assertEqual(maintenance.inventory(root,{'script'}),original_scripts)
            self.assertEqual(maintenance.inventory(dest,{'script'}),original_scripts)

    def test_corrupted_backup_blocks_reset_and_preserves_current_state(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'experiment';books,_=self.prepare(root)
            before=maintenance.inventory(root,maintenance.STATE_NAMES)
            original=maintenance.shutil.copy2
            def corrupt(source,destination,*args,**kwargs):
                value=original(source,destination,*args,**kwargs)
                if Path(destination).name=='attempts.csv':
                    Path(destination).write_bytes(b'corrupted copy')
                return value
            with patch.object(maintenance.shutil,'copy2',side_effect=corrupt):
                with self.assertRaisesRegex(RuntimeError,'Backup or source changed'):
                    maintenance.backup_reset(root,books,process_probe=lambda:[])
            self.assertEqual(maintenance.inventory(root,maintenance.STATE_NAMES),before)

    def test_active_process_blocks_all_changes(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'experiment';books,_=self.prepare(root)
            before=maintenance.inventory(root,maintenance.STATE_NAMES)
            with self.assertRaises(RuntimeError):maintenance.backup_reset(root,books,process_probe=lambda:['worker'])
            self.assertEqual(maintenance.inventory(root,maintenance.STATE_NAMES),before)
            self.assertFalse((root/'backups').exists())

    def test_held_lock_blocks_reset_even_without_process_visibility(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'experiment';books,_=self.prepare(root)
            with (root/'.experiment.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):maintenance.backup_reset(root,books,process_probe=lambda:[])
            self.assertFalse((root/'backups').exists())

if __name__=='__main__':unittest.main(verbosity=2)
