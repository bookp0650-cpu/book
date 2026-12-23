#!/usr/bin/env python3
"""Read saved experiment evidence only. No repairs, SDK imports or device connections."""
import argparse
import json
from pathlib import Path
from experiment_runtime import Session

def inspect(root):
    root=Path(root).resolve()
    if not (root/'experiment_conditions.json').is_file():
        raise RuntimeError('Prepared results root required')
    s=Session(root);s.load()
    print('保存先:',root)
    print('確定件数:',len(s.rows),'総試行:',len(s.attempt_rows),'Pending:',len(s.pending))
    print('次回:',None if s.complete else s.next_plan['trial_id'])
    print('復元確認待ち:',s.needs_restoration['trial_id'] if s.needs_restoration else 'なし')
    for row in s.rows[-3:]:
        print('結果:',row['trial_id'],'manual_success=',row['manual_success'],'attempt_count=',row['attempt_count'])
    shots=sorted((root/'trials').glob('*/*/post_correction/capture.json'))
    print('保存済み補正後RGB記録数:',len(shots))
    for p in shots[-4:]:
        v=json.loads(p.read_text())
        print('補正後RGB:',p,'success=',v.get('success'),'追加秒=',v.get('additional_capture_time_s'),
              'frame=',v.get('after_capture',{}).get('frame_id'),'error=',v.get('error'))
    for p in sorted((root/'logs/shutdown').glob('*.json'),key=lambda p:p.stat().st_mtime)[-4:]:
        v=json.loads(p.read_text());print('終了記録:',p,'success=',v['success'],'steps=',v['steps'])
    owner=root/'logs/ocr_worker_owner.json'
    if owner.exists():print('OCR所有記録:',json.loads(owner.read_text()))
    for name in ('results.csv','attempts.csv','book_summary.csv','summary.json','logs/retrieval_log.csv',
                 'logs/j1_current_summary.csv','logs/j1_current_summary_v2.csv','logs/ocr_lifecycle.jsonl'):
        p=root/name;print('ログ:',p,'bytes=',p.stat().st_size if p.is_file() else '未作成')
    print('未実施時は結果・画像・終了ログが未作成で正常です。上記は保存記録であり実機の現在状態は確認しません。')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--results-root',type=Path,required=True)
    inspect(parser.parse_args().results_root)
