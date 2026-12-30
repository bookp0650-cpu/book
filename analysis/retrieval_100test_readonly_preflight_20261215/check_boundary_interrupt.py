"""Fake stopped hardware and temporary journal; no live imports or signals."""
import sys,tempfile,json,contextlib,io
from pathlib import Path
r=Path('/home/book/pro_book_SAM3/pro_hand_book_python');sys.path.insert(0,str(r/'captures/thesis/manip_100test/script'))
import experiment_runtime as rt
stops=[]
def answer(prompt):
 if '[Y/N]' in prompt:return 'Y'
 if '再配架' in prompt:raise EOFError('mock boundary Ctrl+D')
 return ''
with tempfile.TemporaryDirectory(dir='/tmp',prefix='boundary_eof_') as tmp,contextlib.redirect_stdout(io.StringIO()):
 p=Path(tmp);s=rt.Session(p/'out',input_fn=answer,stopped_check=lambda:None,stop_fn=lambda:stops.append('emergency_stop'))
 books=[dict(book_name=f'book{i}',ISBN_number=str(i)) for i in range(20)]
 s.register_master(books,4);s.load();rt.configure(s)
 t=rt.TrialLog('book0',1,p/'raw');t.shot_dir.mkdir(parents=True);t.row['retrieval_status']='success';t.end_motion()
 try:t.finish()
 except rt.ExperimentHalt as e:halt=str(e)
 s.load();result={'completed':len(s.rows),'pending':len(s.pending),'restoration_wait':s.needs_restoration['trial_id'],'next_trial':s.next_plan['trial_id'],'stop_calls':stops,'halt':halt,'scope':'Runtime EOF boundary with fake stopped hardware; main cleanup statically inspected only'}
 assert result['completed']==1 and result['pending']==0 and result['restoration_wait']=='001' and result['next_trial']=='002'
(r/'analysis/retrieval_100test_readonly_preflight_20261215/evidence/boundary_interrupt_mock.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
