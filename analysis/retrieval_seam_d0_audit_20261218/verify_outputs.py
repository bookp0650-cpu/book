#!/usr/bin/env python3
"""Verify audit outputs and source immutability, without importing project code."""
import ast,csv,hashlib,json
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def readcsv(name):
    with (OUT/name).open() as f: return list(csv.DictReader(f))
summary=json.loads((OUT/'summary.json').read_text())
seam=readcsv('seam_by_attempt.csv');depth=readcsv('depth_by_attempt.csv');equation=readcsv('equation_by_attempt.csv')
assert len(seam)==len(depth)==len(equation)==113
assert {(x['trial_id'],x['attempt_id']) for x in seam}=={(x['trial_id'],x['attempt_id']) for x in depth}
assert sum(x['classification']=='accepted' for x in seam)==89
assert sum(x['classification']=='rejected' for x in seam)==24
assert sum(x['correction_status']=='completed' for x in seam)==111
assert all(x['depth_usable']=='False' and x['representative_depth_mm']=='' and x['sensitivity_delta_mm']=='' for x in depth)
assert max(float(x['absolute_equation_difference_mm']) for x in equation)==0
assert len(readcsv('seam_parameters.csv'))==46
assert sum(x['table_III_minimal']=='True' for x in readcsv('seam_parameters.csv'))==6
for script in OUT.glob('*.py'): ast.parse(script.read_text())
verified=0
for x in readcsv('input_integrity.csv'):
    b=(ROOT/x['path']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==x['sha256_before']==x['sha256_after'],x['path']
    assert len(b)==int(x['bytes_before'])==int(x['bytes_after']),x['path']
    verified+=1
additional=json.loads((OUT/'evidence/additional_input_hashes.json').read_text())
for x in additional:
    assert hashlib.sha256((ROOT/x['path']).read_bytes()).hexdigest()==x['sha256'],x['path']
intrinsics=set();selection=set()
for row in depth:
    t=ROOT/row['capture_path']/'tracking'
    meta=json.loads((t/'post_reaching_capture.json').read_text())
    intrinsics.add(json.dumps(meta['camera_intrinsics'],sort_keys=True))
    assert meta['required_pairs']==meta['post_stop_rgb_depth_pairs']==3
    assert meta['capture_error'] is None
    assert json.loads((t/'raw/99_final.json').read_text())['status']=='TRACKING'
assert len(intrinsics)==1
meta=json.loads(next(iter(intrinsics)))
assert meta['coeffs']==[0.0]*5
verification=dict(status='passed',input_files_rechecked=verified,additional_evidence_files_rechecked=len(additional),
                  attempts=113,source_hashes=183,source_hash_mismatches=0,seam_accepted=89,seam_rejected=24,
                  correction_completed=111,depth_usable_under_audit_gates=0,uniform_saved_intrinsics=meta,
                  production_code_imported=False,hardware_or_services_accessed=False)
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
manifest=[]
for p in sorted(OUT.rglob('*')):
    if p.is_file() and p.name!='output_sha256.csv':
        b=p.read_bytes();manifest.append(dict(path=str(p.relative_to(OUT)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
with (OUT/'output_sha256.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(manifest)
print(json.dumps(verification,ensure_ascii=False,indent=2))
