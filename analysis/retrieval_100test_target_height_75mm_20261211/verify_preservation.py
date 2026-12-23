"""Hash the complete legacy tree without importing experiment/hardware code."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('phase',choices=['before','after']);args=p.parse_args()
out=Path(__file__).resolve().parent
root=out.parents[1]/'captures/thesis/manip_100test'
rows=[]
for f in sorted(root.rglob('*')):
 if f.is_file():
  digest=hashlib.sha256()
  with f.open('rb') as s:
   for b in iter(lambda:s.read(1024*1024),b''):digest.update(b)
  rows.append(dict(path=str(f.relative_to(root)),size=f.stat().st_size,sha256=digest.hexdigest()))
with (out/f'legacy_tree_{args.phase}.json').open('x') as f:json.dump(rows,f,indent=2)
print(args.phase,len(rows),sum(r['size'] for r in rows),flush=True)
if args.phase=='after':
 before={r['path']:r for r in json.loads((out/'legacy_tree_before.json').read_text())}
 after={r['path']:r for r in rows}
 changed=[n for n in before if n in after and before[n]!=after[n]]
 deleted=sorted(before.keys()-after.keys());added=sorted(after.keys()-before.keys())
 allowed={'script/retrieval_100test.py','script/retrieval_100test_worker.py','script/test_retrieval_100test.py'}
 protected={n:r for n,r in before.items() if n not in allowed}
 bad=[n for n in protected if n not in after or protected[n]!=after[n]]
 result=dict(before_count=len(before),after_count=len(after),changed=changed,deleted=deleted,added=added,
              protected_file_count=len(protected),protected_changes=bad,passed=not bad and not deleted and set(changed)<=allowed)
 (out/'preservation_verification.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2));assert result['passed']
