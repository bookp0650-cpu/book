"""Full content inventory; writes only this analysis directory."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
RUN=ROOT/'captures/thesis/manip_100test_75mm_formal_A_restart_20261216_224452'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

stage=sys.argv[1]
assert stage in ('before','after')
files={}
for p in sorted(RUN.rglob('*')):
    if p.is_symlink():raise RuntimeError(f'Unexpected symlink: {p}')
    if p.is_file():files[str(p.relative_to(RUN))]={'bytes':p.stat().st_size,'sha256':sha(p)}
snapshot=ROOT/'captures/thesis/manip_100test_75mm_formal_A_20261216_backups/restart_20261216_224452/source_manifest.json'
sources={rel:sha(ROOT/rel) for rel in json.loads(snapshot.read_text())}
value={'experiment_files':files,'sources':sources,'files':len(files),'bytes':sum(v['bytes'] for v in files.values())}
(OUT/f'preservation_{stage}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
if stage=='after':
    before=json.loads((OUT/'preservation_before.json').read_text())
    assert value==before,'Content changed; investigate'
    print('ALL_EXPERIMENT_AND_199_SOURCE_HASHES_UNCHANGED')
print(stage,value['files'],value['bytes'])
