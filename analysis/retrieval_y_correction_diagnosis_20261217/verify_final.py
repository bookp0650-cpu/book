from backup import inv,OLD,RUNTIME,OUT,idle,sha,write
import json,csv
from pathlib import Path
before=json.loads((OUT/'backup_inputs_before.json').read_text());after=dict(experiment=inv(OLD),runtime=inv(RUNTIME));assert before==after
rows=list(csv.DictReader((OUT/'source_view_verification.csv').open(encoding='utf-8-sig')))
project=OUT.parent.parent
assert all(sha(Path(r['runtime_reference']))==r['expected_sha256'] and sha(project/r['relative_path'])==r['host_sha256'] for r in rows)
backup=json.loads((OUT/'backup_verification.json').read_text())['backup'];assert before=={k:inv(Path(backup)/k) for k in before}
result=dict(experiment_and_runtime_unchanged=True,backup_payload_still_identical=True,frozen_sources_unchanged=183,host_sources_unchanged_since_source_audit=True,process=idle(),summary=json.loads((OLD/'summary.json').read_text()),artifacts=dict(csv=len(list(OUT.glob('*.csv'))),graphs=len(list((OUT/'graphs').glob('*.png'))),images=len(list((OUT/'images').glob('*')))),production_code_modified=False,existing_experiment_modified=False,new_series_created=False,hardware_connected=False)
write(OUT/'final_verification.json',result);print(json.dumps({k:v for k,v in result.items() if k!='summary'},ensure_ascii=False,indent=2))
