from pathlib import Path
import csv,json,hashlib,re,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
def main():
    d=list(csv.DictReader(open(ROOT/'depth_filter_comparison.csv')));g=list(csv.DictReader(open(ROOT/'geometry_comparison.csv')));s=list(csv.DictReader(open(ROOT/'frame_stability.csv')))
    assert len(d)==len(g)==960;assert len(s)==630
    assert len({(r['frame'],r['book'],r['condition']) for r in d})==960
    assert all(float(r['abnormal_pixels'])==0 for r in d if r['condition'] in ['B','C','D','E','A_clean','F_same_median_global'])
    assert all(float(r['filled_pixels'])==0 for r in d if r['condition'] in ['B','C','D'] and r['kind']=='aligned_raw')
    assert all(r['input_measured_pixels']=='' for r in d if r['kind']=='already_filtered_control')
    assert all(r['geometry_ok']=='True' for r in g if r['condition']=='C' and r['tag'] in ['frame_t5','frame_t10'])
    checked=0
    for p in (ROOT/'captures/comparison').glob('*/book_*.npz'):
        if 'pointcloud' in p.name:continue
        a=np.load(p);box=a['bbox_yxyx'];shape=(box[2]-box[0],box[3]-box[1]);assert a['mask'].shape==shape
        for k in a.files:
            if k in ['bbox_yxyx','mask']:continue
            assert a[k].shape==shape
            if k.endswith('_origin'):assert set(np.unique(a[k]))<={0,1,2,3}
        checked+=1
    assert checked==138
    report=(ROOT/'REPORT.md').read_text()
    for path in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report):assert (ROOT/path).is_file(),path
    integrity={}
    for kind in ['source','input']:
        original=json.loads((ROOT/f'evidence/{kind}_sha256_before.json').read_text());changed=[p for p,h in original.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h];assert not changed,changed;integrity[kind]=dict(files=len(original),unchanged=True)
    status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True);(ROOT/'evidence/git_status_after.txt').write_text(status)
    # The output path was absent before this task; outside it, status is unchanged.
    before=(ROOT/'evidence/git_status_before.txt').read_text().splitlines();after=status.splitlines()
    excluded='analysis/book_spine_depth_filter_comparison_20261205'
    git_unchanged=[x for x in before if excluded not in x]==[x for x in after if excluded not in x]
    result=dict(depth_rows=len(d),geometry_rows=len(g),stability_rows=len(s),book_arrays=checked,guardrails=json.loads((ROOT/'evidence/filter_guardrail_tests.json').read_text()),integrity=integrity,git_status_outside_new_output_unchanged=git_unchanged,all_checks_passed=True)
    (ROOT/'evidence/final_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    files={str(p.relative_to(ROOT)):dict(size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in ROOT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts}
    (ROOT/'evidence/artifact_manifest.json').write_text(json.dumps(files,indent=2));print('files',len(files),'bytes',sum(x['size'] for x in files.values()))
if __name__=='__main__':main()
