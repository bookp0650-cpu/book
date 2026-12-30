"""Independent saved-mask/statistic validation, with no perception execution."""
from pathlib import Path
import json,csv,math
import numpy as np
import cv2
from prepare import OUT,ROOT,sha

def main():
 rows=list(csv.DictReader((OUT/'recognition_results.csv').open(encoding='utf-8-sig')))
 s=json.loads((OUT/'recognition_summary.json').read_text())
 assert len(rows)==100 and len({r['case_id'] for r in rows})==100
 ious=[];errors=[];elapsed=[];missing=[]
 for r in rows:
  d=OUT/'full'/r['case_id']
  for name in ['input_rgb.png','gt_mask.png','prediction_mask.png','gt_prediction_comparison.png','recognition_result.png','width_estimation.png','target_point_75mm.png']:
   if not (d/name).exists():missing.append(str(d/name))
  gt=cv2.imread(str(d/'gt_mask.png'),0)>0;pred=cv2.imread(str(d/'prediction_mask.png'),0)>0
  val=float((gt&pred).sum()/(gt|pred).sum());assert abs(val-float(r['iou']))<1e-12;ious.append(val)
  if r['pred_width_mm']:
   error=float(r['pred_width_mm'])-float(r['gt_width_mm']);assert abs(error-float(r['width_signed_error_mm']))<1e-12;errors.append(error)
  elapsed.append(float(r['recognition_total_s']))
 assert math.isclose(float(np.mean(ious)),s['iou']['mean'],abs_tol=1e-12)
 assert math.isclose(float(np.std(ious)),s['iou']['population_sd'],abs_tol=1e-12)
 assert math.isclose(float(np.mean(np.abs(errors))),s['width_absolute_error_mm']['mean'],abs_tol=1e-12)
 assert math.isclose(float(np.sqrt(np.mean(np.square(errors)))),s['width_rmse_mm'],abs_tol=1e-12)
 assert math.isclose(float(np.mean(elapsed)),s['recognition_time_s']['mean'],abs_tol=1e-12)
 assert sum(x>=0.6469755661501788 for x in ious)==s['iou_threshold_count']
 count=len(list((OUT/'target_comparisons').glob('*.png')));assert count==100
 for name in ['comparison_90mm_75mm.csv','target_point_comparison.csv','book_inclination.csv']:
  assert len(list(csv.DictReader((OUT/name).open(encoding='utf-8-sig'))))==100
 assert s['exact_saved_depth_controls']['all_actual_target_reproductions_exact']
 result=dict(passed=not missing,scene_rows=100,comparison_images=count,missing_images=missing,statistics_recomputed=True,valid_width_count=len(errors),report_exists=(OUT/'REPORT.md').exists(),paper_tables_exist=all((OUT/n).exists() for n in ['paper_table.md','paper_table.tex']))
 (OUT/'artifact_validation.json').write_text(json.dumps(result,indent=2)+'\n')
 # Hash every deliverable after all writes, excluding this self-referential inventory.
 hashes={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in ['output_manifest.json'] and not p.name.endswith('.log')}
 (OUT/'output_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')
 print(json.dumps(result,indent=2))
 assert result['passed']
if __name__=='__main__':main()
