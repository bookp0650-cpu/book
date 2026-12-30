# 根拠の行番号付き抜粋

当時のソースは正式snapshotを優先。現行コードは明示した項目のみ。

## 類似度本体

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py:457)

```text
457: def _safe_similarity_score(query, ocr_text):
458:     """Avoid false perfect matches caused by whitespace-only OCR."""
459:     query_clean = str(query).strip() if query is not None else ""
460:     text_clean = str(ocr_text).strip() if ocr_text is not None else ""
461:     if not query_clean or not text_clean:
462:         return 0
463:     return int(fuzz.partial_ratio(query_clean, text_clean))
464: 
465: 
466: 
467: def match_book_name(query, book_texts, shot_dir, threshold=40.0):
468:     matches = []
469:     all_scores = []
470: 
471:     for name, text in book_texts.items():
472:         combined = " ".join(text) if isinstance(text, (list, tuple)) else str(text)
473:         score = int(fuzz.partial_ratio(query, combined))
474:         all_scores.append({"name": name, "score": score, "text": combined})
475: 
476:         if score > threshold:
477:             matches.append((name, score))
478: 
479:     matches.sort(key=lambda x: x[1], reverse=True)
480:     all_scores.sort(key=lambda d: d["score"], reverse=True)
481: 
482:     save_json(
483:         Path(shot_dir) / "similarity_scores.json",
484:         {
485:             "query": query,
486:             "threshold": threshold,
487:             "scores": all_scores,
488:         },
489:     )
490: 
491:     return matches, all_scores
492: 
493: 
494: def match_book_name_by_angle(
495:     query,
496:     book_texts_by_angle,
497:     shot_dir,
498:     threshold=40.0,
499: ):
500:     """Score each OCR angle independently and retain its maximum per mask."""
501:     angle_fields = (
502:         ("0deg", "text_0deg", "score_0deg"),
503:         ("+30deg", "text_plus30", "score_plus30"),
504:         ("-30deg", "text_minus30", "score_minus30"),
505:     )
506:     names = list(book_texts_by_angle["0deg"].keys())
507:     matches = []
508:     all_scores = []
509: 
510:     for name in names:
511:         row = {"name": name}
512:         angle_scores = []
513: 
514:         for angle, text_field, score_field in angle_fields:
515:             parts = book_texts_by_angle[angle].get(name, [])
516:             text = " ".join(parts) if isinstance(parts, (list, tuple)) else str(parts)
517:             score = _safe_similarity_score(query, text)
518:             row[text_field] = text
519:             row[score_field] = score
520:             angle_scores.append((score, angle, text))
521: 
522:         # Tie order intentionally prefers 0deg, then +30deg, then -30deg.
523:         # Adding rescue angles therefore cannot replace an equally good 0deg result.
524:         final_score, source_angle, final_text = max(
525:             angle_scores,
526:             key=lambda item: item[0],
527:         )
528:         row.update(
529:             {
530:                 # Backward-compatible fields used by existing artifacts/readers.
531:                 "score": final_score,
532:                 "text": final_text,
533:                 "final_score": final_score,
534:                 "final_score_source_angle": source_angle,
535:             }
536:         )
537:         all_scores.append(row)
538: 
539:         if final_score > threshold:
540:             matches.append((name, final_score))
541: 
542:     matches.sort(key=lambda item: item[1], reverse=True)
543:     all_scores.sort(key=lambda row: row["final_score"], reverse=True)
544: 
545:     save_json(
546:         Path(shot_dir) / "similarity_scores.json",
547:         {
548:             "query": query,
549:             "threshold": threshold,
550:             "scoring_mode": "max_independent_angle_scores",
551:             "source_priority_for_ties": ["0deg", "+30deg", "-30deg"],
552:             "scores": all_scores,
553:         },
554:     )
555: 
556:     return matches, all_scores
```

## OCR最大得点の入口

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/only_one_tilted.py:606)

```text
606:     else:
607:         book_texts_by_angle = {}
608:         debug_rows_by_angle = {}
609:         book_boxes = None
610: 
611:         assignment_seconds_by_angle = {}
612:         for angle in ("0deg", "+30deg", "-30deg"):
613:             all_text_polys, all_texts = per_angle_text_data[angle]
614:             assignment_start = time.perf_counter()
615:             angle_book_texts, angle_book_boxes, angle_debug_rows = (
616:                 match_text_to_mask_gpu(
617:                     all_text_polys,
618:                     all_texts,
619:                     masks,
620:                     rgb_path,
621:                     forced_angle=90,
622:                     return_debug=True,
623:                     ocr_batch_size=4,
624:                 )
625:             )
626:             assignment_seconds_by_angle[angle] = float(
627:                 time.perf_counter() - assignment_start
628:             )
629:             book_texts_by_angle[angle] = angle_book_texts
630:             debug_rows_by_angle[angle] = angle_debug_rows
631:             if book_boxes is None:
632:                 book_boxes = angle_book_boxes
633: 
634:         similarity_start = time.perf_counter()
635:         matches, all_scores = match_book_name_by_angle(
636:             query,
637:             book_texts_by_angle,
638:             shot_dir,
639:             threshold,
640:         )
```

## 最終選択

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:440)

```text
440: def merge_ocr_and_masks(
441:     query: str,
442:     masks,
443:     shot_dir: Path,
444:     interactive: bool = True,
445:     threshold: int = 40,
446: ):
447:     """
448:     OCR 結果(json) と SAM マスクを統合して、選択マスクを返す。
449:     """
450:     results = match_text_to_mask_main(query, masks, shot_dir, threshold=threshold)
451: 
452:     book_name = results[0]["name"] if results else None
453: 
454:     sel_idx = None
455:     if not interactive:
456:         sel_idx = 1
457: 
458:     if book_name:
459:         m = re.search(r"(\d+)$", book_name)  # 末尾の連続数字
460:         if m:
461:             sel_idx = int(m.group(1))
462: 
463:     if sel_idx is None:
464:         raise RuntimeError("マスクIDが選べませんでした（OCR結果なし or 対応付け失敗）")
465: 
466:     sel_mask = masks[sel_idx - 1]
467:     mask01 = (np.asarray(sel_mask) > 0).astype(np.uint8)
468: 
469:     return {
470:         "results": results,
471:         "book_name": book_name,
472:         "sel_idx": sel_idx,
473:         "sel_mask": sel_mask,
474:         "mask01": mask01,
475:     }
```

## OCR回転とdedup

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_worker.py:131)

```text
131:     # 既存仕様:
132:     # まず時計回り90度
133:     stage_start = time.perf_counter()
134:     base_img = base_ocr.rotate270_cw(
135:         original
136:     )
137:     base_rotation_seconds = time.perf_counter() - stage_start
138: 
139:     all_candidates = []
140:     candidates_by_angle = {}
141:     runtimes = {}
142:     angle_stage_timings = {}
143:     per_angle_dedup_seconds = {}
144:     inference_start_monotonic = time.monotonic()
145: 
146:     for angle in dual.EXTRA_ANGLES_DEG:
147: 
148:         angle_timing = {}
149:         candidates, elapsed = (
150:             dual.run_one_angle(
151:                 ocr,
152:                 base_img,
153:                 shot_dir,
154:                 angle,
155:                 timing_out=angle_timing,
156:             )
157:         )
158: 
159:         all_candidates.extend(
160:             candidates
161:         )
162:         stage_start = time.perf_counter()
163:         candidates_by_angle[float(angle)] = dual.merge_candidates(candidates)
164:         per_angle_dedup_seconds[str(angle)] = float(
165:             time.perf_counter() - stage_start
```

## OCR前処理

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_dual_angle.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/OCR/paddle_ocr_dual_angle.py:232)

```text
232: def normalize_text(text):
233:     return "".join(
234:         str(text)
235:         .replace("　", "")
236:         .replace(" ", "")
237:         .split()
238:     ).lower()
239: 
240: 
241: def candidate_quality(candidate):
242:     """
243:     同じ位置の候補が重複した場合にどちらを残すか。
244:     基本はOCR confidence優先。
245:     confidenceが近い場合は長く読めた文字列を優先。
246:     """
247:     score = candidate.get("score")
248:     if score is None:
249:         score = 0.0
250: 
251:     text_len = len(
252:         normalize_text(candidate.get("text", ""))
253:     )
254: 
255:     return (
256:         float(score),
257:         int(text_len),
258:     )
```

## PCA符号

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/modules/pca_vector.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/modules/pca_vector.py:7)

```text
7: def pca_axes_fix_dir(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
8:     """
9:     PCA: 第一・第二主成分ベクトルを返す（右手系をなるべく保つ）
10:     向きは「第一主成分ベクトルの x 成分が負」になるように反転する。
11:     戻り値: (mean(3,), pc1(3,), pc2(3,))
12:     """
13:     if pts.ndim != 2 or pts.shape[1] != 3:
14:         raise ValueError(f"pts shape must be (N,3), got {pts.shape}")
15:     if pts.shape[0] < 3:
16:         raise ValueError("Need at least 3 points for PCA")
17: 
18:     mean = pts.mean(axis=0)
19:     X = pts - mean
20: 
21:     # SVDで主成分（安定で簡単）
22:     # X = U S Vt, 主成分軸は Vt の行（= V の列）
23:     _, _, vt = np.linalg.svd(X, full_matrices=False)
24:     pc1 = vt[0].astype(np.float32)
25:     pc2 = vt[1].astype(np.float32)
26: 
27:     # pc1 の矢印向きを「x座標負」に固定
28:     if pc1[0] > 0:
29:         pc1 = -pc1
30: 
31:     # pc2 も向きが不定なので、pc1×pc2 の z が正寄りになるよう調整（任意だが安定化）
32:     if np.cross(pc1, pc2)[2] < 0:
33:         pc2 = -pc2
34: 
35:     # 念のため正規化
36:     pc1 /= (np.linalg.norm(pc1) + 1e-12)
```

## 3D姿勢

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:402)

```text
402:         # refine_only deliberately retains the stable depth-range and one
403:         # normal-RANSAC path so that refinement can be isolated.
404:         depth_median, depth_info = current.save_masked_and_cropped(
405:             color_np,
406:             depth_raw,
407:             used_mask.astype(np.uint8),
408:             shot_dir,
409:             "refine_only_median_depth_filter",
410:             z_tolerance_raw=int(depth_merge_tolerance_raw),
411:             return_info=True,
412:         )
413:         depth_mask = used_mask & (depth_median > 0)
414:         if measured:
415:             depth_median, valid, _ = clean_depth(depth_median, depth_scale, depth_quality_config)
416:             depth_mask &= valid
417:             np.save(shot_dir / "06_median_selected_depth.npy", depth_median)
418:             np.save(shot_dir / "07_pointcloud_input_depth.npy", depth_median)
419:         points, uv = current._mask_depth_to_points_uv_for_plane_filter(
420:             depth_mask.astype(np.uint8), depth_median, intr, depth_scale
421:         )
422:         colors = color_np[uv[:, 1], uv[:, 0], ::-1].astype(np.uint8)
423:         if measured:
424:             guard_points(points, config=depth_quality_config)
425:         _, inliers, ransac_info = current._fit_plane_ransac_open3d_for_spine(
426:             points, distance_threshold_m=0.008, ransac_n=3, num_iterations=1200
427:         )
428:         if not ransac_info.get("used"):
429:             raise RuntimeError(f"refine_only normal RANSAC failed: {ransac_info}")
430:         points_for_pca = points[inliers]
431:         if measured:
432:             guard_points(points, inliers, depth_quality_config)
433:             np.save(shot_dir / "08_pca_input_points_m.npy", points_for_pca)
434:             write_json(shot_dir / "measured_geometry_quality.json", ransac_info)
435:         uv_for_pca = uv[inliers]
436:         colors_for_pca = colors[inliers]
437:         save_ply_ascii(shot_dir / "pointcloud_sent_to_pca.ply", points_for_pca, colors_for_pca)
438:         final_depth = depth_median
439:         flatten_info = {
440:             "enabled": False,
441:             "median_source": depth_info.get("depth_reference_source_used"),
442:             "valid_depth_count": int(points.shape[0]),
443:             "valid_depth_ratio": float(points.shape[0] / max(int(used_mask.sum()), 1)),
444:             "median_depth_raw": depth_info.get("median_depth_raw"),
445:             "median_depth_m": None,
446:             "mad": None,
447:             "p10": None,
448:             "p90": None,
449:             "raw_mask_area_px": int(raw_mask.sum()),
450:             "final_mask_area_px": int(used_mask.sum()),
451:             "flattened_pixel_count": None,
452:             "pointcloud_point_count": int(points.shape[0]),
453:             "pca_input_point_count": int(points_for_pca.shape[0]),
454:             "all_final_mask_pixels_assigned_median": False,
455:             "pointcloud_equals_pca_input": False,
456:             "fallback": False,
457:             "fallback_reason": None,
458:             "normal_ransac": ransac_info,
459:         }
460: 
461:     if points_for_pca.shape[0] < 3:
462:         raise RuntimeError(f"insufficient PCA points: {points_for_pca.shape[0]}")
463:     mean, pc1, pc2 = pca_axes_fix_dir(points_for_pca)
464:     norm_xy = float(np.hypot(float(pc1[0]), float(pc1[1])))
465:     roll = 0.0 if norm_xy < 1e-8 else float(np.arctan2(pc1[1], pc1[0]))
```

## 報告前の旧角度

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_median.py:144)

```text
144: def _target_longitudinal_log(
145:     target_info,
146:     target_uv,
147:     old_target,
148:     old_target_uv,
149: ):
150:     """Build and print the auditable camera-frame target-point log."""
151:     origin = np.asarray(target_info["origin_m"], dtype=np.float64).reshape(3)
152:     book_up = np.asarray(
153:         target_info["book_up_vector"], dtype=np.float64
154:     ).reshape(3)
155:     target = np.asarray(target_info["target_m"], dtype=np.float64).reshape(3)
156:     bottom = float(target_info["bottom_longitudinal_m"])
157:     old_height = None
158:     old_distance_mm = None
159:     if old_target is not None:
160:         old = np.asarray(old_target, dtype=np.float64).reshape(3)
161:         old_height = float(np.dot(old - origin, book_up) - bottom)
162:         old_distance_mm = float(np.linalg.norm(target - old) * 1000.0)
163: 
164:     tilt_xy_deg = float(np.degrees(np.arctan2(book_up[0], book_up[1])))
165:     payload = {
166:         "coordinate_frame": "camera",
167:         "unit": "meter",
168:         "pc1_raw": np.asarray(target_info["pc1_raw"], float).tolist(),
169:         "book_up_vector": book_up.tolist(),
170:         "book_tilt_camera_xy_deg": tilt_xy_deg,
171:         "bottom_method": target_info["bottom_method"],
172:         "bottom_percentile": float(target_info["bottom_percentile"]),
173:         "origin_m": origin.tolist(),
174:         "bottom_longitudinal_m": bottom,
175:         "target_height_m": float(target_info["target_height_m"]),
176:         "selected_height_from_bottom_m": float(
177:             target_info["selected_height_from_bottom_m"]
178:         ),
179:         "candidate_tolerance_m": float(
```

## 相対角分岐

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:794)

```text
794:                 print("roll (deg) =", np.degrees(roll))
795:                 raw_pca_book_roll_deg = float(np.degrees(roll))  # diagnostic only; not used in correction
796: 
797:                 if np.degrees(roll) > 90.0:
798:                     roll = -(roll - np.radians(90.0))
799:                 elif np.degrees(roll) < -90.0:
800:                     roll = -(roll + np.radians(90.0))
801:                 else:
802:                     roll = 0.0
803: 
804:                 recognized_book_roll_deg = float(np.degrees(roll))  # use THE SAME roll as reaching
805:                 # Import is hardware-free and also available in AST-only mocks.
806:                 from experiment_backlash import validate_recognition_angles
807:                 try:
808:                     validate_recognition_angles(raw_pca_book_roll_deg, recognized_book_roll_deg)
809:                 except (ValueError, TypeError) as angle_exc:
810:                     _EXPERIMENT.halt(f'Invalid backlash recognition context: {angle_exc}')
811: 
812:                 out = {
813:                     "adjusted_roll_rad": _require_float(roll, "roll"),
814:                     "adjusted_roll_deg": float(
815:                         np.degrees(roll)
816:                     ),
817:                 }
818:                 (shot_dir / "adjusted_roll.json").write_text(
819:                     json.dumps(
```

## 補正式

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:399)

```text
399: def _plan_tcp_reprojection_y_correction(measurement, roll_deg, tcp_pose):
400:     """Derive signed robot-base Y correction from TCP/book reprojection.
401: 
402:     Display image is rotated 180deg, hence display +u means camera -X.
403:     A positive (TCP-display-u minus book-display-u) error requires moving the
404:     TCP in camera +X. We map that camera axis to robot base Y using the same
405:     handeye convention as robot_base_coordinate.py.
406: 
407:     Requested magnitude is signed perpendicular gap / cos(book roll); the
408:     handeye-derived camera-X Y sign determines the robot Y direction.
409:     """
410:     if measurement.get('measurement_type') != 'tcp_reprojection_to_tracked_book_parallel_gap':
411:         raise RuntimeError('Reprojection measurement type mismatch; correction cancelled')
412:     tcp = measurement.get('tcp_projection') or {}
413:     if not tcp.get('valid'):
414:         raise RuntimeError('TCP reprojection invalid; correction cancelled')
415:     signed_gap = float(measurement['signed_mean_perpendicular_distance_mm'])
416:     if not math.isfinite(signed_gap):
417:         raise RuntimeError('Nonfinite signed reprojection error')
418:     cos_roll = math.cos(math.radians(float(roll_deg)))
419:     if not math.isfinite(cos_roll) or abs(cos_roll) < 0.5:
420:         raise RuntimeError(f'Book roll={roll_deg:.2f} deg makes cos correction unsafe')
421:     # The roll argument is the adjusted roll actually passed to reaching.
422:     # It is NOT the raw PCA angle, which may exceed 90 degrees.
423:     magnitude_signed_mm = signed_gap / abs(cos_roll)
424: 
425:     pose = np.asarray(tcp_pose, np.float64).reshape(6)
426:     if not np.all(np.isfinite(pose)):
427:         raise RuntimeError('TCP pose is invalid')
428:     data = json.loads(Path(HANDEYE_JSON_PATH).read_text(encoding='utf-8'))
429:     T_tcp_from_camera = np.asarray(data[HANDEYE_KEY_FOR_TCP_FROM_CAMERA], np.float64)
430:     if T_tcp_from_camera.shape != (4, 4) or not np.all(np.isfinite(T_tcp_from_camera)):
431:         raise RuntimeError('Invalid handeye matrix for direction mapping')
432:     R_base_from_tcp = Rotation.from_euler('xyz', pose[3:], degrees=False).as_matrix()
433:     camera_x_base = R_base_from_tcp @ T_tcp_from_camera[:3, :3] @ np.array([1., 0., 0.])
434:     y_projection = float(camera_x_base[1])
435:     if not math.isfinite(y_projection) or abs(y_projection) < REPROJECTION_Y_AXIS_MIN_ALIGNMENT:
436:         raise RuntimeError(f'Camera +X not aligned with robot Y (Y component={y_projection:.3f}); correction cancelled')
437: 
438:     # Positive TCP-vs-book display gap -> move TCP in camera +X.
439:     delta_y_mm = float(magnitude_signed_mm * (1 if y_projection > 0 else -1))
440:     if not math.isfinite(delta_y_mm):
441:         raise RuntimeError('Nonfinite robot Y correction; retry forbidden')
442:     correction = {
443:         'signed_tcp_to_book_perpendicular_mm': signed_gap,
444:         'reaching_adjusted_roll_deg': float(roll_deg),
445:         'cos_reaching_adjusted_roll': cos_roll,
446:         'signed_div_cos_mm': magnitude_signed_mm,
447:         'camera_plus_x_in_robot_y': y_projection,
448:         'delta_robot_y_mm': delta_y_mm,
449:         'handeye_json': str(HANDEYE_JSON_PATH),
450:         'source_measurement': 'tcp_reprojection_to_tracked_book_parallel_gap',
451:         'note': 'Camera-X to robot-Y sign comes from handeye/TCP rotation; magnitude uses fixed assumed depth and book-roll cosine.'
```

## 補正式への引数

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/retrieval_100test_worker.py:945)

```text
945:                 # Keep the same TCP orientation and X/Z; move only robot-base Y.
946:                 attempt_log.row["error_px"] = _optional_float(
947:                     measurement.get('signed_mean_perpendicular_distance_px'))
948:                 attempt_log.row["correction_status"] = "calculation_failed"
949:                 calculation_started = time.perf_counter()
950:                 correction_pose_before = np.asarray(arm.get_tcp_pose(is_radian=True), dtype=np.float64).reshape(6)
951:                 limit_exceeded = False
952:                 try:
953:                     correction = _plan_tcp_reprojection_y_correction(
954:                         measurement, recognized_book_roll_deg, correction_pose_before
955:                     )
```

## TCP指令

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/xarm7/control/xarm7.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/xarm7/control/xarm7.py:709)

```text
709:         curr = self.get_tcp_pose(is_radian=True)
710: 
711: 
712: 
713:         target_pose = [
714:             float(p_robot_mm[0] + x_offset_mm + calib_x_offset_mm),
715:             float(p_robot_mm[1] + calib_y_offset_mm ),#+ 1.5),
716:             float(p_robot_mm[2]),
717:             float(curr[3] + d_roll_rad ),
718:             float(curr[4]),
719:             float(curr[5]),
720:         ]
721: 
722: 
723:         print("\n========== ABS TARGET MOVE ==========")
724:         print("[target pose]")
725:         print(
726:             f"X={target_pose[0]:.2f} mm, "
727:             f"Y={target_pose[1]:.2f} mm, "
728:             f"Z={target_pose[2]:.2f} mm, "
729:             f"roll={target_pose[3]:.4f}, "
730:             f"pitch={target_pose[4]:.4f}, "
731:             f"yaw={target_pose[5]:.4f}"
732:         )
733: 
734:         ret = self._moveL(
735:             target_pose,
736:             velocity=velocity,
737:             acceleration=acceleration,
738:             asynchronous=False,
739:         )
```

## pixel誤差換算

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_tracking.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_tracking.py:699)

```text
699:     fx = float(color_fx_px) if color_fx_px is not None else float('nan')
700:     if not np.isfinite(fx) or fx <= 0:
701:         raise RuntimeError('Color-camera fx unavailable')
702: 
703:     def line_x(slope, intercept, y):
704:         return float(slope * (y - mid) + intercept)
705: 
706:     def perp_gap_to_line(slope, intercept, u, y):
707:         signed_px = float((u - line_x(slope, intercept, y)) / np.sqrt(1.0 + slope * slope))
708:         signed_mm = float(signed_px * DISTANCE_CONVERSION_DEPTH_MM / fx)
709:         return signed_px, signed_mm
710: 
711:     tcp = tcp_projection or {'valid': False, 'error': 'TCP projection not supplied'}
712:     if not tcp.get('valid'):
713:         raise RuntimeError('TCP projection unavailable; cannot compute reprojection-only gap')
714: 
715:     u_tip, tip_y = [float(v) for v in tcp['uv_display_px']]
716:     gap_tcp_px, gap_tcp_mm = perp_gap_to_line(slope_cur, intercept_cur, u_tip, tip_y)
```

## Depth単位

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_recognition.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/captures/thesis/manip_100test/script/formal75/experiment_recognition.py:44)

```text
44:     profile = None
45:     started = False
46:     capture_timestamp = datetime.now().astimezone()
47:     try:
48:         profile = pipe.start(cfg)
49:         started = True
50:         for _ in range(10):
51:             pipe.wait_for_frames()
52:         frames = pipe.wait_for_frames()
53:         aligned = align.process(frames)
54:         depth_frame = current.depth_filter_like_viewer(aligned.get_depth_frame())
55:         color_frame = aligned.get_color_frame()
56:         if not depth_frame or not color_frame:
57:             raise RuntimeError("aligned RealSense color/depth frame is unavailable")
58: 
59:         rgbd_acquired_at = datetime.now().astimezone().isoformat()
60:         color_np = np.asanyarray(color_frame.get_data())
61:         depth_np = np.asanyarray(depth_frame.get_data())
62:         if color_np.shape != (height, width, 3) or color_np.dtype != np.uint8:
63:             raise RuntimeError(
64:                 f"unexpected RGB frame: shape={color_np.shape} dtype={color_np.dtype}"
65:             )
66:         if depth_np.shape != (height, width) or depth_np.dtype != np.uint16:
67:             raise RuntimeError(
68:                 f"unexpected Depth frame: shape={depth_np.shape} dtype={depth_np.dtype}"
69:             )
70: 
71:         depth_profile = rs.video_stream_profile(depth_frame.get_profile())
72:         intr = depth_profile.get_intrinsics()
73:         depth_scale = float(
74:             profile.get_device().first_depth_sensor().get_depth_scale()
75:         )
76:         cv2.imwrite(str(shot_dir / "after_init_rgb.png"), color_np)
77:         np.save(shot_dir / "after_init_depth.npy", depth_np)
78: 
79:         intrinsics_payload = {
80:             "width": int(intr.width),
81:             "height": int(intr.height),
82:             "fx": float(intr.fx),
83:             "fy": float(intr.fy),
84:             "ppx": float(intr.ppx),
85:             "ppy": float(intr.ppy),
86:             "model": str(intr.model),
87:             "coeffs": [float(value) for value in intr.coeffs],
88:             "depth_scale": depth_scale,
89:         }
90:         _write_json(shot_dir / "camera_intrinsics.json", intrinsics_payload)
91:         device = profile.get_device()
92:         metadata = {
93:             "capture_timestamp": capture_timestamp.isoformat(),
94:             "capture_count": 1,
95:             "warmup_frame_count": 10,
96:             "rgb_shape": list(color_np.shape),
97:             "rgb_dtype": str(color_np.dtype),
98:             "depth_shape": list(depth_np.shape),
99:             "depth_dtype": str(depth_np.dtype),
100:             "rgb_format": "bgr8",
101:             "depth_format": "z16",
102:             "depth_unit": "meter per Z16 count",
103:             "depth_scale": depth_scale,
104:             "camera_intrinsics": intrinsics_payload,
105:             "aligned_depth_to_color": True,
```

## Depth帯

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:261)

```text
261:     selected_nonzero = depth_masked[depth_masked > 0]
262: 
263:     # --- Depth中央値を求める参照領域を決める ---
264:     ref_values = np.asarray([], dtype=depth_u16.dtype)
265:     if depth_reference_mask01 is not None:
266:         ref_mask = (np.asarray(depth_reference_mask01) > 0)
267:         # OCR領域がマスク外まで広がる場合を避けるため，選択マスク内に制限する．
268:         ref_valid = ref_mask & (mask01 > 0) & (depth_u16 > 0)
269:         ref_values = depth_u16[ref_valid]
270:         info["reference_valid_depth_count"] = int(ref_values.size)
271:         info["depth_reference_source_used"] = str(depth_reference_name)
272: 
273:     # OCR領域にDepthが十分なければ，従来どおり選択マスク全体へフォールバックする．
274:     if ref_values.size < 10:
275:         ref_values = selected_nonzero
276:         info["depth_reference_source_used"] = "selected_mask_fallback"
277:         info["reference_valid_depth_count"] = int(ref_values.size)
278:         info["reference_fallback_reason"] = "reference mask has too few valid depth pixels"
279: 
280:     if ref_values.size > 0:
281:         z_med = int(np.median(ref_values))
282:         z_min_keep = int(z_med - int(z_tolerance_raw))
283:         z_max_keep = int(z_med + int(z_tolerance_raw))
284: 
285:         before_count = int(np.count_nonzero(depth_masked > 0))
286: 
287:         # 残したい領域（Trueが残す）
288:         keep = (depth_masked >= z_min_keep) & (depth_masked <= z_max_keep)
289: 
290:         # keep==False のところを 0 にする
291:         depth_masked[~keep] = 0
292: 
293:         after_count = int(np.count_nonzero(depth_masked > 0))
294:         info.update({
295:             "used": True,
296:             "reason": "ok",
297:             "z_median_raw": int(z_med),
298:             "z_min_keep_raw": int(z_min_keep),
299:             "z_max_keep_raw": int(z_max_keep),
300:             "removed_pixel_count": int(before_count - after_count),
301:             "remaining_pixel_count": int(after_count),
```

## Depth filter

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:71)

```text
71: def depth_filter_like_viewer(raw_depth_frame: rs.depth_frame) -> rs.depth_frame:
72:     """
73:     rs-viewer に近いフィルタ処理（あなたの depth_filter と同等）
74:     """
75:     decim = rs.decimation_filter()
76:     decim.set_option(rs.option.filter_magnitude, 2.0)
77: 
78:     spat = rs.spatial_filter()
79:     spat.set_option(rs.option.filter_magnitude, 2.0)
80:     spat.set_option(rs.option.filter_smooth_alpha, 0.5)
81:     spat.set_option(rs.option.filter_smooth_delta, 20.0)
82: 
83:     hole_fill = rs.hole_filling_filter()
84: 
85:     depth_to_disparity = rs.disparity_transform(True)
86:     disparity_to_depth = rs.disparity_transform(False)
87: 
88:     # viewer準拠: decimation は RGB 解像とズレる危険があるのでスキップ
89:     filtered = depth_to_disparity.process(raw_depth_frame)
90:     filtered = spat.process(filtered)
91:     filtered = disparity_to_depth.process(filtered)
92:     filtered = hole_fill.process(filtered)
93:     return filtered.as_depth_frame()
```

## countからm

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/manip_100test_75mm_formal_A_restart_20261217_201515/preparation_evidence/source_snapshot/detection/pro_handbook/sam_py_demo/get_book_points.py:2745)

```text
2745: def _mask_depth_to_points_uv_for_plane_filter(
2746:     mask01: np.ndarray,
2747:     depth_masked: np.ndarray,
2748:     intr,
2749:     depth_scale: float,
2750: ) -> tuple[np.ndarray, np.ndarray]:
2751:     """
2752:     mask & depth>0 の画素をカメラ座標点群とuvへ変換する．
2753:     戻り値:
2754:       points_xyz_m: (N,3) [m]
2755:       uv:           (N,2) [u,v] int
2756:     """
2757:     mask01 = (np.asarray(mask01) > 0).astype(np.uint8)
2758:     depth = np.asarray(depth_masked)
2759:     valid = (mask01 > 0) & (depth > 0)
2760:     ys, xs = np.where(valid)
2761:     if xs.size == 0:
2762:         return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.int32)
2763: 
2764:     z = depth[ys, xs].astype(np.float64) * float(depth_scale)
2765:     good = np.isfinite(z) & (z > 0.0)
2766:     xs = xs[good].astype(np.float64)
2767:     ys = ys[good].astype(np.float64)
2768:     z = z[good]
2769:     if z.size == 0:
2770:         return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.int32)
2771: 
2772:     fx = float(intr.fx)
2773:     fy = float(intr.fy)
2774:     ppx = float(intr.ppx)
2775:     ppy = float(intr.ppy)
2776: 
2777:     x = (xs - ppx) / fx * z
2778:     y = (ys - ppy) / fy * z
2779:     pts = np.stack([x, y, z], axis=1).astype(np.float64)
2780:     uv = np.stack([xs.astype(np.int32), ys.astype(np.int32)], axis=1)
```

## 評価時入力

[/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/evaluate.py](/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/evaluate.py:152)

```text
152:     intr,scale,payload=evaluation._load_intrinsics(DATA/'camera_intrinsics.json')
153:     target_color=evaluation._parse_labelmap(DATA/'thesis_ret/labelmap.txt')['book spine']
154:     previous=list(csv.DictReader((OLD/'recognition_results.csv').open(encoding='utf-8-sig')))
155:     assert [r['case_id'] for r in previous]==[f'{i:04d}' for i in range(1,101)]
156:     ids=[1,37,100] if args.phase=='pilot' else list(range(1,101))
157:     rows=[];times=[]
158:     for number in ids:
159:         old=previous[number-1];cid=old['case_id'];case=phase/cid;case.mkdir()
160:         rgbpath=DATA/str(number)/f'{cid}_rgb.png'
161:         depthpath=DATA/str(number)/f'{cid}_depth_filtered.npy'
162:         gtpath=DATA/'thesis_ret/SegmentationClass'/f'{cid}_rgb.png'
163:         # Only RGB, Depth and actual camera metadata are inputs to recognition.
164:         shutil.copy2(rgbpath,case/'after_init_rgb.png');shutil.copy2(depthpath,case/'after_init_depth.npy')
165:         shutil.copy2(DATA/'camera_intrinsics.json',case/'camera_intrinsics.json')
166:         rgb=cv2.imread(str(rgbpath));depth=np.load(depthpath,allow_pickle=False)
167:         gt=evaluation._load_gt_mask(gtpath,target_color)
168:         assert rgb.shape[:2]==depth.shape==gt.shape and gt.any()
169:         timer.timing={};timer.events=[];timer.worker_timing={};timer.worker_pid=None;timer.stage='entry'
170:         core={};error='';elapsed=None;failure_stage=''
171:         with (case/'console.log').open('w',encoding='utf-8') as log:
172:             with redirect_stdout(log),redirect_stderr(log):
173:                 try:
174:                     with preloaded_initial_reads(case,rgb,depth,cv2,np) as remaining:
175:                         started=time.perf_counter()
176:                         try:
177:                             core=recognize(query=old['target_title'],shot_dir=case,sam_device='gpu',
178:                                            intr=intr,depth_scale=scale,target_height_m=0.075)
```

## 旧認識集計

[/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/analyze.py](/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/analyze.py:140)

```text
140:   inclinations.append(dict(case_id=cid,inclination_camera_xy_deg=r['inclination_camera_xy_deg'],absolute_inclination_deg=abs(r['inclination_camera_xy_deg']) if g else None,roll_rad=r['roll_rad'],definition='Estimated PCA longitudinal direction atan2(up_x,up_y); not measured ground truth'))
```

## 元撮影単位

[/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/ret/1/0001_metadata.json](/home/book/pro_book_SAM3/pro_hand_book_python/captures/thesis/ret/1/0001_metadata.json:1)

```text
1: {
2:   "index": 1,
3:   "captured_at": "2026-10-05T15:35:42+0900",
4:   "depth_scale": 0.0010000000474974513,
5:   "depth_dtype": "uint16",
6:   "depth_file_units": "device units; multiply by depth_scale for metres",
7:   "alignment": "depth aligned to color",
8:   "frame_number_color": 157,
9:   "frame_number_depth": 155
10: }
```

## 現在の通常高さ

[/home/book/pro_book_SAM3/pro_hand_book_python/Retrieval_integration_SAM3.py](/home/book/pro_book_SAM3/pro_hand_book_python/Retrieval_integration_SAM3.py:1634)

```text
1634:                     try:
1635:                         # この関数を呼ぶたびに新しく撮影・認識する。
1636:                         roll, p_xmax, book_width, shot_dir = (
1637:                             run_capture_and_pca_sam3_refined_sam2_width(
1638:                                 query=book_name,
1639:                                 sam_device="gpu",
1640:                                 target_height_m=0.10, 
1641:                             )
```
