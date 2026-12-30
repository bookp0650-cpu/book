# 主要証拠の行番号付き抜粋
ファイルの内容を読んで抜粋したもの。コードは実行していない。

## S125 distribution checksum
`/home/book/ダウンロード/box_upload-selected/SHA256SUMS.txt`
```text
7: 050c16aab4b5e3576d43a16427f77acd96ebee7863d03dd85ac588fca413b42a  sam3_book_r4_lrp60_vb250_s124_anneal16x3_ep19.pt
8: 966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d  sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt
9: 5b21c805188499cb3bda14c4e9ab4effcf02babb8a8d19101cafbd52fd14ddbc  sam3_book_r4_lrp60_vb500_anneal16x3_ep19.pt
```

## Replacement metadata
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/sam3_bookspine_expE_ck16_inference.metadata.json`
```text
77:   "replaced_20261127": {
78:     "note": "本文件对应的 .pt 已替换为新模型；下方其余字段仍描述原 E16 模型",
79:     "new_model": "sam3_book_r4_lrp60_vb250_s125_anneal16x3_ep19.pt",
80:     "new_sha256": "966f86148049fc0d3b3bd3fb56cefc314089d47da6d6992cdefacdc8f50f160d",
81:     "new_val_bf1": 0.9406,
82:     "original_e16_file": "sam3_bookspine_expE_ck16_inference_old.pt",
83:     "original_e16_sha256": "1b43d2906da3f11d9e49c056b169f567762fb96cf91579df0110f66fa27afcdd"
84:   }
85: }
```

## SHA verify and load
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/service/model_loader.py`
```text
47: def _verify_checkpoint_sha256(path, expected: str, role: str) -> str:
48:     digest = hashlib.sha256()
49:     with path.open("rb") as handle:
50:         for chunk in iter(lambda: handle.read(1024 * 1024), b""):
51:             digest.update(chunk)
52:     actual = digest.hexdigest()
53:     if actual != expected:
54:         raise RuntimeError(
55:             f"{role} checkpoint SHA-256 mismatch: expected {expected}, "
56:             f"got {actual} ({path})"
57:         )
58:     return actual
59: 
61: def load_model() -> LoadedModel:
62:     builder_file = SOURCE_DIR / "sam3" / "model_builder.py"
63:     if not builder_file.is_file():
64:         raise RuntimeError(
65:             f"matching SAM3 source is missing: {builder_file}; copy the fine-tuning source "
66:             "at commit 08553cddd6a7833fecf4e99f7f4418d34490a4da, including config and BPE assets"
67:         )
68:     if not MODEL_PATH.is_file():
69:         raise RuntimeError(f"SAM3 checkpoint is missing: {MODEL_PATH}")
70:     _verify_checkpoint_sha256(
71:         MODEL_PATH,
72:         BOOK_SPINE_EXPECTED_SHA256,
73:         "book_spine",
74:     )
75:     if not BPE_PATH.is_file():
76:         raise RuntimeError(f"SAM3 BPE vocabulary is missing: {BPE_PATH}")
77:     owner_adapter_file = OWNER_REPO_DIR / "core" / "sam3_adapter.py"
78:     if not owner_adapter_file.is_file():
79:         raise RuntimeError(f"owner inference sources are missing: {owner_adapter_file}")
80:     started = time.perf_counter()
81:     sys.path.insert(0, str(OWNER_REPO_DIR))
82:     sys.path.insert(0, str(SOURCE_DIR))
83:     from core.sam3_adapter import Sam3Adapter
84: 
85:     device = "cuda" if torch.cuda.is_available() else "cpu"
86:     # Reuse the model owner's actual fail-loud route:
87:     # Sam3Adapter -> load_inference_checkpoint -> strict=True -> Sam3Processor.
88:     adapter = Sam3Adapter(
89:         checkpoint=MODEL_PATH,
90:         sam3_root=SOURCE_DIR,
91:         confidence_threshold=PROCESSOR_CONFIDENCE_THRESHOLD,
92:         dtype_mode="bf16",
93:         device=device,
94:     )
95:     model = adapter.model
96:     missing: list[str] = []
97:     unexpected: list[str] = []
98:     return LoadedModel(
99:         model=model, processor=adapter.processor, adapter=adapter, device=device,
100:         model_load_seconds=time.perf_counter() - started, strict_load=True,
101:         missing_keys=missing, unexpected_keys=unexpected,
102:         checkpoint=str(MODEL_PATH), checkpoint_format="sam3_inference",
```

## Response identity
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/service/predictor.py`
```text
137:         "model_configuration": {
138:             "book_spine": {
139:                 "checkpoint": loaded_models.book_spine.checkpoint,
140:                 "checkpoint_name": Path(
141:                     str(loaded_models.book_spine.checkpoint)
142:                 ).name,
143:                 "checkpoint_format": loaded_models.book_spine.checkpoint_format,
144:                 "checkpoint_sha256_verified": BOOK_SPINE_EXPECTED_SHA256,
145:                 "prompt": "book spine",
146:                 "device": loaded_models.book_spine.device,
147:                 "strict_load": bool(loaded_models.book_spine.strict_load),
148:             },
149:             "book_end": {
150:                 "checkpoint": loaded_models.book_end.checkpoint,
151:                 "checkpoint_name": Path(
152:                     str(loaded_models.book_end.checkpoint)
153:                 ).name,
154:                 "checkpoint_format": loaded_models.book_end.checkpoint_format,
155:                 "checkpoint_sha256_verified": BOOK_END_EXPECTED_SHA256,
156:                 "prompt": "book end",
157:                 "device": loaded_models.book_end.device,
158:                 "strict_load": bool(loaded_models.book_end.strict_load),
```

## Resident dispatch and startup
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/service/service.py`
```text
36:     "loaded": None,
37:     "error": None,
38:     "started": time.time(),
39:     "loads": {"book_spine": 0, "book_end": 0},
40:     "requests": {"single": 0, "storage": 0},
41:     "warmup": None,
42: }
143:                 ):
144:                     raise ValueError("I/O paths must be under /tmp or /dev/shm")
145:                 with INFERENCE_LOCK:
146:                     meta = infer_to_npz(
147:                         STATE["loaded"].book_spine,
148:                         inp,
149:                         out,
150:                         str(body.get("prompt", "book spine")),
151:                     )
152:                     # Retrieval starts PaddleOCR after this response. Release
153:                     # only unused allocator cache; storage inference is unchanged.
154:                     meta["cuda_cache_release_seconds"] = release_cuda_cache(
155:                         STATE["loaded"]
156:                     )
157:                     STATE["requests"]["single"] += 1
174:                 and spine_out.is_relative_to(path)
175:                 and end_out.is_relative_to(path)
176:                 for path in allowed
177:             ):
178:                 raise ValueError("I/O paths must be under /tmp or /dev/shm")
179:             with INFERENCE_LOCK:
180:                 meta = infer_storage_to_npz(
181:                     STATE["loaded"],
182:                     inp,
183:                     spine_out,
184:                     end_out,
185:                 )
186:                 STATE["requests"]["storage"] += 1
187:             LOG.info(
209: def main():
210:     try:
211:         loaded = load_storage_models()
212:         STATE["loads"]["book_spine"] += 1
213:         STATE["loads"]["book_end"] += 1
214:         fixed_rgb = np.asarray(Image.open(FIXED_TEST_IMAGE).convert("RGB"), dtype=np.uint8)
215:         _, _, _, spine_warmup = infer_array(
216:             loaded.book_spine,
217:             fixed_rgb,
218:             PROMPT,
219:         )
220:         _, _, _, end_warmup = infer_array(
221:             loaded.book_end,
222:             fixed_rgb,
223:             "book end",
224:         )
225:         STATE["warmup"] = {
226:             "inference_order": ["book_spine", "book_end"],
227:             "parallel_inference": False,
228:             "book_spine": spine_warmup,
229:             "book_end": end_warmup,
230:         }
231:         STATE["loaded"] = loaded
232:     except Exception as exc:
233:         STATE["error"] = str(exc); LOG.error("model load failed: %s", exc)
234:     server = ThreadingHTTPServer((HOST, PORT), Handler)
235:     signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
236:     LOG.info("listening on http://%s:%d ready=%s", HOST, PORT, bool(STATE["loaded"]))
```

## Client reads server response
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/service/client.py`
```text
187:             ).encode()
188:             request = urllib.request.Request(
189:                 self.endpoint.rstrip("/") + "/infer-storage",
190:                 data=body,
191:                 headers={
192:                     "Content-Type": "application/json",
193:                     "X-Request-ID": request_id,
194:                 },
195:             )
196: 
197:             try:
198:                 http_started = time.perf_counter()
199:                 with urllib.request.urlopen(
200:                     request,
201:                     timeout=self.timeout,
202:                 ) as response:
203:                     metadata = json.load(response)
204: 
205:                 http_roundtrip_seconds = time.perf_counter() - http_started
```

## Offline inputs and inference
`/home/book/pro_book_SAM3/pro_hand_book_python/analysis/recognition_offline_75mm_20261211/evaluate.py`
```text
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
179:                         finally:elapsed=time.perf_counter()-started
180:                         assert not any(remaining.values())
```

## Export metadata is not training-init provenance
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/vendor/owner_repo/core/checkpoint_export.py`
```text
375:     mapped_sd = {mapping_result.mapping[src]: source_sd[src] for src in mapping_result.mapping}
376: 
377:     metadata = {
378:         "source_checkpoint": str(trainer_path),
379:         "source_checkpoint_sha256": sha256_of_file(trainer_path),
380:         "base_checkpoint_sha256": sha256_of_file(base_checkpoint_path) if base_checkpoint_path else None,
381:         "book01_commit": _git_commit(),
382:         "dataset_identity": dataset_identity,
383:         "epoch": trainer_ckpt.get("epoch"),
384:         "exported_at": datetime.now(timezone.utc).isoformat(),
385:         "key_mapping_version": KEY_MAPPING_VERSION,
386:         "key_mapping": mapping_result.to_dict(),
387:         "base_diff": diff_summary,
388:     }
```

## E16 original description
`/home/book/pro_book_SAM3/pro_hand_book_python/detection/pro_handbook/sam3_runtime/models/candidates/sam3_bookspine_expE_ck16/README_ZH.md`
```text
1: # SAM3 书脊分割模型（实验 E，checkpoint 16）
2: 
3: 导出日期：2026-10-14　来源：experiments/loss_ablation_202609/runs/expE_bdice15_k3k9/checkpoints/checkpoint_16.pt
4: （book01 commit 3a18ce5，原 trainer checkpoint sha256 179de18d…）
5: 
6: ## 文件
7: - sam3_bookspine_expE_ck16_inference.pt：推理用权重（只含模型，不含优化器；fp32，1134 个张量，8.4 亿参数）
8:   sha256 1b43d2906da3f11d9e49c056b169f567762fb96cf91579df0110f66fa27afcdd
9: - sam3_bookspine_expE_ck16_inference.metadata.json：导出元数据（键映射、与原版 sam3.pt 的差异等）
10: 
11: ## 训练配方
12: loss：ce 10 / mask focal 200 / dice 30 / 边界带 Dice 15（多尺度核 [3, 9]）；
13: 数据：book_spine_sam3_dataset train 156 张，×70 在线增强，16 epoch。
14: 
15: ## 使用
16: - 文本提示：`book spine`
17: - 推理分辨率 1008（不要调高）；score 阈值默认 0.3，建议 0.70；最小面积 200 px
18: - 加载（需要 sam301 环境与 book01 代码，PYTHONPATH=/home/book/sam301:/home/book/book01）：
19: 
```
