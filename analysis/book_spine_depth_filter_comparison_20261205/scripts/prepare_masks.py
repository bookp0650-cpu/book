"""One saved-RGB inference through the existing perception-only HTTP service.
No robot imports, no service lifecycle operations, no physical camera access.
"""
from pathlib import Path
import json, tempfile, urllib.request, shutil, hashlib
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
SRC=REPO/'analysis/storage_integration_depth_diagnostics_20261205/captures/normal_retrieval/repeat_async/frame_t10/rgb.png'
if __name__=='__main__':
    out=ROOT/'captures/container_masks';out.mkdir(exist_ok=False)
    health=json.load(urllib.request.urlopen('http://127.0.0.1:8765/health',timeout=5))
    (out/'service_health.json').write_text(json.dumps(health,indent=2))
    rgb=cv2.cvtColor(cv2.imread(str(SRC)),cv2.COLOR_BGR2RGB)
    with tempfile.TemporaryDirectory(prefix='depth-mask-comparison-',dir='/tmp') as tmp:
        inp=Path(tmp)/'input.npy';dest=Path(tmp)/'masks.npz';np.save(inp,rgb)
        req=urllib.request.Request('http://127.0.0.1:8765/infer',data=json.dumps(dict(input_npy=str(inp),output_npz=str(dest),prompt='book spine')).encode(),headers={'Content-Type':'application/json'})
        meta=json.load(urllib.request.urlopen(req,timeout=120))
        shutil.copyfile(dest,out/'sam3_masks.npz')
    shutil.copyfile(SRC,out/'reference_rgb.png')
    masks=np.load(out/'sam3_masks.npz'); overlay=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    for i,m in enumerate(masks['masks']):
        m=m.astype(bool);cv2.imwrite(str(out/f'mask_{i:02d}.png'),m.astype('uint8')*255)
        color=np.array([(71*i+40)%255,(119*i+140)%255,(53*i+240)%255]);overlay[m]=(.5*overlay[m]+.5*color).astype('uint8')
        y,x=np.where(m);cv2.putText(overlay,str(i),(int(np.median(x)),int(np.median(y))),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),3)
    cv2.imwrite(str(out/'overlay.png'),overlay)
    meta.update(source=str(SRC),source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),areas=[int(m.sum()) for m in masks['masks']])
    (out/'inference.json').write_text(json.dumps(meta,indent=2));print(meta)
