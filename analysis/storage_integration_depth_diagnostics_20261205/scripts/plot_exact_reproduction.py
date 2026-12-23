"""Plot the strict production warm-up replication from saved arrays only."""
import json
import numpy as np
import cv2
from analyze_depth import ROOT,visual,plt

fig,ax=plt.subplots(3,4,figsize=(16,10))
names=['01_raw','02_aligned','03_depth_from_disparity','03_hole_filling']
for r in range(3):
    p=ROOT/f'captures/parameter_sweep/exact_10_discard_repeat{r+1}/frame_production_frame11'
    m=json.loads((p/'metadata.json').read_text())
    for c,n in enumerate(names):
        a=np.load(p/(n+'.npy'));ax[r,c].imshow(cv2.cvtColor(visual(a,m['depth_scale']),cv2.COLOR_BGR2RGB));ax[r,c].axis('off')
        ax[r,c].set_title(f"Trial {r+1}: {n}\nnonzero {100*(a>0).mean():.2f}%, 65535 {100*(a==65535).mean():.2f}%")
    ax[r,0].text(0,-.13,f"11th frameset; {m['elapsed_s']:.3f}s; exposure {m['raw']['frame_metadata_value.actual_exposure']} us",transform=ax[r,0].transAxes,fontsize=9)
fig.suptitle('Exact production: start -> discard 10 framesets -> acquire -> align -> filters\nAll images: fixed 0.1-1.0 m TURBO; zero black; out-of-range clipped only for display')
fig.tight_layout();fig.savefig(ROOT/'figures/exact_production_reproduction.png',dpi=150);plt.close(fig)
