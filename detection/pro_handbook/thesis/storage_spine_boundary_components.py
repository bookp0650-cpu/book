"""Offline-only boundary proxy; original SAM and collision masks stay intact.

Preserves the approved scene0008 generic crossed-boundary rule (<=8 px).
No scene/view/row/instance constants. Large or ambiguous fragments are kept.
Normal recognition never imports or enables this validation context.
"""
from contextlib import contextmanager
import cv2
import numpy as np
import offline_100test_storage_space_sam3 as recognition

MAX_DETACHED_SPECK_AREA_PX=8  # existing approved validation guard, not a normal default
_CC=cv2.connectedComponentsWithStats


def boundary_proxies(obstacles,roi,held_indices=()):
    proxies=[dict(o) for o in obstacles]
    main_masks={};tiny_masks={};details=[];changes=[];copied=set()
    for i,o in enumerate(obstacles):
        if o['type']!='book_spine':continue
        n,labels,stats,centers=_CC(np.asarray(o['mask'],np.uint8),connectivity=8)
        if n<2:continue
        main=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        tiny=[j for j in range(1,n) if j!=main and stats[j,4]<=MAX_DETACHED_SPECK_AREA_PX]
        ambiguous=any(j!=main and stats[j,4]>MAX_DETACHED_SPECK_AREA_PX for j in range(1,n))
        for j in range(1,n):
            x,y,w,h,area=[int(v) for v in stats[j]]
            details.append({'obstacle_id':o['obstacle_id'],'spine_index':o['instance_index'],
                'component_label':j,'area_px':area,'bbox':[x,y,x+w,y+h],
                'height_width_ratio':h/max(1,w),'area_fraction':area/int(stats[1:,4].sum()),
                'centroid_xy':centers[j].tolist(),'body_component':j==main,'tiny_detached':j in tiny,
                'held_book':o['instance_index'] in held_indices,'ambiguous_large_fragments':ambiguous,
                'boundary_ignored_px':0,'status':'BODY' if j==main else 'RETAINED_LARGE_OR_NONCROSSING_FRAGMENT'})
        if n>2 and o['instance_index'] not in held_indices:
            main_masks[i]=labels==main;tiny_masks[i]=np.isin(labels,tiny)
    if roi is not None:
        x1,y1,x2,y2=roi
        for i in range(len(obstacles)-1):
            left,right=obstacles[i:i+2]
            for y in range(y1,y2):
                lx=np.flatnonzero(left['mask'][y,x1:x2])+x1
                rx=np.flatnonzero(right['mask'][y,x1:x2])+x1
                if not len(lx) or not len(rx) or lx[-1]+1<rx[0]:continue
                for j,side in ((i,'left'),(i+1,'right')):
                    if j not in main_masks:continue
                    xs=np.flatnonzero(main_masks[j][y,x1:x2])+x1
                    if not len(xs):continue
                    old=int(lx[-1] if side=='left' else rx[0]);new=int(xs[-1] if side=='left' else xs[0])
                    other=int(rx[0] if side=='left' else lx[-1])
                    if old==new or not tiny_masks[j][y,old]:continue
                    if not (new+1<other if side=='left' else other+1<new):continue
                    if j not in copied:
                        proxies[j]['mask']=proxies[j]['mask'].copy();copied.add(j)
                    proxies[j]['mask'][y,tiny_masks[j][y]]=False
                    changes.append({'pair_id':i+1,'spine_index':obstacles[j]['instance_index'],
                        'side':side,'y':y,'old_x':old,'new_x':new,'ignored_row_pixels':int(tiny_masks[j][y].sum())})
    for i in copied:
        ignored=obstacles[i]['mask']&~proxies[i]['mask']
        n,labels,stats,_=_CC(np.asarray(obstacles[i]['mask'],np.uint8),connectivity=8)
        for row in details:
            if row['obstacle_id']==obstacles[i]['obstacle_id']:
                row['boundary_ignored_px']=int((ignored&(labels==row['component_label'])).sum())
                if row['boundary_ignored_px']:row['status']='IGNORED_FOR_CROSSED_BOUNDARY_ONLY_OBSTACLE_PRESERVED'
    return proxies,details,changes


@contextmanager
def validation_boundaries(held_indices=()):
    original=recognition.extract_space_candidates_by_obstacle_pairs
    cache={}
    def wrapper(residual,roi,obstacles,**kwargs):
        proxies,details,changes=boundary_proxies(obstacles,roi,held_indices)
        cache.update(component_details=details,boundary_changes=changes,proxy_obstacles=proxies)
        return original(residual,roi,proxies,**kwargs)
    recognition.extract_space_candidates_by_obstacle_pairs=wrapper
    try:yield cache
    finally:recognition.extract_space_candidates_by_obstacle_pairs=original
