"""Camera-only exact production warm-up ordering, no work between discarded frames.
No production imports, no inference or actuator APIs. Three independent trials.
"""
import time
from datetime import datetime,timezone,timedelta
import cv2
import numpy as np
import pyrealsense2 as rs
from capture_depth import ROOT,make_filters,process,meta,save_stage,write_json

def main():
    for trial in range(1,4):
        out=ROOT/'captures/parameter_sweep'/f'exact_10_discard_repeat{trial}'
        out.mkdir(exist_ok=False)
        pipe=rs.pipeline();cfg=rs.config();cfg.enable_device('420122071084')
        cfg.enable_stream(rs.stream.color,1280,720,rs.format.bgr8,6)
        cfg.enable_stream(rs.stream.depth,1280,720,rs.format.z16,6)
        align=rs.align(rs.stream.color);started=False
        try:
            begin=time.monotonic();profile=pipe.start(cfg);started=True;start_return=time.monotonic()
            for _ in range(10):pipe.wait_for_frames()
            frames=pipe.wait_for_frames();received=time.monotonic()
            aligned_frames=align.process(frames)
            final,stages=process(aligned_frames.get_depth_frame(),make_filters(False))
            raw=frames.get_depth_frame();aligned=aligned_frames.get_depth_frame();color=aligned_frames.get_color_frame()
            scale=profile.get_device().first_depth_sensor().get_depth_scale()
            raw_a=np.asanyarray(raw.get_data()).copy();aligned_a=np.asanyarray(aligned.get_data()).copy();final_a=np.asanyarray(final.get_data()).copy();rgb=np.asanyarray(color.get_data()).copy()
            rec=dict(tag='production_frame11',elapsed_s=received-start_return,start_duration_s=start_return-begin,frames_seen=11,raw=meta(raw),aligned=meta(aligned),color=meta(color),final=meta(final),depth_scale=scale)
        finally:
            if started:pipe.stop()
        folder=out/'frame_production_frame11';folder.mkdir()
        cv2.imwrite(str(folder/'rgb.png'),rgb)
        for name,a in [('01_raw',raw_a),('02_aligned',aligned_a),('04_final_camera',final_a)]:save_stage(folder,name,a,scale)
        for name,a in stages.items():save_stage(folder,'03_'+name,a,scale,'disparity' if name in ['disparity','spatial'] else 'z16_count')
        save_stage(folder,'05_meters',final_a.astype(float)*scale,scale,'m')
        write_json(folder/'metadata.json',rec)
        write_json(out/'run.json',dict(status='ok',args=dict(condition=str(out.relative_to(ROOT/'captures')),mode='production_exact_warmup'),depth_scale=scale,records=[rec],restore_errors=[],note='No settings modified. No work between 10 discarded frames. Read sensor options/inventory supplied separately.'))
        print('exact repeat',trial,'time',rec['elapsed_s'],'raw frame',rec['raw']['number'],'exposure',rec['raw'].get('frame_metadata_value.actual_exposure'),'raw valid',float((raw_a>0).mean()),'final65535',float((final_a==65535).mean()),flush=True)

if __name__=='__main__':main()
