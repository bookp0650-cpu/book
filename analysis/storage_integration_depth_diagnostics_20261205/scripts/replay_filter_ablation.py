"""Offline SDK software-device replay. Never opens a physical sensor."""
import json
from pathlib import Path
import cv2
import numpy as np
import pyrealsense2 as rs
from capture_depth import ROOT, make_filters, process, save_stage, write_json
from analyze_depth import stats, csvsave

def software_frame(a,info,scale,baseline):
    dev=rs.software_device();sensor=dev.add_sensor('saved depth only')
    intr=rs.intrinsics()
    for k in ['width','height','fx','fy','ppx','ppy','coeffs']:setattr(intr,k,info[k])
    intr.model=getattr(rs.distortion,info['model'].split('.')[-1])
    vs=rs.video_stream();vs.type=rs.stream.depth;vs.index=0;vs.uid=0;vs.width=a.shape[1];vs.height=a.shape[0];vs.fps=6;vs.bpp=2;vs.fmt=rs.format.z16;vs.intrinsics=intr
    profile=sensor.add_video_stream(vs)
    sensor.add_read_only_option(rs.option.depth_units,scale)
    sensor.add_read_only_option(rs.option.stereo_baseline,baseline)
    q=rs.frame_queue(2);sensor.open(profile);sensor.start(q)
    f=rs.software_video_frame();f.pixels=a;f.bpp=2;f.stride=a.shape[1]*2;f.timestamp=1;f.domain=rs.timestamp_domain.system_time;f.frame_number=1;f.profile=profile.as_video_stream_profile();f.depth_units=scale
    sensor.on_video_frame(f);frame=q.wait_for_frame().as_depth_frame()
    return dev,sensor,frame

def main():
    out=ROOT/'captures/parameter_sweep/offline_filter_ablation';out.mkdir(exist_ok=True)
    if list(out.iterdir()):raise FileExistsError(out)
    baseline=json.loads((ROOT/'evidence/camera_before.json').read_text())[0]['sensors'][0]['options']['Stereo Baseline']['value']
    rows=[];checks=[]
    for tag in ['t0','production_frame11','t10']:
        folder=ROOT/'captures/normal_retrieval/repeat_async'/('frame_'+tag)
        m=json.loads((folder/'metadata.json').read_text());scale=m['depth_scale']
        for alignment in ['aligned','raw']:
            a=np.load(folder/('02_aligned.npy' if alignment=='aligned' else '01_raw.npy'))
            dev,sensor,frame=software_frame(a,m[alignment]['intrinsics'],scale,baseline)
            try:
                variants=['baseline','spatial_off','hole_off','disparity_domain_off','temporal_added_single_frame','decimation_1_added','threshold_0p1_1m_before','hole_nearest'] if alignment=='aligned' else ['baseline']
                for name in variants:
                    seq=make_filters(False)
                    if name=='spatial_off':seq=[(n,f) for n,f in seq if n!='spatial']
                    if name=='hole_off':seq=[(n,f) for n,f in seq if n!='hole_filling']
                    if name=='disparity_domain_off':seq=[(n,f) for n,f in seq if n not in ['disparity','depth_from_disparity']]
                    if name=='temporal_added_single_frame':seq.insert(2,('temporal',rs.temporal_filter()))
                    if name=='decimation_1_added':
                        dec=rs.decimation_filter(1);seq.insert(0,('decimation',dec))
                    if name=='threshold_0p1_1m_before':seq.insert(0,('threshold',rs.threshold_filter(.1,1.)))
                    if name=='hole_nearest':seq[-1]=('hole_filling',rs.hole_filling_filter(2))
                    final,_=process(frame,seq);b=np.asanyarray(final.get_data()).copy()
                    dest=out/f'{tag}_{alignment}_{name}';dest.mkdir()
                    save_stage(dest,'depth',b,scale)
                    rows.append(dict(frame=tag,alignment=alignment,variant=name,**stats(b,scale)))
                    if name=='baseline' and alignment=='aligned':checks.append(dict(frame=tag,exact_reproduction=bool(np.array_equal(b,np.load(folder/'04_final_camera.npy')))))
            finally:sensor.stop();sensor.close()
    csvsave('filter_ablation.csv',rows);write_json(out/'validation.json',checks)
    if not all(c['exact_reproduction'] for c in checks):raise RuntimeError(checks)
    print(checks)

if __name__=='__main__':main()
