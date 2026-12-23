"""Only SDK software_device processing of saved arrays; no physical camera API."""
from pathlib import Path
import json,time
import numpy as np
import pyrealsense2 as rs
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
def replay(a,info,scale,hole):
    dev=rs.software_device();sensor=dev.add_sensor('offline saved depth')
    intr=rs.intrinsics()
    for k in ['width','height','fx','fy','ppx','ppy']:setattr(intr,k,info[k])
    intr.coeffs=info.get('coeffs',[0]*5);intr.model=rs.distortion.inverse_brown_conrady
    vs=rs.video_stream();vs.type=rs.stream.depth;vs.index=0;vs.uid=0;vs.width=a.shape[1];vs.height=a.shape[0];vs.fps=6;vs.bpp=2;vs.fmt=rs.format.z16;vs.intrinsics=intr
    profile=sensor.add_video_stream(vs);sensor.add_read_only_option(rs.option.depth_units,scale)
    before=json.loads((REPO/'analysis/storage_integration_depth_diagnostics_20261205/evidence/camera_before.json').read_text())
    sensor.add_read_only_option(rs.option.stereo_baseline,before[0]['sensors'][0]['options']['Stereo Baseline']['value'])
    q=rs.frame_queue(2);sensor.open(profile);sensor.start(q)
    try:
        f=rs.software_video_frame();f.pixels=a;f.bpp=2;f.stride=a.shape[1]*2;f.timestamp=1;f.domain=rs.timestamp_domain.system_time;f.frame_number=1;f.profile=profile.as_video_stream_profile();f.depth_units=scale
        sensor.on_video_frame(f);frame=q.wait_for_frame().as_depth_frame()
        spat=rs.spatial_filter();spat.set_option(rs.option.filter_magnitude,2);spat.set_option(rs.option.filter_smooth_alpha,.5);spat.set_option(rs.option.filter_smooth_delta,20);spat.set_option(rs.option.holes_fill,0)
        seq=[rs.disparity_transform(True),spat,rs.disparity_transform(False)]
        if hole:seq.append(rs.hole_filling_filter(1))
        t=time.perf_counter()
        for filt in seq:frame=filt.process(frame)
        b=np.asanyarray(frame.get_data()).copy();ms=(time.perf_counter()-t)*1000
        return b,ms
    finally:sensor.stop();sensor.close()
def main():
    checks=[]
    for m in json.loads((ROOT/'captures/manifest.json').read_text()):
        if m['kind']!='aligned_raw':continue
        out=ROOT/'captures/sdk_replay'/m['id'];out.mkdir(parents=True,exist_ok=False)
        a=np.load(m['depth']);scale=m['scale'];valid=np.isfinite(a)&(a!=0)&(a!=65535)&(a*scale>=.1)&(a*scale<=2.)
        clean=np.where(valid,a,0).astype(np.uint16);times={}
        for name,arr,hole in [('A',a,True),('B',clean,False),('A_clean',clean,True)]:
            b,ms=replay(arr,m['intr'],scale,hole)
            if name!='A':b=np.where((b!=65535)&(b*scale>=.1)&(b*scale<=2),b,0).astype(np.uint16)
            np.save(out/(name+'.npy'),b);times[name]=ms
            if name=='A':checks.append(dict(frame=m['id'],exact=np.array_equal(b,np.load(m['baseline']))))
        (out/'timing.json').write_text(json.dumps(times));print(m['id'],checks[-1],flush=True)
    (ROOT/'evidence/sdk_replay_validation.json').write_text(json.dumps(checks,indent=2))
    assert all(c['exact'] for c in checks)
if __name__=='__main__':main()
