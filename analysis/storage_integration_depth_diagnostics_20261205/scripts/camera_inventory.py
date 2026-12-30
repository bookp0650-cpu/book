"""Camera-only readout. No project imports and no actuator APIs."""
import json
import sys
from pathlib import Path
import pyrealsense2 as rs

def options(sensor):
    result = {}
    for opt in sensor.get_supported_options():
        try:
            r = sensor.get_option_range(opt)
            value = sensor.get_option(opt)
            result[str(opt)] = dict(value=value, min=r.min, max=r.max, step=r.step,
                                    default=r.default, readonly=sensor.is_option_read_only(opt),
                                    description=sensor.get_option_value_description(opt, value))
        except Exception as e:
            result[str(opt)] = dict(error=str(e))
    return result

def inventory():
    result = []
    ctx = rs.context()
    for device in ctx.query_devices():
        item = {str(k):device.get_info(k) for k in device.get_supported_info()} if hasattr(device, 'get_supported_info') else {str(k):device.get_info(k) for k in [rs.camera_info.name, rs.camera_info.serial_number, rs.camera_info.firmware_version] if device.supports(k)}
        item['sensors'] = []
        for sensor in device.query_sensors():
            profiles = []
            for p in sensor.get_stream_profiles():
                if p.is_video_stream_profile():
                    v = p.as_video_stream_profile()
                    profiles.append(dict(stream=str(p.stream_type()), format=str(p.format()), fps=p.fps(), width=v.width(), height=v.height()))
            item['sensors'].append(dict(name=sensor.get_info(rs.camera_info.name), options=options(sensor), profiles=profiles))
        result.append(item)
    return result

if __name__ == '__main__':
    result = inventory()
    with Path(sys.argv[1]).open('x') as f:
        json.dump(result, f, indent=2)
    print([(d.get('camera_info.name'),d.get('camera_info.serial_number')) for d in result])
