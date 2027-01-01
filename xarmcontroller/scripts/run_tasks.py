#!/usr/bin/env python3
# Software License Agreement (BSD License)
#
# Copyright (c) 2022, UFACTORY, Inc.
# All rights reserved.
#
# Author: Vinman <vinman.wen@ufactory.cc> <vinman.cub@gmail.com>

import os
import sys
import json
import time
import socket
import logging
import subprocess
from logging.handlers import TimedRotatingFileHandler
from xarm.wrapper import XArmAPI

LOG_PREFIX = '[MODBUS_TCP_TASK]'
LOG_PATH = '/home/uf/.UFACTORY/log/xarm/task'
if not os.path.exists(LOG_PATH):
    os.makedirs(LOG_PATH)

logger = logging.Logger(__file__)
logger.setLevel(logging.INFO)
logger.handlers.clear()
stream_handler = logging.StreamHandler(sys.stdout)
file_handler = TimedRotatingFileHandler(filename=os.path.join(LOG_PATH, 'modbus_task.log'), when='D', interval=3, backupCount=10)
logger_date_fmt = '%Y-%m-%d %H:%M:%S'
file_logger_fmt = '[%(levelname)s] %(asctime)s %(message)s'
stream_logger_fmt = '%(message)s'
stream_handler.setFormatter(logging.Formatter(stream_logger_fmt, logger_date_fmt))
file_handler.setFormatter(logging.Formatter(file_logger_fmt, logger_date_fmt))
stream_handler.setLevel(logging.INFO)
file_handler.setLevel(logging.INFO)
logger.addHandler(stream_handler)
logger.addHandler(file_handler)

logger.info('{} ========== modbus tcp task start =========='.format(LOG_PREFIX))

pid_path = '/home/uf/.UFACTORY/projects/test/task.pid'
tcp_config_path = '/home/uf/.UFACTORY/xarm/config/tcp_config.json'
world_config_path = '/home/uf/.UFACTORY/xarm/config/world_config.json'
pids = []


def get_config(filepath):
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error('{} read config from {} failed, {}'.format(LOG_PREFIX, filepath, e))


def pid_write(pid):
    try:
        pids.append(str(pid))
        with open(pid_path, 'w') as f:
            f.write(' '.join(pids))
        logger.info('{} write pid, pid={}'.format(LOG_PREFIX, pids))
    except Exception as e:
        logger.info('{} write pid error, {}'.format(LOG_PREFIX, e))


def pid_remove(kill=True):
    if os.path.exists(pid_path):
        try:
            os.remove(pid_path)
        except Exception as e:
            logger.error('{} remove pid file error, {}'.format(LOG_PREFIX, e))
    if kill:
        os.system('kill -9 {}'.format(' '.join(pids)))


class TaskExecute(object):
    def __init__(self, robot_ip, task_type, tasks):
        self.robot_ip = robot_ip
        self.task_type = task_type
        self.tasks = tasks
        self.arm = XArmAPI(robot_ip)
        if task_type == 2:
            self.gcode_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.gcode_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.gcode_sock.setblocking(True)
            self.gcode_sock.connect((self.robot_ip, 504))
        else:
            self.gcode_sock = None
        self.alive = True
        self.in_task = False
        pid_write(os.getpid())
    
    def motion_init(self):
        self.arm.clean_error()
        self.arm.motion_enable(True)
        self.arm.set_mode(0)
        self.arm.set_state(0)
        time.sleep(0.5)
    
    def error_warn_change_callback(self, data):
        if self.alive and data and data['error_code'] != 0:
            self.alive = False
            logger.error('{} error callback, exit'.format(LOG_PREFIX))
            self.arm.set_state(4)
            self.arm.disconnect()
            if self.gcode_sock:
                self.gcode_sock.close()
            pid_remove(self.in_task)
            sys.exit(1)
    
    def get_world_offset(self):
        world_config = get_config(world_config_path)
        if world_config:
            if self.arm.axis == self.arm.device_type:
                config = world_config.get('{}'.format(self.arm.axis))
            else:
                axis_type = 'XARM{}-TYPE{}'.format(self.arm.axis, self.arm.device_type)
                config = world_config.get(axis_type, {})
            world_offsets = config.get('WORLD_OFFSET', [])
            default_world_offset_id = config.get('WOELD_OFFSET_DEFUALT_ID', '000001')
            # world_offsets = world_config.get('{}'.format(self.arm.axis))['WORLD_OFFSET']
            # default_world_offset_id = world_config.get('{}'.format(self.arm.axis))['WOELD_OFFSET_DEFUALT_ID']
            default_world_offset = self.arm.world_offset
            for offset in world_offsets:
                if offset['id'] == default_world_offset_id:
                    default_world_offset = offset['values']
        else:
            default_world_offset = self.arm.world_offset
        logger.info('{} default_world_offset: {}'.format(LOG_PREFIX, default_world_offset))
        return default_world_offset
    
    def get_tcp_config(self):
        tcp_config = get_config(tcp_config_path)
        if tcp_config:
            if self.arm.axis == self.arm.device_type:
                config = tcp_config.get('{}'.format(self.arm.axis))
            else:
                axis_type = 'XARM{}-TYPE{}'.format(self.arm.axis, self.arm.device_type)
                config = tcp_config.get(axis_type, {})
            tcp_offsets = config.get('TCP_OFFSET', [])
            default_tcp_offset_id = config.get('TCP_OFFSET_DEFUALT_ID', '000001')
            # tcp_offsets = tcp_config.get('{}'.format(self.arm.axis))['TCP_OFFSET']
            # default_tcp_offset_id = tcp_config.get('{}'.format(self.arm.axis))['TCP_OFFSET_DEFUALT_ID']
            default_tcp_offset = self.arm.tcp_offset
            for offset in tcp_offsets:
                if offset['id'] == default_tcp_offset_id:
                    default_tcp_offset = offset['values']

            tcp_loads = config.get('TCP_LOAD', [])
            default_tcp_load_id = config.get('TCP_LOAD_DEFAULT_ID', '000001')
            # tcp_loads = tcp_config.get('{}'.format(self.arm.axis))['TCP_LOAD']
            # default_tcp_load_id = tcp_config.get('{}'.format(self.arm.axis))['TCP_LOAD_DEFAULT_ID']
            default_tcp_load = self.arm.tcp_load
            for load in tcp_loads:
                if load['id'] == default_tcp_load_id:
                    values = load['values']
                    default_tcp_load = [values[0], values[1:]]
        else:
            default_tcp_offset = self.arm.tcp_offset
            default_tcp_load = self.arm.tcp_load
        logger.info('{} default_tcp_offset: {}'.format(LOG_PREFIX, default_tcp_offset))
        logger.info('{} default_tcp_load: {}'.format(LOG_PREFIX, default_tcp_load))
        return default_tcp_load, default_tcp_offset
    
    def get_task_path(self):
        if self.arm.axis == 6 and self.arm.device_type == 9:
            app_path = '/home/uf/.UFACTORY/projects/test/lite6/app/myapp/'
            ide_path = '/home/uf/.UFACTORY/projects/test/lite6/python/'
            gcode_path = '/home/uf/.UFACTORY/projects/test/lite6/gcode/'
        elif self.arm.axis == 6 and self.arm.device_type == 12:
            app_path = '/home/uf/.UFACTORY/projects/test/850/app/myapp/'
            ide_path = '/home/uf/.UFACTORY/projects/test/850/python/'
            gcode_path = '/home/uf/.UFACTORY/projects/test/850/gcode/'
        elif self.arm.axis == 7 and self.arm.device_type == 13:
            app_path = '/home/uf/.UFACTORY/projects/test/xarm7T/app/myapp/'
            ide_path = '/home/uf/.UFACTORY/projects/test/xarm7T/python/'
            gcode_path = '/home/uf/.UFACTORY/projects/test/xarm7T/gcode/'
        else:
            app_path = '/home/uf/.UFACTORY/projects/test/xarm{}/app/myapp/'.format(self.arm.axis)
            ide_path = '/home/uf/.UFACTORY/projects/test/xarm{}/python/'.format(self.arm.axis)
            gcode_path = '/home/uf/.UFACTORY/projects/test/xarm{}/gcode/'.format(self.arm.axis)
        traj_path = '/home/uf/xArm/traj/'
        return app_path, ide_path, gcode_path, traj_path
    
    def run(self):
        self.motion_init()
        self.arm.register_error_warn_changed_callback(self.error_warn_change_callback)

        world_offset = self.get_world_offset()
        tcp_load, tcp_offset  = self.get_tcp_config()
        app_path, ide_path, gcode_path, traj_path = self.get_task_path()

        # task_type == 0: blockly
        # task_type == 1: python
        # task_type == 2: gcode

        # gcode
        if task_type == 2:
            def send_and_recv(data):
                self.gcode_sock.send(data.encode('utf-8', 'replace') + b'\n')
                recv_data = self.gcode_sock.recv(5)
                code, mode_state, err = recv_data[0:3]
                # state, mode = mode_state & 0x0F, mode_state >> 4
                return code, err

        if not self.alive:
            return

        self.in_task = True
        for task in sys.argv[3:]:
            if not self.alive:
                break
            if task_type == 1:
                # python
                path = os.path.join(ide_path, 'modbus_tcp', '{}.py'.format(task))
            elif task_type == 2:
                # gcode
                path = os.path.join(gcode_path, 'modbus_tcp', '{}.txt'.format(task))
            elif task_type == 3:
                # traj
                path = os.path.join(traj_path, '{}.traj'.format(task))
            else:
                # blockly
                path = os.path.join(app_path, task)
            if not os.path.exists(path):
                logger.error('{} task {} not found, exit'.format(LOG_PREFIX, path))
                break
            if self.arm.error_code != 0 or not self.arm.connected or (self.arm.state == 4 and self.arm.version_number[0] >= 1 and self.arm.version_number[1] >= 1 and self.arm.version_number[2] > 0):
                logger.error('{} connected={}, error_code={}, state={}, exit'.format(LOG_PREFIX, self.arm.connected, self.arm.error_code, self.arm.state))
                break
            logger.info('{} start run task {}'.format(LOG_PREFIX, path))
            if self.arm.world_offset != world_offset:
                self.arm.set_world_offset(world_offset)
                self.arm.set_state(0)
            if self.arm.tcp_load != tcp_load:
                self.arm.set_tcp_load(tcp_load[0], tcp_load[1])
                self.arm.set_state(0)
            if self.arm.tcp_offset != tcp_offset:
                self.arm.set_tcp_offset(tcp_offset)
                self.arm.set_state(0)
            if task_type == 1:
                # python
                p = subprocess.Popen(['/home/uf/.UFACTORY/xarm/software/python/bin/python', path],
                                    universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                pid_write(p.pid)
                stop_cnt = 0
                while p.poll() is None and self.arm.connected:
                    try:
                        stdout = p.stdout.readline()
                        stdout = stdout.strip()
                        try:
                            stdout = stdout.encode(sys.getfilesystemencoding(), errors='ignore').decode('utf-8')
                        except:
                            pass
                        if stdout:
                            logger.info(stdout)
                    except Exception as e:
                        pass
                    if self.arm.state == 4 and self.arm.version_number[0] >= 1 and self.arm.version_number[1] >= 1 and self.arm.version_number[2] > 0:
                        stop_cnt += 1
                        if stop_cnt > 40:
                            break
                    else:
                        stop_cnt = 0
                    time.sleep(0.002)
                try:
                    stdout = p.stdout.read()
                    stdout = stdout.strip()
                    try:
                        stdout = stdout.encode(sys.getfilesystemencoding(), errors='ignore').decode('utf-8')
                    except:
                        pass
                    if stdout:
                        logger.info(stdout)
                except:
                    pass
                logger.info('{} subprocess return_code: {}'.format(LOG_PREFIX, p.returncode))
                p.kill()
            elif task_type == 2:
                # gcode
                try:
                    with open(path, 'r') as f:
                        for line in f.readlines():
                            data = line.strip()
                            if not data:
                                continue
                            code, err = send_and_recv(data)
                            if err != 0:
                                logger.error('{} [G] data: {}, err={}'.format(LOG_PREFIX, data, err))
                            if code != 0:
                                logger.error('{} [G] data: {}, code={}'.format(LOG_PREFIX, data, code))
                                if code != 1 and code != 2:
                                    break
                            if data in ['M2', 'M02', 'M30']:
                                logger.info('{} recv {}, task {} over'.format(LOG_PREFIX, data, path))
                                break
                except Exception as e:
                    logger.error('{} run gcode task {} exception, {}'.format(LOG_PREFIX, path, e))
            elif task_type == 3:
                # traj
                self.arm.load_trajectory('{}.traj'.format(task))
                self.arm.playback_trajectory(wait=True)
            else:
                # blockly
                self.arm.run_blockly_app(path, init=False, wait_seconds=0, axis_type=[self.arm.axis, self.arm.device_type])
            logger.info('{} run task {} over'.format(LOG_PREFIX, path))
        
        # gcode
        if self.alive and self.gcode_sock:
            self.gcode_sock.close()
        
        self.arm.disconnect()
        pid_remove(False)


if __name__ == '__main__':
    if len(sys.argv) < 4:
        logger.error('{} sys.argv error, len(sys.argv)={}'.format(LOG_PREFIX, len(sys.argv)))
        sys.exit(1)
    logger.info('{} argv={}'.format(LOG_PREFIX, sys.argv[1:]))
    robot_ip = sys.argv[1]
    task_type = int(sys.argv[2])
    tasks = sys.argv[3:]

    task_execute = TaskExecute(robot_ip, task_type, tasks)
    task_execute.run()
