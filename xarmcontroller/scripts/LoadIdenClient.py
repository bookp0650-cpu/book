#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from genericpath import exists
import os
import sys
import csv
import time
import math
import mmap
import shutil
import random
import struct
import socket
import threading
import logging
from logging.handlers import TimedRotatingFileHandler
from xarm.wrapper import XArmAPI

LOG_PREFIX = '[IDEN]'
SAVE_SUCCESS_DATA = False
SAVE_FAILURE_DATA = True
IDEN_DATA_PATH = 'iden_data'

LOG_PREFIX = '[IDEN]'
LOG_PATH = '/home/uf/.UFACTORY/log/xarm/iden'
if not os.path.exists(LOG_PATH):
    os.makedirs(LOG_PATH)

logger = logging.Logger(__file__)
logger.setLevel(logging.INFO)
logger.handlers.clear()
stream_handler = logging.StreamHandler(sys.stdout)
file_handler = TimedRotatingFileHandler(filename=os.path.join(LOG_PATH, 'iden.log'), when='D', interval=3, backupCount=10)
logger_date_fmt = '%Y-%m-%d %H:%M:%S'
file_logger_fmt = '[%(levelname)s] %(asctime)s %(message)s'
stream_logger_fmt = '%(message)s'
stream_handler.setFormatter(logging.Formatter(stream_logger_fmt, logger_date_fmt))
file_handler.setFormatter(logging.Formatter(file_logger_fmt, logger_date_fmt))
stream_handler.setLevel(logging.INFO)
file_handler.setLevel(logging.INFO)
logger.addHandler(stream_handler)
logger.addHandler(file_handler)

logger.info('{} ========== iden start =========='.format(LOG_PREFIX))


class Axis:
    XARM5 = 5
    XARM6 = 6
    XARM7 = 7


class Type:
    XARM6_X1 = 1
    XARM7_X2 = 2
    XARM7_X3 = 3
    XARM7_X3MIR = 4
    XARM5_X4 = 5
    XARM6_X4 = 6
    XARM7_X4 = 7
    XARM6_X8 = 8
    XARM6_X6 = 9 # UF Lite 6
    XARM6_X12 = 12 # UF 850

IDENTIFICATION_CONFIG = {
    Axis.XARM5: {
        Type.XARM5_X4: {
            'acc_deg': 2000,
            'vel_deg': 0,
            'spd_limit_low': 0,
            'spd_limit_high': 10,
            'spd_dec_span': (10 - 0) // 10,
            'used_spd_list': [0],
            'j_cmd_list': [
                [0, 0, -90, 0, 0],
                [0, 0, -90, 0, 100],
                [0, 0, -90, 0, -100],
                [0, 0, -90, 0, 0],
                [0, 0, -90, 60, 0],
                [0, 0, -90, -60, 0],
            ]
        }
    },
    Axis.XARM6: {
        Type.XARM6_X4: {
            'acc_deg': 2000,
            'vel_deg': 0,
            'spd_limit_low': 0,
            'spd_limit_high': 10,
            'spd_dec_span': (10 - 0) // 10,
            'used_spd_list': [0],
            'j_cmd_list': [
                [0, 0, -90, 0, 0, 0],
                [0, 0, -90, 0, 0, 100],
                [0, 0, -90, 0, 0, -100],
                [0, 0, -90, 0, 0, 0],
                [0, 0, -90, 0, 60, 0],
                [0, 0, -90, 0, -60, 0],
            ]
        },
        Type.XARM6_X8: {
            'acc_deg': 2000,
            'vel_deg': 0,
            'spd_limit_low': 0,
            'spd_limit_high': 10,
            'spd_dec_span': (10 - 0) // 10,
            'used_spd_list': [0],
            'j_cmd_list': [
                [0, 0, 90, 0, 0, 0],
                [0, 0, 90, 0, 0, 100],
                [0, 0, 90, 0, 0, -100],
                [0, 0, 90, 0, 0, 0],
                [0, 0, 90, 0, 60, 0],
                [0, 0, 90, 0, -60, 0],
            ]
        },
        Type.XARM6_X6: {
            'acc_deg': 2000,
            'vel_deg': 0,
            'spd_limit_low': 0,
            'spd_limit_high': 10,
            'spd_dec_span': (10 - 0) // 10,
            'used_spd_list': [0],
            'j_cmd_list': [
                [0, 0, 90, 0, 0, 0],
                [0, 0, 90, 0, 0, 100],
                [0, 0, 90, 0, 0, -100],
                [0, 0, 90, 0, 0, 0],
                [0, 0, 90, 0, 60, 0],
                [0, 0, 90, 0, -60, 0],
            ]
        },
        Type.XARM6_X12: {
            'acc_deg': 2000,
            'vel_deg': 0,
            'spd_limit_low': 0,
            'spd_limit_high': 10,
            'spd_dec_span': (10 - 0) // 10,
            'used_spd_list': [0],
            'j_cmd_list': [
                [0, 0, -90, 0, 0, 0],
                [0, 0, -90, 0, 0, 100],
                [0, 0, -90, 0, 0, -100],
                [0, 0, -90, 0, 0, 0],
                [0, 0, -90, 0, -60, 0],
                [0, 0, -90, 0, 60, 0],
            ]
        }
    },
    Axis.XARM7: {
        Type.XARM7_X4: {
            'acc_deg': 2000,
            'vel_deg': 0,
            'spd_limit_low': 0,
            'spd_limit_high': 10,
            'spd_dec_span': (10 - 0) // 10,
            'used_spd_list': [0],
            'j_cmd_list': [
                [0, 0, 0, 90, 0, 0, 0],
                [0, 0, 0, 90, 0, 0, 90],
                [0, 0, 0, 90, 0, 0, -90],
                [0, 0, 0, 90, 0, 0, 0],
                [0, 0, 0, 90, 0, 60, 0],
                [0, 0, 0, 90, 0, -60, 0],
                [0, 0, 0, 90, 0, 0, 0],
            ]
        }
    }
}


def mount_angle_from_grav(g_vect):
    t1 = math.acos(g_vect[2])
    if abs(t1) < 1e-5 or abs(math.pi - t1) < 1e-5:
        t2 = 0
    else:
        t2 = math.atan2(g_vect[1], g_vect[0])
    tilt = 180.0 - t1 * 180.0 / math.pi
    rot = -t2 * 180.0 / math.pi
    return round(tilt, 1), round(rot, 1)
    

def update_j_cmd_list(j_cmd_list, inx, tilt, rot):
    j1_new = None
    rot_used = rot
    if tilt != 0 and (rot != 0 and abs(rot) != 180):
        if abs(rot) <= 90:
            j1_new = -rot
            rot_used = 0
        elif 90 < rot < 180:
            j1_new = 180 - rot
            rot_used = 180
        elif -180 < rot < -90:
            j1_new = -180 - rot
            rot_used = -180
        else:
            return None
    #if tilt == 0 and (abs(rot) != 180):
    #    return None
    result = []
    for cmd in j_cmd_list:
        new_cmd = cmd.copy()
        if j1_new is not None:
            new_cmd[0] += j1_new # check, make sure J1 cmd originally 0!
        # tilt changed from 90 to 70 for protection from self-collision
        # This change should also be applied to calculation executable LoadIdenServer: reverse_dir_again
        # ATTN: C++ code should use the exact same logic for elbow_mid [check: // 20231116: Dynamic elbow_mid for non-flat surface mounting]
        if tilt > 0 and tilt <= 90:
            if rot_used == 0:
                new_cmd[inx] = (tilt + 90) if new_cmd[inx] > 0 else -(tilt + 90)
            elif abs(rot_used) == 180 and tilt < 70:
                new_cmd[inx] = (90 - tilt) if new_cmd[inx] > 0 else -(90 - tilt)
            elif abs(rot_used) == 180 and tilt >= 70:
                new_cmd[inx] = (270 - tilt) if new_cmd[inx] > 0 else -(270 - tilt) # reverse again
        elif tilt > 90 and tilt <= 180:
            if rot_used == 0 and tilt > 110:
                new_cmd[inx] = (tilt - 90) if new_cmd[inx] > 0 else -(tilt - 90)
            elif rot_used == 0 and tilt <= 110:
                new_cmd[inx] = (tilt + 90) if new_cmd[inx] > 0 else -(tilt + 90) # reverse again
            elif abs(rot_used) == 180:
                new_cmd[inx] = (270 - tilt) if new_cmd[inx] > 0 else -(270 - tilt)
        result.append(new_cmd)
    return result


class MotionThread(threading.Thread):
    def __init__(self, arm):
        threading.Thread.__init__(self)
        self.daemon = True
        self.alive = True
        self.arm = arm
        self.init_finish = False
    
    def stop(self):
        self.alive = False
    
    def run(self):
        logger.info('{} motion thread start, axis={}, type={}'.format(LOG_PREFIX, self.arm.axis, self.arm.device_type))
        axis_iden_config = IDENTIFICATION_CONFIG.get(self.arm.axis, {})
        if not axis_iden_config:
            logger.error('{} no iden config for axis {}'.format(LOG_PREFIX, self.arm.axis))
            logger.error('{} motion thread exit'.format(LOG_PREFIX))
            self.alive = False
            return
        iden_config = axis_iden_config.get(self.arm.device_type, axis_iden_config.get(self.arm.axis))
        acc_deg = iden_config['acc_deg']
        vel_deg = iden_config['vel_deg']
        spd_limit_low = iden_config['spd_limit_low']
        spd_limit_high = iden_config['spd_limit_high']
        spd_dec_span = iden_config['spd_dec_span']
        used_spd_list = iden_config['used_spd_list'].copy()
        # j_cmd_list = iden_config['j_cmd_list']
        tilt, rot = mount_angle_from_grav(self.arm.gravity_direction)
        logger.info('tilt={}, rot={}'.format(tilt, rot))
        j_cmd_list = update_j_cmd_list(iden_config['j_cmd_list'], 3 if self.arm.axis == 7 else 2, tilt, rot)
        if not j_cmd_list:
            logger.error('{} can not iden, axis={}, tilt={}, rot={}'.format(LOG_PREFIX, self.arm.axis, tilt, rot))
            logger.error('{} motion thread exit'.format(LOG_PREFIX))
            self.alive = False
            return

        ret = self.arm.set_servo_angle(angle=j_cmd_list[0], speed=15, mvacc=1000, is_radian=False, wait=True)
        logger.info('{} set_servo_angle, angle={}, ret={}'.format(LOG_PREFIX, j_cmd_list[0], ret))
        if ret != 0:
            logger.error('{} move to first point failed'.format(LOG_PREFIX))
            self.alive = False
            return
        time.sleep(0.5)
        self.init_finish = True
        logger.info('{} motion init finish'.format(LOG_PREFIX))

        k = 0
        try:
            while self.alive:
                while vel_deg in used_spd_list:
                    if not self.arm.connected:
                        logger.error('{} [0] xarm is disconnect'.format(LOG_PREFIX))
                        return
                    elif self.arm.error_code != 0:
                        logger.error('{} [0] xarm_error_code: {}'.format(LOG_PREFIX, self.arm.error_code))
                        return
                    elif self.arm.state in [3, 4]:
                        logger.error('{} [0] xarm_state: {}'.format(LOG_PREFIX, self.arm.state))
                        return
                    if len(used_spd_list) == spd_dec_span * 10:
                        logger.error('{} used_spd_list is at limit'.format(LOG_PREFIX))
                        break
                    vel_deg = random.randint(spd_limit_low + k * 10 + 1, spd_limit_low + (k + 1) * 10)
                used_spd_list.append(vel_deg)
                k = (k + 1) % spd_dec_span
                vel_deg = 4
                for i in range(len(j_cmd_list)):
                    if not self.alive:
                        return
                    if not self.arm.connected:
                        logger.error('{} [1] xarm is disconnect'.format(LOG_PREFIX))
                        return
                    elif self.arm.error_code != 0:
                        logger.error('{} [1] xarm_error_code: {}'.format(LOG_PREFIX, self.arm.error_code))
                        return
                    elif self.arm.state in [3, 4]:
                        logger.error('{} [1] xarm_state: {}'.format(LOG_PREFIX, self.arm.state))
                        return
                    retry = 3
                    ret = 0
                    while retry > 0:
                        ret = self.arm.set_servo_angle(angle=j_cmd_list[i], speed=vel_deg, mvacc=acc_deg, is_radian=False, wait=True)
                        logger.info('{} set_servo_angle, angle={}, ret={}'.format(LOG_PREFIX, j_cmd_list[i], ret))
                        if self.alive and ret != 0:
                            retry -= 1
                            time.sleep(0.2)
                            continue
                        else:
                            break
                    if ret != 0:
                        return

        except Exception as e:
            logger.error('{} motion thread exception, {}'.format(LOG_PREFIX, e))
        finally:
            self.alive = False
            logger.info('{} motion thread exit'.format(LOG_PREFIX))


class Iden(object):
    REC_FILE = 'rec_data.csv'
    IDEN_RESULT_FILE = 'iden_result'
    REC_LIMIT = 9800
    TRANS_BYTE_NUM = 152
    USEFUL_FLOATS_NUM = 5 * 7
    SCALE_FACTOR = 2

    def __init__(self, ip, axis):
        self.ip = ip
        self.arm = XArmAPI(ip, axis=axis)
        self.alive = True

    def _xarm_init(self):
        ret = self.arm.clean_warn()
        logger.info('{} clean_warn, ret={}'.format(LOG_PREFIX, ret))
        if ret == 3:
            return -1
        ret = self.arm.clean_error()
        logger.info('{} clean_error, ret={}'.format(LOG_PREFIX, ret))
        if ret == 3:
            return -1
        ret = self.arm.motion_enable(True)
        logger.info('{} motion_enable, ret={}'.format(LOG_PREFIX, ret))
        if ret == 3:
            return -1
        ret = self.arm.set_mode(0)
        logger.info('{} set_mode, ret={}'.format(LOG_PREFIX, ret))
        if ret == 3:
            return -1
        ret = self.arm.set_state(0)
        logger.info('{} set_state, ret={}'.format(LOG_PREFIX, ret))
        if ret == 3:
            return -1
        return 0
    
    def run(self):
        if self._xarm_init() != 0:
            logger.info('{} iden client exit'.format(LOG_PREFIX))
            return
        os.system('rm {}'.format(self.IDEN_RESULT_FILE))
        logger.info('{} iden client start'.format(LOG_PREFIX))
        sock = None
        motion_t = None
        succeed = False
        mapfile = None
        time.sleep(0.5) # wait for the arm.collision_sensitivity and tcp_load get updated
        cur_coll_sens = self.arm.collision_sensitivity
        cur_tcp_load = self.arm.tcp_load
        self.alive = True
        recorded = False
        try:
            is_change = False
            if cur_coll_sens != 0:
                ret = self.arm.set_collision_sensitivity(0)
                logger.info('{} set_collision_sensitivity, ret={}'.format(LOG_PREFIX, ret))
                is_change = True
            if cur_tcp_load[0] != 0 or any(cur_tcp_load[1]):
                ret = self.arm.set_tcp_load(0, [0, 0, 0])
                logger.info('{} set_tcp_load, ret={}'.format(LOG_PREFIX, ret))
                is_change = True
            if is_change:
                self.arm.set_state(0)
                logger.info('{} set_state, ret={}'.format(LOG_PREFIX, ret))
                time.sleep(0.5)
            motion_t = MotionThread(self.arm)
            motion_t.start()
            while motion_t.alive and not motion_t.init_finish:
                time.sleep(0.2)
            if not motion_t.alive:
                logger.error('{} motion thread is not alive'.format(LOG_PREFIX))
                return
            
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.settimeout(10)
            sock.connect((self.ip, 30009))
            logger.info('{} connect 30009 success'.format(LOG_PREFIX))
            
            record_num = 0
            rec_floats = [0.0] * self.USEFUL_FLOATS_NUM
            byte_buf = b''
            cycle_cnt = 1
            rec_list = []

            mapfile = mmap.mmap(os.open('/dev/shm/UxShardMemory', os.O_RDWR), 0)

            def set_failed():
                self.alive = False

            t = threading.Timer(10, set_failed)
            t.start()
            sock.settimeout(1)
            fail_cnt = 0
            recorded = True

            with open(self.REC_FILE, 'w+') as csvfile:
                data_writer = csv.writer(csvfile)

                while record_num < self.REC_LIMIT:
                    if not self.alive:
                        logger.error('{} iden alive is False'.format(LOG_PREFIX))
                        return
                    if not motion_t.alive:
                        logger.error('{} motion thread is exit'.format(LOG_PREFIX))
                        return
                    try:
                        byte_buf += sock.recv(self.TRANS_BYTE_NUM)
                    except socket.timeout as e:
                        fail_cnt += 1
                        if fail_cnt >= 10:
                            logger.error('{} socket recv timeout'.format(LOG_PREFIX))
                            return
                        else:
                            continue    
                    fail_cnt = 0

                    if len(byte_buf) < self.TRANS_BYTE_NUM:
                        continue
                    t.cancel()

                    cycle_cnt = (cycle_cnt + 1) % self.SCALE_FACTOR
                    byte_stream = byte_buf[:self.TRANS_BYTE_NUM]
                    byte_buf = byte_buf[self.TRANS_BYTE_NUM:]

                    if cycle_cnt == 0:
                        continue
                    
                    for i in range(self.USEFUL_FLOATS_NUM):
                        rec_floats[i] = struct.unpack('f', byte_stream[(8+i*4):(i*4+3*4)])[0] * 0.001
                    
                    record_num += 1
                    rec_list.append(','.join(map(str, rec_floats)).encode())
                    data_writer.writerow(rec_floats)
                    
                    percent = record_num * 100 // self.REC_LIMIT
                    if not mapfile.closed:
                        mapfile.seek(1)
                        mapfile.write(struct.pack('B', percent))

                    if record_num * 100 % self.REC_LIMIT == 0:
                        if percent % 10 == 0:
                            logger.info('{} {}% done'.format(LOG_PREFIX, percent))

            logger.info('{} rec finish'.format(LOG_PREFIX))
            sock.close()
            self.arm.set_state(4)
            motion_t.stop()

            result = self.comm_to_iden_server(rec_list)
            if result == -1:
                logger.error('{} Identification FAILED!'.format(LOG_PREFIX))
            else:
                logger.info('{} Identification SUCCESS!'.format(LOG_PREFIX))
                signal_f = open(self.IDEN_RESULT_FILE, 'w+')
                result_writer = csv.writer(signal_f)
                result_writer.writerow(result)
                signal_f.close()
                succeed = True
        except Exception as e:
            logger.error('{} iden client exception, {}'.format(LOG_PREFIX, e))
        finally:
            logger.info('{} iden client finally, succeed={}'.format(LOG_PREFIX, succeed))
            if cur_coll_sens != 0:
                ret = self.arm.set_collision_sensitivity(cur_coll_sens)
                logger.info('{} set_collision_sensitivity, ret={}'.format(LOG_PREFIX, ret))
            if cur_tcp_load[0] != 0 or any(cur_tcp_load[1]):
                ret = self.arm.set_tcp_load(cur_tcp_load[0], cur_tcp_load[1])
                logger.info('{} set_tcp_load, ret={}'.format(LOG_PREFIX, ret))
            self.arm.disconnect()
            if motion_t:
                motion_t.stop()
                # motion_t.join()
            if sock:
                sock.close()
            if mapfile and not mapfile.closed:
                mapfile.seek(0)
                mapfile.write(struct.pack('b', 0 if succeed else -1))
                mapfile.close()
            if recorded:
                try:
                    if succeed and SAVE_SUCCESS_DATA:
                        path_name = os.path.join(os.getcwd(), IDEN_DATA_PATH, 'success')
                        if os.path.exists(path_name) and not os.path.isdir(path_name):
                            shutil.rmtree(path_name)
                        if not os.path.exists(path_name):
                            os.makedirs(path_name)
                        shutil.copy(self.REC_FILE, os.path.join(path_name, '{}-{}'.format(self.REC_FILE, time.strftime(
                            '%Y-%m-%d_%H:%M:%S', time.localtime(time.time())
                        ))))
                    elif not succeed and SAVE_FAILURE_DATA:
                        path_name = os.path.join(os.getcwd(), IDEN_DATA_PATH, 'failure')
                        if os.path.exists(path_name) and not os.path.isdir(path_name):
                            shutil.rmtree(path_name)
                        if not os.path.exists(path_name):
                            os.makedirs(path_name)
                        shutil.copy(self.REC_FILE, os.path.join(path_name, '{}-{}'.format(self.REC_FILE, time.strftime(
                            '%Y-%m-%d_%H:%M:%S', time.localtime(time.time())
                        ))))
                    logger.info('{} backup record data finish'.format(LOG_PREFIX))
                except Exception as e:
                    logger.error('{} backup record data exception, {}'.format(LOG_PREFIX, e))
            logger.info('{} iden client exit'.format(LOG_PREFIX))
            exit(0 if succeed else 1)

    def comm_to_iden_server(self, rec_list):
        logger.info('{} comm to iden server'.format(LOG_PREFIX))
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.settimeout(50)
        sock.connect((self.ip, 9736))
        logger.info('{} connect iden server success'.format(LOG_PREFIX))

        inx = 0
        length = 200
        while inx <= len(rec_list):
            sock.sendall(b'\r\r\n'.join(rec_list[inx:inx + length]) + b'\r\r\n')
            inx += length
        logger.info('{} send all rec_list to iden server'.format(LOG_PREFIX))

        ack = sock.recv(1).decode()
        logger.info('{} ack={}'.format(LOG_PREFIX, ack))
        if ack != 's':
            logger.error('{} ack failed'.format(LOG_PREFIX))
            return -1
        
        byte_stream = sock.recv(16)
        sock.close()
        if len(byte_stream) != 16:
            logger.error('{} iden result recv numver ({}) incorrect, failed!'.format(LOG_PREFIX, len(byte_stream)))
            return -1
        
        load_params = [0] * 4
        for i in range(4):
            load_params[i] = struct.unpack('f', byte_stream[i*4:i*4+4])[0]
        logger.info('{} iden result: {}'.format(LOG_PREFIX, load_params))
        
        return load_params

        
if __name__ == '__main__':
    if len(sys.argv) != 3:
        logger.error('{} Client expected 2 arguments({} given): 1. robot_ip (string)  2.degree of freedom (integer)'.format(LOG_PREFIX, len(sys.argv)-1))
        for i in range(len(sys.argv)):
            logger.error(sys.argv[i])
        exit(-1)
    elif int(sys.argv[2]) > 7 or int(sys.argv[2]) < 5 :
        logger.error('{} please give the correct arguments: 1. robot_ip in subnet: 192.168.1.x (string)  2.degree of freedom (integer: 5|6|7)'.format(LOG_PREFIX))
        exit(-1)
    else:
        robot_ip = sys.argv[1]
        robot_dof = int(sys.argv[2])
        logger.info('{} configured robot_ip: {}, robot_dof: {}'.format(LOG_PREFIX, robot_ip, robot_dof))

    iden = Iden(robot_ip, robot_dof)
    iden.run()
