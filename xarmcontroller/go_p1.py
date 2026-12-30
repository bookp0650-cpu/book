#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import os
import time
import random

cmd_out = os.popen('pwd')
pwd = cmd_out.read()[:-1] # remove last '\n'
sys.path.append(pwd)

from xarm.wrapper import XArmAPI

PI = 3.141592654
AXIS = 7
prev_sens = 3

robot_ip = sys.argv[1]
start_jpose = [0.0]*AXIS
for i in range(AXIS):
	start_jpose[i] = float(sys.argv[2+i])

xarm = XArmAPI(robot_ip, enable_report=True, check_is_ready=False, check_joint_limit=False)
# xarm.motion_enable(True)
# will make the notification disappear

# for collision rebounce, firmware will transfer the previous collision sensitivity as additional argument
if len(sys.argv) == 11:
	#prev_sens = xarm.collision_sensitivity
	xarm.set_mode(0)
	prev_sens = int(sys.argv[10])
	# print("xarm API col_sense: "+str(prev_sens))
	xarm.set_collision_sensitivity(0)
	xarm.set_state(0)

if len(sys.argv) == 11:
	ret = xarm.set_servo_angle(angle=start_jpose, speed=0.5, mvacc=4, is_radian=True, wait=False)
	time.sleep(0.2)
	reached = False
	while (not reached):
		time.sleep(0.02)
		ok_cnt = 0
		angles = xarm.angles
		for i in range(AXIS):
			if(abs(angles[i]/180.0*PI - start_jpose[i])<0.03):
				ok_cnt = ok_cnt + 1

		if(ok_cnt == AXIS or xarm.has_error or xarm.state == 4):
			reached = True
	
	xarm.set_collision_sensitivity(prev_sens)
	xarm.set_state(4)

else:
	ret = xarm.set_servo_angle(angle=start_jpose, speed=0.6, mvacc=4, is_radian=True, wait=True)
	print("python set_servo_angle() returns ", ret)

	# check if robot is still in motion
	while(xarm.get_state()[1]==1):
		time.sleep(0.2)

# print("python Program finish")

xarm.disconnect()
