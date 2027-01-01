#!/bin/bash

PASS_WD=$1
COLLISION_LIB_VER=$2
COLL_LIB_NAME="libxarm_collision.so."${COLLISION_LIB_VER}

check_fcl_lib="/usr/local/lib64/libfcl.so"
check_lib_inPack=$COLL_LIB_NAME
check_lib_installed="/usr/local/lib64/"${COLL_LIB_NAME}

# 20220218: copying these files can be very slow at USB-booted hardware. Skip if already exists.
# Unless FCL or CCD lib needs to be upgraded. 
if [ ! -f "$check_fcl_lib" ]; then
	echo "copying files, this could take a while .."
	echo $PASS_WD | sudo -S cp -r fcl_compiled_lib/* /usr/local/lib64/
	echo $PASS_WD | sudo -S cp -r usr_include/* /usr/include/
fi

result=$(echo $LD_LIBRARY_PATH | grep "/usr/local/lib64/")

if [ -z "$result" ]; then
	echo "export LD_LIBRARY_PATH=/usr/local/lib64/:$LD_LIBRARY_PATH" >> ~/.bashrc

	source ~/.bashrc
fi

if [ ! -f "$check_lib_inPack" ]; then
	echo "[ERROR! ] libxarm_collision required version not in this package!"
else
	echo "Update libxarm_collision to new version .."
	echo $PASS_WD | sudo -S rm /usr/local/lib64/libxarm_collision.so*
	echo $PASS_WD | sudo -S cp $COLL_LIB_NAME /usr/local/lib64/
	echo $PASS_WD | sudo -S ln -s /usr/local/lib64/${COLL_LIB_NAME} /usr/local/lib64/libxarm_collision.so
fi

echo "performing ldconfig .."

echo $PASS_WD | sudo -S ldconfig

sleep 2s


echo "Done"
