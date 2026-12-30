#!/bin/bash

PASS_WD=$1
COLLISION_LIB_VER=$2
COLL_LIB_NAME="libxarm_collision.so."${COLLISION_LIB_VER}

echo "Update libxarm_collision to new version .."
echo $PASS_WD | sudo -S rm /usr/local/lib64/libxarm_collision.so*
echo $PASS_WD | sudo -S cp $COLL_LIB_NAME /usr/local/lib64/
echo $PASS_WD | sudo -S ln -s /usr/local/lib64/${COLL_LIB_NAME} /usr/local/lib64/libxarm_collision.so

echo "performing ldconfig .."

echo $PASS_WD | sudo -S ldconfig

sleep 2s

echo "Done"
