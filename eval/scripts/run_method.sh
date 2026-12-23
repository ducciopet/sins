#!/bin/bash
# Replay sensor bag + the shared odometry bag (from the dataset converters)
# and run ONE method on it, without any localization of its own. Records the
# method's ObstacleArray output and the (shared) odometry used for alignment.
# usage: run_method.sh sins <sensor_bag> <odom_bag> <out_bag>   (env EXTRA_TOPICS: more topics to record)
# env:   ADAPTER=1 (derive missing RealSense streams, eval/adapters/realsense_bag_adapter.py), V2_ARGS (launch arguments of SINS)
#        ADAPTER_CAMS (python list for the adapter's camera_names), STEREO=<cam> (online stereo depth for that camera,
#        eval/adapters/stereo_depth_node.py), LIDAR_DEPTH (python list of cameras whose depth is the scan projected online,
#        eval/adapters/lidar_depth_node.py), EXTRA_BAGS (more bags played with the sensor bag, e.g. a stereo pair)
BAG=${2:?sensor bag}; ODOM=${3:?odometry bag}; OUT=${4:?output bag}   # OUT and OUT_logs are overwritten
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}
# DDS on loopback only: an interface vanishing mid-run (e.g. a hotspot) stalled playback once
export ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}
source /opt/ros/jazzy/setup.bash; source ${SINS_WS:-/home/ros/local_install}/setup.bash   # colcon install folder with sins, jo_msgs
DIR=$(dirname $0); rm -rf $OUT; LOG=${OUT}_logs; rm -rf $LOG; mkdir -p $LOG
DUR=$(python3 -c "import yaml;print(int(yaml.safe_load(open('$BAG/metadata.yaml'))['rosbag2_bagfile_information']['duration']['nanoseconds']/1e9)+15)")  # +15 s: guard against a hung play only
if [ -n "$ADAPTER" ]; then
  python3 $DIR/../adapters/realsense_bag_adapter.py --ros-args -p use_sim_time:=true ${ADAPTER_CAMS:+-p "camera_names:=$ADAPTER_CAMS"} $ADAPTER_ARGS > $LOG/adapter.log 2>&1 &
fi
if [ -n "$STEREO" ]; then
  python3 $DIR/../adapters/stereo_depth_node.py --ros-args -p use_sim_time:=true -p camera:=$STEREO > $LOG/stereo.log 2>&1 &
fi
if [ -n "$LIDAR_DEPTH" ]; then
  python3 $DIR/../adapters/lidar_depth_node.py --ros-args -p use_sim_time:=true -p "camera_names:=$LIDAR_DEPTH" > $LOG/lidar_depth.log 2>&1 &
fi
# start the detector BEFORE the bag and give it time to load (YOLO model, ~4-6 s), so no method loses
# the first seconds of the sequence to start-up
ros2 launch sins run_detector.launch.py rviz:=false $V2_ARGS > $LOG/det.log 2>&1 &
sleep ${WARMUP:-12}
ros2 bag record --use-sim-time -o $OUT -s mcap /perception/tracked_dynamic_obstacles /odometry/filtered $EXTRA_TOPICS > $LOG/rec.log 2>&1 &
sleep 3
timeout -k 5 $DUR ros2 bag play -i $BAG -i $ODOM $(for b in $EXTRA_BAGS; do echo -n "-i $b "; done)--clock > $LOG/play.log 2>&1 &
PLAY=$!
wait $PLAY
sleep 3
bash $DIR/cleanup.sh > /dev/null
