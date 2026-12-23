#!/bin/bash
# SINS on DOALS (bags/doals, from eval/datasets/doals/doals_to_bag.py), inside the container, LiDAR-only by configuration
# (no camera in DOALS). Profile paper_doals (sensor overrides only).
# usage (container): TAG=t0 bash eval/scripts/run_doals.sh [hauptgebaeude_1 ...]
D=${BAGS:-/home/ros/bags}/doals; R=$(cd "$(dirname "$0")" && pwd)
for s in ${@:-hauptgebaeude_1 hauptgebaeude_2 niederdorf_1 niederdorf_2 station_1 station_2 shopville_1 shopville_2}; do
  out=$D/runs/${TAG:-t0}_v2_doals_$s
  [ -e $out.done ] && continue
  [ -e $D/$s ] || { echo "missing $D/$s"; continue; }
  mkdir -p $D/runs
  EXTRA_TOPICS="${MORE_TOPICS} /sins/tracker/tracks /sins/dbscan_detector/fused/detections3d /tf /tf_static" \
  V2_ARGS="env:=${DOALS_ENV:-paper_doals} camera_names:=lidar_only_none enable_yolo11:=false enable_yolo26:=false yolo_leaf_method:=box enable_semantic_segmentation:=false enable_calibration:=false raw_depth_transport:=raw $V2_EXTRA" \
    bash $R/run_method.sh sins $D/$s $D/${s}_odom $out && touch $out.done
done
