# SINS: Still Is Not Static

**Real-time detection and tracking of dynamic and potentially-dynamic obstacles for mobile robots, from LiDAR and cameras (ROS 2).**

A person standing still is not part of the map: they can start walking at any moment. SINS gives every tracked object one of three states:

| state | meaning | example |
|---|---|---|
| **D**, dynamic | moving now | a pedestrian crossing |
| **PD**, potentially dynamic | standing still, but able to move | a person waiting, a parked bike |
| **S**, static | part of the scene | a wall, a bollard |

It also reports each object's position, size, velocity and class.

<p align="center">
  <img src="docs/media/crowd.gif" width="49%" alt="SINS on a crowd of pedestrians (CODa)"/>
  <img src="docs/media/pd_out_of_fov.gif" width="49%" alt="Pedestrians leaving the camera field of view (CODa)"/>
</p>
<p align="center"><sub>
CODa, paper version (tag <code>paper-v2</code>).
Top: camera with the 3D boxes SINS publishes (<b>red</b> = D, <b>orange</b> = PD, label = class, state and track id; grey frame = YOLO 2D box).
Bottom: bird's-eye view, SINS on the left, the EagerMOT baseline (EMMC, <b>blue</b>) on the right, CODa ground truth in <b>green</b>, camera field of view as two lines.
Left: a crowd at night. Right: pedestrians walk out of the camera's view; SINS keeps their tracks and class from the LiDAR.
Full clips: <a href="https://github.com/ducciopet/sins/releases/tag/paper-v2">release paper-v2</a>.
</sub></p>

## Highlights

- **Three states, not two.** Movable objects at rest are kept as PD instead of being absorbed into the static map or dropped.
- **Sensor-agnostic.** The same code and behaviour run on LiDAR + RGB-D, LiDAR + RGB, LiDAR + stereo, or LiDAR alone. Only the sensor list and the scale parameters change between platforms.
- **Semantics from 2D only.** YOLO instance masks label the 3D clusters. There is no learned point-cloud model, so a new robot needs no 3D training data.
- **Real time.** Each scan is processed before the next one arrives (< 100 ms per scan on CODa, measured on a laptop with an RTX 4060).
- **Velocity for navigation.** Each track carries a Kalman velocity, so a costmap can inflate obstacles along their motion.

## How it works

```mermaid
flowchart LR
    L[LiDAR scan] --> P[preprocessing_node<br/>ground model, crop, voxel]
    C[RGB / RGB-D / stereo] --> Y[YOLO seg + ByteTrack<br/>instance masks]
    C --> P
    Y --> P
    P -->|LiDAR + depth clouds,<br/>YOLO leaves| D[dbscan_detector_node<br/>clustering + fusion]
    D -->|fused 3D boxes| T[tracker_node<br/>Kalman tracks, D / PD / S]
    T --> O(["/sins/tracker/tracks"])
    S[static_structures_node<br/>floor and walls] --> P
```

1. **preprocessing_node.** Odometry-synchronised LiDAR, a ground model (plane or grid) and floor/roof/wall removal, plus depth from RGB-D or stereo. It also builds *YOLO leaves*: the 3D points inside each YOLO instance mask.
2. **dbscan_detector_node.** Range-adaptive DBSCAN on each source, fusion of the LiDAR and camera clusters, and YOLO refinement. A leaf labels the cluster it overlaps and can split clusters that merged two objects.
3. **tracker_node.** A Kalman filter per object (position, velocity, acceleration) and assignment by connected components. The three-state logic (D / PD / S) uses motion and semantic evidence. A track that has earned its class keeps PD when it stops, even out of the camera's view.

More detail in [`docs/framework_architecture.md`](docs/framework_architecture.md).

## Output

`/sins/tracker/tracks` (`vision_msgs/Detection3DArray`), one detection per confirmed track:

| field | content |
|---|---|
| `id` | `track_<n>` |
| `bbox` | 3D box (centre, orientation, size) |
| `results[0].hypothesis.class_id` | `dynamic`, `potentially_dynamic` or `static` |
| `results[0].hypothesis.score` | horizontal speed [m/s] |
| `results[0].pose.pose.position` | velocity (vx, vy, vz) [m/s] |
| `results[1]` (when present) | YOLO class name and its vote fraction |

Also published:
- `/sins/tracker/tracks_markers`: RViz markers;
- `/perception/tracked_dynamic_obstacles`: `jo_msgs/ObstacleArray`, D and PD tracks only, for map dynamic-rejection and costmaps.

## Install

Tested on Ubuntu 24.04 with ROS 2 Jazzy, an NVIDIA GPU and CUDA.

```bash
# in a colcon workspace
cd ~/ros2_ws/src
git clone https://github.com/ducciopet/sins.git
# also needed: jo_msgs (ObstacleArray, in https://github.com/ducciopet/jo_sim) and realsense2_camera_msgs
rosdep install --from-paths . --ignore-src -y
pip install ultralytics lap          # YOLO segmentation + ByteTrack
cd ~/ros2_ws && colcon build --packages-select sins --symlink-install
```

The YOLO weights used in the paper (`yolo26s-seg.pt`) are in `weights/`.

## Run

```bash
ros2 launch sins run_detector.launch.py env:=<profile> camera_names:=<cam1,cam2> rviz:=true
```

- `env` selects a folder in [`cfg/`](cfg/README.md).
- `camera_names` lists the cameras to use (empty = the profile's list).
- For recorded bags, add `use_sim_time:=true`. Add `enable_calibration:=false` when the bag carries its own calibrated extrinsics.

Example, CODa, as in the paper:

```bash
ros2 launch sins run_detector.launch.py env:=paper_coda camera_names:=front_camera,stereo_camera \
    raw_depth_transport:=raw enable_calibration:=false
```

For a new robot, start from `env:=indoor` or `env:=outdoor` and set the sensor topics, frames and depth ranges.

## Reproducing the paper

- **Code.** Tag [`paper-v2`](https://github.com/ducciopet/sins/tree/paper-v2) (`220a266`). `main` has the same code plus this documentation.
- **Profiles.** `cfg/paper_<dataset>`: byte-identical to the frozen ones, except `paper_forelab` (one parameter changed after the freeze); md5s and the change are in [`cfg/README.md`](cfg/README.md).
- **YOLO.** `weights/yolo26s-seg.pt`, with ByteTrack.
- **Evaluation.** Dataset converters, run scripts and metrics are in [`eval/`](eval/README.md).

## Licence

The code is released under the [MIT licence](LICENSE). The YOLO weights in `weights/` are AGPL-3.0 (Ultralytics) and `include/sins/gseg3d/` is BSD 3-Clause; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

The paper is under review; the BibTeX entry will be added here.
