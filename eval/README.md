# Evaluation scripts

These scripts convert the datasets, run SINS on them and compute the metrics of the paper. The metric scripts read ROS 2 bags with `rosbags` and need no ROS installation; the run scripts need ROS 2 Jazzy with SINS built.

```bash
pip install numpy pandas scipy scikit-learn rosbags pyyaml pillow   # metrics and converters
pip install python-lzf kiss-icp                                     # JRDB converter only
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q eval/harness/tests   # from the repository root
```

## Contents

| path | what it does |
|---|---|
| `coda_eval.py` | MOTA, IDF1, HOTA, recall, precision, identity switches and D/PD state metrics on CODa, JRDB and the laboratory recordings, for SINS and the compared methods |
| `doals_eval.py` | point IoU on DOALS |
| `analysis/velocity_eval.py` | velocity error against the ground-truth velocity |
| `scripts/analysis/persistence.py` | persistence outside the camera field of view, identity across exits and stops |
| `scripts/analysis/exit_loss_causes.py` | why a track is lost after it leaves the field of view |
| `scripts/analysis/make_final_tables.py` | pooled tables over windows and repetitions, with the paired sign and permutation tests |
| `scripts/analysis/bootstrap_claims.py` | the same tests for one pair of methods |
| `map_eval.py`, `scripts/forelab/map/offline_rejection.py` | person points and static points left in the map (laboratory) |
| `harness/` | metrics, track format, bag readers, motion-capture ground truth, tests |
| `adapters/` | input adapters (stereo depth, projected LiDAR depth, missing camera streams) and output adapters (box markers, dynamic points) |
| `datasets/` | converters to ROS 2 bags and ground truth: CODa, DOALS, JRDB, laboratory |
| `scripts/run_{coda,doals,jrdb}.sh` | run SINS on the converted sequences |
| `jo_msgs/msg/` | message definitions needed to read the output bags |

## 1. Convert

```bash
# CODa: sensor bag, odometry bag, ground truth; then the stereo pair
python3 eval/datasets/coda_to_bag.py <CODa> 18 1450 1749 bags/coda/coda18_w1 --no-camera \
    --classes Pedestrian Bike Scooter Skateboard "Service Vehicle" Horse Car Motorcycle "Golf Cart" "Pickup Truck" \
              "Delivery Truck" "Utility Vehicle" Bus Cart Wheelchair
python3 eval/datasets/coda_stereo_bag.py <CODa> bags/coda/coda18_w1_gt.json bags/coda/coda18_w1_stereo
# DOALS
python3 eval/datasets/doals/doals_to_bag.py <DOALS> station/sequence_1 bags/doals/station_1
# JRDB, then its movable objects that are not people (ignored regions)
python3 eval/datasets/jrdb/jrdb_to_bag.py <JRDB>/train_dataset_with_activity clark-center-2019-02-28_0 bags/jrdb/clark0
python3 eval/datasets/jrdb/jrdb_pano_ignore.py <JRDB>/train_dataset_with_activity clark-center-2019-02-28_0 clark0
```

CODa windows (first and last frame; the first 200 frames are a lead-in). `--no-camera` is for the sequences without ZED images (2, 3, 18).

| sequence | windows |
|---|---|
| 2 | w1 2200-2599, w2 4840-5339, w3 5275-5659, w4 6650-7149 |
| 3 | w1 1600-2099, w2 11750-12149 |
| 18 | w1 1450-1749, w2 1830-2129, w3 6300-6699 |
| 11 | w1 1520-2219, w2 4950-5249, w3 5400-5799 |
| 12 | w1 2430-2929, w2 10200-10599, w3 11280-11749 |

JRDB sequences: forbes-cafe-2019-01-22_0 (`forbes`), huang-basement-2019-01-25_0 (`huangb`), packard-poster-session-2019-03-20_2 (`packard2`), tressider-2019-04-26_2 (`tressider2`), clark-center-2019-02-28_0 and _1 (`clark0`, `clark1`).

## 2. Run SINS

`BAGS` is the folder that holds `coda/`, `doals/` and `jrdb/`; `SINS_WS` is the colcon install folder. Run these in a container: at the end of each sequence `cleanup.sh` stops every ROS process it finds.

```bash
export BAGS=$PWD/bags SINS_WS=~/ros2_ws/install
TAG=S2 STEREO=1 bash eval/scripts/run_coda.sh 18_w1     # profile paper_coda  -> bags/coda/runs/S2_v2_coda18_w1
TAG=S2 bash eval/scripts/run_doals.sh station_1          # profile paper_doals
TAG=S2 bash eval/scripts/run_jrdb.sh clark0              # profile paper_jrdb
```

## 3. Score

Options used in the paper. **`--ignore-order joint` is not the default** and is needed to obtain the numbers of the paper.

```bash
W=bags/coda/coda18_w1; R=bags/coda/runs/S2_v2_coda18_w1
# tracking metrics (add --frames testing --coda-root <CODa> for the testing frames only)
python3 eval/coda_eval.py --run $R --gt ${W}_gt.csv --odom ${W}_odom --ignore-undefined --ignore-order joint --out S2_18_w1.json
# state metrics; compared trackers without a state also need --baseline-state debounced
python3 eval/coda_eval.py --run $R --gt ${W}_gt.csv --odom ${W}_odom --ignore-undefined --ignore-order joint --state-buffer 0.5 --out state.json
# JRDB:        add --range 15 --extra-ignore bags/jrdb/clark0_pano.csv
# laboratory:  add --min-pts -1 --points-min-cluster 5
# compared methods: add --method dynablox|lvdot|mdetector (their bag) or simpletrack|eagermot|deepfusionmot (CSV)

python3 eval/doals_eval.py --run bags/doals/runs/S2_v2_doals_station_1 --bag bags/doals/station_1 \
    --odom bags/doals/station_1_odom --gt bags/doals/station_1_doals_gt.json --out doals.json
python3 eval/analysis/velocity_eval.py --gt-csv ${W}_gt.csv --odom ${W}_odom --run $R --ignore-order joint --out velocity.json
python3 eval/scripts/analysis/persistence.py --run $R --gt ${W}_gt.csv --odom ${W}_odom --out persistence.json
```

## 4. Tables

`make_final_tables.py --spec spec.json --out tables.html` pools the JSON files `<TAG>_<window>.json` of one folder; the format of `spec.json` is in its docstring.

## Not included

- The laboratory recordings (available on request) and the outputs of the compared methods. The laboratory scripts expect the recordings under `bags/forelab_loq/`.
- The code of the compared methods, which is available from their authors.

`eval_tracking.py`, `extract_obstacles.py`, `GT_SCHEMA.md` and the `synthetic_*.json` files are an earlier tool for hand-labelled bags; the paper does not use them.
