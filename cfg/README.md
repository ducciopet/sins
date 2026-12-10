# Configuration profiles

`ros2 launch sins run_detector.launch.py env:=<profile>` loads every node's parameters from `cfg/<profile>/<node>.yaml`.

| profile | dataset / use | sensors | internal name (paper-v2 freeze) | md5 of the folder |
|---|---|---|---|---|
| `paper_coda` | CODa (all sequences in the paper) | 128-beam LiDAR + RGB-D camera (ZED) + stereo pair (depth computed online) | `coda_vjsye2i2pcar1lccbma_v2` | `5738f9809ccd30145beb72e965e56e7a` |
| `paper_lab` | indoor laboratory sequences (Qualisys ground truth) | LiDAR + two RGB-D cameras (front, back) | `lab_ucar1lccbma_v2` | `287a207734a2d5cd631a20ad8b6f28f5` |
| `paper_jrdb` | JRDB | LiDAR + five cameras of the panoramic rig | `jrdb_v2` | `930a12a000674f8eef01a91781d8a0f0` |
| `paper_doals` | DOALS | LiDAR only | `doals_v2` | `cdb8f1d2570e6280c5fd5f493dc9e829` |
| `paper_kitti` | KITTI tracking | LiDAR + left colour camera (depth projected from the LiDAR) | `kitti_tracking_v2` | `64a6c8caa05dd220358b5b8b283bd503` |
| `indoor`, `outdoor` | starting points for a new robot | — | — | — |

- The `paper_*` folders are byte-identical copies of the profiles frozen with code tag `paper-v2`. The md5 is computed over the sorted relative file paths plus the file contents. Each folder's `GENERATED.md` records how it was generated.
- Each profile only sets parameters. The code is the same for every dataset: only the sensor set and the scale parameters differ.
- The development profiles used while tuning are in the git history (tags `paper-v1` and `paper-v2`).
