# Third-party components

The MIT licence in [`LICENSE`](LICENSE) covers the code of this repository, except:

| component | path | licence |
|---|---|---|
| ground_segmentation (DFKI) | `include/sins/gseg3d/` | BSD 3-Clause, see `include/sins/gseg3d/LICENSE-ground_segmentation.txt` |
| YOLO weights (Ultralytics) | `weights/*.pt` | AGPL-3.0, <https://ultralytics.com/license> |

Some parts are ported from `jo_detector`, which derives from [LV-DOT](https://github.com/Zhefan-Xu/LV-DOT) (`onboard_detector`, MIT, Copyright (c) 2025 Zhefan Xu); its notice is kept in `LICENSE`.

The YOLO nodes import the `ultralytics` package (AGPL-3.0), which is installed separately. The datasets (CODa, JRDB, DOALS) and the compared methods are not distributed here and keep their own licences.
