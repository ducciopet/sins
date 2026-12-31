/*
    FILE: preprocessing_node.cpp
    ---------------------------------
    Phase 1 of the jo_detector rewrite (see ../README.md).

    Sequential (no threading — see the discussion in the chat this came out
    of: at VLP-16 scan sizes the single-threaded cost is small enough that
    thread spawn/join overhead isn't obviously worth it; revisit with
    ros2 topic bw/hz + std::chrono numbers before parallelizing).

    Wall/floor DETECTION does not happen in this file anymore — it moved to
    its own standalone, asynchronous node (static_structures_node.cpp), exactly
    mirroring jo_detector's own architecture (dynamicDetector doesn't
    run wall RANSAC either — it consumes static_structures_node's output over
    ROS topics). This file's LiDAR pipeline is now:
      1. sensor-frame validity + range crop + distance-weighted subsample
         -> local_pts (the general-purpose cloud's own thinning, unrelated
         to detection).
      2. Separately, straight off the raw scan (no crop of any kind, not
         even step 1's range box): voxel-downsample and publish on
         pub_lidar_voxelized_ (lidar_frame_, i.e. sensor frame) — this is
         the ONLY point static_structures_node's own LiDAR subscription reads
         from; it does its own range crop on these already-downsampled
         centroids (cheap) rather than each node repeating the full
         acquire+voxelize step independently. See that file's own header
         comment for the full reasoning and why this specific split
         ("voxelize once here, crop separately per consumer") is what
         actually fixes the wall-thickness bug this design replaced.
      3. local_pts -> global frame + floor/roof crop, using
         heightAboveGround() (bounded to [wall_removal_margin_,
         ground_roof_offset_]) — the MINIMUM signed distance across every
         camera's own, possibly-tilted ax+by+cz+d=0 plane, not a single
         shared plane and not a flat Z-band: per explicit request, floor
         detection is one plane PER CAMERA (see static_structures_node.cpp's own
         header), and the ground is the UNION of the space below each one.
         None of these planes are fit here either — they arrive
         asynchronously via onWallMarkers(), parsed back out of
         static_structures_node's own MarkerArray publish (one "floor" marker
         per camera, see that method). Until the first message arrives,
         this stays at its single flat ground_height_ bootstrap.
      4. voxel downsample (3)'s output — the published general-purpose
         cloud's basis.
      5. strip any point within wall_removal_margin_ of a wall_planes_global_
         entry (also parsed from onWallMarkers(), the TRACKED set
         static_structures_node's own WallBBoxRegistry maintains — not
         necessarily this exact scan's fresh detections, since that
         update is async and on its own cadence), then publish. Combined
         with step 3's slope-aware crop, this is "remove points inside the
         floor and walls" for LiDAR.

    The global-frame transform itself is also cheap by construction: the
    rigid base_frame->lidar_frame offset never changes, so it's looked up
    over TF once (ensureStaticTf()) and cached; every callback then only
    composes it with the pose already carried in the synced odometry
    message (T_global_base * T_base_lidar) — one 4x4 matrix multiply per
    callback, not a TF buffer lookup/interpolation per callback. This
    mirrors dynamicDetector::ensureStaticTfs()/getLidarPose() in
    jo_detector, which does the same thing for the same reason.

    Depth side: an arbitrary number of cameras (camera_names param — this
    robot has two, front_camera and back_camera, but nothing here assumes a
    fixed count), each an independent CameraStream with its own three
    streams, each on its own camera_info (own intrinsics, never mixed up
    within a camera, and never shared across cameras):
      - aligned_depth_topic (+ aligned_depth_camera_info_topic, which per
        jo_navigation/config/visual_odom.yaml is the COLOR camera's own
        camera_info — aligned depth lives in the color image's pixel grid,
        so it shares the color intrinsics, not the depth sensor's own) is
        deprojected straight into a point cloud: the RealSense driver has
        already done the depth<->color registration for us, so this is the
        "solve the projection problem by not doing it ourselves" path.
        See processAlignedDepth().

        OR, if <name>.aligned_depth_cloud_topic is set (empty/unset by
        default — see setupCamera()), that whole deprojection is skipped
        entirely: some drivers (e.g. RealSense's own "pointcloud" filter,
        <name>/camera/depth/color/points in bags/*_validation_lab) already
        publish a deprojected PointCloud2 themselves, and there's no reason
        to decode an image and reconstruct one ourselves when the input is
        already a point cloud — see onNativeDepthCloud(). The one real
        difference: that native cloud arrives in THIS camera's own
        depth_optical_frame (its own intrinsics), not color_optical_frame
        like the aligned-depth path above — finishDepthCloud() accounts for
        that when composing the calibrated global-frame transform (see its
        own comment on is_native_depth_frame and cam.T_color_depth).

        Either way, the result is published as-is (pub_depth_cloud,
        "original") and, separately, voxel-downsampled with floor/wall
        points stripped (pub_depth_processed, mirroring the LiDAR path) —
        see finishDepthCloud(), shared by both paths. pub_depth_cloud and
        pub_depth_voxelized stay in whichever frame the source actually
        reported (color-optical for the deprojected path, depth-optical for
        the native one) — the floor/wall crop only needs a global-frame
        *copy* of each point to decide what to keep, so there's no reason to
        transform the whole cloud just for those two. pub_depth_processed,
        the one meant to feed the (not yet built) detection phase, is
        different: it's published in global_frame_ (every point actually
        transformed, not just a copy used for the crop test), matching
        pub_lidar_processed_'s own convention — a detector consuming both
        this and the LiDAR cloud needs them in the same frame without
        re-deriving each camera's calibration itself. That global-frame
        transform prefers going through THIS camera's own calibration_icp_node output
        (lidar_frame_ -> <name>_refined, one instance per camera_names_
        entry — see run_detector.launch.py and ensureCameraCalibrationTf()):
        T_global_base_latest_ * T_base_lidar_ * cam.T_lidar_camera. That's
        the actual lidar<->depth alignment this pipeline calibrates, so
        it's what should place each camera's depth points in the same
        global frame the LiDAR cloud and wall/floor planes already live in
        — using the robot's own raw URDF/bag TF chain instead (the
        original design) skips that calibration entirely, which is wrong
        whenever the two disagree. cam.T_base_depth (cached once per
        camera, rigid mount — ensureBaseDepthTf()) is kept only as the
        fallback used before that camera's calibration TF is available.
        T_global_base_latest_ itself is the LiDAR path's most recently
        synced odom pose (see that member's comment for why not a TF
        lookup to global_frame_, which was tried first and needs
        something, e.g. ekf_node, reliably broadcasting
        global_frame_->base_frame_ over TF specifically — empirically NOT
        reliably available even when /odometry/filtered itself is
        publishing fine).
      - depth_topic (the sensor's own, unaligned depth) is only subscribed
        and decoded, not deprojected here — it's for the future UV-map
        detection stage (phase 2), which works on the depth image directly.
      - <name>.ground_mask_topic (empty/unset by default, same convention as
        aligned_depth_cloud_topic): when set, subscribes to a mono8 0/255
        image (yolo_semantic_seg_detector.py's segmentation_mask, run over
        this SAME camera's color image) and publishes semantic_ground_points:
        the depth points that mask marks 255, transformed into global_frame_
        via the exact same computeGlobalDepthTransform() this camera's
        depth_processed output already uses. Two ways to get the labels,
        one per depth path:
          * aligned-depth IMAGE (processAlignedDepth): aligned depth lives
            in the color pixel grid, so the mask is indexed pixel by pixel.
          * native point cloud (onNativeDepthCloud): unorganized, no pixel
            grid — so each point is PROJECTED onto the color image instead:
            depth frame -> color frame through T_color_depth (the color
            camera sits ~5.9 cm off the depth one, so ignoring it would
            shift every pixel), then the color camera's pinhole intrinsics
            (camera_info), then the mask is read at that pixel.
        Best-effort pairing, not hard-synced: a depth frame is masked
        against whatever segmentation_mask arrived most recently (the mask
        arrives on its own async Python-node cadence and can drop frames
        under load — see that node's own header). Fine for a
        debug/visualization output.
      - depth_to_color_extrinsics_topic is the RealSense driver's own
        factory-calibrated depth<->color extrinsic (distinct from our own
        lidar<->camera ICP calibration). Rather than keep it as a private
        cached matrix only this node knows about, it's rebroadcast once as
        a static TF (depth_optical_frame -> color_optical_frame) so any
        node can relate the two frames the normal way, the same as the
        driver's own TF usually already does — this is the explicit,
        defensive version of that in case it isn't published for a given
        setup. See the file-level NOTE below on the one part of this that's
        unverified against the real message definition.

    Each camera's aligned-depth cloud, before its own floor/wall crop, is
    ALSO voxel-downsampled and republished as-is on pub_depth_voxelized
    (see processAlignedDepth) — the depth-side equivalent of
    pub_lidar_voxelized_ above, zero extra compute since that voxel grid
    is already computed for this camera's own crop anyway. This is what
    lets static_structures_node also detect off every camera's depth cloud
    (more viewpoints = more evidence — a rear camera seeing a wall the
    LiDAR's own crop/subsample missed), not just LiDAR, unlike
    jo_detector/wall_detector_node's own precedent (depth contributed
    only a simple bottom-rows ground estimate there, never full wall
    RANSAC).
*/
#include <chrono>
#include <cstring>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/time_reference.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_msgs/msg/float64.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <fstream>
#include <array>
#include <map>
#include <set>
#include <pcl/kdtree/kdtree_flann.h>
#include <utility>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <image_transport/image_transport.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/voxel_grid.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2/exceptions.h>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

// NOTE (build risk, flagged explicitly): this is the one part of this file
// not cross-checked against real code in this repo (unlike everything
// else here, which mirrors an existing, working pattern). The exact
// package/message name for the RealSense depth<->color extrinsics topic,
// and whether its rotation matrix is row-major or column-major (the
// librealsense SDK's own rs2_extrinsics struct is column-major, which is
// what onDepthToColorExtrinsics() below assumes) needs verifying against
// what's actually installed. If the build fails on this include or a
// camera's rebroadcast TF looks wrong (mirrored/transposed), this is the
// first place to check.
#include <realsense2_camera_msgs/msg/extrinsics.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <functional>
#include <deque>
#include <vector>
#include <memory>
#include "sins/ground_grid.hpp"
#include "sins/scan_time.hpp"
#include "sins/time_offset.hpp"
#include "sins/stamp_history.hpp"
#include <map>
#include "sins/range_image.hpp"

class PreprocessingNode : public rclcpp::Node {
public:
    ~PreprocessingNode() override {   // final counters (a window may have fewer fallbacks than the periodic log step)
        if (yolo_leaf_fallback_connected_)
            std::fprintf(stderr, "[preprocessing_node] yolo_leaf_fallback_connected final: %zu box fallbacks, %zu with a leaf, %.3f ms per fallback\n",
                         leaf_fb_n_, leaf_fb_found_, leaf_fb_n_ ? leaf_fb_ms_ / static_cast<double>(leaf_fb_n_) : 0.0);
        if (yolo_leaf_connected_)
            std::fprintf(stderr, "[preprocessing_node] yolo_leaf_connected final: %zu leaves, points kept %.1f%%, %.3f ms per leaf\n",
                         leaf_conn_n_, 100.0 * static_cast<double>(leaf_conn_pts_kept_) / static_cast<double>(std::max<size_t>(1, leaf_conn_pts_in_)),
                         leaf_conn_n_ ? leaf_conn_ms_ / static_cast<double>(leaf_conn_n_) : 0.0);
    }
    PreprocessingNode() : Node("preprocessing_node"), rng_(std::random_device{}()) {
        // random_seed >= 0: fixed seed for the random sampling (RANSAC, subsampling), so that two replays of the same bag
        // draw the same samples (19/11: identical laptop runs differed by up to 18 MOTA points); < 0 = seeded from the
        // OS at every start (the behaviour so far)
        if (const int seed = static_cast<int>(this->declare_parameter("random_seed", -1)); seed >= 0) rng_.seed(static_cast<unsigned>(seed));
        lidar_topic_ = this->declare_parameter("lidar_topic", std::string("/velodyne_points"));
        odom_topic_ = this->declare_parameter("odom_topic", std::string("/odometry/filtered"));

        lidar_frame_ = this->declare_parameter("lidar_frame", std::string("velodyne"));
        base_frame_ = this->declare_parameter("base_frame", std::string("base_link"));
        global_frame_ = this->declare_parameter("global_frame", std::string("odom"));
        // No calibration gate on the LiDAR path anymore — matches
        // jo_detector/dynamicDetector, which never gated its own
        // lidarOdomCB on calibration either (only static_structures_node's own
        // per-camera detection needs each camera's calibration TF — see
        // ensureCameraCalibrationTf below, still used for the depth crop's
        // own global-frame placement, a separate concern).

        // false = every camera's depth crop skips ensureCameraCalibrationTf
        // entirely and always uses ensureBaseDepthTf's raw URDF/bag TF
        // chain instead — for when that chain already places the depth
        // cloud close enough to the LiDAR one that running ICP calibration
        // isn't worth it. See finishDepthCloud()'s own use of this.
        // Forwarded from run_detector.launch.py's enable_calibration arg —
        // same single source of truth static_structures_node.cpp's own
        // calibration_enabled_ uses, and whether calibration_icp_node even
        // gets launched in the first place.
        calibration_enabled_ = this->declare_parameter("calibration_enabled", true);

        depth_scale_ = this->declare_parameter("depth_scale_factor", 1000.0);
        depth_min_ = this->declare_parameter("depth_min_value", 0.5);
        depth_max_ = this->declare_parameter("depth_max_value", 5.0);
        depth_skip_ = this->declare_parameter("depth_skip_pixel", 2);

        lidar_range_x_ = this->declare_parameter("lidar_range_x", 15.0);
        lidar_range_y_ = this->declare_parameter("lidar_range_y", 15.0);
        // LiDAR general-purpose cloud thinning: deterministic voxel-centroid, in two range bands instead
        // of a random subsample. The LiDAR is far denser near the robot than far away, so the near band
        // gets the coarser leaf (density evened out, noise averaged) and the far band a finer one (its
        // points are already sparser than the leaf, so they pass through almost untouched).
        // Wall-detection input (lidar/voxelized_sensor, read by static_structures_node): the raw scan with
        // (1) floor/ceiling points removed — a band of heights above the local ground, with wall_input_height_margin_
        //     cut at both ends (0 = no height crop) — so the ground rings stop eating RANSAC's plane budget, and
        // (2) a RANGE-DEPENDENT voxel: point density falls with the square of the distance, so with one uniform leaf
        //     a far wall holds ~1% of the points and is outvoted by near ones. wall_input_voxel_sizes[i] applies up to
        //     wall_input_band_edges[i] (one more size than edges): coarse near, fine far, evening out the density
        //     per unit of wall surface. Empty sizes = the plain voxel_resolution voxel.
        wall_input_height_margin_ = this->declare_parameter("wall_input_height_margin", 0.0);
        wall_input_voxel_sizes_ = this->declare_parameter("wall_input_voxel_sizes", std::vector<double>{});
        wall_input_band_edges_ = this->declare_parameter("wall_input_band_edges", std::vector<double>{});
        lidar_voxel_near_ = this->declare_parameter("lidar_voxel_near", 0.08);
        lidar_voxel_far_ = this->declare_parameter("lidar_voxel_far", 0.04);
        lidar_voxel_split_range_ = this->declare_parameter("lidar_voxel_split_range", 6.0);

        ground_height_ = this->declare_parameter("ground_height", -0.3);
        ground_roof_offset_ = this->declare_parameter("ground_roof_offset", 5.0);

        voxel_resolution_ = this->declare_parameter("voxel_resolution", 0.15);

        // pub_lidar_processed_'s OWN voxel step (Pass 4), decoupled from
        // voxel_resolution_ above (which stays static_structures_node's shared
        // stage — Pass 2/pub_lidar_voxelized_ — untouched; calibration_icp_node
        // has its own separate pipeline entirely and never reads from here).
        // Mirrors jo_detector's dynamicDetector::lidarPoseCB/
        // lidarOdomCB: voxel-downsample only kicks in if the point count still
        // exceeds lidar_processed_downsample_threshold_ after Pass 1-3, starting
        // at lidar_processed_voxel_size_ and growing the leaf by 10% at a time
        // (re-filtering the previous iteration's output, not the original cloud)
        // until back under threshold. dynamicDetector's own loop actually
        // multiplies the leaf by 1.1 BEFORE the first filter() call (so its real
        // first attempt is 0.11 m, not the 0.1 m it's configured with) — that
        // looks like an off-by-one rather than intent, so it's not reproduced
        // here: the first attempt below is at the configured size itself.
        lidar_processed_voxel_size_ = this->declare_parameter("lidar_processed_voxel_size", 0.1);
        lidar_processed_voxel_max_range_ = this->declare_parameter("lidar_processed_voxel_max_range", 0.0);
        lidar_processed_downsample_threshold_ = this->declare_parameter("downsample_threshold", 7000);
        // (1/12/2026, KITTI real-time probe) default false = unchanged (+10% per pass). true: after a pass that is still
        // over budget, the next leaf is scaled by sqrt(points / budget) (a surface sampled on a grid keeps ~1/leaf^2 points),
        // at least +10%, so the budget is met in 1-2 passes instead of up to ~7 (each pass re-filters the whole cloud).
        downsample_leaf_jump_ = this->declare_parameter("downsample_leaf_jump", false);
        // (1/12/2026, KITTI real-time) default false = no extra log. true: per-pass wall time of the LiDAR callback and
        // the share of scans over the point budget (and voxel passes), median of every 50 scans. Log only.
        preproc_pass_timing_ = this->declare_parameter("preproc_pass_timing", false);

        // pub_depth_processed_'s OWN density filter (finishDepthCloud, used
        // for depth_final only), decoupled from voxel_resolution_ above the
        // same way — pub_depth_voxelized (static_structures_node's shared depth
        // input) keeps using voxel_resolution_ untouched. Inspired by
        // dynamicDetector::voxelFilter's density gate (a voxel with fewer
        // than depth_processed_voxel_occupied_thresh_ points is dropped
        // entirely, unlike plain pcl::VoxelGrid which emits a centroid for
        // ANY occupied voxel, even a single-point one) but not a literal
        // port of it: jo_detector's own version keeps one raw,
        // scan-order-arbitrary point per voxel once the count hits the
        // threshold; this one accumulates every point a qualifying voxel
        // gets and emits their centroid instead — see occupancyVoxelFilter()'s
        // own comment. Declared as a double, not an int, because the yaml
        // value is written as N.0 — jo_detector's own equivalent
        // (voxel_occupied_thresh) hit a rclcpp parameter-type mismatch when
        // that mismatch runs the other way (yaml float vs. declared int).
        // Runs on finishDepthCloud's `cloud` argument directly (full
        // resolution, sensor frame) — by the time that function runs, both
        // processAlignedDepth (2D image -> deprojected points) and
        // onNativeDepthCloud (already a PointCloud2) have already converged
        // to the same pcl::PointCloud<PointXYZ> representation, so one
        // filter (occupancyVoxelFilter()) covers both sources.
        // The occupancy gate is range-dependent: the native cloud is decimated by the driver, so its
        // spacing grows with distance (~1 cm at 1 m, ~6 cm at 4 m) and one fixed voxel is either too
        // coarse near or too empty far. depth_processed_voxel_size/_occupied_thresh below are the NEAR
        // band (camera-frame range < depth_processed_split_range); *_far are the band beyond it — a
        // larger voxel so distant voxels can still gather enough points, and usually a lower threshold.
        depth_processed_voxel_size_far_ = this->declare_parameter("depth_processed_voxel_size_far", 0.1);
        depth_processed_voxel_occupied_thresh_far_ = this->declare_parameter("depth_processed_voxel_occupied_thresh_far", 2.0);
        depth_processed_split_range_ = this->declare_parameter("depth_processed_split_range", 2.0);
        // true: native depth clouds are processed only for the frame closest in time to each LiDAR scan
        // (scan_trigger), not for every camera frame — the detection tick is the scan, so the other
        // ~2 of every 3 frames would be processed and never used.
        depth_process_on_scan_trigger_ = this->declare_parameter("depth_process_on_scan_trigger", false);
        // at most this many points read from a native depth cloud (every k-th point); 0 = all
        depth_input_max_points_ = this->declare_parameter("depth_input_max_points", 0);
        // "box" (default): crop each detection's (inflated) 2D box out of the depth cloud, then isolate the
        // detected object's own depth cluster within that crop (mode + valley-bounded window — see
        // depthModeValleyWindow()). Works with ANY plain object-detection model (the existing COCO detection
        // leg already running). "mask": skip the box/inflate heuristics and use a YOLO INSTANCE-segmentation
        // model's own per-pixel masks for pixel-EXACT object membership in IMAGE space instead — still goes
        // through the SAME depth mode/valley window as "box" though (empirically confirmed necessary: a
        // silhouette edge can have a background point reproject into the mask's own 2D footprint purely from
        // depth<->color sensor parallax, despite genuinely being behind the object — pixel-exact membership in
        // image space does not imply depth consistency; see depthModeValleyWindow()'s own comment), at the
        // cost of needing yolo_seg_track_node running (its own GPU budget) and narrower class coverage
        // (whatever target_classes that node's own config lists, e.g. just "person" by default) instead of the
        // full COCO set the box method gets from the existing detection leg. Chosen per the run_detector
        // launch's own yolo_leaf_method arg, which — when "mask" — points yolo_mask_topic at that node's
        // detected_masks_topic_template and REPOINTS yolo_detections_topic at its own detections (same message
        // shape either detector publishes, see yolo_mask_topic's own comment) instead of the box detector's.
        yolo_leaf_method_ = this->declare_parameter("yolo_leaf_method", std::string("box"));
        yolo_leaf_box_inflate_ = this->declare_parameter("yolo_leaf_box_inflate", 0.10);
        yolo_leaf_min_points_ = this->declare_parameter("yolo_leaf_min_points", 10);
        yolo_leaf_depth_tolerance_ = this->declare_parameter("yolo_leaf_depth_tolerance", 0.7);
        yolo_leaf_max_age_ = this->declare_parameter("yolo_leaf_max_age", 0.3);
        // Depth-histogram bin width for the MODE-based foreground extraction (see publishSemanticLeaves's own
        // comment on why mode, not nearest-depth) — fine enough to separate the detected object from a nearer
        // occluder a typical room's worth of distance away, coarse enough to be robust to per-point depth noise.
        yolo_leaf_depth_bin_ = this->declare_parameter("yolo_leaf_depth_bin", 0.3);
        // Valley-stop fraction for the depth window around that mode (see publishSemanticLeaves's own comment):
        // expansion away from the peak bin stops at the first bin whose point count drops below this fraction
        // of the peak's own count — the "gap" that marks where the detected object's own surface ends and
        // whatever's adjacent to it in depth begins.
        yolo_leaf_valley_fraction_ = this->declare_parameter("yolo_leaf_valley_fraction", 0.15);
        // LiDAR points as semantic-leaf candidates where the depth camera cannot see: the latest scan (floor/roof
        // cropped, global frame) is brought into the depth frame and its points FARTHER than depth_max_value along
        // the optical axis join the depth points of each detection's box, then go through the same mode/valley
        // window. A YOLO detection beyond the depth range (stereo/ToF depth degrades quadratically with range, a
        // long-range LiDAR does not) still yields a leaf, so the object it labels is classified; within the depth
        // range nothing changes. false = depth-only leaves (indoor profile: RealSense range covers the room).
        yolo_leaf_lidar_beyond_depth_ = this->declare_parameter("yolo_leaf_lidar_beyond_depth", false);
        // SCAN LEAF (yolo_scan_leaf, default false = paper-v2): the leaves are built at SCAN time from the scan's own
        // LiDAR points (all ranges, floor/roof/wall cropped, global frame) projected into the instance mask of the
        // image NEAREST the scan (camera pose at the image stamp, so the robot's own motion between the two is
        // removed), and published with the SCAN stamp. The detector can then fuse the leaf with its own scan instead
        // of one ~100 ms older (the depth-triggered leaf). Depth-frame leaves are no longer published. A scan waits at
        // most yolo_scan_leaf_wait [s] (wall clock) for that image's detections+mask; an image farther than
        // yolo_scan_leaf_tol [s] from the scan is not used (empty leaves, the consumers still see the camera alive).
        yolo_scan_leaf_ = this->declare_parameter("yolo_scan_leaf", false);
        yolo_scan_leaf_wait_ = this->declare_parameter("yolo_scan_leaf_wait", 0.05);
        yolo_scan_leaf_tol_ = this->declare_parameter("yolo_scan_leaf_tol", 0.06);
        // a detection whose 2D box comes within this many pixels of the image border is cut by the field of view:
        // counted (diagnostic) and its leaf flagged in the "edge" field (1 = truncated), so a consumer can take its
        // class without trusting its extent
        yolo_scan_leaf_edge_px_ = this->declare_parameter("yolo_scan_leaf_edge_px", 4);
        // [s] when the LiDAR sweeps the cameras' view relative to its scan stamp (a spinning LiDAR stamps the whole
        // sweep with one instant; the points in front of the camera are taken up to one period off it). The image is
        // chosen nearest scan stamp + this offset, and the object motion below is compensated over the remaining gap.
        // A physical sensor-timing constant: measure it (eval/scripts/analysis/scan_leaf_offset.py), do not tune it.
        yolo_scan_leaf_time_offset_ = this->declare_parameter("yolo_scan_leaf_time_offset", 0.0);
        // true: an object that moves between the image and the LiDAR instant is matched where it WAS at the image
        // instant: its points p are looked up at p + v (t_image - t_lidar), v = horizontal velocity of the same YOLO
        // track id (ByteTrack) from its scan leaves' centroids in the two previous scans (global frame, so the robot's
        // own motion is already out). Used only when two consecutive estimates agree within 1 m/s, neither leaf was
        // at the image border (a view cut by the border slides its centroid), and the speed is in [0.3, 25] m/s.
        yolo_scan_leaf_motion_comp_ = this->declare_parameter("yolo_scan_leaf_motion_comp", true);
        // true: each camera's image_time_offset is MEASURED online instead of trusted. A stamp can be wrong (a dataset
        // conversion, a driver stamping at readout instead of exposure, a camera restarted with another delay); no
        // stamp arithmetic can see that, the data can. For an older scan (images on both sides of it have arrived),
        // every candidate c in -1..+1 s (0.05 steps) projects the scan with the camera pose at the image stamp + c
        // into the image whose stamp + c is nearest the scan; per YOLO mask, the LiDAR part that falls most in it is
        // taken whole and the distance between its image centroid and the mask's pixel centroid is measured, in mask
        // widths. Centroids are scale-free (a nearer or farther view, a depth-scale error, a mask fatter or thinner
        // than the body: all grow around the same centre), so only a time shift moves them apart. Candidates are
        // compared on the same scan (paired), differences decay 0.98 per scan; once every candidate has 10
        // evaluations the best is used if it beats the current one by more than 1% of a mask width and 3 standard errors (after 50 evaluations per candidate), and lies at least
        // 4% of a mask width below the mean of all candidates (a clear minimum, not noise on a flat curve).
        yolo_scan_leaf_offset_auto_ = this->declare_parameter("yolo_scan_leaf_offset_auto", false);
        // lidar_point_time (default false = off): the scan is not taken as one instant. Every point is brought from the pose the robot had when
        // it was taken (its own "time" field, see sins/scan_time.hpp) to the pose of the stamp, before anything else reads the scan, and the
        // table direction -> instant goes out on /sins/lidar/point_time for dbscan_detector_node (fusion_lidar_instant). The image of a scan
        // leaf is then chosen for the instant at which the LiDAR looks where the camera looks.
        // lidar_time_offset [s] (default 0; only with lidar_point_time): added to the instant of every point. For a sensor whose stamp is
        // wrong by a known, measured time, e.g. -0.08 for CODa's 3d_comp scans (eval/scripts/analysis/scan_skew.py), which have no time per point.
        lidar_point_time_ = this->declare_parameter("lidar_point_time", false);
        lidar_time_offset_ = this->declare_parameter("lidar_time_offset", 0.0);
        if (lidar_point_time_) pub_point_time_ = this->create_publisher<sensor_msgs::msg::LaserScan>("/sins/lidar/point_time", rclcpp::QoS(10).reliable());
        // camera_time_offset_auto (default false = off; needs yolo_scan_leaf, camera_pose_at_stamp): the time offset of every camera is measured
        // on the still scene while the robot turns (sins/time_offset.hpp) and added to its depth_time_offset and image_time_offset, once its
        // standard error is under 10 ms and it is above 20 ms and 3 standard errors. A camera without enough evidence is left as it is.
        camera_time_offset_auto_ = this->declare_parameter("camera_time_offset_auto", false);
        // Depth window of a leaf: false = the most populated depth cluster in the box (indoor: dense depth, the
        // object fills its box); true = the nearest cluster with at least yolo_leaf_min_points points (see
        // depthModeValleyWindow), for sparse LiDAR leaves of thin far objects whose box shows mostly background.
        yolo_leaf_nearest_cluster_ = this->declare_parameter("yolo_leaf_nearest_cluster", false);
        // with yolo_leaf_nearest_cluster: the chosen cluster must span at least this fraction of the box width
        yolo_leaf_min_box_coverage_ = this->declare_parameter("yolo_leaf_min_box_coverage", 0.5);
        // mask method: a detection whose mask yields no leaf falls back to its own box (box method, same detection)
        yolo_leaf_mask_box_fallback_ = this->declare_parameter("yolo_leaf_mask_box_fallback", false);
        // mask method, physical alternative to the depth window (default off): a LiDAR/depth point inside an instance mask
        // belongs to that instance unless it is cut off from it in 3D. The leaf is the largest group of mask points linked
        // by gaps <= max(yolo_leaf_connect_radius, yolo_leaf_connect_radius_per_m * median camera depth) (the beam
        // spacing grows with range); background seen past the silhouette edge (a wall, a canopy behind a car) is a
        // separate group and is dropped. No cap along the camera axis, so a car seen obliquely keeps its whole visible
        // length (the +-yolo_leaf_depth_tolerance window keeps a ~0.6 m slice of it, measured 19/11 on CODa: 5.7 m -> 1.4 m).
        yolo_leaf_connected_ = this->declare_parameter("yolo_leaf_connected", false);
        yolo_leaf_connect_radius_ = this->declare_parameter("yolo_leaf_connect_radius", 0.5);
        yolo_leaf_connect_radius_per_m_ = this->declare_parameter("yolo_leaf_connect_radius_per_m", 0.0);
        // yolo_leaf_fallback_connected (default off): the mask->box fallback (a detection whose mask yields no leaf) also uses
        // 3D connectivity instead of the depth window: the box points are split into groups linked by gaps <= the same
        // radius, and the leaf is the NEAREST group (median camera depth) with >= yolo_leaf_min_points points spanning
        // >= yolo_leaf_min_box_coverage of the box width (an occluder in front, a bollard, covers a sliver of it; the
        // wall behind is farther). No distance window anywhere on the points of a YOLO detection.
        yolo_leaf_fallback_connected_ = this->declare_parameter("yolo_leaf_fallback_connected", false);
        // Same class list the YOLO detection nodes use (cfg/coco.names by default) — loaded here only to turn a
        // detection's class STRING into a small numeric index for the semantic-leaves cloud (see
        // publishSemanticLeaves's own comment on why a number, not the string, travels on the wire).
        {
            const std::string class_names_path = ament_index_cpp::get_package_share_directory("sins") +
                "/" + this->declare_parameter("yolo_class_names_path", std::string("cfg/coco.names"));
            std::ifstream f(class_names_path);
            std::string line;
            while (std::getline(f, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                coco_class_to_idx_[line] = static_cast<int>(coco_class_names_.size());
                coco_class_names_.push_back(line);
            }
            RCLCPP_INFO(this->get_logger(), "Loaded %zu YOLO class names from %s for semantic leaves",
                        coco_class_names_.size(), class_names_path.c_str());
        }
        depth_trigger_max_wait_sec_ = this->declare_parameter("depth_trigger_max_wait_sec", 0.15);
        // depth_wait_while_arriving: a scan is given up only when the camera has been SILENT for depth_silence_sec, not when
        //   its newest frame is older than the scan by its stamp. A camera whose frames are right but delivered late (ForeLab:
        //   221 ms after their stamp, the scan 1.5 ms) is always "older" when a scan comes in: once the queue emptied, every
        //   new scan was given up on arrival and the camera stayed lost (371 s of forelab_moving). Up to 10 scans wait
        //   instead of 4, and a frame farther than depth_trigger_max_wait_sec from the scan is not paired. false = as before
        depth_wait_while_arriving_ = this->declare_parameter("depth_wait_while_arriving", false);
        depth_silence_sec_ = this->declare_parameter("depth_silence_sec", 0.5);
        // Time coherence of the camera products (all default off = previous behaviour):
        // camera_pose_at_stamp: a depth frame goes into global_frame with the robot pose AT ITS OWN STAMP (interpolated
        //   between the LiDAR-synced odometry poses, extrapolated by at most one interval), not with the latest scan's
        //   pose. Camera frames reach the node 10-150 ms after capture (150 ms on the robot's compressed topics), the
        //   latest pose belongs to another instant and the moving robot shifts every camera point.
        // yolo_leaf_sync: the semantic leaves of a depth frame are built only once the YOLO detections of the same
        //   instant are here (a detection stamped at/after the frame arrived, so none can come closer), from the
        //   detection nearest in stamp within yolo_leaf_sync_tol. Before, the leaves were built on the depth frame's
        //   arrival, when its own detections were still in YOLO: the boxes of the PREVIOUS image (100-130 ms older on
        //   CODa, 1-2 frames on the street) cut the depth of the current one — background inside, the object outside.
        camera_pose_at_stamp_ = this->declare_parameter("camera_pose_at_stamp", false);
        yolo_leaf_sync_ = this->declare_parameter("yolo_leaf_sync", false);
        yolo_leaf_sync_tol_ = this->declare_parameter("yolo_leaf_sync_tol", 0.07);
        // true: with yolo_leaf_sync and the mask method, a waiting depth frame needs the mask of ITS OWN detection (the
        // one nearest its stamp), not the mask of the newest detection. When the masks (3.7 MB each) reach the node
        // later than the next detection, the newest detection's mask is never there: no frame was ever decidable, the
        // queue stayed at its 4-frame cap and every leaf was built ~400 ms late on a detection 200 ms away (seen in
        // 13 of 108 lab runs on the lab PC, and in every run when the detections are published earlier). A mask that
        // can no longer come (a newer one is already here) does not block either. The waiting queue is capped at 2
        // frames instead of 4 (a frame normally waits ~16 ms; 2 frames = 200 ms at 10 Hz). Default false = paper-v2.
        yolo_leaf_sync_own_mask_ = this->declare_parameter("yolo_leaf_sync_own_mask", false);
        // yolo_leaf_sync_image_offset (default false; 30/12): the depth frame carries stamp + depth_time_offset, the detections and masks their own
        // stamp: with an offset (camera_time_offset_auto sets it while running) the two of ONE shot looked that much apart, and beyond half a period
        // a frame was cut with the masks of the NEXT image (CODa 18_w1: offset -65 ms, 35 ms from the wrong image, on every frame).
        // True: detections and masks are compared at stamp + image_time_offset, their real instant, as the scan leaf already does; the offset in use is
        // published on /sins/<camera>/image_time_offset [s] for the tracker (yolo2d_image_offset).
        yolo_leaf_sync_image_offset_ = this->declare_parameter("yolo_leaf_sync_image_offset", false);
        // true: the YOLO instance masks are received RELIABLY (keep last 3) instead of best effort. A mask is a 3.7 MB
        // image at up to 30 Hz: best effort drops the whole image when one fragment is lost, and under load the masks
        // stopped arriving for seconds while the detections kept coming (the leaves of those frames are then lost).
        // Default false = paper-v2.
        yolo_mask_reliable_ = this->declare_parameter("yolo_mask_reliable", false);
        // static_structures_min_age [s] (default -1 = off: the walls/floors that arrived last): a cloud is cropped with the newest walls
        // and floors taken at least this long before it. Needs marker_data_stamp in static_structures.
        static_min_age_ = this->declare_parameter("static_structures_min_age", -1.0);
        // depth_pair_by_stamp (default false = off): the camera frame of a scan is chosen from the STAMPS alone. Off: from the
        // frames that happen to have arrived; with depth_trigger_early the same scan took the frame before it, or the nearer
        // one after it, depending on which message came first. On: the frames are looked at in stamp order and the first one
        // that settles the choice (at or after the scan, or within half a period before it) closes it, later ones ignored.
        depth_pair_by_stamp_ = this->declare_parameter("depth_pair_by_stamp", false);
        // depth_frame_before_scan [s] (default 0 = off; wins over depth_pair_by_stamp): a scan takes the NEWEST camera frame taken before it, at
        // most this old. A frame thus goes to the first scan after it, so with 0.1 at 10 Hz (almost) none is left out, and nothing is
        // waited for: the nearest-frame rule had to see the next frame, which an irregular camera (CODa's ZED: gaps of 100-180 ms)
        // delivers after the scan is over. The choice is announced on /sins/<camera>/depth/scan_frame (header.stamp = scan, time_ref
        // = frame, 0 = none), so the fusion knows what to expect. depth_frame_grace_sec: a frame taken just before the scan may still be
        // on its way; only when one can be (last frame older than the shortest recent gap), the choice is held this long.
        // The time of a frame = its stamp + <camera>.depth_time_offset.
        depth_frame_before_scan_ = this->declare_parameter("depth_frame_before_scan", 0.0);
        depth_frame_grace_sec_ = this->declare_parameter("depth_frame_grace_sec", 0.015);
        // depth_from_image (default false = off): cameras with a native cloud (aligned_depth_cloud_topic) are read from the sensor's own
        // depth IMAGE (depth_topic, 16UC1) and deprojected here, the same points in the same order. The image is 1-2.5 MB where the
        // cloud is 4-11 MB: it fits the receive buffer, none is lost, and one more hop in another process goes away.
        // <camera>.depth_image_stride: every n-th pixel in u and v (2 for a depth computed at half size and repeated 2x2).
        depth_from_image_ = this->declare_parameter("depth_from_image", false);
        // depth_cloud_reliable: the cameras' native depth clouds are received with reliable QoS. A dense stereo cloud is about
        // 10 MB, i.e. many packets: best effort loses the whole cloud with one packet. A retransmitted cloud can arrive one
        // scan late. Not tried in complete runs. Needs a RELIABLE publisher: with a best
        // effort one no cloud arrives at all. false (default) = previous behaviour.
        depth_cloud_reliable_ = this->declare_parameter("depth_cloud_reliable", false);
        // semantic leaves also for a camera fed by an aligned-depth IMAGE (processAlignedDepth); before, only the
        // native-cloud path built them, so such a camera never produced any (default false = previous behaviour)
        yolo_leaf_aligned_path_ = this->declare_parameter("yolo_leaf_aligned_path", false);
        depth_trigger_early_ = this->declare_parameter("depth_trigger_early", false);
        depth_processed_voxel_size_ = this->declare_parameter("depth_processed_voxel_size", 0.1);
        depth_processed_voxel_occupied_thresh_ = this->declare_parameter("depth_processed_voxel_occupied_thresh", 5.0);

        // [m] a point within this distance of a wall plane (received via
        // onWallMarkers(), see the file header) is dropped from the
        // published (LiDAR and depth) clouds.
        wall_removal_margin_ = this->declare_parameter("wall_removal_margin", 0.10);
        // false: LiDAR points near the static_structures walls are kept (the floor/roof crop is unchanged). The wall
        // detector takes any vertical surface >= wall2d_min_vertical_extent tall and >= wall2d_min_length long, which
        // outdoors includes the sides of vans, pickups and trucks (19/11 audit: a wall centred on 33% of the CODa vehicle
        // rows); building facades then reach the clusterer and are rejected by the size test or tracked as static.
        wall_removal_enabled_ = this->declare_parameter("wall_removal_enabled", true);
        // [m] how far past a wall's own in-plane extent (its tracked box) points are still stripped — see isNearAnyWall()
        wall_removal_extent_margin_ = this->declare_parameter("wall_removal_extent_margin", 0.20);

        // Bootstrap floor_planes_global_ with one flat plane at
        // ground_height_ — real, possibly-tilted, per-camera fits arrive
        // asynchronously via onWallMarkers() once static_structures_node starts
        // publishing (see the file header); this is only what's used before
        // the first one lands.
        {
            PlaneModel bootstrap;
            bootstrap.normal = Eigen::Vector3d::UnitZ();
            bootstrap.d = -ground_height_;
            floor_planes_global_.push_back(bootstrap);
        }

        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this, false);
        static_tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);

        rclcpp::QoS qos(10);
        pub_lidar_processed_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/sins/lidar/processed", qos);

        // the scan above the ground before the wall strip and the adaptive voxel, global frame; published only if somebody listens
        // (tracker_node with track_occupied_share > 0)
        pub_lidar_above_ground_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/sins/lidar/above_ground", qos);
        // the full raw scan as an image of distances (include/sins/range_image.hpp), sensor frame; published only if somebody listens
        // (tracker_node with track_free_before_share > 0)
        pub_lidar_range_image_ = this->create_publisher<sensor_msgs::msg::Image>("/sins/lidar/range_image", qos);

        // Ground model used by every floor/roof crop (heightAboveGround): "planes" = the per-camera floor planes from
        // static_structures_node (min over them), the lab default; "grid" = a terrain-following height map grown from
        // the robot (include/sins/ground_grid.hpp): cameras near the robot, the full LiDAR scan where it reaches, the
        // robot's own base plane in the LiDAR's blind cone. Outside the grid the planes still apply.
        ground_model_ = this->declare_parameter("ground_model", std::string("planes"));
        if (ground_model_ == "grid") {
            sins::GroundGrid::Params gp;
            gp.cell = this->declare_parameter("ground_grid_cell", gp.cell);
            gp.tol = this->declare_parameter("ground_grid_tol", gp.tol);
            gp.max_grad_deg = this->declare_parameter("ground_grid_max_slope_deg", gp.max_grad_deg);
            gp.radius = this->declare_parameter("ground_grid_radius", std::max(lidar_range_x_, lidar_range_y_));
            gp.memory_s = this->declare_parameter("ground_grid_memory_s", gp.memory_s);
            gp.robot_radius = this->declare_parameter("ground_grid_robot_radius", gp.robot_radius);
            gp.camera_min_age = this->declare_parameter("ground_grid_camera_min_age", gp.camera_min_age);
            gp.flat_cells = this->declare_parameter("ground_grid_flat_cells", false);   // 1/12: same output, faster
            gp.verify_flat = this->declare_parameter("ground_grid_verify_flat", false); // diagnosis: run both, count diffs
            ground_grid_ = std::make_unique<sins::GroundGrid>(gp);
            pub_ground_grid_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/sins/ground/grid", 1);
            RCLCPP_INFO(this->get_logger(), "ground_model: grid (cell %.2f m, tol %.2f m, max slope %.0f deg, radius %.1f m)",
                        gp.cell, gp.tol, gp.max_grad_deg, gp.radius);
        }
        if (yolo_scan_leaf_)   // a scan whose image never comes is released by its wait deadline, not by the next message
            scan_leaf_timer_ = this->create_wall_timer(std::chrono::milliseconds(5), [this]() {
                for (auto& cam : cameras_) if (!cam->pending_scans.empty()) resolveScanLeaves(*cam);
            });
        // Tiny per-scan trigger (header only, stamp = the scan's own stamp),
        // published the moment a scan is accepted in onLidarOdom, before any
        // heavy processing — lets other nodes (YOLO detection) run ONE
        // inference per scan on the camera frame closest to it instead of
        // free-running on every frame.
        pub_scan_trigger_ = this->create_publisher<std_msgs::msg::Header>(
            "/sins/lidar/scan_trigger", qos);
        // Voxel-downsampled, NOT range/ground-cropped — the ONLY thing
        // static_structures_node's own LiDAR subscription reads (see the file
        // header and that node's own header comment). Sensor frame
        // (lidar_frame_), published straight from onLidarOdom's Pass 2.
        pub_lidar_voxelized_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/sins/lidar/voxelized_sensor", qos);
        // static_structures_node's own output — walls (ns="wall_bbox") and each
        // camera's own fitted floor plane (ns="floor", one per camera),
        // parsed back into wall_planes_global_/floor_planes_global_ by
        // onWallMarkers(). Also this node's only source of wall/floor
        // visualization now (no
        // separate publishDetectedPlanes() here anymore — rviz subscribes
        // to this same topic directly).
        sub_wall_markers_ = this->create_subscription<visualization_msgs::msg::MarkerArray>(
            "/sins/static_structures/wall_markers", qos,
            [this](const visualization_msgs::msg::MarkerArray::ConstSharedPtr& msg) { onWallMarkers(msg); });

        sub_lidar_.subscribe(this, lidar_topic_);
        sub_odom_.subscribe(this, odom_topic_);
        sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
            SyncPolicy(20), sub_lidar_, sub_odom_);
        sync_->registerCallback(&PreprocessingNode::onLidarOdom, this);

        // ---- Cameras: an arbitrary list, not hardcoded to one. Each name
        // in camera_names gets its own parameter sub-tree (<name>.depth_topic,
        // <name>.aligned_depth_topic, ...) — same key names as the old
        // single-camera flat parameters, just prefixed per camera now.
        // Defaults below are front_camera's actual values (this robot's
        // primary camera; back_camera has no sensible universal default, so
        // its cfg entry must set every key explicitly — see
        // cfg/indoor/preprocessing.yaml). ----
        camera_names_ = this->declare_parameter(
            "camera_names", std::vector<std::string>{"front_camera"});
        for (const auto& name : camera_names_) {
            setupCamera(name);
        }
        if (depth_frame_before_scan_ > 0.0)
            depth_grace_timer_ = this->create_wall_timer(std::chrono::milliseconds(5), [this]() {
                for (auto& c : cameras_)
                    if (!c->native_targets.empty()) resolveNativeTargets(*c);
            });

        RCLCPP_INFO(this->get_logger(), "preprocessing_node ready");
        RCLCPP_INFO(this->get_logger(), "  lidar topic: %s", lidar_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "  odom topic:  %s", odom_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "  cameras: %zu", cameras_.size());
        for (const auto& cam : cameras_) {
            RCLCPP_INFO(this->get_logger(), "    [%s] depth (raw, acquired only): %s [%s] + %s",
                        cam->name.c_str(), cam->depth_topic.c_str(), cam->depth_transport.c_str(),
                        cam->depth_camera_info_topic.c_str());
            if (cam->aligned_depth_cloud_topic.empty()) {
                RCLCPP_INFO(this->get_logger(), "    [%s] depth (aligned, deprojected from image): %s [%s] + %s",
                            cam->name.c_str(), cam->aligned_depth_topic.c_str(), cam->aligned_depth_transport.c_str(),
                            cam->aligned_depth_camera_info_topic.c_str());
            } else {
                RCLCPP_INFO(this->get_logger(), "    [%s] depth (aligned, native point cloud, no deprojection): %s",
                            cam->name.c_str(), cam->aligned_depth_cloud_topic.c_str());
            }
            RCLCPP_INFO(this->get_logger(), "    [%s] depth<->color extrinsics: %s -> static TF %s -> %s",
                        cam->name.c_str(), cam->depth_to_color_extrinsics_topic.c_str(),
                        cam->depth_optical_frame.c_str(), cam->color_optical_frame.c_str());
        }
        RCLCPP_INFO(this->get_logger(), "  frames: lidar=%s base=%s global=%s",
                    lidar_frame_.c_str(), base_frame_.c_str(), global_frame_.c_str());
        RCLCPP_INFO(this->get_logger(), "  ground(bootstrap)=%.2f roof_offset=%.2f voxel=%.3f removal_margin=%.3f",
                    ground_height_, ground_roof_offset_, voxel_resolution_, wall_removal_margin_);
        RCLCPP_INFO(this->get_logger(), "  wall/floor planes sourced from static_structures_node via /sins/static_structures/wall_markers");
    }

private:
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::PointCloud2,
        nav_msgs::msg::Odometry>;

    // =====================================================================
    // CameraStream — everything one camera needs: its own params, decoded
    // intrinsics, cached TF, subscribers and publishers. cameras_ holds one
    // per entry in camera_names_ — nothing else in this file assumes a
    // fixed count or specific names.
    // =====================================================================
    struct CameraStream {
        std::string name;
        double depth_min = 0.5, depth_max = 5.0;  // per-camera depth range (default: the global depth_min/max_value)

        // Scan-triggered depth processing (depth_process_on_scan_trigger_): recent native cloud
        // messages + the LiDAR scan stamps still waiting for a camera frame at/after them.
        std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> native_ring;
        std::deque<double> native_targets;
        std::deque<std::chrono::steady_clock::time_point> native_target_since;   // depth_frame_before_scan: when each target was queued
        double depth_time_offset{0.0};
        rclcpp::Publisher<sensor_msgs::msg::TimeReference>::SharedPtr pub_scan_frame;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_depth_image;   // depth_from_image
        int depth_image_stride{1};
        std::deque<sensor_msgs::msg::Image::ConstSharedPtr> held_depth;   // images that came before the camera_info
        std::chrono::steady_clock::time_point native_last_arrival{};   // depth_wait_while_arriving
        size_t native_arrived{0};   // native clouds received so far (diagnostic)
        double last_processed_native_stamp{-1e9};

        // ---- Params ----
        std::string depth_topic, depth_camera_info_topic, depth_transport;
        std::string aligned_depth_topic, aligned_depth_camera_info_topic, aligned_depth_transport;
        // Empty (default) = semantic ground-point extraction off for this
        // camera — see the file header. Only meaningful alongside the
        // aligned-depth-IMAGE path (aligned_depth_cloud_topic empty).
        std::string ground_mask_topic;
        std::string depth_to_color_extrinsics_topic;
        std::string depth_optical_frame, color_optical_frame;
        // If set (non-empty), this camera's already-deprojected PointCloud2
        // is read directly from here (e.g. a RealSense driver's own
        // "<name>/camera/depth/color/points") instead of decoding+deprojecting
        // aligned_depth_topic ourselves — see setupCamera() and
        // onNativeDepthCloud(). aligned_depth_topic/aligned_depth_camera_info_topic
        // and their subscriptions are unused in that case.
        std::string aligned_depth_cloud_topic;

        // ---- Decoded intrinsics — each stream's own, never shared/reused
        // across streams or cameras. ----
        double fx_depth{0.0}, fy_depth{0.0}, cx_depth{0.0}, cy_depth{0.0};
        double fx_aligned{0.0}, fy_aligned{0.0}, cx_aligned{0.0}, cy_aligned{0.0};
        // full colour-camera model for the scan leaf (yolo_scan_leaf): skew K[0][1] and plumb_bob distortion
        // k1 k2 p1 p2 k3 (zeros for a rectified image); the older leaf paths keep the plain pinhole above
        double skew_aligned{0.0};
        std::array<double, 5> dist_aligned{0.0, 0.0, 0.0, 0.0, 0.0};
        bool dist_nonzero{false};
        double dist_r2_max{std::numeric_limits<double>::infinity()};   // the distortion polynomial grows only up to this radius (squared, normalized plane)
        int aligned_width{0}, aligned_height{0};   // color camera_info resolution K refers to
        bool has_depth_camera_info{false};
        bool has_aligned_depth_camera_info{false};
        bool has_extrinsics{false};
        bool logged_first_raw_depth{false};

        // Latest received segmentation_mask (mono8, 0/255), used best-effort
        // against whichever aligned-depth frame arrives next — see
        // ground_mask_topic's own comment and onGroundMask().
        cv::Mat latest_ground_mask;
        bool has_ground_mask{false};

        // ---- Cached static transform (base_frame -> this camera's aligned
        // depth cloud frame), same idea as the LiDAR path's T_base_lidar_ —
        // lazily resolved once the frame_id is known (first depth message),
        // then assumed rigid and never re-queried. ----
        bool has_base_depth_tf{false};
        std::string cached_depth_frame;
        Eigen::Matrix4d T_base_depth{Eigen::Matrix4d::Identity()};

        // ---- Per-camera calibration TF (lidar_frame_ -> this camera's own
        // refined_camera_frame, e.g. "front_camera_refined"), published by a
        // dedicated calibration_icp_node instance for THIS camera — see
        // ensureCameraCalibrationTf(). This is the actual lidar<->depth
        // alignment used to bring this camera's depth cloud into
        // global_frame_ (T_global_base_latest_ * T_base_lidar_ *
        // T_lidar_camera), replacing T_base_depth (the robot's own raw
        // URDF/bag TF chain) for that purpose — T_base_depth stays only as
        // the fallback used before calibration is ready. ----
        std::string refined_camera_frame;
        bool has_lidar_camera_tf{false};
        Eigen::Matrix4d T_lidar_camera{Eigen::Matrix4d::Identity()};

        // ---- Depth->color factory extrinsic, cached as a matrix (not
        // just broadcast as a TF — see onDepthToColorExtrinsics):
        // p_coloropt = T_color_depth * p_depthopt. This is EXACTLY the
        // realsense2_camera_msgs/Extrinsics "depth_to_color" message's own
        // R,t (rs2_extrinsics: rotate+translate a point FROM the depth
        // frame INTO the color frame) — NOT its inverse. (An earlier version
        // of this file, and calibration_icp_node/static_structures_node, cached
        // it under the name T_depth_color and applied .inverse(): that
        // inverted the ~5.9 cm baseline's sign — verified against the
        // aligned-depth image's own deprojection, where applying the
        // message directly gives ~0.5 cm agreement and the inverse ~4.9 cm,
        // worse than no correction at all.) Needed ONLY when
        // aligned_depth_cloud_topic is set, to bring a native cloud (which
        // arrives in depth_optical_frame) into the SAME frame convention
        // T_lidar_camera was actually calibrated against (aligned-depth's
        // own color-intrinsics deprojection, i.e. color_optical_frame) —
        // see finishDepthCloud(). Unused, harmlessly, in the default
        // (aligned-depth-image) mode.
        bool has_depth_color_matrix{false};
        Eigen::Matrix4d T_color_depth{Eigen::Matrix4d::Identity()};

        // ---- ROS I/O ----
        image_transport::Subscriber sub_depth;
        rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_depth_camera_info;
        image_transport::Subscriber sub_aligned_depth;
        rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_aligned_depth_camera_info;
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_aligned_depth_cloud;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_ground_mask;
        rclcpp::Subscription<realsense2_camera_msgs::msg::Extrinsics>::SharedPtr sub_depth_to_color_extrinsics;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_depth_cloud;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_depth_processed;
        // Voxel-downsampled, NOT floor/wall-cropped — the depth-side
        // equivalent of pub_lidar_voxelized_ (see the file header), read by
        // static_structures_node's own per-camera subscription. Published from
        // the SAME voxel grid processAlignedDepth already computes for its
        // own crop, so this costs nothing extra.
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_depth_voxelized;
        // Debug-only: the SAME cloud as pub_depth_voxelized, but pre-
        // transformed into global_frame_ instead of left in this camera's
        // own sensor frame_id — see finishDepthCloud()'s own comment on why.
        // Nothing downstream reads this; it exists purely so rviz (or
        // anything else with no independent TF opinion) can render it next
        // to static_structures_node's floor-plane markers (also global_frame_)
        // and have the comparison mean something.
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_depth_voxelized_global;
        // Only created when ground_mask_topic is set — see that member's
        // own comment and publishGroundPoints().
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_ground_points;
        // YOLO 2D detections -> 3D "semantic leaves" (see publishSemanticLeaves): the depth points that fall in each
        // detection's (inflated) box, foreground only, in global_frame with the detection's track id per point.
        std::string yolo_detections_topic;
        rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr sub_yolo;
        std::deque<vision_msgs::msg::Detection2DArray::ConstSharedPtr> yolo_ring;  // last few detections, newest last
        // Instance-MASK leaf extraction (yolo_leaf_method=="mask", an alternative to the box-crop method above —
        // see publishSemanticLeaves's own comment): a 32SC1 label image (0=background, pixel value = the SAME
        // id as the matching Detection2DArray entry's own det.id, string-parsed) from a YOLO INSTANCE-
        // segmentation node (yolo_seg_track_node.py's own detected_masks_topic_template) — pixel-EXACT object
        // membership, no box/depth-window heuristics needed at all, since instance segmentation already
        // separates objects (including occlusion) in 2D. yolo_detections_topic above is reused as-is for the
        // matching Detection2DArray (same message shape either detector publishes) — only the launch file's
        // topic wiring differs between the two methods, not this node's own subscription code.
        std::string yolo_mask_topic;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_yolo_mask;
        std::deque<sensor_msgs::msg::Image::ConstSharedPtr> yolo_mask_ring;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_semantic_leaves;
        // yolo_leaf_sync: depth frames whose leaves wait for the YOLO detections of their own instant
        struct PendingLeafFrame { pcl::PointCloud<pcl::PointXYZ> cloud; builtin_interfaces::msg::Time stamp; std::string frame_id; bool is_native;
                                 std::chrono::steady_clock::time_point queued = std::chrono::steady_clock::now(); };
        std::vector<double> leaf_wait_ms, leaf_build_ms;   // timing diagnostic of the leaf sync (wait for YOLO, build+publish)
        std::deque<PendingLeafFrame> pending_leaf_frames;
        std::vector<double> leaf_dt_ms;   // |depth - detection| stamp gap of the leaves built (diagnostic)
        // yolo_scan_leaf: scans waiting for the image nearest them, and the depth frame the projection uses
        struct PendingScan { double t; builtin_interfaces::msg::Time stamp; std::shared_ptr<const pcl::PointCloud<pcl::PointXYZ>> cloud;
                             std::chrono::steady_clock::time_point queued = std::chrono::steady_clock::now(); };
        std::deque<PendingScan> pending_scans;
        std::string leaf_frame_id; bool leaf_is_native = true, leaf_frame_known = false;
        double image_time_offset = 0.0;
        rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr pub_image_offset;   // yolo_leaf_sync_image_offset
        // yolo_scan_leaf_offset_auto: recent scans to evaluate, per-candidate decayed (kept, total) and evaluation count
        std::deque<std::pair<double, std::shared_ptr<const pcl::PointCloud<pcl::PointXYZ>>>> off_scans;
        std::array<double, 41> off_kept{}, off_total{}, off_sq{};
        std::array<int, 41> off_n{};
        size_t off_rr = 0, off_evals = 0;
        std::vector<double> sl_wait_ms, sl_build_ms, sl_dt_ms;      // diagnostics, logged every 100 scans
        struct LabelMotion { double t = -1.0; Eigen::Vector2d c{0.0, 0.0}, v{0.0, 0.0}, v_prev{0.0, 0.0}; int nv = 0; bool edge = true; };
        std::map<int32_t, LabelMotion> label_motion;   // per YOLO track id: last leaf centroid and velocity (scan leaf)
        size_t sl_comp_labels = 0, sl_comp_pts = 0;
        size_t sl_n = 0, sl_empty_far = 0, sl_empty_nomask = 0, sl_timeout = 0, sl_leaves = 0, sl_edge = 0, sl_pts = 0;
    };

    std::vector<std::string> camera_names_;
    std::vector<std::shared_ptr<CameraStream>> cameras_;

    // ---- ROS I/O (LiDAR) ----
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> sub_lidar_;
    message_filters::Subscriber<nav_msgs::msg::Odometry> sub_odom_;
    std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_lidar_processed_, pub_lidar_above_ground_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_lidar_range_image_;
    double range_image_ms_{0.0}, range_image_ms_max_{0.0};
    long range_image_n_{0};
    std::string ground_model_{"planes"};
    std::unique_ptr<sins::GroundGrid> ground_grid_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_ground_grid_;
    rclcpp::Publisher<std_msgs::msg::Header>::SharedPtr pub_scan_trigger_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_lidar_voxelized_;
    rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr sub_wall_markers_;

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

    // ---- Parameters ----
    std::string lidar_topic_, odom_topic_;
    std::string lidar_frame_, base_frame_, global_frame_;

    double depth_scale_{1000.0}, depth_min_{0.5}, depth_max_{5.0};
    int depth_skip_{2};
    double lidar_range_x_{15.0}, lidar_range_y_{15.0};
    double wall_input_height_margin_{0.0};
    std::vector<double> wall_input_voxel_sizes_, wall_input_band_edges_;
    double lidar_voxel_near_{0.08}, lidar_voxel_far_{0.04}, lidar_voxel_split_range_{6.0};
    double ground_height_{-0.3}, ground_roof_offset_{5.0};
    double voxel_resolution_{0.15};
    double lidar_processed_voxel_size_{0.1};
    int lidar_processed_downsample_threshold_{7000};
    bool downsample_leaf_jump_{false};
    bool preproc_pass_timing_{false};
    std::vector<std::array<double, 6>> pass_ms_;
    std::vector<std::array<double, 6>> grid_ms_;
    size_t gpts_n_{0};
    int pass_scans_{0}, pass_over_budget_{0}, pass_vox_passes_{0}, pass_max_points_{0};
    double depth_processed_voxel_size_{0.1};
    double depth_processed_voxel_size_far_{0.1}, depth_processed_voxel_occupied_thresh_far_{2.0}, depth_processed_split_range_{2.0};
    bool depth_process_on_scan_trigger_{false};
    std::vector<std::string> coco_class_names_;
    std::map<std::string, int> coco_class_to_idx_;
    std::string yolo_leaf_method_{"box"};
    double yolo_leaf_box_inflate_{0.10}, yolo_leaf_depth_tolerance_{0.7}, yolo_leaf_max_age_{0.3}, yolo_leaf_depth_bin_{0.3};
    bool yolo_leaf_lidar_beyond_depth_{false};
    bool yolo_scan_leaf_{false};
    double yolo_scan_leaf_wait_{0.05}, yolo_scan_leaf_tol_{0.06};
    int yolo_scan_leaf_edge_px_{4};
    double yolo_scan_leaf_time_offset_{0.0};
    bool yolo_scan_leaf_motion_comp_{true};
    bool yolo_scan_leaf_offset_auto_{false};
    bool lidar_point_time_{false}, camera_time_offset_auto_{false};
    double lidar_time_offset_{0.0};
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr pub_point_time_;
    sins::StampHistory<sins::ScanTimeTable> scan_time_hist_;
    std::map<std::string, sins::TimeOffsetEstimator> time_offset_est_;
    size_t point_time_scans_{0}, point_time_none_{0};
    double point_time_ms_{0.0}, point_time_shift_{0.0};

    // instant, relative to the stamp of scan t, at which the LiDAR looks where the camera looks (0 with lidar_point_time off)
    double lidarInstantOf(CameraStream& cam, double t) {
        const auto* tab = lidar_point_time_ ? scan_time_hist_.at(t, 0.0) : nullptr;
        Eigen::Matrix4d T;
        if (!tab || cam.leaf_frame_id.empty() || !computeGlobalDepthTransform(cam, cam.leaf_frame_id, cam.leaf_is_native, T, t)) return 0.0;
        return tab->at(T(0, 2), T(1, 2));
    }

    // lidar_point_time (see the parameter): every point from the pose at its own instant to the pose of the stamp, in the sensor's frame
    void alignScan(const sensor_msgs::msg::PointCloud2& msg, pcl::PointCloud<pcl::PointXYZ>& cloud, const Eigen::Matrix4d& T_gb) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> rel;
        if (!sins::pointTimes(msg, rel) || rel.size() != cloud.points.size()) {
            ++point_time_none_;
            if (lidar_time_offset_ == 0.0) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000, "lidar_point_time: the scan has no usable time per point and lidar_time_offset is 0: taken as one instant");
            }
            rel.assign(cloud.points.size(), 0.0f);
        }
        if (rel.empty()) return;
        const double stamp = stampSec(msg.header.stamp);
        float lo = rel[0], hi = rel[0];
        for (float r : rel) { lo = std::min(lo, r); hi = std::max(hi, r); }
        constexpr double kStep = 0.002;            // one pose every 2 ms: at 2 rad/s and 25 m, 5 cm between neighbours at the most
        const int n = static_cast<int>((hi - lo) / kStep) + 1;
        const Eigen::Matrix4d T_gl = T_gb * T_base_lidar_, inv = T_gl.inverse();
        std::vector<Eigen::Matrix4f> M(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k)
            M[k] = (inv * poseInterp(stamp + lidar_time_offset_ + lo + (n > 1 ? (k + 0.5) * kStep : 0.0)) * T_base_lidar_).cast<float>();
        std::vector<float> az, at;
        az.reserve(rel.size() / 8 + 1); at.reserve(rel.size() / 8 + 1);
        for (size_t i = 0; i < rel.size(); ++i) {
            auto& p = cloud.points[i];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
            const Eigen::Matrix4f& T = M[static_cast<size_t>(std::clamp(static_cast<int>((rel[i] - lo) / kStep), 0, n - 1))];
            const Eigen::Vector3f q = T.topLeftCorner<3, 3>() * Eigen::Vector3f(p.x, p.y, p.z) + T.topRightCorner<3, 1>();
            p.x = q.x(); p.y = q.y(); p.z = q.z();
            if (i % 8 == 0 && q.head<2>().norm() > 1.0f) {
                const Eigen::Vector3d g = T_gl.topLeftCorner<3, 3>() * q.cast<double>() + T_gl.topRightCorner<3, 1>() - T_gb.topRightCorner<3, 1>();
                az.push_back(static_cast<float>(std::atan2(g.y(), g.x())));
                at.push_back(static_cast<float>(rel[i] + lidar_time_offset_));
            }
        }
        sins::ScanTimeTable tab;
        tab.build(az, at);
        if (!tab.empty()) {
            std_msgs::msg::Header h = msg.header;
            h.frame_id = global_frame_;
            pub_point_time_->publish(tab.toMsg(h));
            scan_time_hist_.push(stamp, tab);
        }
        const Eigen::Matrix3f R = M[0].topLeftCorner<3, 3>();
        point_time_shift_ += std::abs(std::atan2(R(1, 0), R(0, 0))) * 180.0 / M_PI;
        point_time_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (++point_time_scans_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "lidar_point_time: %zu scans (%zu without time per point), instants %+.0f..%+.0f ms from the stamp, yaw taken out of the oldest points %.2f deg on average, %.2f ms per scan",
                        point_time_scans_, point_time_none_, 1e3 * (lo + lidar_time_offset_), 1e3 * (hi + lidar_time_offset_),
                        point_time_shift_ / point_time_scans_, point_time_ms_ / point_time_scans_);
    }

    void pushPose(double ts, const Eigen::Matrix4d& T) {
        if (!pose_hist_.empty() && ts < pose_hist_.back().first - 1.0) pose_hist_.clear();   // clock jumped back (bag loop)
        if (pose_hist_.empty() || ts > pose_hist_.back().first) pose_hist_.emplace_back(ts, T);
        while (pose_hist_.size() > 30) pose_hist_.pop_front();
    }

    // camera_time_offset_auto (see the parameter): one more processed camera cloud, global frame
    void measureTimeOffset(CameraStream& cam, const pcl::PointCloud<pcl::PointXYZ>& cloud, double t) {
        const pcl::PointCloud<pcl::PointXYZ>* scan = nullptr;
        double best = 0.06;
        for (const auto& [ts, c] : lidar_leaf_ring_)
            if (std::abs(ts - t) < best) { best = std::abs(ts - t); scan = c.get(); }
        if (!scan || pose_hist_.size() < 3) return;
        const Eigen::Matrix4d A = poseInterp(t - 0.1), B = poseInterp(t);
        const Eigen::Matrix3d R = A.topLeftCorner<3, 3>().transpose() * B.topLeftCorner<3, 3>();
        auto& e = time_offset_est_[cam.name];
        if (!e.add(cloud, *scan, Eigen::Vector2d(B(0, 3), B(1, 3)), std::atan2(R(1, 0), R(0, 0)) / 0.1)) return;
        double tau = 0.0, se = 0.0;
        const bool ready = e.estimate(tau, se);
        if (e.used() % 10 == 0)
            RCLCPP_INFO(get_logger(), "[%s] time offset left: %+.0f ms +- %.0f (%zu frames)%s", cam.name.c_str(), 1e3 * tau, 1e3 * se, e.used(), ready ? "" : ", not ready");
        if (!ready || std::abs(tau) < 0.02 || std::abs(tau) < 3.0 * se) return;
        if (std::abs(cam.depth_time_offset + tau) > 0.5) { e.clear(); return; }
        cam.depth_time_offset += tau;
        cam.image_time_offset += tau;
        publishImageOffset(cam);
        RCLCPP_INFO(get_logger(), "[%s] time offset measured %+.0f ms +- %.0f on %zu frames: depth_time_offset now %+.0f ms, image_time_offset %+.0f ms",
                    cam.name.c_str(), 1e3 * tau, 1e3 * se, e.used(), 1e3 * cam.depth_time_offset, 1e3 * cam.image_time_offset);
        e.clear();
    }
    rclcpp::TimerBase::SharedPtr scan_leaf_timer_;
    // latest LiDAR scan after the floor/roof crop (global frame), kept for yolo_leaf_lidar_beyond_depth_
    pcl::PointCloud<pcl::PointXYZ> lidar_leaf_cloud_;
    bool yolo_leaf_nearest_cluster_ = false;
    double lidar_processed_voxel_max_range_ = 0.0;
    double yolo_leaf_min_box_coverage_ = 0.5;
    bool yolo_leaf_mask_box_fallback_ = false;
    bool yolo_leaf_connected_ = false;
    bool yolo_leaf_fallback_connected_ = false;
    double yolo_leaf_connect_radius_ = 0.5, yolo_leaf_connect_radius_per_m_ = 0.0;
    size_t leaf_conn_n_ = 0, leaf_conn_pts_in_ = 0, leaf_conn_pts_kept_ = 0;
    double leaf_conn_ms_ = 0.0;
    size_t leaf_fb_n_ = 0, leaf_fb_found_ = 0;
    double leaf_fb_ms_ = 0.0;

    // largest group of points linked by gaps of about r: points are binned in cells of r/2, cells are the nodes and two
    // occupied cells touching (26-neighbourhood) are linked, so two points link when 0 < gap <= ~r (at most r/2*2*sqrt(3)
    // in the worst corner case). Cost grows with the occupied cells, not with the points (dense depth leaves).
    // group id (any int) of every point
    // plumb_bob: r (1 + k1 r^2 + k2 r^4 + k3 r^6) stops growing at some radius when the coefficients say so; beyond it the
    // formula brings points the camera cannot see back INSIDE the image. Smallest such radius squared, infinity if none.
    static double distortionR2Max(const std::array<double, 5>& k) {
        for (double r = 0.0; r < 60.0; r += 1e-3) {   // 60 = 89 deg off the axis
            const double r2 = r * r;
            if (1.0 + r2 * (3.0 * k[0] + r2 * (5.0 * k[1] + r2 * 7.0 * k[4])) <= 0.0) return r2;
        }
        return std::numeric_limits<double>::infinity();
    }
    static std::vector<int> connectedGroups(const std::vector<Eigen::Vector3f>& p, double r) {
        const double c = 0.5 * r;
        auto cellOf = [c](const Eigen::Vector3f& q) {
            return Eigen::Vector3i(static_cast<int>(std::floor(q.x() / c)), static_cast<int>(std::floor(q.y() / c)), static_cast<int>(std::floor(q.z() / c)));
        };
        auto key = [](const Eigen::Vector3i& k) {
            return (static_cast<int64_t>(k.x()) * 73856093) ^ (static_cast<int64_t>(k.y()) * 19349663) ^ (static_cast<int64_t>(k.z()) * 83492791);
        };
        std::unordered_map<int64_t, int> cellId;
        std::vector<Eigen::Vector3i> cells;
        std::vector<int> pointCell(p.size());
        for (size_t i = 0; i < p.size(); ++i) {
            const Eigen::Vector3i k = cellOf(p[i]);
            auto [it, fresh] = cellId.emplace(key(k), static_cast<int>(cells.size()));
            if (fresh) cells.push_back(k);
            pointCell[i] = it->second;
        }
        std::vector<int> par(cells.size());
        for (size_t i = 0; i < cells.size(); ++i) par[i] = static_cast<int>(i);
        auto find = [&par](int x) { while (par[static_cast<size_t>(x)] != x) { par[static_cast<size_t>(x)] = par[static_cast<size_t>(par[static_cast<size_t>(x)])]; x = par[static_cast<size_t>(x)]; } return x; };
        for (size_t i = 0; i < cells.size(); ++i)
            for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
                const auto it = cellId.find(key(cells[i] + Eigen::Vector3i(dx, dy, dz)));
                if (it == cellId.end()) continue;
                const int a = find(static_cast<int>(i)), b = find(it->second);
                if (a != b) par[static_cast<size_t>(a)] = b;
            }
        std::vector<int> group(p.size());
        for (size_t i = 0; i < p.size(); ++i) group[i] = find(pointCell[i]);
        return group;
    }
    static std::vector<char> largestConnected(const std::vector<Eigen::Vector3f>& p, double r) {
        const auto group = connectedGroups(p, r);
        std::unordered_map<int, int> cnt;
        int best = -1, bestN = 0;
        for (const int g : group) if (++cnt[g] > bestN) { bestN = cnt[g]; best = g; }
        std::vector<char> keep(p.size(), 0);
        for (size_t i = 0; i < p.size(); ++i) keep[i] = group[i] == best;
        return keep;
    }
    double lidar_leaf_stamp_{-1e9};
    // yolo_leaf_sync: the last scans, so a leaf built late (when YOLO answers) takes the scan nearest its OWN frame
    std::deque<std::pair<double, std::shared_ptr<const pcl::PointCloud<pcl::PointXYZ>>>> lidar_leaf_ring_;
    double yolo_leaf_valley_fraction_{0.15};
    int yolo_leaf_min_points_{10};
    double depth_trigger_max_wait_sec_{0.15};
    bool depth_wait_while_arriving_{false};
    double depth_silence_sec_{0.5};
    double depth_processed_voxel_occupied_thresh_{5.0};
    double wall_removal_margin_{0.10};
    bool wall_removal_enabled_{true};
    double wall_removal_extent_margin_{0.20};

    // A plane n·p + d = 0. Always global frame here (both wall_planes_global_
    // and floor_planes_global_ below) — this file never fits one itself
    // anymore (see the file header), only receives already-global-frame
    // planes from static_structures_node via onWallMarkers() and uses them to
    // decide what to crop.
    struct PlaneModel {
        Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
        double d{0.0};
        double distance(const Eigen::Vector3d& p) const { return std::abs(normal.dot(p) + d); }
        // Positive on the side normal points toward. For a floor plane
        // (normal oriented upward), positive = above the floor surface,
        // which is what the slope-aware crop needs (plain distance() can't
        // tell above from below).
        double signedDistance(const Eigen::Vector3d& p) const { return normal.dot(p) + d; }
    };

    // wall_planes_global_/floor_planes_global_: both populated by
    // onWallMarkers(), parsed out of static_structures_node's own MarkerArray
    // publish (ns="wall_bbox" -> one plane per tracked wall,
    // rotation.col(0)=normal, using the box's own center as a point on the
    // plane; ns="floor" -> one entry in floor_planes_global_ PER CAMERA, see
    // that method). Neither is fit in this file. floor_planes_global_
    // starts as one flat bootstrap plane at ground_height_ in the ctor and
    // is only ever overwritten wholesale by an incoming set of "floor"
    // markers — never reverts to the bootstrap once real data has been
    // seen, same "keep the last estimate" idea onWallMarkers' own comment
    // explains. The crop (floorHeightAboveGround(), below) treats the
    // union of the space below every one of these planes as "the ground" —
    // per explicit request, not a single shared/merged plane.
    // A tracked wall: its plane PLUS its extent (the wall_bbox CUBE: local x = normal/thickness, y/z = in-plane).
    // Removal is bounded to the wall's own box — see isNearAnyWall().
    struct WallModel {
        PlaneModel plane;
        Eigen::Vector3d center{Eigen::Vector3d::Zero()};
        Eigen::Matrix3d R{Eigen::Matrix3d::Identity()};
        Eigen::Vector3d half_size{Eigen::Vector3d::Zero()};
    };
    std::vector<WallModel> wall_planes_global_;
    std::vector<PlaneModel> floor_planes_global_;
    double static_min_age_{-1.0};
    sins::StampHistory<std::vector<WallModel>> wall_hist_;
    std::map<int, sins::StampHistory<PlaneModel>> floor_hist_;   // by marker id = one per floor source

    // ---- Cached static transform (base_frame -> lidar_frame), see the
    // file-level comment: looked up once over TF, not per callback. ----
    bool has_static_tf_{false};
    Eigen::Matrix4d T_base_lidar_{Eigen::Matrix4d::Identity()};

    // Latest synced odom pose (T_global_base), refreshed every onLidarOdom
    // call. processAlignedDepth reuses this for every camera — instead of
    // its own TF lookup to global_frame_ — to place depth points in the
    // global frame for the floor/wall crop: depth arrives faster than LiDAR
    // and unsynced, so this is at most one LiDAR period stale, and
    // critically doesn't add a dependency on anything (e.g. ekf_node)
    // broadcasting global_frame_->base_frame_ over TF — which, unlike the
    // robot's own rigid base_frame_->camera TF, may not be reliably
    // available (this was tried first and empirically was NOT).
    bool has_odom_{false};
    Eigen::Matrix4d T_global_base_latest_{Eigen::Matrix4d::Identity()};
    bool depth_pair_by_stamp_{false}, depth_from_image_{false};
    bool camera_pose_at_stamp_{false}, yolo_leaf_sync_{false}, yolo_leaf_aligned_path_{false}, depth_trigger_early_{false};
    double yolo_leaf_sync_tol_{0.07};
    bool yolo_leaf_sync_own_mask_{false};
    bool yolo_leaf_sync_image_offset_{false};
    // real instant of an image (detections, masks) for the comparison with a depth frame: see yolo_leaf_sync_image_offset
    double imageTime(const CameraStream& cam, const builtin_interfaces::msg::Time& t) const { return stampSec(t) + (yolo_leaf_sync_image_offset_ ? cam.image_time_offset : 0.0); }
    void publishImageOffset(const CameraStream& cam) {
        if (!cam.pub_image_offset) return;
        std_msgs::msg::Float64 m; m.data = cam.image_time_offset; cam.pub_image_offset->publish(m);
    }
    bool yolo_mask_reliable_{false};
    bool depth_cloud_reliable_{false};
    double depth_frame_before_scan_{0.0}, depth_frame_grace_sec_{0.015};
    rclcpp::TimerBase::SharedPtr depth_grace_timer_;
    std::deque<std::pair<double, Eigen::Matrix4d>> pose_hist_;   // (stamp, T_global_base) of the last LiDAR-synced poses

    // T_global_base at time t (camera_pose_at_stamp): interpolation between the two bracketing LiDAR-synced poses
    // (translation linear, rotation along the relative axis), extrapolation by at most one pose interval.
    Eigen::Matrix4d poseAt(double t) const {
        if (!camera_pose_at_stamp_ || t <= 0.0) return T_global_base_latest_;
        return poseInterp(t);
    }
    Eigen::Matrix4d poseInterp(double t) const {
        if (pose_hist_.size() < 2) return pose_hist_.empty() ? T_global_base_latest_ : pose_hist_.back().second;
        size_t i = 1;
        while (i + 1 < pose_hist_.size() && pose_hist_[i].first < t) ++i;
        const auto& a = pose_hist_[i - 1];
        const auto& b = pose_hist_[i];
        const double span = b.first - a.first;
        if (span < 1e-6) return b.second;
        const double s = std::clamp((t - a.first) / span, -1.0, 2.0);
        const Eigen::Matrix3d Ra = a.second.topLeftCorner<3, 3>(), Rb = b.second.topLeftCorner<3, 3>();
        const Eigen::AngleAxisd d(Ra.transpose() * Rb);
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.topLeftCorner<3, 3>() = Ra * Eigen::AngleAxisd(d.angle() * s, d.axis()).toRotationMatrix();
        T.topRightCorner<3, 1>() = a.second.topRightCorner<3, 1>() + s * (b.second.topRightCorner<3, 1>() - a.second.topRightCorner<3, 1>());
        return T;
    }
    bool calibration_enabled_{true};
    std::vector<double> lidar_age_ms_;
    int depth_input_max_points_{0};

    std::mt19937 rng_;

    // ---- Per-camera setup: declares that camera's parameters (prefixed
    // <name>.), wires its subscriptions/publishers, all bound to its own
    // CameraStream instance via a capturing lambda (not std::bind — a
    // member-only callback has nowhere to carry "which camera" otherwise).
    void setupCamera(const std::string& name) {
        auto cam = std::make_shared<CameraStream>();
        cam->name = name;

        auto p = [&](const std::string& key, auto def) {
            return this->declare_parameter(name + "." + key, def);
        };

        cam->depth_topic = p("depth_topic", std::string("/") + name + "/camera/depth/image_rect_raw");
        cam->depth_camera_info_topic = p("depth_camera_info_topic", std::string("/") + name + "/camera/depth/camera_info");
        cam->depth_transport = p("depth_transport", std::string("compressedDepth"));

        cam->aligned_depth_topic = p("aligned_depth_topic", std::string("/") + name + "/camera/aligned_depth_to_color/image_raw");
        cam->aligned_depth_camera_info_topic = p("aligned_depth_camera_info_topic", std::string("/") + name + "/camera/color/camera_info");
        cam->aligned_depth_transport = p("aligned_depth_transport", std::string("compressedDepth"));
        // Empty (default) = decode+deproject aligned_depth_topic ourselves,
        // as below. Non-empty = skip that entirely and just read an
        // already-deprojected PointCloud2 straight from this topic instead
        // (e.g. a RealSense driver's own "<name>/camera/depth/color/points",
        // when the input is already a point cloud there's no reason to
        // reconstruct one from its source image) — see onNativeDepthCloud().
        cam->aligned_depth_cloud_topic = p("aligned_depth_cloud_topic", std::string(""));
        // depth range of THIS camera's sensor (a stereo pair with a wider baseline is accurate farther than a
        // RealSense/ZED); default the global depth_min_value/depth_max_value
        cam->depth_min = p("depth_min_value", depth_min_);
        cam->depth_max = p("depth_max_value", depth_max_);
        // [s] true capture time of this camera's colour image minus its header stamp (scan leaf only). A sensor /
        // dataset timing constant, measured by projecting the LiDAR onto the images (CODa stereo bags: +0.1, the
        // conversion stamps frame i with scan i but frame i shows the scene of scan i+1). 0 = stamps are right.
        cam->image_time_offset = p("image_time_offset", 0.0);
        // [s] the same for its depth image (depth_from_image): added to the stamp on arrival, so the pose, the pairing with the scan and the
        // motion compensation of the fusion all use the true instant. Measured on the still scene and on the images' rotation
        // (jo_sim eval/scripts/analysis/depth_lag_yaw.py, image_lag_yaw.py); CODa stereo +0.08: frame i belongs to scan i + 1.
        cam->depth_time_offset = p("depth_time_offset", 0.0);
        if (depth_frame_before_scan_ > 0.0)
            cam->pub_scan_frame = this->create_publisher<sensor_msgs::msg::TimeReference>("/sins/" + name + "/depth/scan_frame", rclcpp::QoS(10).reliable());
        cam->depth_image_stride = std::max(1, static_cast<int>(p("depth_image_stride", 1)));
        cam->ground_mask_topic = p("ground_mask_topic", std::string(""));
        cam->yolo_detections_topic = p("yolo_detections_topic", std::string(""));
        cam->yolo_mask_topic = p("yolo_mask_topic", std::string(""));

        cam->depth_to_color_extrinsics_topic = p("depth_to_color_extrinsics_topic", std::string("/") + name + "/camera/extrinsics/depth_to_color");
        cam->depth_optical_frame = p("depth_optical_frame", name + "_depth_optical_frame");
        cam->color_optical_frame = p("color_optical_frame", name + "_color_optical_frame");
        // Default follows the same "<name>_refined" convention
        // run_detector.launch.py uses for each camera's calibration_icp_node
        // instance's own refined_camera_frame arg (see that launch file).
        cam->refined_camera_frame = p("refined_camera_frame", name + "_refined");

        rclcpp::QoS qos(10);
        cam->pub_depth_cloud = this->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/sins/" + name + "/depth/cloud", qos);
        cam->pub_depth_processed = this->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/sins/" + name + "/depth/processed", qos);
        cam->pub_depth_voxelized = this->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/sins/" + name + "/depth/voxelized_sensor", qos);
        cam->pub_depth_voxelized_global = this->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/sins/" + name + "/depth/voxelized_global", qos);

        cam->sub_depth = image_transport::create_subscription(
            this, cam->depth_topic,
            [this, cam](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { onRawDepth(*cam, msg); },
            cam->depth_transport, rmw_qos_profile_sensor_data);
        cam->sub_depth_camera_info = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            cam->depth_camera_info_topic, rclcpp::SensorDataQoS(),
            [this, cam](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) { onDepthCameraInfo(*cam, msg); });

        if (!cam->aligned_depth_cloud_topic.empty()) {
            // Native point cloud already deprojected upstream — no image to
            // decode or deproject on our side.
            if (depth_from_image_)
                cam->sub_depth_image = this->create_subscription<sensor_msgs::msg::Image>(
                    cam->depth_topic, depth_cloud_reliable_ ? rclcpp::QoS(5).reliable() : rclcpp::SensorDataQoS(),
                    [this, cam](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { onDepthImage(*cam, msg); });
            else
            cam->sub_aligned_depth_cloud = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                cam->aligned_depth_cloud_topic, depth_cloud_reliable_ ? rclcpp::QoS(5).reliable() : rclcpp::SensorDataQoS(),
                [this, cam](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { onNativeDepthArrival(*cam, msg); });
            // camera_info is still needed ONLY to project native points onto
            // a 2D segmentation mask (semantic ground, see onNativeDepthCloud)
            // — the color camera's own intrinsics, same topic the image path
            // reads for its deprojection.
            if (!cam->ground_mask_topic.empty() || !cam->yolo_detections_topic.empty()) {
                cam->sub_aligned_depth_camera_info = this->create_subscription<sensor_msgs::msg::CameraInfo>(
                    cam->aligned_depth_camera_info_topic, rclcpp::SensorDataQoS(),
                    [this, cam](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) { onAlignedDepthCameraInfo(*cam, msg); });
            }
        } else {
            cam->sub_aligned_depth = image_transport::create_subscription(
                this, cam->aligned_depth_topic,
                [this, cam](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { processAlignedDepth(*cam, msg); },
                cam->aligned_depth_transport, rmw_qos_profile_sensor_data);
            cam->sub_aligned_depth_camera_info = this->create_subscription<sensor_msgs::msg::CameraInfo>(
                cam->aligned_depth_camera_info_topic, rclcpp::SensorDataQoS(),
                [this, cam](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) { onAlignedDepthCameraInfo(*cam, msg); });
        }
        if (!cam->yolo_detections_topic.empty()) {
            cam->sub_yolo = this->create_subscription<vision_msgs::msg::Detection2DArray>(
                cam->yolo_detections_topic, rclcpp::QoS(10),
                [this, cam](const vision_msgs::msg::Detection2DArray::ConstSharedPtr& msg) {
                    cam->yolo_ring.push_back(msg);
                    while (cam->yolo_ring.size() > (yolo_scan_leaf_offset_auto_ ? 28u : 6u)) cam->yolo_ring.pop_front();
                    if (yolo_leaf_sync_) resolvePendingLeaves(*cam);
                    if (yolo_scan_leaf_) resolveScanLeaves(*cam);
                });
            cam->pub_semantic_leaves = this->create_publisher<sensor_msgs::msg::PointCloud2>(
                "/sins/" + name + "/semantic_leaves", qos);
            if (yolo_leaf_sync_image_offset_) {
                cam->pub_image_offset = this->create_publisher<std_msgs::msg::Float64>("/sins/" + name + "/image_time_offset", rclcpp::QoS(1).transient_local().reliable());
                publishImageOffset(*cam);
            }
        }
        if (!cam->yolo_mask_topic.empty()) {
            cam->sub_yolo_mask = this->create_subscription<sensor_msgs::msg::Image>(
                cam->yolo_mask_topic, yolo_mask_reliable_ ? rclcpp::QoS(3).reliable() : rclcpp::SensorDataQoS(),
                [this, cam](const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
                    cam->yolo_mask_ring.push_back(msg);
                    while (cam->yolo_mask_ring.size() > (yolo_scan_leaf_offset_auto_ ? 28u : 6u)) cam->yolo_mask_ring.pop_front();
                    if (yolo_leaf_sync_) resolvePendingLeaves(*cam);
                    if (yolo_scan_leaf_) resolveScanLeaves(*cam);
                });
        }
        // Semantic ground works on BOTH depth paths (per-pixel masking of the
        // aligned image, or per-point projection of a native cloud onto the
        // mask) — see ground_mask_topic's own comment.
        if (!cam->ground_mask_topic.empty()) {
            cam->sub_ground_mask = this->create_subscription<sensor_msgs::msg::Image>(
                cam->ground_mask_topic, rclcpp::SensorDataQoS(),
                [this, cam](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { onGroundMask(*cam, msg); });
            cam->pub_ground_points = this->create_publisher<sensor_msgs::msg::PointCloud2>(
                "/sins/" + name + "/semantic_ground_points", qos);
        }

        // transient_local — matches what the RealSense driver (and this
        // bag, which recorded the SAME offered QoS) actually publishes this
        // topic with: exactly once, a latched static fact, not a stream
        // (see calibration_icp_node.cpp's own onDepthToColorExtrinsics
        // subscription for the full reasoning — same fix, same topic kind).
        // A plain volatile QoS(1) here meant a late-joining subscriber (any
        // restart of this node after the bag's own single send for the
        // current loop) could wait up to a full bag loop before this
        // arrived, during which finishDepthCloud() fell back to the
        // degraded ensureBaseDepthTf() path instead.
        cam->sub_depth_to_color_extrinsics = this->create_subscription<realsense2_camera_msgs::msg::Extrinsics>(
            cam->depth_to_color_extrinsics_topic, rclcpp::QoS(1).transient_local(),
            [this, cam](const realsense2_camera_msgs::msg::Extrinsics::ConstSharedPtr& msg) { onDepthToColorExtrinsics(*cam, msg); });

        cameras_.push_back(cam);
    }

    bool ensureStaticTf() {
        if (has_static_tf_) {
            return true;
        }
        try {
            // Zero timeout: tf_listener_ has no dedicated thread (see the
            // ctor), so any nonzero-timeout lookupTransform call can't
            // actually be serviced and just prints tf2_buffer's "Do not
            // call lookupTransform with a timeout..." warning instead of
            // waiting. This is called from every onLidarOdom callback
            // until it succeeds (has_static_tf_ latches true after), so at
            // ~10Hz a nonzero timeout here would spam that warning for
            // however long the static TF takes to appear.
            auto tf_stamped = tf_buffer_->lookupTransform(
                base_frame_, lidar_frame_, tf2::TimePointZero);
            Eigen::Quaterniond q(
                tf_stamped.transform.rotation.w, tf_stamped.transform.rotation.x,
                tf_stamped.transform.rotation.y, tf_stamped.transform.rotation.z);
            T_base_lidar_.setIdentity();
            T_base_lidar_.block<3, 3>(0, 0) = q.normalized().toRotationMatrix();
            T_base_lidar_(0, 3) = tf_stamped.transform.translation.x;
            T_base_lidar_(1, 3) = tf_stamped.transform.translation.y;
            T_base_lidar_(2, 3) = tf_stamped.transform.translation.z;
            has_static_tf_ = true;
            RCLCPP_INFO(this->get_logger(), "Cached static TF %s -> %s", base_frame_.c_str(), lidar_frame_.c_str());
        } catch (const tf2::TransformException& ex) {
            RCLCPP_WARN(this->get_logger(), "Waiting for static TF %s -> %s: %s",
                        base_frame_.c_str(), lidar_frame_.c_str(), ex.what());
        }
        return has_static_tf_;
    }

    // Same idea as ensureStaticTf(), for one camera's aligned-depth cloud
    // frame instead of lidar_frame_. That frame isn't known until the
    // first depth message from THAT camera arrives (it's whatever the
    // driver reports), so this is called from processAlignedDepth instead
    // of setupCamera(); once resolved for a given frame name it's assumed
    // rigid and never re-queried, same assumption ensureStaticTf() makes.
    bool ensureBaseDepthTf(CameraStream& cam, const std::string& depth_frame) {
        if (cam.has_base_depth_tf && cam.cached_depth_frame == depth_frame) {
            return true;
        }
        try {
            auto tf_stamped = tf_buffer_->lookupTransform(
                base_frame_, depth_frame, tf2::TimePointZero);
            Eigen::Quaterniond q(
                tf_stamped.transform.rotation.w, tf_stamped.transform.rotation.x,
                tf_stamped.transform.rotation.y, tf_stamped.transform.rotation.z);
            cam.T_base_depth.setIdentity();
            cam.T_base_depth.block<3, 3>(0, 0) = q.normalized().toRotationMatrix();
            cam.T_base_depth(0, 3) = tf_stamped.transform.translation.x;
            cam.T_base_depth(1, 3) = tf_stamped.transform.translation.y;
            cam.T_base_depth(2, 3) = tf_stamped.transform.translation.z;
            cam.has_base_depth_tf = true;
            cam.cached_depth_frame = depth_frame;
            RCLCPP_INFO(this->get_logger(), "Cached static TF %s -> %s", base_frame_.c_str(), depth_frame.c_str());
        } catch (const tf2::TransformException& ex) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "Waiting for static TF %s -> %s: %s", base_frame_.c_str(), depth_frame.c_str(), ex.what());
        }
        return cam.has_base_depth_tf;
    }

    // Per-camera equivalent of ensureBaseDepthTf, but sourced from
    // calibration instead of the robot's own URDF/bag TF chain: looks up
    // lidar_frame_ -> cam.refined_camera_frame (e.g. "front_camera_refined"),
    // published by the calibration_icp_node instance dedicated to THIS
    // camera (see run_detector.launch.py, one instance per camera_names_
    // entry). This is what actually aligns each camera's depth cloud with
    // the LiDAR cloud for the global-frame crop/registry-strip in
    // processAlignedDepth — T_base_depth (the raw TF chain) is only the
    // fallback used before this is ready. Cached once resolved, same
    // "rigid enough, don't re-query every callback" tradeoff
    // ensureBaseDepthTf makes; a running calibration_icp_node in periodic
    // recalibration mode would need this invalidated to pick up a refined
    // estimate, which isn't done here (out of scope for now — the initial
    // ICP convergence is what this pipeline depends on being correct).
    bool ensureCameraCalibrationTf(CameraStream& cam) {
        if (cam.has_lidar_camera_tf) {
            return true;
        }
        try {
            auto tf_stamped = tf_buffer_->lookupTransform(
                lidar_frame_, cam.refined_camera_frame, tf2::TimePointZero);
            Eigen::Quaterniond q(
                tf_stamped.transform.rotation.w, tf_stamped.transform.rotation.x,
                tf_stamped.transform.rotation.y, tf_stamped.transform.rotation.z);
            cam.T_lidar_camera.setIdentity();
            cam.T_lidar_camera.block<3, 3>(0, 0) = q.normalized().toRotationMatrix();
            cam.T_lidar_camera(0, 3) = tf_stamped.transform.translation.x;
            cam.T_lidar_camera(1, 3) = tf_stamped.transform.translation.y;
            cam.T_lidar_camera(2, 3) = tf_stamped.transform.translation.z;
            cam.has_lidar_camera_tf = true;
            RCLCPP_INFO(this->get_logger(), "Cached calibration TF %s -> %s for camera '%s'",
                        lidar_frame_.c_str(), cam.refined_camera_frame.c_str(), cam.name.c_str());
        } catch (const tf2::TransformException& ex) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "Waiting for calibration TF %s -> %s (camera '%s'): %s — falling back to raw TF chain",
                lidar_frame_.c_str(), cam.refined_camera_frame.c_str(), cam.name.c_str(), ex.what());
        }
        return cam.has_lidar_camera_tf;
    }

    // =====================================================================
    // Wall/floor points are stripped using wall_planes_global_/
    // floor_planes_global_, both populated externally by onWallMarkers()
    // below — see the file header for the full architecture.
    // =====================================================================

    // Within wall_removal_margin_ of a wall's plane AND within its in-plane extent (+ wall_removal_extent_margin_).
    // The plane alone is unbounded: every point within the margin of a wall's infinite EXTENSION was dropped too —
    // observed on a lab bag: a person standing still 5 m from a 3.6 m wall, on the line of its extension, lost
    // ~60% of their LiDAR points the moment that wall was registered, and with them their detection.
    bool isNearAnyWall(const Eigen::Vector3d& p_global) const {
        if (!wall_removal_enabled_) return false;   // wall_removal_enabled: see its own comment
        for (const auto& w : wall_planes_global_) {
            if (w.plane.distance(p_global) >= wall_removal_margin_) continue;
            const Eigen::Vector3d local = w.R.transpose() * (p_global - w.center);
            if (std::abs(local.y()) <= w.half_size.y() + wall_removal_extent_margin_ &&
                std::abs(local.z()) <= w.half_size.z() + wall_removal_extent_margin_)
                return true;
        }
        return false;
    }

    // "Height above ground" at a point, generalized to N floor planes (one
    // per camera — see the file header and onWallMarkers()): the MINIMUM
    // signedDistance across every plane. Per explicit request, the ground
    // is the UNION of the space below each camera's own plane, not a
    // single shared/merged one — taking the min is exactly that union: if
    // ANY plane's signedDistance is small/negative (the point is at/below
    // that camera's floor), the min captures it and the existing
    // "h < margin" crop test drops the point; a point only survives the
    // "too high above the ground" (roof) test when it's far above EVERY
    // plane, i.e. the min itself exceeds the roof offset. With exactly one
    // plane (the bootstrap, or only one camera ever finding a floor) this
    // reduces to the original single-plane behavior exactly.
    double heightAboveGround(const Eigen::Vector3d& p_global) const {
        if (ground_grid_) {                       // ground_model "grid": the height map, planes only outside it
            const double hg = ground_grid_->heightAbove(p_global);
            if (std::isfinite(hg)) return hg;
        }
        double h_min = std::numeric_limits<double>::infinity();
        for (const auto& plane : floor_planes_global_) {
            h_min = std::min(h_min, plane.signedDistance(p_global));
        }
        return h_min;
    }

    // Parses static_structures_node's own MarkerArray publish back into
    // wall_planes_global_/floor_planes_global_ — the async replacement for
    // this file's own former inline RANSAC. Mirrors
    // jo_detector/dynamicDetector's wallMarkersCB exactly (same
    // ns="wall_bbox" CUBE -> OBB parse), generalized to ALSO recover EVERY
    // camera's own floor plane, one per ns="floor" marker (static_structures_node
    // encodes each losslessly: orientation's local +Z axis is the plane
    // normal — see that file's own publishMarkers() — position is any
    // point on the plane, so d = -normal·position).
    void onWallMarkers(const visualization_msgs::msg::MarkerArray::ConstSharedPtr& msg) {
        std::vector<WallModel> new_walls;
        new_walls.reserve(msg->markers.size());
        std::vector<PlaneModel> new_floors;

        for (const auto& m : msg->markers) {
            if (m.action == visualization_msgs::msg::Marker::DELETEALL) continue;
            const Eigen::Quaterniond q(
                m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z);
            const Eigen::Matrix3d R = q.normalized().toRotationMatrix();
            const Eigen::Vector3d center(m.pose.position.x, m.pose.position.y, m.pose.position.z);

            if (m.ns == "wall_bbox") {
                WallModel wall;
                wall.plane.normal = R.col(0);  // rotation.col(0) = normal, by convention (see static_structures_node's WallBBox)
                wall.plane.d = -wall.plane.normal.dot(center);
                wall.center = center;
                wall.R = R;
                wall.half_size = 0.5 * Eigen::Vector3d(m.scale.x, m.scale.y, m.scale.z);
                new_walls.push_back(wall);
            } else if (m.ns == "floor") {
                // One marker per camera now (id = that camera's index in
                // static_structures_node's own cameras_) — collect all of them,
                // don't just keep the last one seen.
                PlaneModel plane;
                plane.normal = R.col(2);  // local +Z axis = the plane's normal (see static_structures_node)
                plane.d = -plane.normal.dot(center);
                new_floors.push_back(plane);
            }
        }

        if (static_min_age_ > 0.0) {   // chosen by stamp in selectStatic
            size_t k = 0;
            for (const auto& m : msg->markers) {
                if (m.action == visualization_msgs::msg::Marker::DELETEALL) {
                    if (stampSec(m.header.stamp) > 0.0) wall_hist_.push(stampSec(m.header.stamp), new_walls);
                } else if (m.ns == "floor") {
                    floor_hist_[m.id].push(stampSec(m.header.stamp), new_floors[k++]);
                }
            }
            return;
        }
        wall_planes_global_ = std::move(new_walls);
        // Only overwrite on an actual non-empty floor set — never revert to
        // the ground_height_ bootstrap just because a given publish
        // happened not to include any (shouldn't normally happen once at
        // least one camera has an estimate, but defensive all the same).
        if (!new_floors.empty()) {
            floor_planes_global_ = std::move(new_floors);
        }
    }

    // static_structures_min_age: the walls and floors for a cloud taken at t
    void selectStatic(double t) {
        if (static_min_age_ <= 0.0) return;
        const auto* w = wall_hist_.at(t, static_min_age_);
        if (w) wall_planes_global_ = *w; else wall_planes_global_.clear();
        std::vector<PlaneModel> floors;
        for (const auto& kv : floor_hist_)
            if (const auto* f = kv.second.at(t, static_min_age_)) floors.push_back(*f);
        if (!floors.empty()) floor_planes_global_ = std::move(floors);
    }

    void onDepthCameraInfo(CameraStream& cam, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
        cam.fx_depth = msg->k[0]; cam.fy_depth = msg->k[4]; cam.cx_depth = msg->k[2]; cam.cy_depth = msg->k[5];
        if (!cam.has_depth_camera_info) {
            cam.has_depth_camera_info = true;
            for (const auto& m : cam.held_depth) onDepthImage(cam, m);
            cam.held_depth.clear();
            RCLCPP_INFO(this->get_logger(), "[%s] Depth (raw) intrinsics: fx=%.3f fy=%.3f cx=%.3f cy=%.3f",
                        cam.name.c_str(), cam.fx_depth, cam.fy_depth, cam.cx_depth, cam.cy_depth);
        }
    }

    void onAlignedDepthCameraInfo(CameraStream& cam, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
        cam.fx_aligned = msg->k[0]; cam.fy_aligned = msg->k[4]; cam.cx_aligned = msg->k[2]; cam.cy_aligned = msg->k[5];
        cam.skew_aligned = msg->k[1];
        cam.dist_nonzero = false;
        if ((msg->distortion_model == "plumb_bob" || msg->distortion_model == "rational_polynomial") && msg->d.size() >= 5) {
            for (size_t i = 0; i < 5; ++i) { cam.dist_aligned[i] = msg->d[i]; cam.dist_nonzero |= msg->d[i] != 0.0; }
        cam.dist_r2_max = distortionR2Max(cam.dist_aligned);
            if (msg->distortion_model == "rational_polynomial" && msg->d.size() >= 8 && (msg->d[5] != 0.0 || msg->d[6] != 0.0 || msg->d[7] != 0.0))
                RCLCPP_WARN_ONCE(this->get_logger(), "[%s] rational_polynomial k4-k6 ignored by the scan leaf projection", cam.name.c_str());
        } else if (!msg->d.empty() && std::any_of(msg->d.begin(), msg->d.end(), [](double x) { return x != 0.0; })) {
            RCLCPP_WARN_ONCE(this->get_logger(), "[%s] distortion model '%s' not handled by the scan leaf projection (pinhole used)",
                             cam.name.c_str(), msg->distortion_model.c_str());
        }
        cam.aligned_width = static_cast<int>(msg->width); cam.aligned_height = static_cast<int>(msg->height);
        if (!cam.has_aligned_depth_camera_info) {
            cam.has_aligned_depth_camera_info = true;
            RCLCPP_INFO(this->get_logger(), "[%s] Depth (aligned) intrinsics (= color camera's): fx=%.3f fy=%.3f cx=%.3f cy=%.3f",
                        cam.name.c_str(), cam.fx_aligned, cam.fy_aligned, cam.cx_aligned, cam.cy_aligned);
        }
    }

    // See the file-level NOTE on this function: rotation is assumed
    // column-major (librealsense's rs2_extrinsics convention); if a
    // camera's rebroadcast TF looks mirrored/wrong, transpose it here.
    void onDepthToColorExtrinsics(CameraStream& cam, const realsense2_camera_msgs::msg::Extrinsics::ConstSharedPtr& msg) {
        if (cam.has_extrinsics) {
            return;  // static, only needs to be broadcast once
        }
        Eigen::Matrix3d R;
        R << msg->rotation[0], msg->rotation[3], msg->rotation[6],
             msg->rotation[1], msg->rotation[4], msg->rotation[7],
             msg->rotation[2], msg->rotation[5], msg->rotation[8];
        Eigen::Quaterniond q(R);
        q.normalize();

        // The message's own R,t map a DEPTH-frame point into the COLOR
        // frame: p_color = R p_depth + t (see CameraStream::T_color_depth's
        // own comment).
        cam.T_color_depth.setIdentity();
        cam.T_color_depth.block<3, 3>(0, 0) = q.toRotationMatrix();
        cam.T_color_depth(0, 3) = msg->translation[0];
        cam.T_color_depth(1, 3) = msg->translation[1];
        cam.T_color_depth(2, 3) = msg->translation[2];
        cam.has_depth_color_matrix = true;

        // A TF message (parent=depth_optical, child=color_optical) carries
        // the child's pose in the parent, i.e. p_parent = T * p_child =
        // p_depth = T * p_color: the INVERSE of the matrix above. (Publishing
        // the message's numbers as-is, as an earlier version did, put the
        // ~5.9 cm baseline on the wrong side; this now agrees with the
        // RealSense driver's own depth->color TF that the robot/bag already
        // broadcasts, instead of fighting it.)
        const Eigen::Matrix4d T_depth_color_tf = cam.T_color_depth.inverse();
        const Eigen::Quaterniond q_tf(Eigen::Matrix3d(T_depth_color_tf.block<3, 3>(0, 0)));
        geometry_msgs::msg::TransformStamped tf_msg;
        tf_msg.header.stamp = this->now();
        tf_msg.header.frame_id = cam.depth_optical_frame;
        tf_msg.child_frame_id = cam.color_optical_frame;
        tf_msg.transform.translation.x = T_depth_color_tf(0, 3);
        tf_msg.transform.translation.y = T_depth_color_tf(1, 3);
        tf_msg.transform.translation.z = T_depth_color_tf(2, 3);
        tf_msg.transform.rotation.w = q_tf.w();
        tf_msg.transform.rotation.x = q_tf.x();
        tf_msg.transform.rotation.y = q_tf.y();
        tf_msg.transform.rotation.z = q_tf.z();
        static_tf_broadcaster_->sendTransform(tf_msg);

        cam.has_extrinsics = true;
        RCLCPP_INFO(this->get_logger(), "[%s] Published static TF %s -> %s from depth<->color extrinsics",
                    cam.name.c_str(), cam.depth_optical_frame.c_str(), cam.color_optical_frame.c_str());
    }

    static Eigen::Matrix4d odomToGlobalBase(const nav_msgs::msg::Odometry::ConstSharedPtr& odom) {
        Eigen::Quaterniond q(
            odom->pose.pose.orientation.w, odom->pose.pose.orientation.x,
            odom->pose.pose.orientation.y, odom->pose.pose.orientation.z);
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.block<3, 3>(0, 0) = q.normalized().toRotationMatrix();
        T(0, 3) = odom->pose.pose.position.x;
        T(1, 3) = odom->pose.pose.position.y;
        T(2, 3) = odom->pose.pose.position.z;
        return T;
    }

    // Acquired only — see file header. Nothing consumes this yet; the
    // future UV-map detection stage (phase 2) will subscribe to each
    // camera's depth_topic directly itself rather than go through this
    // node, this is just here so the wiring/config exists and the image is
    // known to decode correctly end to end.
    void onRawDepth(CameraStream& cam, const sensor_msgs::msg::Image::ConstSharedPtr& depth_msg) {
        if (!cam.logged_first_raw_depth) {
            cam.logged_first_raw_depth = true;
            RCLCPP_INFO(this->get_logger(), "[%s] First raw depth frame received (%ux%u, %s) — acquired, not processed here",
                        cam.name.c_str(), depth_msg->width, depth_msg->height, depth_msg->encoding.c_str());
        }
    }

    // mono8, 0/255 — see ground_mask_topic's own comment. Stored as-is;
    // matched against whichever aligned-depth frame processAlignedDepth
    // next receives, not this exact one (best-effort, see file header).
    void onGroundMask(CameraStream& cam, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
        try {
            cam.latest_ground_mask = cv_bridge::toCvCopy(msg, "mono8")->image;
            cam.has_ground_mask = true;
        } catch (const std::exception& ex) {
            RCLCPP_ERROR(this->get_logger(), "[%s] Ground mask cv_bridge conversion failed: %s", cam.name.c_str(), ex.what());
        }
    }

    // Global-frame transform for THIS camera's aligned-depth-frame points —
    // factored out of finishDepthCloud (still its only other caller) so
    // publishGroundPoints() can place semantic-ground points in the exact
    // same global frame as depth_final without re-deriving this camera's
    // calibration a second, possibly-drifting way. See finishDepthCloud's
    // own (unchanged) comment for the full reasoning behind this specific
    // composition — not repeated here.
    bool computeGlobalDepthTransform(CameraStream& cam, const std::string& frame_id,
                                      bool is_native_depth_frame, Eigen::Matrix4d& T_global_depth, double stamp = -1.0) {
        const bool have_depth_color_tf = !is_native_depth_frame || cam.has_depth_color_matrix;
        const bool have_calibration_tf = calibration_enabled_ && have_depth_color_tf &&
            ensureStaticTf() && ensureCameraCalibrationTf(cam);
        // Calibration is enabled but not applied this frame: the fallback
        // below silently uses the raw URDF/bag TF chain, and points from
        // this camera then do NOT line up with the (calibrated) LiDAR
        // cloud — normally only for the first moments after startup, but
        // it must never be invisible. The missing-calibration-TF case is
        // already warned inside ensureCameraCalibrationTf(); the missing
        // depth<->color extrinsic (native-cloud path only) had no log.
        if (calibration_enabled_ && !have_depth_color_tf) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "[%s] calibration enabled but NOT applied: native depth cloud needs the depth<->color extrinsic "
                "(%s), not received yet — using the raw TF chain, depth will not be aligned with the LiDAR until it arrives",
                cam.name.c_str(), cam.depth_to_color_extrinsics_topic.c_str());
        }
        const bool have_global_tf = has_odom_ &&
            (have_calibration_tf || ensureBaseDepthTf(cam, frame_id));
        if (!have_global_tf) {
            return false;
        }
        Eigen::Matrix4d T_lidar_frame = cam.T_lidar_camera;
        if (is_native_depth_frame && have_calibration_tf) {
            // p_lidar = T_lidar_camera * p_color = T_lidar_camera * T_color_depth * p_depth
            T_lidar_frame = Eigen::Matrix4d(T_lidar_frame * cam.T_color_depth);
        }
        const Eigen::Matrix4d T_global_base = poseAt(stamp);
        T_global_depth = have_calibration_tf
            ? Eigen::Matrix4d(T_global_base * T_base_lidar_ * T_lidar_frame)
            : Eigen::Matrix4d(T_global_base * cam.T_base_depth);
        return true;
    }

    // floor_cloud: points processAlignedDepth already deprojected AND found
    // masked 255 in cam.latest_ground_mask — this just transforms them into
    // global_frame_ (same convention as depth_processed, see the file
    // header) and publishes, no further crop (the mask already decided
    // "this is ground", unlike depth_processed's own geometric height/wall
    // test). No-op if this camera has no ground_mask_topic configured
    // (pub_ground_points null) or nothing survived the mask this frame.
    void publishGroundPoints(CameraStream& cam, pcl::PointCloud<pcl::PointXYZ>& floor_cloud,
                              const builtin_interfaces::msg::Time& stamp, const std::string& frame_id,
                              bool is_native_depth_frame) {
        if (!cam.pub_ground_points || floor_cloud.points.empty()) {
            return;
        }
        Eigen::Matrix4d T_global_depth;
        if (!computeGlobalDepthTransform(cam, frame_id, is_native_depth_frame, T_global_depth, stampSec(stamp))) {
            return;
        }
        pcl::PointCloud<pcl::PointXYZ> global_cloud;
        global_cloud.points.reserve(floor_cloud.points.size());
        for (const auto& pt : floor_cloud.points) {
            const Eigen::Vector4d p_global4 = T_global_depth * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
            global_cloud.points.emplace_back(
                static_cast<float>(p_global4(0)), static_cast<float>(p_global4(1)), static_cast<float>(p_global4(2)));
        }
        global_cloud.width = static_cast<uint32_t>(global_cloud.points.size());
        global_cloud.height = 1;
        sensor_msgs::msg::PointCloud2 out;
        pcl::toROSMsg(global_cloud, out);
        out.header.stamp = stamp;
        out.header.frame_id = global_frame_;
        cam.pub_ground_points->publish(out);
    }

    void processAlignedDepth(CameraStream& cam, const sensor_msgs::msg::Image::ConstSharedPtr& depth_msg) {
        if (!cam.has_aligned_depth_camera_info) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
                "[%s] No camera_info yet on %s, skipping aligned depth frame",
                cam.name.c_str(), cam.aligned_depth_camera_info_topic.c_str());
            return;
        }

        cv::Mat depth_image;
        try {
            depth_image = cv_bridge::toCvShare(depth_msg)->image;
        } catch (const std::exception& ex) {
            RCLCPP_ERROR(this->get_logger(), "[%s] Aligned depth cv_bridge conversion failed: %s", cam.name.c_str(), ex.what());
            return;
        }

        const bool is_u16 = depth_image.type() == CV_16UC1;
        const bool is_f32 = depth_image.type() == CV_32FC1;
        if (!is_u16 && !is_f32) {
            RCLCPP_ERROR(this->get_logger(), "[%s] Unsupported aligned depth encoding (need 16UC1 or 32FC1)", cam.name.c_str());
            return;
        }

        pcl::PointCloud<pcl::PointXYZ> cloud;
        cloud.points.reserve((depth_image.rows / depth_skip_) * (depth_image.cols / depth_skip_));

        // Only meaningful when both true: a mask exists AND is the exact
        // same resolution as this depth frame (aligned depth lives in the
        // color pixel grid — see file header — and so does
        // segmentation_mask, since it's run on that same camera's color
        // image; a size mismatch means something upstream reconfigured
        // without the other, so skip rather than index out of bounds/wrong).
        const bool have_mask = cam.pub_ground_points && cam.has_ground_mask &&
            cam.latest_ground_mask.rows == depth_image.rows && cam.latest_ground_mask.cols == depth_image.cols;
        if (cam.pub_ground_points && cam.has_ground_mask && !have_mask) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "[%s] ground mask size (%dx%d) != aligned depth size (%dx%d), skipping semantic ground points this frame",
                cam.name.c_str(), cam.latest_ground_mask.cols, cam.latest_ground_mask.rows,
                depth_image.cols, depth_image.rows);
        }
        pcl::PointCloud<pcl::PointXYZ> floor_cloud;

        for (int y = 0; y < depth_image.rows; y += depth_skip_) {
            for (int x = 0; x < depth_image.cols; x += depth_skip_) {
                double z = 0.0;
                if (is_u16) {
                    const uint16_t d = depth_image.at<uint16_t>(y, x);
                    if (d == 0) continue;
                    z = static_cast<double>(d) / depth_scale_;
                } else {
                    const float d = depth_image.at<float>(y, x);
                    if (!std::isfinite(d) || d <= 0.0f) continue;
                    z = static_cast<double>(d);
                }
                if (z < cam.depth_min || z > cam.depth_max) continue;

                // Aligned depth's own (= this camera's color) intrinsics —
                // never the raw depth sensor's fx_depth/cx_depth/etc, and
                // never another camera's.
                pcl::PointXYZ pt;
                pt.x = static_cast<float>((static_cast<double>(x) - cam.cx_aligned) * z / cam.fx_aligned);
                pt.y = static_cast<float>((static_cast<double>(y) - cam.cy_aligned) * z / cam.fy_aligned);
                pt.z = static_cast<float>(z);
                cloud.points.push_back(pt);

                if (have_mask && cam.latest_ground_mask.at<uint8_t>(y, x) >= 128) {
                    floor_cloud.points.push_back(pt);
                }
            }
        }

        // Aligned depth lives in the color camera's pixel grid, so its
        // points are expressed in the color optical frame, not the depth
        // sensor's own — use the driver-reported frame_id when present
        // (it should already say so), falling back to this camera's
        // configured color_optical_frame otherwise.
        const std::string frame_id = !depth_msg->header.frame_id.empty() ? depth_msg->header.frame_id : cam.color_optical_frame;
        // YOLO leaves on this path too (they were built only for native clouds: a camera fed by an aligned-depth IMAGE,
        // e.g. the robot's compressedDepth topic, never had any) — gated by yolo_leaf_aligned_path
        if (yolo_leaf_aligned_path_ && cam.pub_semantic_leaves) {
            if (yolo_leaf_sync_) {
                cam.pending_leaf_frames.push_back({cloud, depth_msg->header.stamp, frame_id, false});
                resolvePendingLeaves(cam);
            } else {
                publishSemanticLeaves(cam, cloud, depth_msg->header.stamp, frame_id, false);
            }
        }
        finishDepthCloud(cam, cloud, depth_msg->header.stamp, frame_id, /*is_native_depth_frame=*/false);
        publishGroundPoints(cam, floor_cloud, depth_msg->header.stamp, frame_id, /*is_native_depth_frame=*/false);
    }

    // Alternative to processAlignedDepth() above, when
    // aligned_depth_cloud_topic is set (see setupCamera): the upstream
    // driver has already deprojected depth into a PointCloud2 (e.g. a
    // RealSense driver's own "<name>/camera/depth/color/points"), so there's
    // no image to decode or intrinsics to apply — pcl::fromROSMsg extracts
    // just the x/y/z fields it needs, silently ignoring any extra ones
    // (e.g. an rgb field) the source cloud may carry. Only real added work
    // is the depth_min_/depth_max_ range filter processAlignedDepth's own
    // per-pixel loop would otherwise have applied — everything else is
    // shared via finishDepthCloud.
    static double stampSec(const builtin_interfaces::msg::Time& t) { return t.sec + t.nanosec * 1e-9; }

    // depth_from_image: 16UC1 depth image -> the cloud the camera driver would publish (depth_optical_frame, invalid pixels left out)
    void onDepthImage(CameraStream& cam, const sensor_msgs::msg::Image::ConstSharedPtr& img) {
        if (!cam.has_depth_camera_info) {
            cam.held_depth.push_back(img);
            while (cam.held_depth.size() > 5) cam.held_depth.pop_front();
            return;
        }
        if (img->encoding != "16UC1" && img->encoding != "mono16") {
            RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "[%s] depth_from_image: encoding %s not handled",
                                  cam.name.c_str(), img->encoding.c_str());
            return;
        }
        const uint32_t st = static_cast<uint32_t>(cam.depth_image_stride);
        auto out = std::make_shared<sensor_msgs::msg::PointCloud2>();
        out->header = img->header;
        if (cam.depth_time_offset != 0.0)
            out->header.stamp = rclcpp::Time(img->header.stamp) + rclcpp::Duration::from_nanoseconds(static_cast<int64_t>(std::llround(cam.depth_time_offset * 1e9)));
        out->fields.resize(3);
        for (size_t i = 0; i < 3; ++i) {
            out->fields[i].name = std::string(1, static_cast<char>('x' + i));
            out->fields[i].offset = static_cast<uint32_t>(4 * i);
            out->fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
            out->fields[i].count = 1;
        }
        out->is_bigendian = false;
        out->is_dense = true;
        out->point_step = 12;
        out->height = 1;
        out->data.resize(static_cast<size_t>((img->width + st - 1) / st) * ((img->height + st - 1) / st) * 12);
        size_t n = 0;
        for (uint32_t v = 0; v < img->height; v += st) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(img->data.data() + static_cast<size_t>(v) * img->step);
            for (uint32_t u = 0; u < img->width; u += st) {
                if (!row[u]) continue;
                const float z = static_cast<float>(static_cast<float>(row[u]) / static_cast<float>(depth_scale_));
                const float p[3] = {static_cast<float>((static_cast<double>(u) - cam.cx_depth) * z / cam.fx_depth),
                                    static_cast<float>((static_cast<double>(v) - cam.cy_depth) * z / cam.fy_depth), z};
                std::memcpy(out->data.data() + 12 * n, p, 12);
                ++n;
            }
        }
        out->data.resize(12 * n);
        out->width = static_cast<uint32_t>(n);
        out->row_step = static_cast<uint32_t>(12 * n);
        onNativeDepthArrival(cam, out);
    }

    void onNativeDepthArrival(CameraStream& cam, const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) {
        if (!depth_process_on_scan_trigger_) {
            onNativeDepthCloud(cam, msg);
            return;
        }
        if (!cam.native_ring.empty() && stampSec(msg->header.stamp) < stampSec(cam.native_ring.back()->header.stamp) - 1.0) {
            cam.native_ring.clear();  // clock jumped back (bag loop)
            cam.native_targets.clear();
            cam.native_target_since.clear();
            cam.last_processed_native_stamp = -1e9;
        }
        cam.native_ring.push_back(msg);
        ++cam.native_arrived;
        cam.native_last_arrival = std::chrono::steady_clock::now();
        while (cam.native_ring.size() > (depth_pair_by_stamp_ || depth_frame_before_scan_ > 0.0 ? 12u : 6u)) cam.native_ring.pop_front();
        resolveNativeTargets(cam);
    }

    // A LiDAR scan arrived: every native-cloud camera will process the frame closest to its stamp,
    // as soon as a frame at/after that stamp exists (camera clouds arrive ~30 ms after their stamp).
    // per camera: [frame age at processing start, processing time] samples, logged as medians every 10 s
    std::map<std::string, std::vector<std::array<double, 3>>> cam_timing_;
    void noteCamTiming(CameraStream& cam, double age_ms, double proc_ms, size_t pts) {
        auto& v = cam_timing_[cam.name];
        v.push_back({age_ms, proc_ms, static_cast<double>(pts)});
        if (v.size() < 50) return;
        auto med = [&v](int k) { std::vector<double> x; for (const auto& a : v) x.push_back(a[k]);
                                 std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end()); return x[x.size() / 2]; };
        RCLCPP_INFO(this->get_logger(), "[%s] camera timing (median of %zu frames): frame age at start %.1f ms, processing %.1f ms, %.0f input points; clouds arrived so far %zu",
                    cam.name.c_str(), v.size(), med(0), med(1), med(2), cam.native_arrived);
        v.clear();
    }

    void queueDepthTargets(const builtin_interfaces::msg::Time& scan_stamp) {
        if (!depth_process_on_scan_trigger_) return;
        const double t = stampSec(scan_stamp);
        for (auto& cam : cameras_) {
            if (cam->aligned_depth_cloud_topic.empty()) continue;
            if (!cam->native_targets.empty() && t < cam->native_targets.back() - 1.0) { cam->native_targets.clear(); cam->native_target_since.clear(); }
            cam->native_targets.push_back(t);
            while (cam->native_targets.size() > (depth_wait_while_arriving_ ? 10u : 4u)) cam->native_targets.pop_front();
            cam->native_target_since.push_back(std::chrono::steady_clock::now());
            while (cam->native_target_since.size() > cam->native_targets.size()) cam->native_target_since.pop_front();
            resolveNativeTargets(*cam);
        }
    }

    // depth_frame_before_scan (see the parameter's own comment)
    void resolveBeforeScan(CameraStream& cam) {
        while (!cam.native_targets.empty()) {
            const double target = cam.native_targets.front();
            sensor_msgs::msg::PointCloud2::ConstSharedPtr best;
            bool newer = false;
            double prev = 0.0, gap = 0.0;      // shortest of the last gaps between frames, up to the scan
            for (const auto& m : cam.native_ring) {
                const double s = stampSec(m->header.stamp);
                if (s > target + 1e-4) { newer = true; break; }
                if (prev > 0.0 && s > prev && (gap == 0.0 || s - prev < gap)) gap = s - prev;
                prev = s;
                best = m;
            }
            const bool settled = newer || (best && gap > 0.0 && prev + 0.8 * gap > target);   // no other frame can lie between it and the scan
            const double held = std::chrono::duration<double>(std::chrono::steady_clock::now() - cam.native_target_since.front()).count();
            if (!settled && held < depth_frame_grace_sec_) return;      // looked at again by depth_grace_timer_ or by the next frame
            cam.native_targets.pop_front();
            cam.native_target_since.pop_front();
            const bool use = best && target - prev <= depth_frame_before_scan_ + 1e-4;
            sensor_msgs::msg::TimeReference ref;
            ref.header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(target * 1e9)));
            ref.source = cam.name;
            if (use) ref.time_ref = best->header.stamp;
            cam.pub_scan_frame->publish(ref);
            if (use && prev != cam.last_processed_native_stamp) {
                cam.last_processed_native_stamp = prev;
                onNativeDepthCloud(cam, best);
            }
        }
    }

    // no frame is coming for this scan (see depth_wait_while_arriving)
    bool giveUpScan(const CameraStream& cam, double newest, double target) const {
        if (!depth_wait_while_arriving_) return newest < target - depth_trigger_max_wait_sec_;
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - cam.native_last_arrival).count() > depth_silence_sec_;
    }

    void resolveNativeTargets(CameraStream& cam) {
        if (depth_frame_before_scan_ > 0.0) { resolveBeforeScan(cam); return; }
        while (!cam.native_targets.empty() && !cam.native_ring.empty()) {
            const double target = cam.native_targets.front();
            if (depth_pair_by_stamp_) {
                const auto& ring = cam.native_ring;
                size_t j = 0;
                for (; j < ring.size(); ++j) {
                    const double s = stampSec(ring[j]->header.stamp);
                    if (s >= target) break;
                    double gap = 0.0;   // shortest of the last 4 gaps up to this frame (none known: no early choice)
                    for (size_t i = j; i > 0 && j - i < 4; --i) {
                        const double g = stampSec(ring[i]->header.stamp) - stampSec(ring[i - 1]->header.stamp);
                        if (g > 0.0 && (gap == 0.0 || g < gap)) gap = g;
                    }
                    if (depth_trigger_early_ && j >= 2 && target - s <= 0.5 * gap) break;
                }
                if (j == ring.size()) {   // not settled yet
                    if (giveUpScan(cam, stampSec(ring.back()->header.stamp), target)) { cam.native_targets.pop_front(); continue; }
                    break;
                }
                auto best = ring[j];
                if (j > 0 && std::abs(stampSec(ring[j - 1]->header.stamp) - target) < std::abs(stampSec(best->header.stamp) - target)) best = ring[j - 1];
                cam.native_targets.pop_front();
                const double bs = stampSec(best->header.stamp);
                if (depth_wait_while_arriving_ && std::abs(bs - target) > depth_trigger_max_wait_sec_) continue;
                if (bs != cam.last_processed_native_stamp) {
                    cam.last_processed_native_stamp = bs;
                    onNativeDepthCloud(cam, best);
                }
                continue;
            }
            const double newest = stampSec(cam.native_ring.back()->header.stamp);
            // depth_trigger_early: the newest frame is before the scan but within half a camera period of it, so the
            // next frame (one period later) cannot be nearer: process now instead of waiting a whole period for it
            const double half_period = depth_trigger_early_ ? 0.5 * minPeriod(cam.native_ring) : 0.0;
            if (newest >= target || (half_period > 0.0 && target - newest <= half_period)) {
                sensor_msgs::msg::PointCloud2::ConstSharedPtr best = cam.native_ring.front();
                double best_dt = std::abs(stampSec(best->header.stamp) - target);
                for (const auto& m : cam.native_ring) {
                    const double dt = std::abs(stampSec(m->header.stamp) - target);
                    if (dt < best_dt) { best_dt = dt; best = m; }
                }
                cam.native_targets.pop_front();
                const double bs = stampSec(best->header.stamp);
                if (depth_wait_while_arriving_ && std::abs(bs - target) > depth_trigger_max_wait_sec_) continue;
                if (bs != cam.last_processed_native_stamp) {
                    cam.last_processed_native_stamp = bs;
                    onNativeDepthCloud(cam, best);
                }
            } else if (giveUpScan(cam, newest, target)) {
                cam.native_targets.pop_front();  // no frame is coming for this scan
            } else {
                break;
            }
        }
    }

    // YOLO 2D detections -> 3D leaves. Every native depth point is projected onto the colour image (depth -> colour
    // extrinsic, colour intrinsics); the points inside a detection's box, inflated by yolo_leaf_box_inflate (the YOLO frame
    // is older than the depth frame by a few tens of ms and the object moved), form its candidate cluster; only the
    // DOMINANT DEPTH CLUSTER is kept — the box's own depth histogram (binned by yolo_leaf_depth_bin), starting at
    // its mode (peak bin) and expanding outward until the point density drops below yolo_leaf_valley_fraction of
    // the peak's own count (a VALLEY, not a fixed distance — see below for why), capped by
    // yolo_leaf_depth_tolerance as an absolute safety bound — so a wall or boxes sharing the same rectangle are
    // left out. This used to anchor on the single NEAREST depth (as jo_detector does) — correct for the
    // common case (the detected object is the closest thing in its own box) but systematically wrong for a
    // PARTIALLY-OCCLUDED detection (visible through/around something nearer within the same inflated box, e.g. a
    // person behind boxes): the nearest-depth anchor would lock onto the occluder's own surface every time,
    // silently losing the actual detection's semantic leaf even though YOLO classified it correctly. The mode
    // (and the valley-bounded window around it) is a much better proxy for "the object this box was actually
    // drawn around", since a correctly classified detection's own pixels dominate its box even when some of the
    // occluder's nearer pixels are unavoidably included too.
    //
    // Output: global_frame points with the detection's track id AND class (as class_idx, an index into coco_class_names_ so it fits a PointCloud2 field —
    // see coco_class_to_idx_'s own comment), published on every depth frame (empty if there is none, so consumers
    // can tell). The track id is a LOCAL, SAME-MESSAGE key only — grouping points into one leaf per detection — it
    // is not meant to, and does not need to, survive past dbscan_detector_node's onLeaves(): identity across ticks
    // and across cameras is the 3D tracker's own job (position/motion in global_frame, camera-agnostic by
    // construction), not something built out of a 2D per-camera ByteTrack id that changes the moment an object
    // crosses from one camera's field of view into the other's.
    // Depth-histogram MODE, not nearest-depth (see publishSemanticLeaves's own comment on why): the DOMINANT
    // depth cluster (most points, binned by yolo_leaf_depth_bin_) within a set of candidate points that are
    // already known to belong to one detection/instance in IMAGE SPACE — a box-crop's foreground split, or a
    // mask label's own reprojected points. Shared by both yolo_leaf_method branches because both need it: a
    // box crop can contain an occluder's own nearer pixels alongside the detected object's; a per-pixel mask,
    // even though it is already pixel-exact in image space, has no such guarantee in DEPTH — at a silhouette
    // edge, a background point (behind the object) can reproject into the mask's own 2D footprint purely from
    // depth<->color sensor parallax (different viewpoints, same scene), despite never actually being part of
    // that instance. Valley-bounded expansion from the mode bin, not a fixed +/- window: it follows the real
    // SHAPE of the depth distribution, stopping at the first near-empty bin (density below
    // yolo_leaf_valley_fraction_ of the peak) — i.e. the actual gap between the object and whatever's adjacent
    // to it in depth, however close that gap is, while keeping the object's own full extent if it's genuinely
    // deep (points stay dense all the way through, no valley to stop at). yolo_leaf_depth_tolerance_ remains an
    // absolute safety cap on top, in case a noisy/sparse histogram never finds a clean valley.
    std::pair<float, float> depthModeValleyWindow(const std::vector<float>& depths, const std::vector<float>* us = nullptr,
                                                  double box_width = 0.0, double depth_max = -1.0) const {
        if (depth_max < 0.0) depth_max = depth_max_;
        // nearest-cluster rule only for a leaf made mostly of LiDAR points beyond the depth range (sparse returns
        // of a far object); a leaf inside the depth range keeps the most populated cluster (dense depth)
        const bool nearest = yolo_leaf_nearest_cluster_ &&
            2 * std::count_if(depths.begin(), depths.end(), [depth_max](float d) { return d > depth_max; }) > static_cast<long>(depths.size());
        const float dmin = *std::min_element(depths.begin(), depths.end());
        const float dmax = *std::max_element(depths.begin(), depths.end());
        const int nBins = std::max(1, static_cast<int>(std::ceil((dmax - dmin) / static_cast<float>(yolo_leaf_depth_bin_))) + 1);
        std::vector<int> hist(static_cast<size_t>(nBins), 0);
        for (float d : depths) {
            int bin = static_cast<int>((d - dmin) / static_cast<float>(yolo_leaf_depth_bin_));
            bin = std::min(std::max(bin, 0), nBins - 1);
            ++hist[static_cast<size_t>(bin)];
        }
        int bestBin = 0;
        for (int i = 1; i < nBins; ++i) if (hist[static_cast<size_t>(i)] > hist[static_cast<size_t>(bestBin)]) bestBin = i;
        const int valleyFloor = std::max(1, static_cast<int>(std::ceil(hist[static_cast<size_t>(bestBin)] * yolo_leaf_valley_fraction_)));
        int lo = bestBin, hi = bestBin;
        bool found = false;
        if (nearest) {
            // the nearest valley-bounded depth cluster with at least yolo_leaf_min_points points, instead of the
            // most populated one: the detected object is in FRONT of whatever shows around it in its 2D box, and
            // for a thin object (a bike at 10+ m, ~20 LiDAR returns) the wall behind it has more points than it
            for (int s = 0; s < nBins;) {
                if (hist[static_cast<size_t>(s)] < valleyFloor) { ++s; continue; }
                int e = s, n = 0, peak = s;
                while (e < nBins && hist[static_cast<size_t>(e)] >= valleyFloor) {
                    n += hist[static_cast<size_t>(e)];
                    if (hist[static_cast<size_t>(e)] > hist[static_cast<size_t>(peak)]) peak = e;
                    ++e;
                }
                // ...that also spans at least yolo_leaf_min_box_coverage of the box width in the image: the
                // detected object fills its own box sideways, a narrower thing in front of it (a bollard before a
                // parked bike) does not
                bool wide = true;
                if (us && box_width > 0.0) {
                    const float zlo = dmin + static_cast<float>(s) * static_cast<float>(yolo_leaf_depth_bin_);
                    const float zhi = dmin + static_cast<float>(e) * static_cast<float>(yolo_leaf_depth_bin_);
                    float umin = std::numeric_limits<float>::max(), umax = std::numeric_limits<float>::lowest();
                    for (size_t q = 0; q < depths.size(); ++q)
                        if (depths[q] >= zlo && depths[q] < zhi) { umin = std::min(umin, (*us)[q]); umax = std::max(umax, (*us)[q]); }
                    wide = umax - umin >= yolo_leaf_min_box_coverage_ * box_width;
                }
                if (n >= yolo_leaf_min_points_ && wide) { bestBin = peak; lo = s; hi = e - 1; found = true; break; }
                s = e;
            }
        }
        if (!found) {  // most populated cluster (also when no cluster qualifies for the nearest rule)
            while (lo > 0 && hist[static_cast<size_t>(lo - 1)] >= valleyFloor) --lo;
            while (hi < nBins - 1 && hist[static_cast<size_t>(hi + 1)] >= valleyFloor) ++hi;
        }
        const float modeDepth = dmin + (static_cast<float>(bestBin) + 0.5f) * static_cast<float>(yolo_leaf_depth_bin_);
        const float depthLo = std::max(dmin + static_cast<float>(lo) * static_cast<float>(yolo_leaf_depth_bin_),
                                       modeDepth - static_cast<float>(yolo_leaf_depth_tolerance_));
        const float depthHi = std::min(dmin + static_cast<float>(hi + 1) * static_cast<float>(yolo_leaf_depth_bin_),
                                       modeDepth + static_cast<float>(yolo_leaf_depth_tolerance_));
        return {depthLo, depthHi};
    }

    // is_native: depth_cloud in the depth sensor's own optical frame (native cloud: projected onto the colour image
    // through T_color_depth); false: already in the colour optical frame (deprojected aligned-depth image, pixel-aligned
    // with the colour image by construction)
    void publishSemanticLeaves(CameraStream& cam, const pcl::PointCloud<pcl::PointXYZ>& depth_cloud,
                               const builtin_interfaces::msg::Time& stamp, const std::string& frame_id, bool is_native = true) {
        if (!cam.pub_semantic_leaves) return;
        cam.leaf_frame_id = frame_id; cam.leaf_is_native = is_native; cam.leaf_frame_known = true;
        if (yolo_scan_leaf_) return;   // the leaves come from the scans (publishScanLeaf)
        Eigen::Matrix4d T_global_depth;
        if (!computeGlobalDepthTransform(cam, frame_id, is_native, T_global_depth, stampSec(stamp))) return;

        // yolo_leaf_lidar_beyond_depth_: the depth points plus the latest scan's points beyond the depth range,
        // both in the depth frame (see the parameter's own comment)
        pcl::PointCloud<pcl::PointXYZ> augmented;
        const pcl::PointCloud<pcl::PointXYZ>* lidar_leaf = &lidar_leaf_cloud_;
        double lidar_leaf_t = lidar_leaf_stamp_;
        if (yolo_leaf_sync_)
            for (const auto& e : lidar_leaf_ring_)
                if (std::abs(e.first - stampSec(stamp)) < std::abs(lidar_leaf_t - stampSec(stamp))) { lidar_leaf = e.second.get(); lidar_leaf_t = e.first; }
        if (yolo_leaf_lidar_beyond_depth_ && !lidar_leaf->empty() &&
            std::abs(lidar_leaf_t - stampSec(stamp)) < (yolo_leaf_sync_ ? 0.06 : yolo_leaf_max_age_)) {
            const Eigen::Matrix4d T_depth_global = T_global_depth.inverse();
            augmented = depth_cloud;
            for (const auto& pt : lidar_leaf->points) {
                const Eigen::Vector4d pd = T_depth_global * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                if (pd.z() > cam.depth_max)
                    augmented.points.emplace_back(static_cast<float>(pd.x()), static_cast<float>(pd.y()), static_cast<float>(pd.z()));
            }
        }
        const pcl::PointCloud<pcl::PointXYZ>& cloud = augmented.empty() ? depth_cloud : augmented;

        // Leaf.class_idx: index into class_names_ (loaded from yolo_class_names_path, the same cfg/coco.names the
        // YOLO detection nodes use) for the ORIGINAL detection's own class string — -1 when that string isn't in
        // the list. Encoded as a number (not the string itself) because PointCloud2 fields are numeric; the class
        // is a per-DETECTION property (one leaf = one detection), so it never needs to survive past this camera's
        // own detection message — no track id crosses this boundary (see the file header's own reasoning on why
        // semantic identity lives on the 3D track, not on any 2D id).
        struct Leaf { double id; int class_idx; std::vector<Eigen::Vector3f> pts; };
        std::vector<Leaf> leaves;
        // the detection whose frame stamp is closest to this depth frame's stamp (the newest one may still be in flight)
        vision_msgs::msg::Detection2DArray::ConstSharedPtr det;
        for (const auto& d : cam.yolo_ring)
            if (!det || std::abs(imageTime(cam, d->header.stamp) - rclcpp::Time(stamp).seconds()) <
                            std::abs(imageTime(cam, det->header.stamp) - rclcpp::Time(stamp).seconds()))
                det = d;
        const Eigen::Matrix4d T_proj = is_native ? cam.T_color_depth : Eigen::Matrix4d(Eigen::Matrix4d::Identity());
        const bool ready = det && !det->detections.empty() && (cam.has_depth_color_matrix || !is_native) && cam.has_aligned_depth_camera_info &&
                           std::abs(imageTime(cam, det->header.stamp) - rclcpp::Time(stamp).seconds()) <
                               (yolo_leaf_sync_ ? yolo_leaf_sync_tol_ : yolo_leaf_max_age_);

        // "mask" method (see yolo_leaf_method_'s own comment): pixel-EXACT object membership from a YOLO
        // instance-segmentation node's own per-pixel label image — no 2D box/inflate heuristics needed to
        // find an instance's own pixels. Still needs the SAME depth-window filtering as the box method below
        // (depthModeValleyWindow(), shared) though: pixel membership is exact in IMAGE space, but at a
        // silhouette edge a background point can reproject into the mask's own footprint purely from
        // depth<->color parallax, despite genuinely being behind the object — see depthModeValleyWindow's own
        // comment. Empirically confirmed: without this filter, mask-derived leaves for a person were
        // routinely 1-3m deep (reprojected background bleeding in at the edges), worse than the box method's
        // own pre-valley-fix leaves.
        if (yolo_leaf_method_ == "mask") {
            sensor_msgs::msg::Image::ConstSharedPtr mask_img;
            // the mask of the chosen detection (same image), not just the one nearest the depth frame
            const auto mstamp = (yolo_leaf_sync_ && det) ? det->header.stamp : stamp;
            for (const auto& m : cam.yolo_mask_ring)
                if (!mask_img || std::abs(rclcpp::Time(m->header.stamp).seconds() - rclcpp::Time(mstamp).seconds()) <
                                    std::abs(rclcpp::Time(mask_img->header.stamp).seconds() - rclcpp::Time(mstamp).seconds()))
                    mask_img = m;
            // yolo_leaf_sync: the mask must be the one of the chosen detection's own image (labels are per image)
            const bool mask_ready = ready && mask_img && mask_img->encoding == "32SC1" &&
                                    (yolo_leaf_sync_
                                         ? std::abs(stampSec(mask_img->header.stamp) - stampSec(det->header.stamp)) < 1e-3
                                         : std::abs(rclcpp::Time(mask_img->header.stamp).seconds() - rclcpp::Time(stamp).seconds()) < yolo_leaf_max_age_);
            if (mask_ready) {
                // label (== the SAME id a Detection2DArray entry's own det.id carries, see
                // yolo_seg_track_detector.py's own mask_label comment) -> (id, class_idx), built once per tick.
                std::map<int32_t, std::pair<double, int>> byLabel;
                std::map<int32_t, double> widthByLabel;  // detection box width [px], for the nearest-cluster coverage test
                std::map<int32_t, std::array<double, 4>> boxByLabel;  // inflated box x0, x1, y0, y1 [px], box fallback
                for (const auto& d : det->detections) {
                    int32_t label = 0;
                    try { label = static_cast<int32_t>(std::stol(d.id)); } catch (...) { continue; }
                    int class_idx = -1;
                    if (!d.results.empty()) {
                        const auto it = coco_class_to_idx_.find(d.results[0].hypothesis.class_id);
                        if (it != coco_class_to_idx_.end()) class_idx = it->second;
                    }
                    byLabel[label] = {static_cast<double>(label), class_idx};
                    widthByLabel[label] = d.bbox.size_x;
                    const double hw = d.bbox.size_x * 0.5 * (1.0 + 2.0 * yolo_leaf_box_inflate_), hh = d.bbox.size_y * 0.5 * (1.0 + 2.0 * yolo_leaf_box_inflate_);
                    boxByLabel[label] = {d.bbox.center.position.x - hw, d.bbox.center.position.x + hw,
                                         d.bbox.center.position.y - hh, d.bbox.center.position.y + hh};
                }
                std::set<int32_t> leafLabels;  // labels that produced a mask leaf
                // (camera-frame depth, point in depth-sensor frame) per label — depth kept per-point so the
                // same mode+valley window used by the box method can reject background bleed-through here too.
                std::map<int32_t, std::vector<std::pair<float, Eigen::Vector3f>>> ptsByLabel;
                std::map<int32_t, std::vector<float>> usByLabel;
                const auto* data = reinterpret_cast<const int32_t*>(mask_img->data.data());
                const int w = static_cast<int>(mask_img->width), h = static_cast<int>(mask_img->height);
                const size_t stepElems = mask_img->step / sizeof(int32_t);
                for (const auto& pt : cloud.points) {
                    const Eigen::Vector4d pc = T_proj * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                    if (pc.z() <= 0.05) continue;
                    const int u = static_cast<int>(cam.fx_aligned * pc.x() / pc.z() + cam.cx_aligned);
                    const int v = static_cast<int>(cam.fy_aligned * pc.y() / pc.z() + cam.cy_aligned);
                    if (u < 0 || u >= w || v < 0 || v >= h) continue;
                    const int32_t label = data[static_cast<size_t>(v) * stepElems + static_cast<size_t>(u)];
                    if (label == 0 || byLabel.find(label) == byLabel.end()) continue;  // background, or a stale/stray label not in this tick's own detections
                    ptsByLabel[label].emplace_back(static_cast<float>(pc.z()), Eigen::Vector3f(pt.x, pt.y, pt.z));
                    usByLabel[label].push_back(static_cast<float>(u));
                }
                for (auto& [label, pv] : ptsByLabel) {
                    if (static_cast<int>(pv.size()) < yolo_leaf_min_points_) continue;
                    std::vector<float> depths;
                    depths.reserve(pv.size());
                    for (const auto& dp : pv) depths.push_back(dp.first);
                    // an occluder in front of the object can fall inside its mask (a bollard before a van): the
                    // same box-width coverage test as the box method
                    const auto& info = byLabel.at(label);
                    Leaf leaf{info.first, info.second, {}};
                    if (yolo_leaf_connected_) {  // see yolo_leaf_connected's own comment
                        const auto t0 = std::chrono::steady_clock::now();
                        std::vector<Eigen::Vector3f> q;
                        q.reserve(pv.size());
                        for (const auto& dp : pv) q.push_back(dp.second);
                        std::vector<float> ds = depths;
                        std::nth_element(ds.begin(), ds.begin() + static_cast<long>(ds.size() / 2), ds.end());
                        const double r = std::max(yolo_leaf_connect_radius_, yolo_leaf_connect_radius_per_m_ * ds[ds.size() / 2]);
                        const auto keep = largestConnected(q, r);
                        for (size_t i = 0; i < pv.size(); ++i)
                            if (keep[i]) {
                                const auto& pd = pv[i].second;
                                const Eigen::Vector4d pg = T_global_depth * Eigen::Vector4d(pd.x(), pd.y(), pd.z(), 1.0);
                                leaf.pts.emplace_back(static_cast<float>(pg.x()), static_cast<float>(pg.y()), static_cast<float>(pg.z()));
                            }
                        ++leaf_conn_n_; leaf_conn_pts_in_ += pv.size(); leaf_conn_pts_kept_ += leaf.pts.size();
                        leaf_conn_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (leaf_conn_n_ % 500 == 0)
                            RCLCPP_INFO(this->get_logger(), "yolo_leaf_connected: %zu leaves, points kept %.1f%%, %.3f ms per leaf",
                                        leaf_conn_n_, 100.0 * static_cast<double>(leaf_conn_pts_kept_) / static_cast<double>(std::max<size_t>(1, leaf_conn_pts_in_)),
                                        leaf_conn_ms_ / static_cast<double>(leaf_conn_n_));
                        if (static_cast<int>(leaf.pts.size()) >= yolo_leaf_min_points_) { leaves.push_back(std::move(leaf)); leafLabels.insert(label); }
                        continue;
                    }
                    const auto [depthLo, depthHi] = depthModeValleyWindow(depths, &usByLabel[label], widthByLabel[label], cam.depth_max);
                    for (const auto& dp : pv)
                        if (dp.first >= depthLo && dp.first <= depthHi) {
                            const Eigen::Vector4d pg = T_global_depth * Eigen::Vector4d(dp.second.x(), dp.second.y(), dp.second.z(), 1.0);
                            leaf.pts.emplace_back(static_cast<float>(pg.x()), static_cast<float>(pg.y()), static_cast<float>(pg.z()));
                        }
                    if (static_cast<int>(leaf.pts.size()) >= yolo_leaf_min_points_) { leaves.push_back(std::move(leaf)); leafLabels.insert(label); }
                }
                // yolo_leaf_mask_box_fallback: a detection whose mask yields no leaf (a coarse mask of a thin far
                // object holds too few points) gets the box method on its own box — same detection, same class
                if (yolo_leaf_mask_box_fallback_) {
                    std::map<int32_t, std::vector<std::pair<float, Eigen::Vector3f>>> boxPts;
                    std::map<int32_t, std::vector<float>> boxUs;
                    for (const auto& pt : cloud.points) {
                        const Eigen::Vector4d pc = T_proj * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                        if (pc.z() <= 0.05) continue;
                        const double u = cam.fx_aligned * pc.x() / pc.z() + cam.cx_aligned, v = cam.fy_aligned * pc.y() / pc.z() + cam.cy_aligned;
                        int32_t best = 0;
                        double best_area = std::numeric_limits<double>::max();
                        for (const auto& [label, b] : boxByLabel) {
                            if (leafLabels.count(label) || u < b[0] || u > b[1] || v < b[2] || v > b[3]) continue;
                            const double area = (b[1] - b[0]) * (b[3] - b[2]);
                            if (area < best_area) { best_area = area; best = label; }  // the smallest box that contains it
                        }
                        if (best == 0) continue;
                        boxPts[best].emplace_back(static_cast<float>(pc.z()), Eigen::Vector3f(pt.x, pt.y, pt.z));
                        boxUs[best].push_back(static_cast<float>(u));
                    }
                    for (auto& [label, pv] : boxPts) {
                        if (static_cast<int>(pv.size()) < yolo_leaf_min_points_) continue;
                        std::vector<float> depths;
                        for (const auto& dp : pv) depths.push_back(dp.first);
                        const auto& info = byLabel.at(label);
                        Leaf leaf{info.first, info.second, {}};
                        if (yolo_leaf_fallback_connected_) {  // see yolo_leaf_fallback_connected's own comment
                            const auto t0 = std::chrono::steady_clock::now();
                            std::vector<Eigen::Vector3f> q;
                            q.reserve(pv.size());
                            for (const auto& dp : pv) q.push_back(dp.second);
                            std::vector<float> ds = depths;
                            std::nth_element(ds.begin(), ds.begin() + static_cast<long>(ds.size() / 2), ds.end());
                            const double r = std::max(yolo_leaf_connect_radius_, yolo_leaf_connect_radius_per_m_ * ds[ds.size() / 2]);
                            const auto group = connectedGroups(q, r);
                            std::unordered_map<int, std::vector<size_t>> members;
                            for (size_t i = 0; i < group.size(); ++i) members[group[i]].push_back(i);
                            const double boxW = std::max(1e-6, widthByLabel[label]);
                            int best = 0; bool found = false; float bestDepth = std::numeric_limits<float>::max();
                            for (auto& [g, idx] : members) {
                                if (static_cast<int>(idx.size()) < yolo_leaf_min_points_) continue;
                                float umin = std::numeric_limits<float>::max(), umax = -umin;
                                std::vector<float> gd;
                                gd.reserve(idx.size());
                                for (const size_t i : idx) { umin = std::min(umin, boxUs[label][i]); umax = std::max(umax, boxUs[label][i]); gd.push_back(pv[i].first); }
                                if ((umax - umin) / boxW < yolo_leaf_min_box_coverage_) continue;
                                std::nth_element(gd.begin(), gd.begin() + static_cast<long>(gd.size() / 2), gd.end());
                                if (gd[gd.size() / 2] < bestDepth) { bestDepth = gd[gd.size() / 2]; best = g; found = true; }
                            }
                            if (found)
                                for (const size_t i : members[best]) {
                                    const auto& pd = pv[i].second;
                                    const Eigen::Vector4d pg = T_global_depth * Eigen::Vector4d(pd.x(), pd.y(), pd.z(), 1.0);
                                    leaf.pts.emplace_back(static_cast<float>(pg.x()), static_cast<float>(pg.y()), static_cast<float>(pg.z()));
                                }
                            ++leaf_fb_n_; leaf_fb_found_ += found ? 1 : 0;
                            leaf_fb_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            if (leaf_fb_n_ % 50 == 0)
                                RCLCPP_INFO(this->get_logger(), "yolo_leaf_fallback_connected: %zu box fallbacks, %zu with a leaf, %.3f ms per fallback",
                                            leaf_fb_n_, leaf_fb_found_, leaf_fb_ms_ / static_cast<double>(leaf_fb_n_));
                            if (static_cast<int>(leaf.pts.size()) >= yolo_leaf_min_points_) leaves.push_back(std::move(leaf));
                            continue;
                        }
                        const auto [depthLo, depthHi] = depthModeValleyWindow(depths, &boxUs[label], widthByLabel[label], cam.depth_max);
                        for (const auto& dp : pv)
                            if (dp.first >= depthLo && dp.first <= depthHi) {
                                const Eigen::Vector4d pg = T_global_depth * Eigen::Vector4d(dp.second.x(), dp.second.y(), dp.second.z(), 1.0);
                                leaf.pts.emplace_back(static_cast<float>(pg.x()), static_cast<float>(pg.y()), static_cast<float>(pg.z()));
                            }
                        if (static_cast<int>(leaf.pts.size()) >= yolo_leaf_min_points_) leaves.push_back(std::move(leaf));
                    }
                }
            }
        } else if (ready) {
            struct Box { double x0, x1, y0, y1, area; double id; int class_idx; };
            std::vector<Box> boxes;
            for (size_t i = 0; i < det->detections.size(); ++i) {
                const auto& d = det->detections[i];
                const double hw = d.bbox.size_x * 0.5 * (1.0 + 2.0 * yolo_leaf_box_inflate_), hh = d.bbox.size_y * 0.5 * (1.0 + 2.0 * yolo_leaf_box_inflate_);
                double id = static_cast<double>(i);
                try { id = std::stod(d.id); } catch (...) {}
                int class_idx = -1;
                if (!d.results.empty()) {
                    const auto it = coco_class_to_idx_.find(d.results[0].hypothesis.class_id);
                    if (it != coco_class_to_idx_.end()) class_idx = it->second;
                }
                boxes.push_back({d.bbox.center.position.x - hw, d.bbox.center.position.x + hw,
                                 d.bbox.center.position.y - hh, d.bbox.center.position.y + hh, 4.0 * hw * hh, id, class_idx});
            }
            std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.area < b.area; });  // smallest first
            std::vector<std::vector<std::pair<float, Eigen::Vector3f>>> inside(boxes.size());  // (depth, point in depth frame)
            std::vector<std::vector<float>> inside_u(boxes.size());                            // image column of each
            for (const auto& pt : cloud.points) {
                const Eigen::Vector4d pc = T_proj * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                if (pc.z() <= 0.05) continue;
                const double u = cam.fx_aligned * pc.x() / pc.z() + cam.cx_aligned, v = cam.fy_aligned * pc.y() / pc.z() + cam.cy_aligned;
                for (size_t b = 0; b < boxes.size(); ++b)
                    if (u >= boxes[b].x0 && u <= boxes[b].x1 && v >= boxes[b].y0 && v <= boxes[b].y1) {
                        inside[b].push_back({static_cast<float>(pc.z()), Eigen::Vector3f(pt.x, pt.y, pt.z)});
                        inside_u[b].push_back(static_cast<float>(u));
                        break;  // a point belongs to the smallest box that contains it
                    }
            }
            for (size_t b = 0; b < boxes.size(); ++b) {
                auto& v = inside[b];
                if (static_cast<int>(v.size()) < yolo_leaf_min_points_) continue;
                std::vector<float> depths;
                depths.reserve(v.size());
                for (const auto& q : v) depths.push_back(q.first);
                // Partially-occluded detection (visible through/around something nearer within the same
                // inflated box, e.g. a person behind boxes) inevitably has SOME of the occluder's own nearer
                // pixels inside its box too — depthModeValleyWindow() isolates the dominant depth cluster
                // (see its own comment) instead of anchoring on the single nearest depth, which systematically
                // picked the occluder's surface instead of the detected object's own.
                const double box_w = (boxes[b].x1 - boxes[b].x0) / (1.0 + 2.0 * yolo_leaf_box_inflate_);  // un-inflated
                const auto [depthLo, depthHi] = depthModeValleyWindow(depths, &inside_u[b], box_w, cam.depth_max);
                Leaf leaf{boxes[b].id, boxes[b].class_idx, {}};
                for (const auto& q : v)
                    if (q.first >= depthLo && q.first <= depthHi) {
                        const Eigen::Vector4d pg = T_global_depth * Eigen::Vector4d(q.second.x(), q.second.y(), q.second.z(), 1.0);
                        leaf.pts.emplace_back(static_cast<float>(pg.x()), static_cast<float>(pg.y()), static_cast<float>(pg.z()));
                    }
                if (static_cast<int>(leaf.pts.size()) >= yolo_leaf_min_points_) leaves.push_back(std::move(leaf));
            }
        }

        sensor_msgs::msg::PointCloud2 out;
        out.header.stamp = stamp;
        out.header.frame_id = global_frame_;
        sensor_msgs::PointCloud2Modifier mod(out);
        mod.setPointCloud2Fields(5, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "z", 1, sensor_msgs::msg::PointField::FLOAT32, "track_id", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "class_idx", 1, sensor_msgs::msg::PointField::FLOAT32);
        size_t n = 0;
        for (const auto& l : leaves) n += l.pts.size();
        mod.resize(n);
        sensor_msgs::PointCloud2Iterator<float> ox(out, "x"), oy(out, "y"), oz(out, "z"), oid(out, "track_id"), ocls(out, "class_idx");
        for (const auto& l : leaves)
            for (const auto& q : l.pts) {
                *ox = q.x(); *oy = q.y(); *oz = q.z(); *oid = static_cast<float>(l.id); *ocls = static_cast<float>(l.class_idx);
                ++ox; ++oy; ++oz; ++oid; ++ocls;
            }
        cam.pub_semantic_leaves->publish(out);
    }

    // yolo_leaf_sync: build the leaves of the oldest waiting depth frame once no detection can come closer to it in
    // stamp (one stamped at/after the frame has arrived, and its mask too with the mask method). YOLO silent for more
    // than 1 s, or more than 4 frames waiting: build them with what there is (no detection within the tolerance =
    // empty leaves, so the consumers still see the camera alive).
    // shortest recent stamp gap of a message ring (0 when fewer than 3 messages)
    template <typename Ring>
    static double minPeriod(const Ring& ring) {
        if (ring.size() < 3) return 0.0;
        std::vector<double> d;
        for (size_t i = 1; i < ring.size(); ++i) {
            const double g = stampSec(ring[i]->header.stamp) - stampSec(ring[i - 1]->header.stamp);
            if (g > 0.0) d.push_back(g);
        }
        if (d.empty()) return 0.0;
        return *std::min_element(d.begin(), d.end());   // the SHORTEST recent gap: a throttled stream is irregular
                                                         // (street: 100 ms on average, 33-133 ms gaps), and the next
                                                         // frame may come after the shortest gap, not the typical one
    }

    // yolo_scan_leaf: publish the leaves of the oldest waiting scans whose nearest image is known (a detection at or
    // after the scan has arrived, or one within half a frame period of it) together with that image's own mask; a
    // scan that waited yolo_scan_leaf_wait uses the best image there is, or gets empty leaves.
    void resolveScanLeaves(CameraStream& cam) {
        while (!cam.pending_scans.empty()) {
            const auto& f = cam.pending_scans.front();
            const double tt = f.t + yolo_scan_leaf_time_offset_ + lidarInstantOf(cam, f.t);   // when the LiDAR looks where the camera looks
            vision_msgs::msg::Detection2DArray::ConstSharedPtr det;
            double newest = -1e18;
            const double io = cam.image_time_offset;
            for (const auto& d : cam.yolo_ring) {
                const double td = stampSec(d->header.stamp) + io;
                newest = std::max(newest, td);
                if (!det || std::abs(td - tt) < std::abs(stampSec(det->header.stamp) + io - tt)) det = d;
            }
            sensor_msgs::msg::Image::ConstSharedPtr mask;
            if (det)
                for (const auto& m : cam.yolo_mask_ring)
                    if (std::abs(stampSec(m->header.stamp) - stampSec(det->header.stamp)) < 1e-3) mask = m;
            const double gap = det ? std::abs(stampSec(det->header.stamp) + io - tt) : 1e9;
            const bool near = gap <= yolo_scan_leaf_tol_;
            const bool certain = det && (newest >= tt || gap <= 0.5 * minPeriod(cam.yolo_ring));
            const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - f.queued).count();
            const bool usable = near && mask && mask->encoding == "32SC1";
            if (!(usable && certain) && waited <= yolo_scan_leaf_wait_ && cam.pending_scans.size() <= 3) break;
            if (!(usable && certain)) ++cam.sl_timeout;
            if (!near) ++cam.sl_empty_far; else if (!usable) ++cam.sl_empty_nomask;
            cam.sl_wait_ms.push_back(1000.0 * waited);
            const auto t0 = std::chrono::steady_clock::now();
            publishScanLeaf(cam, f, usable ? det : nullptr, usable ? mask : nullptr);
            cam.sl_build_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (usable) cam.sl_dt_ms.push_back(1000.0 * (stampSec(det->header.stamp) + io - tt));
            if (yolo_scan_leaf_offset_auto_) {
                cam.off_scans.emplace_back(f.t, f.cloud);
                while (cam.off_scans.size() > 16) cam.off_scans.pop_front();
            }
            cam.pending_scans.pop_front();
            if (yolo_scan_leaf_offset_auto_) evalImageOffset(cam);
            if (++cam.sl_n % 100 == 0) {
                auto med = [](std::vector<double> v, double q) { if (v.empty()) return 0.0; const size_t k = static_cast<size_t>(q * (v.size() - 1));
                                                                 std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end()); return v[k]; };
                RCLCPP_INFO(this->get_logger(), "[%s] scan leaf (last 100 scans): waited median %.1f p90 %.1f ms, built in %.1f ms, image - scan stamp median %.1f "
                            "(p10 %.1f, p90 %.1f) ms; no image within tol %zu, no mask %zu, timed out %zu; %zu leaves (%zu at the image border), %.0f points per leaf; "
                            "motion-compensated %zu leaves, %zu points",
                            cam.name.c_str(), med(cam.sl_wait_ms, 0.5), med(cam.sl_wait_ms, 0.9), med(cam.sl_build_ms, 0.5), med(cam.sl_dt_ms, 0.5),
                            med(cam.sl_dt_ms, 0.1), med(cam.sl_dt_ms, 0.9), cam.sl_empty_far, cam.sl_empty_nomask, cam.sl_timeout, cam.sl_leaves, cam.sl_edge,
                            cam.sl_leaves ? static_cast<double>(cam.sl_pts) / static_cast<double>(cam.sl_leaves) : 0.0, cam.sl_comp_labels, cam.sl_comp_pts);
                cam.sl_wait_ms.clear(); cam.sl_build_ms.clear(); cam.sl_dt_ms.clear();
                cam.sl_empty_far = cam.sl_empty_nomask = cam.sl_timeout = cam.sl_leaves = cam.sl_edge = cam.sl_pts = 0;
                cam.sl_comp_labels = cam.sl_comp_pts = 0;
            }
        }
    }

    // yolo_scan_leaf_offset_auto: score one candidate image-time offset on one older scan (see the parameter)
    void evalImageOffset(CameraStream& cam) {
        static constexpr int NC = 41;
        static constexpr double kCand[NC] = {-1.00, -0.95, -0.90, -0.85, -0.80, -0.75, -0.70, -0.65, -0.60, -0.55, -0.50, -0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00};
        if (cam.off_scans.empty() || cam.yolo_mask_ring.empty() || !cam.leaf_frame_known || !cam.has_aligned_depth_camera_info) return;
        if (cam.off_rr++ % 2) return;   // every other scan: all candidates on the SAME scan (paired comparison)
        const double newest = stampSec(cam.yolo_mask_ring.back()->header.stamp);
        // the newest scan whose images up to 0.2 s after it have arrived (and whose older ones are still kept)
        const std::pair<double, std::shared_ptr<const pcl::PointCloud<pcl::PointXYZ>>>* sc = nullptr;
        for (const auto& e : cam.off_scans) if (e.first <= newest - 1.05) sc = &e;
        if (!sc) return;
        const double per = minPeriod(cam.yolo_mask_ring);
        const auto& pts = sc->second->points;
        std::array<double, NC> kept{}, total{};
        std::array<char, NC> ok{};
        for (size_t ci = 0; ci < NC; ++ci) {
            const double c = kCand[ci];
            sensor_msgs::msg::Image::ConstSharedPtr mask;   // the image whose (stamp + c) is nearest the scan
            for (const auto& m : cam.yolo_mask_ring)
                if (!mask || std::abs(stampSec(m->header.stamp) + c - sc->first) < std::abs(stampSec(mask->header.stamp) + c - sc->first)) mask = m;
            if (!mask || mask->encoding != "32SC1" || std::abs(stampSec(mask->header.stamp) + c - sc->first) > std::max(0.02, 0.5 * per)) continue;
            Eigen::Matrix4d T_global_depth;
            if (!computeGlobalDepthTransform(cam, cam.leaf_frame_id, cam.leaf_is_native, T_global_depth, stampSec(mask->header.stamp) + c)) continue;
            const Eigen::Matrix4d T_cam_global = (cam.leaf_is_native ? cam.T_color_depth : Eigen::Matrix4d(Eigen::Matrix4d::Identity())) * T_global_depth.inverse();
            const int w = static_cast<int>(mask->width), h = static_cast<int>(mask->height);
            const auto* data = reinterpret_cast<const int32_t*>(mask->data.data());
            const size_t stepElems = mask->step / sizeof(int32_t);
            // per mask: the points projecting into its box (grown 30%), their connected parts, and the part that best
            // matches the mask: F1 of (part points in the mask) vs (part points) and (mask points). An aligned mask
            // covers one whole body and nothing else; a shifted one covers part of it plus background.
            struct Bx { double u0, u1, v0, v1; };
            std::map<int32_t, Bx> boxes;
            std::map<int32_t, std::pair<double, double>> mcent;   // mask pixel centroid
            std::map<int32_t, double> mwidth;
            std::map<int32_t, size_t> mcount;
            for (int v = 0; v < h; v += 4)
                for (int u = 0; u < w; u += 4) {
                    const int32_t l = data[static_cast<size_t>(v) * stepElems + static_cast<size_t>(u)];
                    if (!l) continue;
                    mcent[l].first += u; mcent[l].second += v; mcount[l]++;
                    auto it = boxes.find(l);
                    if (it == boxes.end()) boxes[l] = {double(u), double(u), double(v), double(v)};
                    else { auto& b = it->second; b.u0 = std::min(b.u0, double(u)); b.u1 = std::max(b.u1, double(u)); b.v0 = std::min(b.v0, double(v)); b.v1 = std::max(b.v1, double(v)); }
                }
            for (auto& [l, c2] : mcent) { c2.first /= double(mcount[l]); c2.second /= double(mcount[l]); mwidth[l] = boxes[l].u1 - boxes[l].u0; }
            for (auto& [l, b] : boxes) { const double gu = 0.3 * (b.u1 - b.u0) + 4, gv = 0.3 * (b.v1 - b.v0) + 4; b.u0 -= gu; b.u1 += gu; b.v0 -= gv; b.v1 += gv; }
            std::map<int32_t, std::vector<Eigen::Vector3f>> roi;   // points in each grown box
            std::map<int32_t, std::vector<char>> inm;              // ... and whether they fall in that mask
            std::map<int32_t, std::vector<float>> dep;
            std::map<int32_t, std::vector<std::pair<double, double>>> uvs;
            for (size_t i = 0; i < pts.size(); i += 2) {
                const Eigen::Vector4d pc = T_cam_global * Eigen::Vector4d(pts[i].x, pts[i].y, pts[i].z, 1.0);
                if (pc.z() <= 0.05) continue;
                const double x = pc.x() / pc.z(), y = pc.y() / pc.z();
                const double uf = cam.fx_aligned * x + cam.skew_aligned * y + cam.cx_aligned, vf = cam.fy_aligned * y + cam.cy_aligned;
                if (uf < 0.0 || vf < 0.0 || uf >= w || vf >= h) continue;
                const int32_t label = data[static_cast<size_t>(vf) * stepElems + static_cast<size_t>(uf)];
                for (const auto& [l, b] : boxes)
                    if (uf >= b.u0 && uf <= b.u1 && vf >= b.v0 && vf <= b.v1) {
                        roi[l].emplace_back(pts[i].x, pts[i].y, pts[i].z); inm[l].push_back(label == l); dep[l].push_back(static_cast<float>(pc.z())); uvs[l].emplace_back(uf, vf);
                    }
            }
            for (auto& [l, q] : roi) {
                size_t nm = 0;
                for (const char m : inm[l]) nm += m ? 1 : 0;
                if (static_cast<int>(nm) < yolo_leaf_min_points_) continue;
                auto ds = dep[l];
                std::nth_element(ds.begin(), ds.begin() + static_cast<long>(ds.size() / 2), ds.end());
                const double r = std::max(yolo_leaf_connect_radius_, yolo_leaf_connect_radius_per_m_ * ds[ds.size() / 2]);
                const auto g = connectedGroups(q, r);
                std::unordered_map<int, size_t> cnt;   // group -> points in the mask
                for (size_t i = 0; i < g.size(); ++i) if (inm[l][i]) cnt[g[i]]++;
                int bg = -1; size_t bn = 0;
                for (const auto& [gid, c2] : cnt) if (c2 > bn) { bn = c2; bg = gid; }
                if (bg < 0) continue;
                // image centroid of that whole LiDAR part vs the mask's own pixel centroid (scale-free: a nearer or
                // farther view grows or shrinks both around the same centre)
                double su = 0.0, sv = 0.0; size_t sn = 0;
                for (size_t i = 0; i < g.size(); ++i) if (g[i] == bg) { su += uvs[l][i].first; sv += uvs[l][i].second; ++sn; }
                const auto& mc = mcent[l];
                const double err = std::hypot(su / sn - mc.first, sv / sn - mc.second) / std::max(8.0, mwidth[l]);   // in mask widths
                kept[ci] += std::min(err, 1.0) * double(nm); total[ci] += double(nm);
            }
            ok[ci] = total[ci] >= 20.0;
        }
        // paired: only candidates scored on this scan, each as its share minus the scan's mean share
        double mean = 0.0; int nok = 0;
        for (size_t k = 0; k < NC; ++k) if (ok[k]) { mean += kept[k] / total[k]; ++nok; }
        if (nok < 3) return;
        mean /= nok;
        for (size_t k = 0; k < NC; ++k) {
            if (!ok[k]) continue;
            cam.off_kept[k] = 0.98 * cam.off_kept[k] + (kept[k] / total[k] - mean);
            cam.off_sq[k] = 0.98 * cam.off_sq[k] + (kept[k] / total[k] - mean) * (kept[k] / total[k] - mean);   // decayed sum of paired differences
            cam.off_total[k] = 0.98 * cam.off_total[k] + 1.0;
            ++cam.off_n[k];
        }
        ++cam.off_evals;
        if (cam.off_evals % 25 == 0) {
            std::string line;
            for (size_t k = 0; k < NC; ++k) { char b[40]; std::snprintf(b, sizeof(b), " %+.2f:%+.1f(%d)", kCand[k], 100.0 * cam.off_kept[k] / std::max(1e-9, cam.off_total[k]), cam.off_n[k]); line += b; }
            RCLCPP_INFO(this->get_logger(), "[%s] image_time_offset in use %.2f s; centroid error vs scan mean, %% of mask width (n) per offset:%s", cam.name.c_str(), cam.image_time_offset, line.c_str());
        }
        // decide among the candidates with >= 50 evaluations (a candidate between two frames of a camera synchronised
        // with the LiDAR is rarely evaluable and must not block the others); at least 10 of them
        std::vector<size_t> ev;
        for (size_t k = 0; k < NC; ++k) if (cam.off_n[k] >= 50) ev.push_back(k);
        if (ev.size() < 10) return;
        size_t best = ev[0], cur = ev[0];
        double cur_d = 1e9, cmean = 0.0;
        for (const size_t k : ev) {
            if (cam.off_kept[k] / cam.off_total[k] < cam.off_kept[best] / cam.off_total[best]) best = k;
            if (std::abs(kCand[k] - cam.image_time_offset) < cur_d) { cur_d = std::abs(kCand[k] - cam.image_time_offset); cur = k; }
            cmean += cam.off_kept[k] / cam.off_total[k];
        }
        cmean /= static_cast<double>(ev.size());
        const double sb = cam.off_kept[best] / cam.off_total[best], scur = cam.off_kept[cur] / cam.off_total[cur];
        auto se2 = [&](size_t k) { const double m = cam.off_kept[k] / cam.off_total[k];
                                  return std::max(0.0, cam.off_sq[k] / cam.off_total[k] - m * m) / std::max(1.0, cam.off_total[k]); };
        // a clear minimum (>= 4% of a mask width below the mean of the evaluated candidates) that beats the current
        // offset by more than 1% and 3 standard errors
        if (best != cur && scur - sb > std::max(0.01, 3.0 * std::sqrt(se2(best) + se2(cur))) && cmean - sb > 0.04) {
            RCLCPP_INFO(this->get_logger(), "[%s] image_time_offset %.2f -> %.2f s (mask-to-LiDAR centroid error vs scan mean %+.1f vs %+.1f %% of the mask width)",
                        cam.name.c_str(), cam.image_time_offset, kCand[best], 100.0 * sb, 100.0 * scur);
            cam.image_time_offset = kCand[best];
        }
    }

    void publishScanLeaf(CameraStream& cam, const CameraStream::PendingScan& f, const vision_msgs::msg::Detection2DArray::ConstSharedPtr& det,
                         const sensor_msgs::msg::Image::ConstSharedPtr& mask) {
        struct Leaf { int32_t id; int class_idx; bool edge; std::vector<Eigen::Vector3f> pts; };
        std::vector<Leaf> leaves;
        Eigen::Matrix4d T_global_depth;
        if (det && mask && cam.leaf_frame_known && cam.has_aligned_depth_camera_info && (cam.has_depth_color_matrix || !cam.leaf_is_native) &&
            computeGlobalDepthTransform(cam, cam.leaf_frame_id, cam.leaf_is_native, T_global_depth, stampSec(det->header.stamp) + cam.image_time_offset)) {
            const int w = static_cast<int>(mask->width), h = static_cast<int>(mask->height);
            std::map<int32_t, std::pair<int, bool>> byLabel;   // label -> (class_idx, box at the image border)
            for (const auto& d : det->detections) {
                int32_t label = 0;
                try { label = static_cast<int32_t>(std::stol(d.id)); } catch (...) { continue; }
                int class_idx = -1;
                if (!d.results.empty()) {
                    const auto it = coco_class_to_idx_.find(d.results[0].hypothesis.class_id);
                    if (it != coco_class_to_idx_.end()) class_idx = it->second;
                }
                const double e = yolo_scan_leaf_edge_px_;
                const bool edge = d.bbox.center.position.x - 0.5 * d.bbox.size_x <= e || d.bbox.center.position.x + 0.5 * d.bbox.size_x >= w - 1 - e ||
                                  d.bbox.center.position.y - 0.5 * d.bbox.size_y <= e || d.bbox.center.position.y + 0.5 * d.bbox.size_y >= h - 1 - e;
                byLabel[label] = {class_idx, edge};
            }
            // global point at the scan instant -> camera frame at the image instant
            const Eigen::Matrix4d T_cam_global = (cam.leaf_is_native ? cam.T_color_depth : Eigen::Matrix4d(Eigen::Matrix4d::Identity())) * T_global_depth.inverse();
            const auto* data = reinterpret_cast<const int32_t*>(mask->data.data());
            const size_t stepElems = mask->step / sizeof(int32_t);
            // label under a global point as seen from the image (skew + plumb_bob distortion), 0 = none / outside
            auto labelAt = [&](const Eigen::Vector3d& pg, double* depth) -> int32_t {
                const Eigen::Vector4d pc = T_cam_global * Eigen::Vector4d(pg.x(), pg.y(), pg.z(), 1.0);
                if (pc.z() <= 0.05) return 0;
                double x = pc.x() / pc.z(), y = pc.y() / pc.z();
                if (cam.dist_nonzero) {
                    const auto& k = cam.dist_aligned;   // k1 k2 p1 p2 k3
                    const double r2 = x * x + y * y, rad = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]));
                    if (r2 >= cam.dist_r2_max) return 0;   // outside what the lens model covers
                    const double xd = x * rad + 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x);
                    const double yd = y * rad + k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y;
                    x = xd; y = yd;
                }
                const double uf = cam.fx_aligned * x + cam.skew_aligned * y + cam.cx_aligned, vf = cam.fy_aligned * y + cam.cy_aligned;
                // compared before the conversion: a value beyond the int range (or NaN) turns negative and would read outside the mask
                if (!(uf >= 0.0 && vf >= 0.0 && uf < w && vf < h)) return 0;
                const int u = static_cast<int>(uf), v = static_cast<int>(vf);
                if (depth) *depth = pc.z();
                return data[static_cast<size_t>(v) * stepElems + static_cast<size_t>(u)];
            };
            // moving YOLO tracks: where each was at the image instant relative to the LiDAR instant
            const double dt_img = stampSec(det->header.stamp) + cam.image_time_offset - (f.t + yolo_scan_leaf_time_offset_ + lidarInstantOf(cam, f.t));
            std::vector<std::pair<int32_t, Eigen::Vector3d>> moving;   // (label, shift p_image - p_lidar)
            if (yolo_scan_leaf_motion_comp_)
                for (const auto& [label, info] : byLabel) {
                    const auto it = cam.label_motion.find(label);
                    if (it == cam.label_motion.end() || it->second.nv < 2 || it->second.edge || info.second) continue;
                    const auto& m = it->second;
                    const double sp = m.v.norm();
                    if (sp < 0.3 || sp > 25.0 || (m.v - m.v_prev).norm() > 1.0 || f.t - m.t > 0.35) continue;
                    const Eigen::Vector3d sh(m.v.x() * dt_img, m.v.y() * dt_img, 0.0);
                    if (sh.norm() > 0.03) moving.emplace_back(label, sh);
                }
            std::map<int32_t, std::vector<std::pair<float, Eigen::Vector3f>>> ptsByLabel;   // (camera depth, global point)
            std::set<int32_t> compensated;
            for (const auto& pt : f.cloud->points) {
                const Eigen::Vector3d pg(pt.x, pt.y, pt.z);
                double depth = 0.0;
                int32_t label = 0;
                for (const auto& [ml, sh] : moving)   // a moving track claims the points that were in its mask at the image instant
                    if (labelAt(pg + sh, &depth) == ml) { label = ml; compensated.insert(ml); ++cam.sl_comp_pts; break; }
                if (label == 0) {
                    label = labelAt(pg, &depth);
                    // a moving track's points are taken only through its compensated lookup above
                    if (label != 0 && std::any_of(moving.begin(), moving.end(), [&](const auto& m) { return m.first == label; })) label = 0;
                }
                if (label == 0 || !byLabel.count(label)) continue;
                ptsByLabel[label].emplace_back(static_cast<float>(depth), Eigen::Vector3f(pt.x, pt.y, pt.z));
            }
            cam.sl_comp_labels += compensated.size();
            for (auto& [label, pv] : ptsByLabel) {
                if (static_cast<int>(pv.size()) < yolo_leaf_min_points_) continue;
                Leaf leaf{label, byLabel.at(label).first, byLabel.at(label).second, {}};
                if (yolo_leaf_connected_) {   // the object's own connected part: background seen at the mask's edges drops out
                    std::vector<Eigen::Vector3f> q;
                    std::vector<float> ds;
                    q.reserve(pv.size()); ds.reserve(pv.size());
                    for (const auto& dp : pv) { q.push_back(dp.second); ds.push_back(dp.first); }
                    std::nth_element(ds.begin(), ds.begin() + static_cast<long>(ds.size() / 2), ds.end());
                    const double r = std::max(yolo_leaf_connect_radius_, yolo_leaf_connect_radius_per_m_ * ds[ds.size() / 2]);
                    const auto keep = largestConnected(q, r);
                    for (size_t i = 0; i < q.size(); ++i) if (keep[i]) leaf.pts.push_back(q[i]);
                } else {
                    for (const auto& dp : pv) leaf.pts.push_back(dp.second);
                }
                if (static_cast<int>(leaf.pts.size()) < yolo_leaf_min_points_) continue;
                ++cam.sl_leaves; cam.sl_edge += leaf.edge ? 1 : 0; cam.sl_pts += leaf.pts.size();
                leaves.push_back(std::move(leaf));
            }
            // per-track centroid velocity for the next scans (global frame: the robot's own motion is not in it)
            for (const auto& l : leaves) {
                Eigen::Vector2d c(0.0, 0.0);
                for (const auto& q : l.pts) c += Eigen::Vector2d(q.x(), q.y());
                c /= static_cast<double>(l.pts.size());
                auto& m = cam.label_motion[l.id];
                const double dt = f.t - m.t;
                if (m.t > 0.0 && dt > 0.05 && dt < 0.35 && !m.edge && !l.edge) {
                    m.v_prev = m.v; m.v = (c - m.c) / dt; ++m.nv;
                } else {
                    m.nv = 0; m.v.setZero(); m.v_prev.setZero();
                }
                m.t = f.t; m.c = c; m.edge = l.edge;
            }
            for (auto it = cam.label_motion.begin(); it != cam.label_motion.end();)
                it = (f.t - it->second.t > 1.0) ? cam.label_motion.erase(it) : std::next(it);
        }
        sensor_msgs::msg::PointCloud2 out;
        out.header.stamp = f.stamp;
        out.header.frame_id = global_frame_;
        sensor_msgs::PointCloud2Modifier mod(out);
        mod.setPointCloud2Fields(6, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "z", 1, sensor_msgs::msg::PointField::FLOAT32, "track_id", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "class_idx", 1, sensor_msgs::msg::PointField::FLOAT32, "edge", 1, sensor_msgs::msg::PointField::FLOAT32);
        size_t n = 0;
        for (const auto& l : leaves) n += l.pts.size();
        mod.resize(n);
        sensor_msgs::PointCloud2Iterator<float> ox(out, "x"), oy(out, "y"), oz(out, "z"), oid(out, "track_id"), ocls(out, "class_idx"), oe(out, "edge");
        for (const auto& l : leaves)
            for (const auto& q : l.pts) {
                *ox = q.x(); *oy = q.y(); *oz = q.z(); *oid = static_cast<float>(l.id); *ocls = static_cast<float>(l.class_idx); *oe = l.edge ? 1.f : 0.f;
                ++ox; ++oy; ++oz; ++oid; ++ocls; ++oe;
            }
        cam.pub_semantic_leaves->publish(out);
    }

    void resolvePendingLeaves(CameraStream& cam) {
        while (!cam.pending_leaf_frames.empty()) {
            auto& f = cam.pending_leaf_frames.front();
            const double t = stampSec(f.stamp);
            double newest_det = -1e18, newest_mask = -1e18;
            for (const auto& d : cam.yolo_ring) newest_det = std::max(newest_det, imageTime(cam, d->header.stamp));
            for (const auto& m : cam.yolo_mask_ring) newest_mask = std::max(newest_mask, imageTime(cam, m->header.stamp));
            // decidable: a detection at/after the frame arrived, or the newest one is within half a YOLO period
            // before it (the next detection, at least one period later, cannot be nearer)
            const double half_period = 0.5 * minPeriod(cam.yolo_ring);
            const bool det_ok = newest_det >= t - 1e-4 || (half_period > 0.0 && t - newest_det <= half_period);
            bool mask_ok = yolo_leaf_method_ != "mask" || newest_mask >= newest_det - 1e-4;   // the newest detection's mask is here too
            if (yolo_leaf_sync_own_mask_ && yolo_leaf_method_ == "mask") {
                // the mask of the detection this frame will use (nearest in stamp), or a newer mask (that one was lost)
                double chosen = -1e18, gap = 1e18;
                for (const auto& d : cam.yolo_ring) {
                    const double g = std::abs(imageTime(cam, d->header.stamp) - t);
                    if (g < gap) { gap = g; chosen = imageTime(cam, d->header.stamp); }
                }
                bool have = false;
                for (const auto& m : cam.yolo_mask_ring) if (std::abs(imageTime(cam, m->header.stamp) - chosen) < 1e-3) have = true;
                mask_ok = have || newest_mask > chosen + 1e-3;
            }
            const bool yolo_dead = newest_det < t - 1.0 && stampSec(cam.pending_leaf_frames.back().stamp) - t >= 0.0;
            if (!(det_ok && mask_ok) && !yolo_dead && cam.pending_leaf_frames.size() <= (yolo_leaf_sync_own_mask_ ? 2 : 4)) break;
            if (!(det_ok && mask_ok) && !yolo_dead)
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "[%s] leaf sync: frame forced out of a full queue (%zu waiting): det_ok %d mask_ok %d, frame - newest det %.0f ms, newest det - newest mask %.0f ms",
                    cam.name.c_str(), cam.pending_leaf_frames.size(), det_ok, mask_ok, (t - newest_det) * 1000.0, (newest_det - newest_mask) * 1000.0);
            double best = 1e18;
            for (const auto& d : cam.yolo_ring) best = std::min(best, std::abs(imageTime(cam, d->header.stamp) - t));
            if (best < 1.0) {
                cam.leaf_dt_ms.push_back(best * 1000.0);
                if (cam.leaf_dt_ms.size() >= 100) {
                    std::vector<double> v = cam.leaf_dt_ms;
                    std::sort(v.begin(), v.end());
                    RCLCPP_INFO(this->get_logger(), "[%s] leaf sync: depth-detection stamp gap median %.1f ms, p90 %.1f ms, within tol %.0f%% (100 frames)",
                                cam.name.c_str(), v[50], v[90],
                                100.0 * std::count_if(v.begin(), v.end(), [this](double x) { return x <= yolo_leaf_sync_tol_ * 1000.0; }) / v.size());
                    cam.leaf_dt_ms.clear();
                }
            }
            const auto tb = std::chrono::steady_clock::now();
            publishSemanticLeaves(cam, f.cloud, f.stamp, f.frame_id, f.is_native);
            cam.leaf_wait_ms.push_back(std::chrono::duration<double, std::milli>(tb - f.queued).count());
            cam.leaf_build_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count());
            if (cam.leaf_wait_ms.size() >= 100) {
                auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
                RCLCPP_INFO(this->get_logger(), "[%s] leaf timing (median of 100): depth frame waited %.1f ms for its YOLO detections/mask, leaves built+published in %.1f ms",
                            cam.name.c_str(), med(cam.leaf_wait_ms), med(cam.leaf_build_ms));
                cam.leaf_wait_ms.clear(); cam.leaf_build_ms.clear();
            }
            cam.pending_leaf_frames.pop_front();
        }
    }

    void onNativeDepthCloud(CameraStream& cam, const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) {
        // timing diagnostic: how old the frame is when its processing starts, and how long the processing takes
        const double t_in = (this->now() - rclcpp::Time(msg->header.stamp)).seconds() * 1000.0;
        selectStatic(stampSec(msg->header.stamp));
        const auto t0 = std::chrono::steady_clock::now();
        struct Done {
            PreprocessingNode* n; CameraStream& c; double in; std::chrono::steady_clock::time_point t0; size_t pts;
            ~Done() { n->noteCamTiming(c, in, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), pts); }
        } done{this, cam, t_in, t0, static_cast<size_t>(msg->width) * msg->height};
        // depth_input_max_points: read every k-th point (k = ceil(n / max)) straight from the message instead of
        // converting the whole cloud; a stereo/RGB-D cloud is far denser than the 5-10 cm voxels used downstream
        const size_t n_in = static_cast<size_t>(msg->width) * msg->height;
        const size_t step = depth_input_max_points_ > 0 && n_in > static_cast<size_t>(depth_input_max_points_)
            ? (n_in + depth_input_max_points_ - 1) / depth_input_max_points_ : 1;
        pcl::PointCloud<pcl::PointXYZ> raw_cloud;
        if (step == 1) {
            pcl::fromROSMsg(*msg, raw_cloud);
        } else {
            raw_cloud.points.reserve(n_in / step + 1);
            sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x"), iy(*msg, "y"), iz(*msg, "z");
            for (size_t i = 0; ix != ix.end(); ++ix, ++iy, ++iz, ++i)
                if (i % step == 0) raw_cloud.points.emplace_back(*ix, *iy, *iz);
        }

        pcl::PointCloud<pcl::PointXYZ> cloud;
        cloud.points.reserve(raw_cloud.points.size());
        pcl::PointCloud<pcl::PointXYZ> floor_cloud;
        const bool can_project = cam.pub_ground_points && cam.has_ground_mask && cam.has_depth_color_matrix &&
            cam.has_aligned_depth_camera_info && cam.aligned_width > 0 && cam.aligned_height > 0 &&
            !cam.latest_ground_mask.empty();
        // The mask is the COLOR image's resolution; camera_info's K is in
        // that same resolution's pixels — scale only if they ever differ.
        const double mask_sx = can_project ? static_cast<double>(cam.latest_ground_mask.cols) / cam.aligned_width : 1.0;
        const double mask_sy = can_project ? static_cast<double>(cam.latest_ground_mask.rows) / cam.aligned_height : 1.0;
        for (const auto& pt : raw_cloud.points) {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
            // z is this point's depth along the optical axis, same quantity
            // processAlignedDepth's own per-pixel z value is — same bounds
            // apply for the same reason (too close/far to trust).
            if (pt.z < cam.depth_min || pt.z > cam.depth_max) continue;
            cloud.points.push_back(pt);

            // Semantic ground: a native cloud is unorganized (no pixel grid
            // to index a 2D mask with), so instead PROJECT each point onto
            // the color image: depth-frame point -> color frame through the
            // factory extrinsic (T_color_depth: the color camera sits ~5.9 cm
            // from the depth one, ignoring it would shift every projected
            // pixel), then the color camera's own pinhole intrinsics, then
            // read the mask there. Same "latest mask, best-effort pairing"
            // semantics as the aligned-depth-image path.
            if (can_project) {
                const Eigen::Vector4d pc = cam.T_color_depth * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                if (pc.z() > 0.05) {
                    const int u = static_cast<int>(std::lround((cam.fx_aligned * pc.x() / pc.z() + cam.cx_aligned) * mask_sx));
                    const int v = static_cast<int>(std::lround((cam.fy_aligned * pc.y() / pc.z() + cam.cy_aligned) * mask_sy));
                    if (u >= 0 && u < cam.latest_ground_mask.cols && v >= 0 && v < cam.latest_ground_mask.rows &&
                        cam.latest_ground_mask.at<uint8_t>(v, u) >= 128) {
                        floor_cloud.points.push_back(pt);
                    }
                }
            }
        }

        const std::string frame_id = !msg->header.frame_id.empty() ? msg->header.frame_id : cam.depth_optical_frame;
        if (yolo_leaf_sync_ && cam.pub_semantic_leaves) {
            cam.pending_leaf_frames.push_back({cloud, msg->header.stamp, frame_id, true});
            resolvePendingLeaves(cam);
        } else {
            publishSemanticLeaves(cam, cloud, msg->header.stamp, frame_id);
        }
        finishDepthCloud(cam, cloud, msg->header.stamp, frame_id, /*is_native_depth_frame=*/true);
        publishGroundPoints(cam, floor_cloud, msg->header.stamp, frame_id, /*is_native_depth_frame=*/true);
    }

    // Shared tail end of both depth sources above: publish the raw
    // deprojected/native cloud as-is, voxel-downsample + republish
    // uncropped (static_structures_node's own input, see the file header),
    // then crop by floor/wall and publish the processed cloud.
    //
    // is_native_depth_frame: whether `cloud`'s points are expressed in this
    // camera's own depth_optical_frame (onNativeDepthCloud) rather than its
    // color_optical_frame (processAlignedDepth's aligned-depth deprojection,
    // and what cam.T_lidar_camera was actually calibrated against — see
    // ensureCameraCalibrationTf). When true, the calibrated global-frame
    // transform gets one extra step, composing with
    // cam.T_color_depth (the RealSense factory depth->color extrinsic,
    // cached in onDepthToColorExtrinsics) to bring a depth-frame point into
    // the SAME frame convention the calibration was computed against,
    // before applying it — otherwise every point would be off by that
    // factory extrinsic's translation (a few cm, not negligible for a
    // wall/floor margin test). The raw-TF-chain fallback (cam.T_base_depth)
    // needs no such correction: ensureBaseDepthTf() looks up base_frame_ ->
    // frame_id directly, whichever frame_id this call was actually given.
    // See depth_processed_voxel_size_'s own declare_parameter comment for
    // why this exists and what it does differently from pcl::VoxelGrid. Key
    // collisions across voxel cells are astronomically unlikely at LiDAR/
    // depth-camera scales (points stay within a few hundred meters at most),
    // so a plain hashed-index map is used instead of jo_detector's own
    // fixed-size array + localSensorRange_ bound (voxelFilter/posToAddress)
    // — simpler, and doesn't need a separate range parameter.
    //
    // Deliberately NOT a literal port of jo_detector's voxelFilter(),
    // which keeps a single RAW point per voxel — specifically whichever one
    // happens to arrive Nth in scan order once a voxel's running count hits
    // the threshold exactly. That point is arbitrary (an accident of pixel
    // scan order, not a geometric property) and still carries that one
    // sample's own sensor noise. This version keeps the actually useful part
    // — voxels with fewer than the threshold's worth of points are pure
    // noise/too-sparse-to-trust and are dropped entirely — but accumulates
    // every point in a voxel that DOES clear the threshold and emits their
    // centroid instead of one raw sample, denoising the emitted point and
    // removing the scan-order dependency. Two passes over the accumulator
    // instead of one over the points, but still linear.
    pcl::PointCloud<pcl::PointXYZ>::Ptr occupancyVoxelFilter(const pcl::PointCloud<pcl::PointXYZ>& in) const {
        auto out = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        if (depth_processed_voxel_size_ <= 0.0 || in.points.empty()) {
            *out = in;
            return out;
        }

        // Two range bands (range = distance from the camera, the cloud is in its own optical frame),
        // each with its own voxel size and minimum point count. Exact voxel key (no hash collisions):
        // 21 bits per axis, offset so negative cells are fine.
        struct VoxelAccum {
            Eigen::Vector3d sum{Eigen::Vector3d::Zero()};
            int count{0};
        };
        auto runBand = [&](bool far_band) {
            const double res = far_band ? depth_processed_voxel_size_far_ : depth_processed_voxel_size_;
            const int thresh = static_cast<int>(far_band ? depth_processed_voxel_occupied_thresh_far_
                                                         : depth_processed_voxel_occupied_thresh_);
            if (res <= 0.0) return;
            std::unordered_map<std::uint64_t, VoxelAccum> occupancy;
            occupancy.reserve(in.points.size());
            constexpr std::int64_t kOffset = 1 << 20;
            for (const auto& pt : in.points) {
                const double r = std::sqrt(static_cast<double>(pt.x) * pt.x + static_cast<double>(pt.y) * pt.y +
                                           static_cast<double>(pt.z) * pt.z);
                if ((r >= depth_processed_split_range_) != far_band) continue;
                const std::int64_t ix = static_cast<std::int64_t>(std::floor(pt.x / res)) + kOffset;
                const std::int64_t iy = static_cast<std::int64_t>(std::floor(pt.y / res)) + kOffset;
                const std::int64_t iz = static_cast<std::int64_t>(std::floor(pt.z / res)) + kOffset;
                const std::uint64_t key = (static_cast<std::uint64_t>(ix & 0x1FFFFF) << 42) |
                                          (static_cast<std::uint64_t>(iy & 0x1FFFFF) << 21) |
                                          static_cast<std::uint64_t>(iz & 0x1FFFFF);
                VoxelAccum& acc = occupancy[key];
                acc.sum += Eigen::Vector3d(pt.x, pt.y, pt.z);
                ++acc.count;
            }
            for (const auto& kv : occupancy) {
                if (kv.second.count < thresh) continue;
                const Eigen::Vector3d centroid = kv.second.sum / static_cast<double>(kv.second.count);
                out->points.emplace_back(
                    static_cast<float>(centroid.x()), static_cast<float>(centroid.y()), static_cast<float>(centroid.z()));
            }
        };
        out->points.reserve(in.points.size() / 4);
        runBand(false);
        runBand(true);
        out->width = static_cast<uint32_t>(out->points.size());
        out->height = 1;
        return out;
    }

    void finishDepthCloud(CameraStream& cam, pcl::PointCloud<pcl::PointXYZ>& cloud,
                           const builtin_interfaces::msg::Time& stamp, const std::string& frame_id,
                           bool is_native_depth_frame) {
        selectStatic(stampSec(stamp));
        cloud.width = static_cast<uint32_t>(cloud.points.size());
        cloud.height = 1;

        sensor_msgs::msg::PointCloud2 out;
        pcl::toROSMsg(cloud, out);
        out.header.stamp = stamp;
        out.header.frame_id = frame_id;
        cam.pub_depth_cloud->publish(out);

        // ---- Downsampled + floor/wall-removed depth cloud ----
        // Voxel-downsample first (in the depth cloud's own frame — cheap,
        // frame-independent), then decide what to drop using a *global-frame
        // copy* of each surviving point; the published cloud itself stays in
        // frame_id throughout — only the removal decision needs the
        // global-frame position.
        pcl::PointCloud<pcl::PointXYZ>::Ptr depth_downsampled(new pcl::PointCloud<pcl::PointXYZ>());
        if (voxel_resolution_ > 0.0 && !cloud.points.empty()) {
            pcl::VoxelGrid<pcl::PointXYZ> voxel;
            voxel.setInputCloud(cloud.makeShared());
            voxel.setLeafSize(
                static_cast<float>(voxel_resolution_), static_cast<float>(voxel_resolution_), static_cast<float>(voxel_resolution_));
            voxel.filter(*depth_downsampled);
        } else {
            *depth_downsampled = cloud;
        }

        // Republish this SAME voxel grid, as-is (no crop) — the depth-side
        // equivalent of pub_lidar_voxelized_, and static_structures_node's own
        // per-camera input (see the file header and CameraStream's own
        // comment on pub_depth_voxelized). Zero extra compute: it's the
        // exact cloud just built above for this camera's own crop.
        {
            sensor_msgs::msg::PointCloud2 voxelized_out;
            pcl::toROSMsg(*depth_downsampled, voxelized_out);
            voxelized_out.header.stamp = stamp;
            voxelized_out.header.frame_id = frame_id;
            cam.pub_depth_voxelized->publish(voxelized_out);
        }

        // See computeGlobalDepthTransform()'s own comment for the full
        // reasoning behind this composition (calibrated T_lidar_camera
        // preferred, cam.T_base_depth as the fallback) — factored out from
        // here so publishGroundPoints() can reuse the exact same logic.
        Eigen::Matrix4d T_global_depth;
        const bool have_global_tf = computeGlobalDepthTransform(cam, frame_id, is_native_depth_frame, T_global_depth, stampSec(stamp));
        if (ground_grid_ && have_global_tf) {     // the camera's near field for the ground height map
            std::vector<Eigen::Vector3d> gpts;
            gpts.reserve(depth_downsampled->points.size());
            for (const auto& pt : depth_downsampled->points)
                gpts.emplace_back((T_global_depth * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0)).head<3>());
            ground_grid_->setCameraPoints(cam.name, std::move(gpts), rclcpp::Time(stamp).seconds());
        }

        // Debug-only global-frame republish (pub_depth_voxelized_global —
        // see that member's own comment on why). Same T_global_depth as the
        // crop decision below, just applied to every surviving voxel
        // instead of only used for a threshold test — no separate transform
        // to keep in sync.
        if (have_global_tf) {
            pcl::PointCloud<pcl::PointXYZ> voxelized_global;
            voxelized_global.points.reserve(depth_downsampled->points.size());
            for (const auto& pt : depth_downsampled->points) {
                const Eigen::Vector4d p_global4 = T_global_depth * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                voxelized_global.points.emplace_back(
                    static_cast<float>(p_global4(0)), static_cast<float>(p_global4(1)), static_cast<float>(p_global4(2)));
            }
            voxelized_global.width = static_cast<uint32_t>(voxelized_global.points.size());
            voxelized_global.height = 1;
            sensor_msgs::msg::PointCloud2 voxelized_global_out;
            pcl::toROSMsg(voxelized_global, voxelized_global_out);
            voxelized_global_out.header.stamp = stamp;
            voxelized_global_out.header.frame_id = global_frame_;
            cam.pub_depth_voxelized_global->publish(voxelized_global_out);
        }

        // Density-gate filter for the processed/detection cloud specifically
        // — separate from depth_downsampled above (voxel_resolution_, stays
        // feeding pub_depth_voxelized only). Runs on the full-resolution
        // `cloud`, not on depth_downsampled — jo_detector's own
        // voxelFilter() likewise runs on the raw deprojected points, not a
        // pre-downsampled cloud.
        pcl::PointCloud<pcl::PointXYZ>::Ptr depth_detection = occupancyVoxelFilter(cloud);

        // Published in global_frame_ (odom), not frame_id — matching
        // pub_lidar_processed_'s own convention (onLidarOdom's Pass 5,
        // always global) instead of every other depth publisher above
        // (pub_depth_cloud/pub_depth_voxelized, deliberately left in
        // sensor frame — see their own comments). This is the one depth
        // output meant to feed the (not-yet-built) detection phase
        // directly, the same way pub_lidar_processed_ already does for
        // LiDAR — a detector consuming both needs them in the SAME frame
        // without independently re-deriving this camera's calibrated
        // transform itself. No have_global_tf fallback: without a global
        // transform there's no correct way to label these points
        // global_frame_ at all, so this cycle's cloud is just skipped
        // (same choice pub_depth_voxelized_global already makes) rather
        // than publish sensor-frame points mislabeled as global.
        if (have_global_tf) {
            pcl::PointCloud<pcl::PointXYZ> depth_final;
            depth_final.points.reserve(depth_detection->points.size());
            for (const auto& pt : depth_detection->points) {
                const Eigen::Vector4d p_global4 = T_global_depth * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                const Eigen::Vector3d p_global = p_global4.head<3>();
                const double h = heightAboveGround(p_global);
                // Lower bound is wall_removal_margin_, not 0.0 — see the
                // matching comment on the LiDAR crop in onLidarOdom for why
                // a plain "h < 0" test leaves roughly half of the actual
                // floor-surface points in the cloud instead of dropping them.
                if (h < wall_removal_margin_ || h > ground_roof_offset_) continue;
                if (isNearAnyWall(p_global)) continue;
                depth_final.points.emplace_back(
                    static_cast<float>(p_global4(0)), static_cast<float>(p_global4(1)), static_cast<float>(p_global4(2)));
            }
            depth_final.width = static_cast<uint32_t>(depth_final.points.size());
            depth_final.height = 1;
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
                "[%s] depth point counts: input=%zu | plain voxel %.2fm (voxelized_sensor)=%zu | "
                "occupancy gate (voxel %.2fm, >=%d pts)=%zu | after floor/roof/wall crop (processed)=%zu",
                cam.name.c_str(), cloud.points.size(), voxel_resolution_, depth_downsampled->points.size(),
                depth_processed_voxel_size_, static_cast<int>(depth_processed_voxel_occupied_thresh_),
                depth_detection->points.size(), depth_final.points.size());

            sensor_msgs::msg::PointCloud2 processed_out;
            pcl::toROSMsg(depth_final, processed_out);
            processed_out.header.stamp = stamp;
            processed_out.header.frame_id = global_frame_;
            cam.pub_depth_processed->publish(processed_out);
            if (camera_time_offset_auto_) measureTimeOffset(cam, depth_final, stampSec(stamp));
        }
    }

    void onLidarOdom(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
                      const nav_msgs::msg::Odometry::ConstSharedPtr& odom_msg) {
        const auto scan_t0 = std::chrono::steady_clock::now();
        lidar_age_ms_.push_back((this->now() - rclcpp::Time(lidar_msg->header.stamp)).seconds() * 1000.0);
        if (lidar_age_ms_.size() >= 50) {
            std::nth_element(lidar_age_ms_.begin(), lidar_age_ms_.begin() + 25, lidar_age_ms_.end());
            RCLCPP_INFO(this->get_logger(), "lidar timing: scan age at processing start %.1f ms (median of 50)", lidar_age_ms_[25]);
            lidar_age_ms_.clear();
        }
        pub_scan_trigger_->publish(lidar_msg->header);
        selectStatic(stampSec(lidar_msg->header.stamp));
        // the camera frames waiting for this scan are processed AFTER the LiDAR cloud is published (on every exit
        // of this callback): run first, a frame already here put its whole depth processing (40-60 ms for a dense
        // stereo cloud) in front of the LiDAR, and the camera crop used the previous scan's ground and leaf cloud
        struct AfterScan {
            PreprocessingNode* n; builtin_interfaces::msg::Time st;
            ~AfterScan() { n->queueDepthTargets(st); }
        } after_scan{this, lidar_msg->header.stamp};
        if (!ensureStaticTf()) {
            return;
        }
        if (!odom_msg->child_frame_id.empty() && odom_msg->child_frame_id != base_frame_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "odom child_frame_id '%s' != configured base_frame '%s' — check odom_topic/base_frame",
                odom_msg->child_frame_id.c_str(), base_frame_.c_str());
        }
        if (!odom_msg->header.frame_id.empty() && odom_msg->header.frame_id != global_frame_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "odom header.frame_id '%s' != configured global_frame '%s' — check odom_topic/global_frame",
                odom_msg->header.frame_id.c_str(), global_frame_.c_str());
        }

        pcl::PointCloud<pcl::PointXYZ> raw_cloud;
        pcl::fromROSMsg(*lidar_msg, raw_cloud);
        if (lidar_point_time_) {
            const Eigen::Matrix4d T_gb = odomToGlobalBase(odom_msg);
            pushPose(stampSec(odom_msg->header.stamp), T_gb);
            alignScan(*lidar_msg, raw_cloud, T_gb);
        }

        // Pass 1 (sensor frame, cheap): validity + local range crop, then a deterministic
        // voxel-centroid in two range bands (lidar_voxel_near_ up to lidar_voxel_split_range_,
        // lidar_voxel_far_ beyond) -> local_pts, the general-purpose cloud's own thinning
        // (unrelated to detection, which moved out to static_structures_node — see the file header).
        // Each surviving point is the centroid (mean) of the raw points in its voxel; no minimum
        // point count is required.
        pcl::PointCloud<pcl::PointXYZ>::Ptr band_near(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PointCloud<pcl::PointXYZ>::Ptr band_far(new pcl::PointCloud<pcl::PointXYZ>());
        for (const auto& pt : raw_cloud.points) {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
            if (std::abs(pt.x) > lidar_range_x_ || std::abs(pt.y) > lidar_range_y_) continue;
            const double r = std::sqrt(static_cast<double>(pt.x) * pt.x + static_cast<double>(pt.y) * pt.y +
                                       static_cast<double>(pt.z) * pt.z);
            (r < lidar_voxel_split_range_ ? band_near : band_far)->points.push_back(pt);
        }
        std::vector<Eigen::Vector4d> local_pts;
        local_pts.reserve(band_near->points.size() + band_far->points.size());
        for (auto& band_leaf : {std::make_pair(band_near, lidar_voxel_near_), std::make_pair(band_far, lidar_voxel_far_)}) {
            auto band = band_leaf.first;
            if (band->points.empty()) continue;
            band->width = static_cast<uint32_t>(band->points.size());
            band->height = 1;
            pcl::PointCloud<pcl::PointXYZ> out;
            if (band_leaf.second > 0.0) {
                pcl::VoxelGrid<pcl::PointXYZ> voxel;
                voxel.setInputCloud(band);
                voxel.setLeafSize(static_cast<float>(band_leaf.second), static_cast<float>(band_leaf.second),
                                  static_cast<float>(band_leaf.second));
                voxel.filter(out);
            } else {
                out = *band;
            }
            for (const auto& pt : out.points) local_pts.emplace_back(pt.x, pt.y, pt.z, 1.0);
        }

        const auto tp1 = std::chrono::steady_clock::now();
        // Pass 2: voxel-downsample the RAW scan directly — no crop of any
        // kind, sensor frame — and publish it as-is. This is the ONLY
        // point static_structures_node's own LiDAR subscription reads from
        // (see the file header and that node's own header comment on why
        // sharing this one voxel-grid pass, instead of it re-acquiring and
        // re-voxelizing raw /velodyne_points itself, is the actual fix for
        // the wall-thickness bug this architecture replaced).
        {
            pcl::PointCloud<pcl::PointXYZ>::Ptr raw_voxelized(new pcl::PointCloud<pcl::PointXYZ>());
            const bool banded = !wall_input_voxel_sizes_.empty() &&
                                wall_input_band_edges_.size() + 1 == wall_input_voxel_sizes_.size();
            if ((banded || wall_input_height_margin_ > 0.0) && !raw_cloud.points.empty()) {
                const Eigen::Matrix4d T_gl = odomToGlobalBase(odom_msg) * T_base_lidar_;
                std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> bands;
                for (size_t b = 0; b < (banded ? wall_input_voxel_sizes_.size() : 1); ++b)
                    bands.emplace_back(new pcl::PointCloud<pcl::PointXYZ>());
                for (const auto& pt : raw_cloud.points) {
                    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
                    if (wall_input_height_margin_ > 0.0) {
                        const Eigen::Vector4d pg = T_gl * Eigen::Vector4d(pt.x, pt.y, pt.z, 1.0);
                        const double h = heightAboveGround(pg.head<3>());
                        if (h < wall_input_height_margin_ || h > ground_roof_offset_ - wall_input_height_margin_) continue;
                    }
                    size_t b = 0;
                    if (banded) {
                        const double r = std::sqrt(static_cast<double>(pt.x) * pt.x + static_cast<double>(pt.y) * pt.y +
                                                   static_cast<double>(pt.z) * pt.z);
                        while (b < wall_input_band_edges_.size() && r >= wall_input_band_edges_[b]) ++b;
                    }
                    bands[b]->points.push_back(pt);
                }
                for (size_t b = 0; b < bands.size(); ++b) {
                    if (bands[b]->points.empty()) continue;
                    bands[b]->width = static_cast<uint32_t>(bands[b]->points.size());
                    bands[b]->height = 1;
                    const double leaf = banded ? wall_input_voxel_sizes_[b] : voxel_resolution_;
                    if (leaf > 0.0) {
                        pcl::PointCloud<pcl::PointXYZ> out;
                        pcl::VoxelGrid<pcl::PointXYZ> voxel;
                        voxel.setInputCloud(bands[b]);
                        voxel.setLeafSize(static_cast<float>(leaf), static_cast<float>(leaf), static_cast<float>(leaf));
                        voxel.filter(out);
                        raw_voxelized->points.insert(raw_voxelized->points.end(), out.points.begin(), out.points.end());
                    } else {
                        raw_voxelized->points.insert(raw_voxelized->points.end(), bands[b]->points.begin(), bands[b]->points.end());
                    }
                }
                raw_voxelized->width = static_cast<uint32_t>(raw_voxelized->points.size());
                raw_voxelized->height = 1;
                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
                    "wall input: raw=%zu -> voxelized_sensor=%zu (height margin %.2f, %zu range bands)",
                    raw_cloud.points.size(), raw_voxelized->points.size(), wall_input_height_margin_, bands.size());
            } else if (voxel_resolution_ > 0.0 && !raw_cloud.points.empty()) {
                pcl::VoxelGrid<pcl::PointXYZ> voxel;
                voxel.setInputCloud(raw_cloud.makeShared());
                voxel.setLeafSize(
                    static_cast<float>(voxel_resolution_), static_cast<float>(voxel_resolution_), static_cast<float>(voxel_resolution_));
                voxel.filter(*raw_voxelized);
            } else {
                *raw_voxelized = raw_cloud;
            }
            sensor_msgs::msg::PointCloud2 voxelized_out;
            pcl::toROSMsg(*raw_voxelized, voxelized_out);
            voxelized_out.header.stamp = lidar_msg->header.stamp;
            voxelized_out.header.frame_id = lidar_msg->header.frame_id.empty() ? lidar_frame_ : lidar_msg->header.frame_id;
            pub_lidar_voxelized_->publish(voxelized_out);
        }

        const auto tp2 = std::chrono::steady_clock::now();
        // The transform itself is one matrix multiply per point (T_global_base
        // is already in the synced odom message; T_base_lidar_ is cached),
        // not a TF lookup per point or even per callback.
        const Eigen::Matrix4d T_global_base = odomToGlobalBase(odom_msg);
        const Eigen::Matrix4d T_global_lidar = T_global_base * T_base_lidar_;

        // Cache for processAlignedDepth to reuse (see the member comment) —
        // depth arrives faster than LiDAR and unsynced, so it can't get its
        // own fresh T_global_base this way; this is at most one LiDAR
        // period stale for it, which is fine for a floor/wall crop.
        T_global_base_latest_ = T_global_base;
        has_odom_ = true;
        pushPose(stampSec(odom_msg->header.stamp), T_global_base);

        // ground_model "grid": this scan (all of it, before any crop: the floor band is what it needs) + the latest
        // camera depth points grow the height map the crops below use.
        if (ground_grid_) {
            std::vector<Eigen::Vector3d> gpts;
            gpts.reserve(local_pts.size());
            for (const auto& p : local_pts) gpts.emplace_back((T_global_lidar * p).head<3>());
            gpts_n_ = gpts.size();
            ground_grid_->update(gpts, T_global_base, rclcpp::Time(lidar_msg->header.stamp).seconds());
            if (pub_ground_grid_->get_subscription_count() > 0) {
                pcl::PointCloud<pcl::PointXYZ> gc;
                for (const auto& q : ground_grid_->cellsForDisplay())
                    gc.points.emplace_back(static_cast<float>(q.x()), static_cast<float>(q.y()), static_cast<float>(q.z()));
                gc.width = static_cast<uint32_t>(gc.points.size());
                gc.height = 1;
                sensor_msgs::msg::PointCloud2 gm;
                pcl::toROSMsg(gc, gm);
                gm.header.stamp = lidar_msg->header.stamp;
                gm.header.frame_id = global_frame_;
                pub_ground_grid_->publish(gm);
            }
        }

        const auto tp3 = std::chrono::steady_clock::now();
        // Pass 3 (global frame, one combined loop): transform local_pts +
        // slope-aware floor/roof crop together, using heightAboveGround()
        // (bounded to [wall_removal_margin_, ground_roof_offset_]) — the
        // MINIMUM signed distance across every camera's own, possibly-tilted
        // plane received from static_structures_node (onWallMarkers()), not fit
        // here; per explicit request, the ground is the UNION of the space
        // below each camera's plane, not one shared/merged plane — see that
        // method's own comment. The lower bound is wall_removal_margin_, NOT
        // 0.0: a real floor-surface point's signedDistance sits close to
        // zero on EITHER side (RANSAC fits the plane roughly through its
        // inliers, not strictly above them), so a plain "h < 0" test only
        // drops the roughly-half of floor points that end up marginally
        // below the fit and keeps the rest — this margin instead drops
        // anything close to the floor plane at all, symmetric to
        // isNearAnyWall's own margin-gated wall strip below.
        pcl::PointCloud<pcl::PointXYZ> global_cloud;
        global_cloud.points.reserve(local_pts.size());
        for (const auto& p : local_pts) {
            const Eigen::Vector4d p_global4 = T_global_lidar * p;
            const Eigen::Vector3d p_global = p_global4.head<3>();
            const double h = heightAboveGround(p_global);
            if (h < wall_removal_margin_ || h > ground_roof_offset_) continue;
            global_cloud.points.emplace_back(
                static_cast<float>(p_global.x()), static_cast<float>(p_global.y()), static_cast<float>(p_global.z()));
        }
        global_cloud.width = static_cast<uint32_t>(global_cloud.points.size());
        global_cloud.height = 1;
        if (yolo_leaf_lidar_beyond_depth_ || yolo_scan_leaf_) {
            // the same wall strip as the published cloud (pass 5): a leaf is matched against clusters of that cloud,
            // and a thin object in front of a wall (a parked bike) has fewer returns in its YOLO box than the wall
            // behind it, so with the wall left in the leaf's depth mode lands on the wall, where no cluster exists
            lidar_leaf_cloud_.clear();
            for (const auto& pt : global_cloud.points)
                if (!isNearAnyWall(Eigen::Vector3d(pt.x, pt.y, pt.z))) lidar_leaf_cloud_.points.push_back(pt);
            lidar_leaf_cloud_.width = static_cast<uint32_t>(lidar_leaf_cloud_.points.size());
            lidar_leaf_cloud_.height = 1;
            lidar_leaf_stamp_ = rclcpp::Time(lidar_msg->header.stamp).seconds();
            if (!lidar_leaf_ring_.empty() && lidar_leaf_stamp_ < lidar_leaf_ring_.back().first - 1.0) lidar_leaf_ring_.clear();
            lidar_leaf_ring_.emplace_back(lidar_leaf_stamp_, std::make_shared<const pcl::PointCloud<pcl::PointXYZ>>(lidar_leaf_cloud_));
            while (lidar_leaf_ring_.size() > 5) lidar_leaf_ring_.pop_front();
            if (yolo_scan_leaf_)
                for (auto& cam : cameras_) {
                    if (!cam->pub_semantic_leaves) continue;
                    cam->pending_scans.push_back({lidar_leaf_stamp_, lidar_msg->header.stamp, lidar_leaf_ring_.back().second});
                    resolveScanLeaves(*cam);
                }
        }

        const auto tp4 = std::chrono::steady_clock::now();
        const int pts_before_budget = static_cast<int>(global_cloud.points.size());
        int n_vox_passes = 0;
        // Pass 4: voxel downsample the general-purpose cloud — adaptive leaf
        // size, matching jo_detector's dynamicDetector::lidarPoseCB/
        // lidarOdomCB (see lidar_processed_voxel_size_'s own declare_parameter
        // comment): only runs at all if still above the point budget, and
        // escalates the leaf size until back under it.
        // lidar_processed_voxel_max_range > 0: only points closer than that (horizontal range from the sensor) are
        // voxelized; farther ones are already sparser than the leaf and pass untouched (a far object keeps all of
        // its returns), the budget still counts them.
        pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PointCloud<pcl::PointXYZ> far_pts;
        if (lidar_processed_voxel_max_range_ > 0.0) {
            const Eigen::Vector3d sensor = T_global_lidar.block<3, 1>(0, 3);
            for (const auto& pt : global_cloud.points) {
                if (std::hypot(pt.x - sensor.x(), pt.y - sensor.y()) < lidar_processed_voxel_max_range_) downsampled->points.push_back(pt);
                else far_pts.points.push_back(pt);
            }
            downsampled->width = static_cast<uint32_t>(downsampled->points.size());
            downsampled->height = 1;
        } else {
            *downsampled = global_cloud;
        }
        float leaf = static_cast<float>(lidar_processed_voxel_size_);
        if (lidar_processed_voxel_size_ > 0.0) {
            pcl::VoxelGrid<pcl::PointXYZ> voxel;
            while (static_cast<int>(downsampled->size() + far_pts.size()) > lidar_processed_downsample_threshold_ &&
                   !downsampled->empty() && leaf < 2.0f) {
                voxel.setInputCloud(downsampled);
                voxel.setLeafSize(leaf, leaf, leaf);
                pcl::PointCloud<pcl::PointXYZ>::Ptr next(new pcl::PointCloud<pcl::PointXYZ>());
                voxel.filter(*next);
                // near band alone cannot bring the total under budget (far points are never voxelized): stop
                if (lidar_processed_voxel_max_range_ > 0.0 && next->size() == downsampled->size()) { downsampled = next; break; }
                downsampled = next;
                ++n_vox_passes;
                if (downsample_leaf_jump_ && static_cast<int>(downsampled->size() + far_pts.size()) > lidar_processed_downsample_threshold_)
                    leaf *= std::max(1.1f, 1.05f * std::sqrt(static_cast<float>(downsampled->size() + far_pts.size()) /
                                                             static_cast<float>(lidar_processed_downsample_threshold_)));
                else
                    leaf *= 1.1f;
            }
        }
        downsampled->points.insert(downsampled->points.end(), far_pts.points.begin(), far_pts.points.end());
        downsampled->width = static_cast<uint32_t>(downsampled->points.size());
        downsampled->height = 1;

        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
            "lidar point counts: raw=%u | after floor/roof crop=%zu | adaptive voxel (final leaf %.3f m, budget %d)=%zu | scan %.1f ms",
            lidar_msg->width * lidar_msg->height, global_cloud.points.size(),
            downsampled->size() < global_cloud.points.size() ? leaf / 1.1f : 0.0f,
            lidar_processed_downsample_threshold_, downsampled->size(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - scan_t0).count());

        const auto tp5 = std::chrono::steady_clock::now();
        // Pass 5: strip points near a wall_planes_global_ entry (also
        // received from static_structures_node), then publish.
        pcl::PointCloud<pcl::PointXYZ> final_cloud;
        final_cloud.points.reserve(downsampled->points.size());
        for (const auto& pt : downsampled->points) {
            if (isNearAnyWall(Eigen::Vector3d(pt.x, pt.y, pt.z))) continue;
            final_cloud.points.push_back(pt);
        }
        final_cloud.width = static_cast<uint32_t>(final_cloud.points.size());
        final_cloud.height = 1;

        sensor_msgs::msg::PointCloud2 out;
        pcl::toROSMsg(final_cloud, out);
        out.header.stamp = lidar_msg->header.stamp;
        out.header.frame_id = global_frame_;
        pub_lidar_processed_->publish(out);
        if (pub_lidar_above_ground_->get_subscription_count() > 0) {   // after the detection cloud, which must not wait for it
            sensor_msgs::msg::PointCloud2 above;
            sensor_msgs::PointCloud2Modifier mod(above);
            mod.setPointCloud2Fields(3, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                     "z", 1, sensor_msgs::msg::PointField::FLOAT32);
            mod.resize(global_cloud.points.size());
            sensor_msgs::PointCloud2Iterator<float> x(above, "x"), y(above, "y"), z(above, "z");
            for (const auto& p : global_cloud.points) { *x = p.x; *y = p.y; *z = p.z; ++x; ++y; ++z; }
            above.header = out.header;
            pub_lidar_above_ground_->publish(above);
        }
        if (pub_lidar_range_image_->get_subscription_count() > 0) {
            const auto ti = std::chrono::steady_clock::now();
            sensor_msgs::msg::Image img;
            img.header = lidar_msg->header;
            img.header.frame_id = lidar_frame_;
            img.width = sins::range_image::kCols; img.height = sins::range_image::kRows;
            img.encoding = "16UC1"; img.step = img.width * 2;
            img.data.assign(static_cast<size_t>(img.step) * img.height, 0);
            auto* px = reinterpret_cast<uint16_t*>(img.data.data());
            for (const auto& p : raw_cloud.points) sins::range_image::add(px, p.x, p.y, p.z);
            pub_lidar_range_image_->publish(img);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti).count();
            range_image_ms_ += ms; range_image_ms_max_ = std::max(range_image_ms_max_, ms);
            if (++range_image_n_ % 100 == 0)
                RCLCPP_INFO(this->get_logger(), "range image: %ld scans, mean %.2f max %.2f ms", range_image_n_, range_image_ms_ / range_image_n_, range_image_ms_max_);
        }
        if (preproc_pass_timing_) {
            const auto tp6 = std::chrono::steady_clock::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            pass_ms_.push_back({ms(scan_t0, tp1), ms(tp1, tp2), ms(tp2, tp3), ms(tp3, tp4), ms(tp4, tp5), ms(tp5, tp6)});
            ++pass_scans_;
            if (n_vox_passes > 0) ++pass_over_budget_;
            if (ground_grid_) { const auto g = ground_grid_->lastMs(); grid_ms_.push_back({g[0], g[1], g[2], static_cast<double>(ground_grid_->lastMem()),
                                                                                             static_cast<double>(gpts_n_), 0.0}); }
            pass_vox_passes_ += n_vox_passes;
            pass_max_points_ = std::max(pass_max_points_, pts_before_budget);
            if (pass_ms_.size() >= 50) {
                std::array<double, 6> med{};
                for (size_t k = 0; k < 6; ++k) {
                    std::vector<double> v;
                    for (const auto& r : pass_ms_) v.push_back(r[k]);
                    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                    med[k] = v[v.size() / 2];
                }
                RCLCPP_INFO(this->get_logger(),
                    "preproc pass timing (median of %zu): pass1 crop+band voxel %.1f | pass2 raw grid %.1f | odom+ground grid %.1f | "
                    "pass3 transform+floor/roof crop %.1f | pass4 budget voxel %.1f | pass5 walls+publish %.1f ms || cumulative: "
                    "%d scans, %d over budget %d (voxel passes %d), max points before budget %d | ground grid flat-vs-ref check: %zu scans, %zu differing cells",
                    pass_ms_.size(), med[0], med[1], med[2], med[3], med[4], med[5], pass_scans_, pass_over_budget_,
                    lidar_processed_downsample_threshold_, pass_vox_passes_, pass_max_points_,
                    ground_grid_ ? ground_grid_->verifyScans() : size_t(0), ground_grid_ ? ground_grid_->verifyDiffCells() : size_t(0));
                pass_ms_.clear();
                if (!grid_ms_.empty()) {
                    std::array<double, 6> gm{};
                    for (size_t k = 0; k < 5; ++k) {
                        std::vector<double> v;
                        for (const auto& r : grid_ms_) v.push_back(r[k]);
                        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                        gm[k] = v[v.size() / 2];
                    }
                    RCLCPP_INFO(this->get_logger(), "ground grid timing (median): bucket points %.1f | memory prune %.1f | traversal %.1f ms "
                                "| memory cells %.0f | input points %.0f | window cells %d", gm[0], gm[1], gm[2], gm[3], gm[4],
                                ground_grid_->windowCells());
                    grid_ms_.clear();
                }
            }
        }
    }
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<PreprocessingNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
