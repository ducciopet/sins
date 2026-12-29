/*
    FILE: dbscan_detector_node.cpp
    ---------------------------------
    DBSCAN obstacle detection on the LiDAR cloud and on every depth camera's
    cloud, producing 3D oriented bounding boxes (OBB), and FUSING the sources:
    each source's boxes are still published separately (to check them one by
    one), and the fused set — one box per physical object, LiDAR + cameras —
    is published on .../fused/*. No tracking yet.

    Fusion (fuseAndPublish): a pending "tick" holds the LiDAR result of one scan
    and gathers each camera's result (their stamps agree within
    fusion_stamp_tolerance; a camera cloud arrives ~45 ms after the LiDAR one,
    so the tick waits for all cameras or fusion_timeout_sec). Then:
      1. One-to-one MUTUAL best match between sources (like jo_detector's
         BboxesMerger, but on rotated footprints): two boxes of different
         sources are the same object only if each is the other's best
         3D-IoU partner in that source and IoU >= fusion_iou_thresh (0.6, as
         jo_detector's lidar_visual_filtering_BBox_IOU_threshold; peers within
         one source use fusion_iou_same 0.4 = samegroupIOU_threshold).
         A big box can never swallow two neighbours through a chain.
      2. NESTING as a parent/child hierarchy. A group nested in a bigger one
         (volume IOV >= fusion_iov_cross across sensors, fusion_iov_same within one) is
         its child only with evidence of being the same object: it brings a
         source the parent lacks, or its points are attached to the parent's
         (closest pair <= fusion_nest_attach_dist — a fragment of it). A small
         object in the empty interior of a bigger box (notch of an L-shaped
         cluster) is NOT a child and stays separate. Each child takes its best
         parent; parents are resolved bottom-up: one child is absorbed; two or
         more mutually disjoint children mean the parent was an over-merged
         cluster and it is replaced by its leaves (fusion_nested_multi_child).
    Whenever groups are merged: union of the points, range-banded voxel
    centroid (fusion_voxel_*, the LiDAR's own values, so the density is not
    changed by the union) and an OBB refit on that union (not a union of boxes,
    which would inflate an oriented box). Boxes seen by one source only pass
    through untouched. No tracking yet.
*/
#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/time_reference.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <functional>
#include <deque>
#include <fstream>
#include <future>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "sins/stamp_history.hpp"
#include "sins/scan_time.hpp"
#include <map>
#include "sins/box_fusion.hpp"
#include "sins/cluster_obb.hpp"

using sins::Obb;

namespace {

struct SourceResult {
    size_t small_kept = 0;   // clusters below min_box_volume kept by small_cluster_track_margin
    std::vector<Obb> boxes;
    std::vector<std::vector<int>> box_points;   // indices into pts of each kept box's cluster
    std::vector<std::string> box_class;         // YOLO class name per box, only set for "<camera>_yolo" leaf sources (else empty)
    std::vector<char> box_edge;                  // leaf sources: 1 = the detection was cut by the image border (scan leaf "edge" field)
    std::vector<int> box_track_id;               // YOLO 2D (ByteTrack) track id per box, only set for "<camera>_yolo" leaf sources (else -1) — see onLeaves()'s own comment on why this used to be discarded
    std::vector<Eigen::Vector3f> pts;           // all input points
    std::vector<int> point_cluster;             // cluster index per point, -1 = none/dropped
    size_t num_points = 0;
    size_t num_clusters = 0;
    size_t flat_boxes = 0;    // boxes lower than 0.2 m but longer than 1 m (a wall split into one box per ring)
    size_t large_boxes = 0;   // boxes with a footprint side > 1.5 m (fusion indicator)
    size_t splits = 0;        // clusters split into a tall column + the low rest
    std::vector<int> box_split_parent;          // per kept box: id of the pre-split DBSCAN cluster when the splitter cut it (else -1)
    double ms = 0.0;
    bool valid = false;
};

// Range-adaptive DBSCAN radius: eps grows linearly from `near` (at the sensor) to `far` (at range_far
// and beyond), following the LiDAR's spacing that grows with distance. near == far = constant eps.
struct EpsRange {
    double near = 0.2, far = 0.2, range_far = 10.0;
    // Vertical radius: at least the horizontal eps, and at least margin * (vertical spacing of the
    // sensor's rings at that range) when vert_angle_deg > 0 (0 = isotropic).
    double vert_angle_deg = 0.0, vert_margin = 1.4;
    float at(double r) const {
        const double t = range_far > 0.0 ? std::min(1.0, std::max(0.0, r / range_far)) : 1.0;
        return static_cast<float>(near + (far - near) * t);
    }
    float atZ(double r) const {
        const float xy = at(r);
        if (vert_angle_deg <= 0.0) return xy;
        return std::max(xy, static_cast<float>(vert_margin * r * std::tan(vert_angle_deg * M_PI / 180.0)));
    }
};

// Geometric split of an over-merged cluster ("a person walking past some boxes"): a tall column sticking out of a low plateau.
struct SplitParams {
    bool enabled = false;
    double min_footprint = 0.8;   // [m^2] only clusters whose box footprint is at least this big are examined
    double split_height = 0.7;    // [m] height above the local ground separating the low plateau from the tall part
    double tall_height = 1.0;     // [m] a part above split_height is a tall object only if it reaches this height
    double column_margin = 0.15;  // [m] low points closer than this (in the horizontal plane) to a tall part belong to its column
};

// small_cluster_track_margin: footprint where a published agent (dynamic or potentially dynamic track) is expected at the time of a cloud
struct ExpectedPlace {
    double x, y, c, s, hl, hw;   // centre, cos/sin of the yaw, half sides already grown by the margin
    bool holds(double px, double py) const {
        const double dx = px - x, dy = py - y;
        return std::abs(c * dx + s * dy) <= hl && std::abs(-s * dx + c * dy) <= hw;
    }
};

struct FloorPlane {
    Eigen::Vector3d point;   // a point on the plane (global frame)
    Eigen::Vector3d normal;  // unit, pointing up
};

struct Stats {
    double ms = 0, points = 0, clusters = 0, boxes = 0, large = 0, flat = 0, splits = 0;
    int n = 0;
};

}  // namespace

class DbscanDetectorNode : public rclcpp::Node {
public:
    DbscanDetectorNode() : Node("dbscan_detector_node") {
        // dbscan_csr_threads (0 = off, the reference implementation): exact-output fast DBSCAN on this many threads (see
        // sins/cluster_obb.hpp FAST PATH). dbscan_csr_verify: run both, log mismatching calls (expected 0) and both times.
        sins::dbscanCsrThreads() = static_cast<int>(declare_parameter<int64_t>("dbscan_csr_threads", 0));
        sins::dbscanCsrVerify() = declare_parameter<bool>("dbscan_csr_verify", false);
        global_frame_ = declare_parameter<std::string>("global_frame", "odom");
        camera_names_ = declare_parameter<std::vector<std::string>>("camera_names", {"front_camera", "back_camera"});
        lidar_topic_ = declare_parameter<std::string>("lidar_topic", "/sins/lidar/processed");
        camera_topic_template_ = declare_parameter<std::string>(
            "camera_topic_template", "/sins/{camera}/depth/processed");

        const std::string obb_mode = declare_parameter<std::string>("obb_mode", "pca3d");
        yaw_only_ = (obb_mode == "yaw");
        if (obb_mode != "yaw" && obb_mode != "pca3d")
            RCLCPP_WARN(get_logger(), "obb_mode '%s' unknown, using pca3d", obb_mode.c_str());

        lidar_eps_.near = declare_parameter<double>("lidar_eps_near", 0.12);
        lidar_eps_.far = declare_parameter<double>("lidar_eps_far", 0.3);
        lidar_eps_.range_far = declare_parameter<double>("lidar_eps_range_far", 15.0);
        lidar_eps_.vert_angle_deg = declare_parameter<double>("lidar_eps_vertical_angle_deg", 0.0);
        lidar_eps_.vert_margin = declare_parameter<double>("lidar_eps_vertical_margin", 1.4);
        lidar_min_points_ = declare_parameter<int>("lidar_min_points", 8);
        camera_eps_.near = declare_parameter<double>("camera_eps_near", 0.1);
        camera_eps_.far = declare_parameter<double>("camera_eps_far", 0.1);
        camera_eps_.range_far = declare_parameter<double>("camera_eps_range_far", 5.0);
        odom_topic_ = declare_parameter<std::string>("odom_topic", "/odometry/filtered");
        camera_min_points_ = declare_parameter<int>("camera_min_points", 8);

        const auto max_ext = declare_parameter<std::vector<double>>("max_box_extent", {3.0, 3.0, 2.5});
        if (max_ext.size() == 3) max_extent_ = Eigen::Vector3d(max_ext[0], max_ext[1], max_ext[2]);
        max_volume_ = declare_parameter<double>("max_box_volume", 12.0);
        min_volume_ = declare_parameter<double>("min_box_volume", 1e-3);
        // small_cluster_track_margin [m] (default -1 = off; 29/12): min_box_volume judges a volume, but a sensor sees one side only: a person half hidden
        // is a thin surface with almost no volume and is dropped, although its points passed the clustering. From 0 up, a cluster below min_box_volume is
        // kept if its centre lies in the box of a published agent (dynamic or potentially dynamic track of the last 0.5 s, moved on to the
        // stamp of the cloud with its velocity if dynamic) grown by this margin. Elsewhere the limit stays: most small clusters are clutter.
        small_track_margin_ = declare_parameter<double>("small_cluster_track_margin", -1.0);
        stats_period_ = declare_parameter<double>("stats_log_period_sec", 5.0);

        pub_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>(
            "/sins/dbscan_detector/boxes_markers", rclcpp::QoS(10));
        lidar_pub_ = create_publisher<vision_msgs::msg::Detection3DArray>("/sins/dbscan_detector/lidar/detections3d", rclcpp::QoS(10));
        lidar_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/sins/dbscan_detector/lidar/clusters", rclcpp::SensorDataQoS());

        marker_lifetime_sec_ = declare_parameter<double>("marker_lifetime_sec", 0.0);
        // Same class list preprocessing_node loads (cfg/coco.names by default) to turn the semantic leaves'
        // numeric class_idx back into a name — see onLeaves() and this node's own header.
        {
            const std::string class_names_path = ament_index_cpp::get_package_share_directory("sins") +
                "/" + declare_parameter<std::string>("yolo_class_names_path", "cfg/coco.names");
            std::ifstream f(class_names_path);
            std::string line;
            while (std::getline(f, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) class_names_.push_back(line);
            }
            RCLCPP_INFO(get_logger(), "Loaded %zu YOLO class names from %s", class_names_.size(), class_names_path.c_str());
        }
        split_.enabled = declare_parameter<bool>("split_enabled", false);
        split_.min_footprint = declare_parameter<double>("split_min_footprint", 0.8);
        split_.split_height = declare_parameter<double>("split_height", 0.7);
        split_.tall_height = declare_parameter<double>("split_tall_height", 1.0);
        split_.column_margin = declare_parameter<double>("split_column_margin", 0.15);
        yolo_refine_enabled_ = declare_parameter<bool>("yolo_refine_enabled", true);
        // 0.2 was picked assuming a reasonably tight 3D match between a leaf and its true fused object; measured
        // against this bag, a CORRECT match for a non-rectangular object (a person, via a plain 2D box with no
        // instance segmentation — the box's rectangle always includes some same-depth background around the
        // actual silhouette) tops out around 0.15-0.3 IoU even with the valley-bounded depth extraction above,
        // not the near-1.0 a tight match would otherwise suggest. The REAL correctness guard here is the
        // distance-sanity check below (candidate center must be close to the fused object's own), not this
        // threshold — so it's lowered to match what a genuinely correct match actually achieves instead of
        // rejecting it outright.
        yolo_refine_min_iou_ = declare_parameter<double>("yolo_refine_min_iou", 0.12);
        yolo_refine_margin_ = declare_parameter<double>("yolo_refine_margin", 0.10);
        yolo_refine_nested_ = declare_parameter<bool>("yolo_refine_nested", false);
        // "iou" (default): leaf box vs object box 3D IoU + ambiguity/distance/retention tests; "points": the object
        // sharing the most of the leaf's points (see the refinement loop)
        yolo_refine_points_ = declare_parameter<std::string>("yolo_refine_assoc", std::string("iou")) == "points";
        // Minimum physical height per class (parallel lists; empty = no check): a YOLO class is only given to an
        // object at least that tall (see the size check in the refinement loop)
        {
            const auto cls = declare_parameter<std::vector<std::string>>("yolo_class_min_height_classes", std::vector<std::string>{});
            const auto hgt = declare_parameter<std::vector<double>>("yolo_class_min_height_values", std::vector<double>{});
            for (size_t i = 0; i < std::min(cls.size(), hgt.size()); ++i) yolo_class_min_height_[cls[i]] = hgt[i];
        }
        // Misattribution guard: when a person stands close to another object, its fused box can end up a
        // near-tie with the person's own fused box for IoU against the YOLO leaf (imperfect box fit, partial
        // occlusion, ...) — refining the wrong one is exactly how a NEARBY GENERIC OBJECT inherits the semantic
        // class, at the detection/fusion level rather than by any track-association mistake downstream in
        // tracker_node. Two independent checks below, both "skip this tick" (never refine the wrong object,
        // even at the cost of an occasional missed refinement):
        //  - min IoU margin over the runner-up candidate (a real near-tie is ambiguous, not a clear winner)
        //  - the leaf's own box and the chosen fused box must be near-coincident (they are built from
        //    overlapping views of the SAME physical object) — a "best" that is really just an adjacent object
        //    is rejected even when it is the ONLY candidate above yolo_refine_min_iou_.
        // Lowered alongside yolo_refine_min_iou above, proportionately: an 0.08 ABSOLUTE margin was a large
        // fraction of a ~0.2+ typical IoU, but is disproportionately strict now that genuinely correct matches
        // often only reach ~0.15-0.3 — a real competitor's IoU and the true match's can both be modest in that
        // range without the pairing actually being ambiguous.
        yolo_refine_min_iou_margin_ = declare_parameter<double>("yolo_refine_min_iou_margin", 0.05);
        // Retention-fraction guard (v1 has no cut at all, so no direct equivalent — but it carries the same
        // spirit as dynamicDetector.cpp's own yoloPointFractionThresh_/sparseLargeBox checks: don't trust a
        // match built from only a SLIVER of the evidence). The cut below keeps only the fused object's own
        // points that fall inside the leaf's rotated box; camera_min_points_ is an ABSOLUTE floor on that
        // "inside" count, with no check on how much of the PRE-CUT object it actually represents. A fused
        // object with plenty of points pre-cut can still pass that absolute floor while keeping only a thin,
        // barely-representative corner of itself — observed on a live bag (negative-X "person" misclassification
        // report): a healthy ~200-point fused object intermittently produced sub-20-point "inside" sets a few
        // ticks in a row, each one individually clearing camera_min_points_, that the tracker then received as
        // that tick's own detection size — this is what let it "follow" a nearby, mostly-unrelated sliver of
        // points instead of its own well-formed object. Requiring a minimum RETENTION fraction in addition to
        // the absolute floor rejects a marginal/coincidental overlap outright rather than accepting it as a
        // valid, if small, match.
        yolo_refine_min_retention_ = declare_parameter<double>("yolo_refine_min_retention", 0.35);
        // diagnostic: every yolo_refine rejection is logged (with the leaf position), not one per 2 s — offline
        // attribution of a still object whose leaf never classified its cluster (eval/diagnostics/pd_funnel.py)
        yolo_refine_log_all_ = declare_parameter<bool>("yolo_refine_log_all", false);
        yolo_keep_rest_ = declare_parameter<bool>("yolo_refine_keep_rest", true);
        leaves_enabled_ = declare_parameter<bool>("leaves_enabled", true);
        // ABLATION switch (default false, 25/11; for the paper's leave-one-out only): a refining leaf gives its class to
        // the fused object but does not cut it to the leaf's points (and absorbs nothing).
        yolo_refine_class_only_ = declare_parameter<bool>("yolo_refine_class_only", false);
        leaves_topic_template_ = declare_parameter<std::string>("leaves_topic_template", "/sins/{camera}/semantic_leaves");
        const auto fc = declare_parameter<std::vector<double>>("fused_color", {1.0, 1.0, 0.0});
        if (fc.size() == 3) fused_color_ = {static_cast<float>(fc[0]), static_cast<float>(fc[1]), static_cast<float>(fc[2])};
        fusion_enabled_ = declare_parameter<bool>("fusion_enabled", true);
        fusion_footprint_metric_ = declare_parameter<std::string>("fusion_metric", "footprint") == "footprint";
        fusion_z_overlap_ = declare_parameter<double>("fusion_z_overlap", 0.3);
        fusion_nest_thresh_ = declare_parameter<double>("fusion_nest_thresh", 0.8);
        fusion_nest_z_ = declare_parameter<double>("fusion_nest_z", 0.6);
        fusion_iou_thresh_ = declare_parameter<double>("fusion_iou_thresh", 0.2);
        fusion_iou_same_ = declare_parameter<double>("fusion_iou_same", 0.0);
        fusion_iov_cross_ = declare_parameter<double>("fusion_iov_cross", 0.7);
        fusion_iov_same_ = declare_parameter<double>("fusion_iov_same", 0.5);
        fusion_margin_ = declare_parameter<double>("fusion_margin", 0.05);
        fusion_stamp_tolerance_ = declare_parameter<double>("fusion_stamp_tolerance", 0.08);
        fusion_timeout_sec_ = declare_parameter<double>("fusion_timeout_sec", 0.12);
        // ADAPTIVE WAIT (fusion_adaptive_wait, default false): every camera source's arrival delay after its scan is
        // measured all the time (also when nobody waits for it); a scan waits only for the sources whose median delay
        // over the last 30 arrivals is within fusion_timeout_sec. A camera that always comes too late (a slow YOLO,
        // a frame rate below the LiDAR's) no longer costs the full timeout on every scan for nothing; its data is
        // still fused whenever it is already there.
        fusion_adaptive_wait_ = declare_parameter<bool>("fusion_adaptive_wait", false);
        // > 0: YOLO leaves are built when the detections of their own image arrive (preprocessing yolo_leaf_sync), often
        // after their scan was fused. A leaf up to this old [s] that no scan has used yet joins the NEXT scan instead
        // of being dropped, and the fusion no longer waits for leaves (only for the camera clouds). The leaf is a
        // region prior (class + extent), not geometry: a person moves ~15 cm in 100 ms, the overlap still holds.
        fusion_late_leaves_max_age_ = declare_parameter<double>("fusion_late_leaves_max_age", 0.0);
        // true: a LATE leaf (older than this scan beyond fusion_stamp_tolerance) is moved to the scan instant with the
        // velocity of the tracker's track it belongs to (the track predicted back to the image stamp, nearest within
        // fusion_late_leaves_track_radius of the leaf), then refines geometry like an on-time leaf. The robot's own
        // motion is already out (leaf and scan are in the global frame, each with the pose at its own stamp): only the
        // object's motion separates them. A leaf with no track nearby keeps the class-only rule. With a camera that is
        // on time the leaf is never late and nothing changes.
        fusion_late_leaves_motion_comp_ = declare_parameter<bool>("fusion_late_leaves_motion_comp", false);
        fusion_late_leaves_track_radius_ = declare_parameter<double>("fusion_late_leaves_track_radius", 1.5);
        // true: "retro fusion" of late leaves. A leaf built from the image of the PREVIOUS scan (it arrives ~40 ms after
        // that scan was fused) is matched to that scan's own clusters, kept in memory: same instant, exact alignment, the
        // leaf's points select exactly the object's points (as an on-time leaf does). Each leaf-selected part, and the rest
        // of its cluster, gives a seed (its horizontal centroid). On the current scan, a cluster whose footprint (grown by
        // yolo_refine_margin) holds two or more seeds is split by assigning every point to the nearest seed: neighbours
        // the LiDAR sees as one cluster are separated by the mask of the scan before. No leaf is moved with a velocity
        // (people move ~15 cm in 100 ms, less than the distance between two of them); no wait, so no added latency.
        // The leaf-selected parts get the leaf's class. Default off = paper-v2.
        fusion_retro_leaves_ = declare_parameter<bool>("fusion_retro_leaves", false);
        // > 0 (scan leaves, preprocessing yolo_scan_leaf): a scan waits up to this [s] (wall clock, from its own
        // arrival) for the YOLO leaves stamped with ITS OWN stamp, and only for them (camera clouds already there are
        // fused, later ones are not waited for). 0 = paper-v2 behaviour (fusion_timeout_sec / late leaves).
        fusion_leaf_wait_sec_ = declare_parameter<double>("fusion_leaf_wait_sec", 0.0);
        // fusion_camera_wait (default false = off): the CAMERA CLOUD (its clusters) of a scan is treated like the scan's leaves.
        // Off: a scan is fused as soon as its leaves are there, with the camera cloud or without it, whichever came first, so
        // the same recording gives different boxes from run to run; and a frame of the scan before, still within
        // fusion_stamp_tolerance, keeps out the nearer frame that arrives later. On: the nearest frame wins, and the scan
        // waits for it, never beyond fusion_leaf_wait_sec. Works only with fusion_leaf_wait_sec > 0.
        fusion_camera_wait_ = declare_parameter<bool>("fusion_camera_wait", false);
        // fusion_camera_announced (with fusion_camera_wait; default false = off): the camera cloud of a scan is the one preprocessing announces
        // on /sins/<camera>/depth/scan_frame (depth_frame_before_scan). Off: guessed from the shortest gap between frames, and with an
        // irregular camera the scan waited, up to fusion_leaf_wait_sec, for a frame that had never been taken.
        fusion_camera_announced_ = declare_parameter<bool>("fusion_camera_announced", false);
        // fusion_camera_motion_comp (default false = off): a camera cluster on a MOVING track is moved from the instant of its frame to the
        // instant of the scan (track velocity x (scan - frame)) before it is merged with the scan's clusters. Without it one object seen at
        // two instants is joined as if it were longer. A cluster is on a track when its centre lies in the track's box, predicted at the
        // frame's instant and enlarged by fusion_camera_motion_margin [m]. The tracks are those of the scan before, chosen by stamp. Needs
        // true frame times (<camera>.depth_time_offset): with wrong ones it moves the points the wrong way.
        fusion_camera_motion_comp_ = declare_parameter<bool>("fusion_camera_motion_comp", false);
        fusion_camera_motion_margin_ = declare_parameter<double>("fusion_camera_motion_margin", 0.3);
        // fusion_lidar_instant (default false = off; needs lidar_point_time in preprocessing): the same for the clusters of the LiDAR and for the
        // leaves cut from the scan: what lies in a direction was taken at the instant at which the turn passed there, not at the stamp. With
        // fusion_camera_motion_comp everything that is joined, and the measure the tracker gets, then refers to one instant, the stamp of the scan.
        // NOT TO BE USED (28/12, Marina di Pisa: recall 67.9 -> 64.4%): only clusters on a track already called moving are shifted, so the object
        // jumps back when the label goes and looks slower just when the tracker decides. Kept to repeat that test; see fusion_camera_to_lidar.
        fusion_lidar_instant_ = declare_parameter<bool>("fusion_lidar_instant", false);
        // fusion_camera_to_lidar (default false = off): the LiDAR clusters stay where they were measured; a camera cluster is moved from the
        // instant of its frame to the instant at which the turn passed over that place (stamp + /sins/lidar/point_time; without a table, the
        // stamp), by the velocity of the track it lies on. Only tracks called moving: still ones carry false velocities (10_w2: median 0.5 m/s).
        // The shift does not switch with the label, which would make the object jump: it grows and fades over kShiftRamp = 1 s. The published boxes are brought to the stamp by tracker_node (track_publish_at_stamp).
        fusion_camera_to_lidar_ = declare_parameter<bool>("fusion_camera_to_lidar", false);
        if (fusion_lidar_instant_ || fusion_camera_to_lidar_)
            point_time_sub_ = create_subscription<sensor_msgs::msg::LaserScan>("/sins/lidar/point_time", rclcpp::QoS(10).reliable(),
                [this](const sensor_msgs::msg::LaserScan::ConstSharedPtr m) { scan_time_hist_.push(stampSec(m->header.stamp), sins::ScanTimeTable::fromMsg(*m)); });
        // fusion_camera_motion_cameras: only these cameras (default empty = all). List the ones whose capture time has been measured: with an
        // uncertainty as large as the frame's age the correction is as likely to worsen as to help.
        for (const auto& c : declare_parameter<std::vector<std::string>>("fusion_camera_motion_cameras", std::vector<std::string>{}))
            if (!c.empty()) fusion_camera_motion_cameras_.insert(c);
        // fusion_camera_max_ahead [s] (with fusion_camera_wait; default 0.03): a frame taken later than this after the scan is left
        // to the next one, and is not waited for: the wait stays short and the choice depends on the stamps, not on the arrivals.
        fusion_camera_max_ahead_ = declare_parameter<double>("fusion_camera_max_ahead", 0.03);
        // true: a leaf whose detection touches the image border (field "edge") gives its class but never cuts: the
        // camera saw only part of the object, the LiDAR may see the rest outside the image
        fusion_edge_leaves_class_only_ = declare_parameter<bool>("fusion_edge_leaves_class_only", false);
        // true: the leaf cuts its object by FOOTPRINT only (any height): a mask misses thin parts (legs, a bike's
        // frame, a car's wheels at the mask resolution) and the points above/below the leaf's own height range
        // belong to the same body. Two bodies are not stacked in a footprint in these scenes.
        yolo_refine_footprint_cut_ = declare_parameter<bool>("yolo_refine_footprint_cut", false);
        // v4 (11/12, V7c diagnosis): a piece left over by a leaf cut whose horizontal centre lies over the kept object's
        // footprint (+ yolo_refine_rejoin_margin) rejoins it instead of becoming an object of its own: two objects do not
        // stand stacked on one footprint. V7c: the mask misses the top of a person (head, shoulders, a carried object), the
        // leftover 0.4 m slab above the body became a second track that swapped identity with the person every few frames.
        yolo_refine_rejoin_stacked_ = declare_parameter<bool>("yolo_refine_rejoin_stacked", false);
        yolo_refine_rejoin_margin_ = declare_parameter<double>("yolo_refine_rejoin_margin", 0.30);
        // yolo_refine_cut_gated (default false = paper-v2 / V7 behaviour: an on-time leaf always cuts its object). true: the
        // leaf cuts only with physical evidence that the object is merged with something else, otherwise it labels the
        // object and absorbs its fragments without removing any point. V7d cut audit (11/12): 86% of the person cuts
        // acted on boxes that already fitted the person (~1% merged), and a mask narrower than the body removed points
        // from it. Evidence (any): (a) >= yolo_refine_cut_gate_min_out of the object's points lie outside the leaf's
        // FOOTPRINT (+ yolo_refine_margin), and at least camera_min_points of them: merged sideways; (b) the object is taller
        // than the leaf by > yolo_refine_cut_gate_height_margin: merged with something above/below; (c) another leaf of the
        // same camera and scan has its centre inside the object's footprint: one cluster, several masks.
        yolo_refine_cut_gated_ = declare_parameter<bool>("yolo_refine_cut_gated", false);
        yolo_refine_cut_gate_min_out_ = declare_parameter<double>("yolo_refine_cut_gate_min_out", 0.20);
        yolo_refine_cut_gate_height_margin_ = declare_parameter<double>("yolo_refine_cut_gate_height_margin", 1.0);
        // (a) needs also a pre-cut footprint longer than the class can physically be (a box that fits a person is never
        // cut sideways): V7d logs, 76% of the person objects with >= 20% outside the mask footprint were <= 1.0 m long.
        // Classes not listed: no size condition.
        {
            const auto cls = declare_parameter<std::vector<std::string>>("yolo_refine_cut_gate_size_classes", std::vector<std::string>{});
            const auto len = declare_parameter<std::vector<double>>("yolo_refine_cut_gate_size_max_len", std::vector<double>{});
            for (size_t i = 0; i < std::min(cls.size(), len.size()); ++i) yolo_refine_cut_gate_max_len_[cls[i]] = len[i];
        }
        tracks_topic_ = declare_parameter<std::string>("tracks_topic", "/sins/tracker/tracks");
        // state_at_stamp (default false = off: what arrived last): the robot position used for a cloud or a scan is the last one at or
        // before its stamp. static_structures_min_age [s] (default -1 = off): same for the floors, see preprocessing.
        state_at_stamp_ = declare_parameter<bool>("state_at_stamp", false);
        static_min_age_ = declare_parameter<double>("static_structures_min_age", -1.0);
        // true: a refining leaf (iou association) also absorbs the OTHER unclaimed fused objects that lie inside it
        // (>= camera_min_points and >= yolo_refine_merge_min_inside of their points within the leaf box + margin)
        // before the cut — a car the LiDAR sees in pieces (glass, dark paint, ring gaps) that one YOLO mask covers.
        yolo_refine_merge_fragments_ = declare_parameter<bool>("yolo_refine_merge_fragments", false);
        yolo_refine_merge_min_inside_ = declare_parameter<double>("yolo_refine_merge_min_inside", 0.5);
        // true (default off, 21/11): the tall/low split of a LiDAR cluster (split_enabled) is undone at fusion when ONE YOLO
        // instance covers it — every kept part has >= yolo_refine_merge_min_inside of its points inside a leaf box (+ yolo_refine_margin)
        // and no other leaf holds >= camera_min_points of any part. Several instances (a crowd, a person beside a car) or none keep
        // the split. Class-agnostic: the mask decides, no class or size threshold.
        split_masked_ = declare_parameter<bool>("split_masked", false);
        // PAIR SPLIT (pair_split_min_length, <= 0 = off; 19/12, jo_sim lab_queue s.105-106): two pedestrians walking side by
        // side 0.5-0.9 m apart out of the camera FOV become ONE LiDAR cluster (G0 rep 1: fused boxes holding >= 2 GT
        // pedestrians are 1.28 m long at the median, 94% >= 1.05 m; boxes of a single walker 0.63 m, 2.6% >= 1.05 m), the
        // tracker then holds one track and the second walker is a miss for as long as they walk together. Physical prior:
        // one person is at most ~0.9 m along any horizontal axis. A final object that is not classified as something else
        // (no YOLO class, or a class in pair_split_classes), as tall as a person (pair_split_min_height..max_height) and
        // pair_split_min_length..max_length long is cut ACROSS ITS LONG AXIS at the emptiest bin (pair_split_bin) of its
        // point profile along that axis, when that bin holds at most pair_split_valley_ratio x the mean per-bin count of the
        // thinner side and both sides are at least pair_split_min_part long and hold pair_split_min_points. One cut only.
        // Both parts must be plausible boxes no longer than pair_split_max_part, or the object stays whole. The larger part
        // keeps the YOLO track id; both keep the class.
        pair_split_min_length_ = declare_parameter<double>("pair_split_min_length", 0.0);
        pair_split_max_length_ = declare_parameter<double>("pair_split_max_length", 1.6);
        pair_split_min_height_ = declare_parameter<double>("pair_split_min_height", 1.0);
        pair_split_max_height_ = declare_parameter<double>("pair_split_max_height", 2.2);
        pair_split_bin_ = declare_parameter<double>("pair_split_bin", 0.05);
        pair_split_valley_ratio_ = declare_parameter<double>("pair_split_valley_ratio", 0.35);
        pair_split_min_part_ = declare_parameter<double>("pair_split_min_part", 0.3);
        pair_split_max_part_ = declare_parameter<double>("pair_split_max_part", 1.0);
        pair_split_min_points_ = declare_parameter<int>("pair_split_min_points", 15);
        // (v2, 19/12) pair_split_moving_radius > 0: only an object whose centre lies within this horizontal distance of the
        // predicted position (pos + vel x age) of a track published DYNAMIC on tracks_topic (last message, at most 0.5 s old)
        // is cut: parked bikes, bollards and other still objects are never cut (v1 A/B: ~2800 cuts per 16_w1 run, pdprev
        // seq0 veto). 0 = v1 behaviour (no gate).
        pair_split_moving_radius_ = declare_parameter<double>("pair_split_moving_radius", 0.0);
        {
            const auto v = declare_parameter<std::vector<std::string>>("pair_split_classes", std::vector<std::string>{"person"});
            pair_split_classes_ = std::set<std::string>(v.begin(), v.end());
        }
        // OBJECT-SCALE FRAGMENT MERGE (fragment_merge_gap_ratio, < 0 = off): a second grouping of the final objects, at
        // the scale of the pieces themselves instead of DBSCAN's fixed eps. Two pieces join when ALL agree: (1) their
        // horizontal point-to-point gap is at most this ratio x the shorter piece's length (and fragment_merge_max_gap),
        // so a 2 m piece of a car bridges a window-sized hole while two 0.5 m pedestrians keep DBSCAN's own scale;
        // (2) their height ranges overlap by at least fragment_merge_min_z_overlap of the lower one; (3) they are in
        // line: the union is not wider than the wider piece + fragment_merge_width_margin; (4) the union passes the
        // usual size filter (max_box_extent/volume); (5) YOLO does not disagree: a person piece never joins, two
        // different classes never join. Greedy, smallest gap first; groups are re-checked as a whole.
        fragment_merge_gap_ratio_ = declare_parameter<double>("fragment_merge_gap_ratio", -1.0);
        fragment_merge_max_gap_ = declare_parameter<double>("fragment_merge_max_gap", 1.0);
        fragment_merge_min_z_overlap_ = declare_parameter<double>("fragment_merge_min_z_overlap", 0.5);
        fragment_merge_width_margin_ = declare_parameter<double>("fragment_merge_width_margin", 0.3);
        // ANCHORED MODE (-1 = off): a merge needs an ELONGATED anchor, a piece at least this long and at least twice as
        // long as wide (a car's body seen side-on: street two-piece vehicles have a 2.7 m main piece and a ~1 m, 0.4 m
        // tall end piece 1.5 m along its axis, all LiDAR-only, so no YOLO class can join them). The allowed gap scales
        // with the ANCHOR's length (fragment_merge_gap_ratio x anchor, capped at fragment_merge_max_gap), not with the
        // smaller piece: two small objects side by side (pedestrians walking together) have no anchor and never merge.
        fragment_merge_anchor_min_length_ = declare_parameter<double>("fragment_merge_anchor_min_length", -1.0);
        // VEHICLE-ANCHORED MODE (fragment_merge_vehicle_anchor, default off; needs fragment_merge_gap_ratio > 0): a merge needs a
        // piece YOLO classed as a vehicle (car/truck/bus) on one side and an UNCLASSIFIED piece on the other. CODa seq 10 (25/11,
        // eval/diagnostics/veh_leaf_cover.py): 52% of the missed vehicles in the camera FOV hold a vehicle-classed piece covering
        // only ~46% of the vehicle length (30% for >= 6 m trucks) next to unclassified pieces of the same body (the leaf sees part of
        // the body; the cut leaves the rest as separate pieces). Gap allowed: fragment_merge_max_gap (not the ratio x length: the
        // classed piece is often a short slice); the in-line width test is replaced by an absolute vehicle width cap
        // (fragment_merge_vehicle_max_width: an L-shaped side+rear view is wider than either piece); height overlap and the usual
        // size filter as above. Unclassified+unclassified and classed+classed pairs never join. Counters: the object-scale
        // merge line (merges/scan, ms/scan).
        fragment_merge_vehicle_anchor_ = declare_parameter<bool>("fragment_merge_vehicle_anchor", false);
        fragment_merge_vehicle_max_width_ = declare_parameter<double>("fragment_merge_vehicle_max_width", 2.8);
        // OCCLUSION EDGES (occlusion_edge_check, default off): for every published object, how many of its two visible
        // side edges (as seen from the robot, in azimuth) are occlusion boundaries: another object's points lie just past
        // that edge (within max(occlusion_edge_min_angle_deg, the LiDAR eps at that range)) and nearer than the edge by
        // at least occlusion_edge_range_margin. With both edges occluded the object is seen through a gap: its true
        // extent is unknown and its centre slides with the viewpoint (a wall patch moving by parallax). Sent to the
        // tracker in results[0].pose.pose.position.x (0, 1, 2), the same stash convention the tracker uses for velocity.
        occlusion_edge_check_ = declare_parameter<bool>("occlusion_edge_check", false);
        occlusion_edge_min_angle_deg_ = declare_parameter<double>("occlusion_edge_min_angle_deg", 1.0);
        occlusion_edge_range_margin_ = declare_parameter<double>("occlusion_edge_range_margin", 0.5);
        fusion_voxel_near_ = declare_parameter<double>("fusion_voxel_near", 0.05);
        fusion_voxel_far_ = declare_parameter<double>("fusion_voxel_far", 0.03);
        fusion_voxel_split_ = declare_parameter<double>("fusion_voxel_split_range", 6.0);
        fusion_nest_attach_dist_ = declare_parameter<double>("fusion_nest_attach_dist", 0.4);
        fusion_child_overlap_ = declare_parameter<double>("fusion_child_overlap", 0.1);
        fusion_nested_leaves_ = declare_parameter<std::string>("fusion_nested_multi_child", "leaves") == "leaves";
        fused_pub_ = create_publisher<vision_msgs::msg::Detection3DArray>("/sins/dbscan_detector/fused/detections3d", rclcpp::QoS(10));
        fused_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/sins/dbscan_detector/fused/boxes_markers", rclcpp::QoS(10));
        fused_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/sins/dbscan_detector/fused/clusters", rclcpp::SensorDataQoS());
        // the same points, one per 10 cm cell and x/y/z only, for tracker_node's track_vehicle_box_fit (published only when subscribed):
        // fused/clusters grows past 1 MB near vehicles and then mostly gets lost (best effort, 23/12: 100% received below 400 KB, ~10% above 800 KB)
        fused_thin_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/sins/dbscan_detector/fused/points_thin", rclcpp::SensorDataQoS());
        // the points of each box for the tracker's motion vote, small enough to arrive and delivered reliably (tracker_node, track_points_by_box);
        // published only if somebody listens, see publishByBox()
        fused_by_box_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/sins/dbscan_detector/fused/points_by_box", rclcpp::QoS(10).reliable());
        fusion_timer_ = create_wall_timer(std::chrono::milliseconds(fusion_leaf_wait_sec_ > 0.0 ? 5 : 20), [this] { tryFuse(); });

        int color_idx = 0;
        for (const auto& name : camera_names_) {
            ++color_idx;
            Camera cam;
            cam.name = name;
            cam.eps_scale = declare_parameter<double>(name + ".eps_scale", 1.0);
            cam.pub = create_publisher<vision_msgs::msg::Detection3DArray>("/sins/dbscan_detector/" + name + "/detections3d", rclcpp::QoS(10));
            cam.cloud_pub = create_publisher<sensor_msgs::msg::PointCloud2>("/sins/dbscan_detector/" + name + "/clusters", rclcpp::SensorDataQoS());
            std::string topic = camera_topic_template_;
            const auto pos = topic.find("{camera}");
            if (pos != std::string::npos) topic.replace(pos, 8, name);
            cameras_.emplace(name, std::move(cam));
            auto* cam_ptr = &cameras_.at(name);
            cam_ptr->sub = create_subscription<sensor_msgs::msg::PointCloud2>(
                topic, rclcpp::SensorDataQoS(),
                [this, cam_ptr, color_idx](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { onCameraCloud(*cam_ptr, color_idx, msg); });
            if (fusion_camera_announced_)
                cam_ptr->frame_sub = create_subscription<sensor_msgs::msg::TimeReference>(
                    "/sins/" + cam_ptr->name + "/depth/scan_frame", rclcpp::QoS(10).reliable(),
                    [this, cam_ptr](const sensor_msgs::msg::TimeReference::ConstSharedPtr m) {
                        auto& sf = cam_ptr->scan_frame;
                        const double t = stampSec(m->header.stamp);
                        if (!sf.empty() && t < sf.rbegin()->first - 1.0) sf.clear();   // clock jumped back (bag loop)
                        sf[t] = stampSec(m->time_ref);
                        while (sf.size() > 12) sf.erase(sf.begin());
                        tryFuse();
                    });
            if (leaves_enabled_) {
                std::string ltopic = leaves_topic_template_;
                const auto lp = ltopic.find("{camera}");
                if (lp != std::string::npos) ltopic.replace(lp, 8, name);
                cam_ptr->leaves_sub = create_subscription<sensor_msgs::msg::PointCloud2>(
                    ltopic, rclcpp::QoS(10),
                    [this, cam_ptr, color_idx](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { onLeaves(*cam_ptr, color_idx + 3, msg); });
            }
        }
        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            odom_topic_, rclcpp::QoS(10), [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) {
                const Eigen::Vector3d p(msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z);
                if (state_at_stamp_) origin_hist_.push(stampSec(msg->header.stamp), p);
                else origin_ = p;
            });
        wall_markers_sub_ = create_subscription<visualization_msgs::msg::MarkerArray>(
            "/sins/static_structures/wall_markers", rclcpp::QoS(10),
            [this](const visualization_msgs::msg::MarkerArray::ConstSharedPtr msg) { onWallMarkers(msg); });
        if (fusion_late_leaves_motion_comp_ || pair_split_moving_radius_ > 0.0 || fusion_camera_motion_comp_ || fusion_lidar_instant_ || fusion_camera_to_lidar_ ||
            small_track_margin_ >= 0.0)
            tracks_sub_ = create_subscription<vision_msgs::msg::Detection3DArray>(
                tracks_topic_, rclcpp::QoS(10), [this](const vision_msgs::msg::Detection3DArray::ConstSharedPtr msg) {
                    tracks_.clear();
                    tracks_stamp_ = msg->header.stamp.sec + 1e-9 * msg->header.stamp.nanosec;
                    for (const auto& d : msg->detections) {
                        if (d.results.empty()) continue;
                        const auto& v = d.results[0].pose.pose.position;   // tracker_node: results[0] = status, pose = velocity
                        tracks_.push_back({Eigen::Vector3d(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z),
                                           Eigen::Vector3d(v.x, v.y, v.z), d.results[0].hypothesis.class_id == "dynamic",
                                           Eigen::Vector3d(d.bbox.size.x, d.bbox.size.y, d.bbox.size.z),
                                           Eigen::Quaterniond(d.bbox.center.orientation.w, d.bbox.center.orientation.x, d.bbox.center.orientation.y, d.bbox.center.orientation.z)});
                        if (small_track_margin_ >= 0.0 && d.results[0].hypothesis.class_id != "static") agents_[d.id] = {tracks_.back(), tracks_stamp_};
                        if (!fusion_camera_to_lidar_) continue;
                        auto [it, fresh] = shift_weight_.emplace(d.id, std::make_pair(0.0, tracks_stamp_));
                        auto& [w, t] = it->second;
                        const double dt = std::clamp(tracks_stamp_ - t, 0.0, kShiftRamp);
                        w = std::clamp(w + (tracks_.back().dynamic ? dt : -dt) / kShiftRamp, 0.0, 1.0); t = tracks_stamp_;
                        tracks_.back().weight = w;
                    }
                    for (auto it = agents_.begin(); it != agents_.end();)
                        it = std::abs(tracks_stamp_ - it->second.second) > kExpectedMaxAge ? agents_.erase(it) : std::next(it);
                    for (auto it = shift_weight_.begin(); it != shift_weight_.end();)
                        it = std::abs(tracks_stamp_ - it->second.second) > 2.0 ? shift_weight_.erase(it) : std::next(it);
                    if (fusion_camera_motion_comp_ || fusion_lidar_instant_ || fusion_camera_to_lidar_) tracks_hist_.push(tracks_stamp_, tracks_);
                });
        lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar_topic_, rclcpp::SensorDataQoS(),
            [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { onLidar(msg); });

        last_log_ = now();
        RCLCPP_INFO(get_logger(), "dbscan_detector_node ready: lidar eps %.2f->%.2f (over %.0f m) minPts=%d | camera eps %.2f->%.2f (over %.0f m) minPts=%d | obb=%s",
                    lidar_eps_.near, lidar_eps_.far, lidar_eps_.range_far, lidar_min_points_,
                    camera_eps_.near, camera_eps_.far, camera_eps_.range_far, camera_min_points_, yaw_only_ ? "yaw" : "pca3d");
    }

private:
    struct Camera {
        std::string name;
        double eps_scale = 1.0;  // per-camera multiplier on camera_eps_near/far
        rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr pub;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub;
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub;
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr leaves_sub;
        rclcpp::Subscription<sensor_msgs::msg::TimeReference>::SharedPtr frame_sub;
        std::map<double, double> scan_frame;   // fusion_camera_announced: scan stamp -> stamp of its frame (0 = none)
        double cloud_seen = -1e9;   // wall-clock time of the last camera cloud
        std::deque<double> periods;  // stamp differences of the last clouds [s]
        double leaves_seen = -1e9;  // wall-clock time of the last leaves message (a source only counts while it is alive)
    };

    // static_structures_node encodes each camera's floor plane as an ns="floor" marker: position = a
    // point on the plane, local +Z axis of the orientation = its normal.
    void onWallMarkers(const visualization_msgs::msg::MarkerArray::ConstSharedPtr& msg) {
        std::vector<FloorPlane> planes;
        for (const auto& m : msg->markers) {
            if (m.ns != "floor" || m.action != visualization_msgs::msg::Marker::ADD) continue;
            const Eigen::Quaterniond q(m.pose.orientation.w, m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z);
            Eigen::Vector3d n = q.normalized().toRotationMatrix().col(2);
            if (n.z() < 0.0) n = -n;
            planes.push_back({Eigen::Vector3d(m.pose.position.x, m.pose.position.y, m.pose.position.z), n});
        }
        if (static_min_age_ > 0.0) {
            size_t k = 0;
            for (const auto& m : msg->markers)
                if (m.ns == "floor" && m.action == visualization_msgs::msg::Marker::ADD) floor_hist_[m.id].push(stampSec(m.header.stamp), planes[k++]);
            return;
        }
        if (!planes.empty()) floor_planes_ = std::move(planes);
    }

    // state_at_stamp / static_structures_min_age: robot position and floors for data taken at t
    void selectState(double t) {
        if (state_at_stamp_)
            if (const auto* p = origin_hist_.at(t, 0.0)) origin_ = *p;
        if (static_min_age_ > 0.0) {
            std::vector<FloorPlane> f;
            for (const auto& kv : floor_hist_)
                if (const auto* q = kv.second.at(t, static_min_age_)) f.push_back(*q);
            if (!f.empty()) floor_planes_ = std::move(f);
        }
    }

    static double stampSec(const builtin_interfaces::msg::Time& t) { return t.sec + t.nanosec * 1e-9; }

    // Local "up" for a cluster: the normal of the floor plane (from static_structures_node) whose
    // reference point is nearest to the cluster, world +Z when no plane is known. On a slope the
    // yaw box then stands on the slope instead of being cut by the world horizontal.
    static Eigen::Vector3d localUp(const std::vector<FloorPlane>& planes, const Eigen::Vector3d& c) {
        const FloorPlane* best = nullptr;
        double best_d = std::numeric_limits<double>::max();
        for (const auto& pl : planes) {
            const double d = (pl.point - c).squaredNorm();
            if (d < best_d) { best_d = d; best = &pl; }
        }
        return best ? best->normal : Eigen::Vector3d::UnitZ();
    }

    // Split a cluster that is a tall part sticking out of a low plateau (a person next to boxes, a pole on a pallet). Heights
    // are measured above the nearest floor plane along its normal. The points above split_height are clustered on their own
    // (DBSCAN, same radii); each component that reaches tall_height is a tall object and takes every point of the cluster
    // within column_margin of it in the horizontal plane (its column, including the low points at its feet); what is left is
    // the low rest, clustered again. If there is no tall component, or nothing (or too little) is left, the cluster is
    // returned unchanged.
    static std::vector<std::vector<int>> splitTallColumns(const std::vector<Eigen::Vector3f>& pts, const std::vector<int>& idx,
                                                          const std::vector<float>& eps_i, const std::vector<float>& epsz_i, int min_pts,
                                                          const std::vector<FloorPlane>& planes, const SplitParams& sp) {
        std::vector<std::vector<int>> whole{idx};
        if (static_cast<int>(idx.size()) < 3 * min_pts) return whole;
        Eigen::Vector3d c = Eigen::Vector3d::Zero();
        for (int i : idx) c += pts[i].cast<double>();
        c /= static_cast<double>(idx.size());
        const FloorPlane* plane = nullptr;
        double bd = std::numeric_limits<double>::max();
        for (const auto& pl : planes) {
            const double d = (pl.point - c).squaredNorm();
            if (d < bd) { bd = d; plane = &pl; }
        }
        if (!plane) return whole;
        double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9, hmax = -1e9;
        std::vector<double> h(idx.size());
        for (size_t k = 0; k < idx.size(); ++k) {
            const Eigen::Vector3d p = pts[idx[k]].cast<double>();
            h[k] = (p - plane->point).dot(plane->normal);
            hmax = std::max(hmax, h[k]);
            xmin = std::min(xmin, p.x()); xmax = std::max(xmax, p.x());
            ymin = std::min(ymin, p.y()); ymax = std::max(ymax, p.y());
        }
        if (hmax < sp.tall_height || (xmax - xmin) * (ymax - ymin) < sp.min_footprint) return whole;

        std::vector<int> high;  // indices (into idx) above split_height
        for (size_t k = 0; k < idx.size(); ++k) if (h[k] >= sp.split_height) high.push_back(static_cast<int>(k));
        if (static_cast<int>(high.size()) < min_pts) return whole;
        std::vector<Eigen::Vector3f> hp;
        std::vector<float> he, hez;
        for (int k : high) { hp.push_back(pts[idx[k]]); he.push_back(eps_i[idx[k]]); hez.push_back(epsz_i[idx[k]]); }
        const auto comps = sins::dbscanGrid(hp, he, hez, min_pts);

        std::vector<std::vector<int>> tall;  // points of each tall component (indices into idx)
        std::vector<std::vector<int>> tall_high;
        for (const auto& comp : comps) {
            double top = -1e9;
            for (int q : comp) top = std::max(top, h[static_cast<size_t>(high[static_cast<size_t>(q)])]);
            if (top < sp.tall_height) continue;
            tall_high.emplace_back();
            for (int q : comp) tall_high.back().push_back(high[static_cast<size_t>(q)]);
        }
        if (tall_high.empty()) return whole;
        tall.assign(tall_high.size(), {});
        std::vector<char> taken(idx.size(), 0);
        const double m2 = sp.column_margin * sp.column_margin;
        for (size_t t = 0; t < tall_high.size(); ++t)
            for (size_t k = 0; k < idx.size(); ++k) {
                if (taken[k]) continue;
                const Eigen::Vector3f& p = pts[idx[k]];
                for (int q : tall_high[t]) {
                    const Eigen::Vector3f& r = pts[idx[static_cast<size_t>(q)]];
                    if ((p.x() - r.x()) * (p.x() - r.x()) + (p.y() - r.y()) * (p.y() - r.y()) <= m2) {
                        tall[t].push_back(static_cast<int>(k));
                        taken[k] = 1;
                        break;
                    }
                }
            }
        std::vector<int> rest;
        for (size_t k = 0; k < idx.size(); ++k) if (!taken[k]) rest.push_back(static_cast<int>(k));
        if (static_cast<int>(rest.size()) < min_pts) return whole;  // nothing worth keeping apart from the tall part(s)

        std::vector<std::vector<int>> out;
        for (auto& t : tall) {
            if (static_cast<int>(t.size()) < min_pts) return whole;
            std::vector<int> g;
            for (int k : t) g.push_back(idx[static_cast<size_t>(k)]);
            out.push_back(std::move(g));
        }
        std::vector<Eigen::Vector3f> rp;
        std::vector<float> re, rez;
        for (int k : rest) { rp.push_back(pts[idx[static_cast<size_t>(k)]]); re.push_back(eps_i[idx[static_cast<size_t>(k)]]); rez.push_back(epsz_i[idx[static_cast<size_t>(k)]]); }
        const auto rest_clusters = sins::dbscanGrid(rp, re, rez, min_pts);
        if (rest_clusters.empty()) return whole;
        for (const auto& rc : rest_clusters) {
            std::vector<int> g;
            for (int q : rc) g.push_back(idx[static_cast<size_t>(rest[static_cast<size_t>(q)])]);
            out.push_back(std::move(g));
        }
        return out;
    }

    static SourceResult cluster(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud, const EpsRange& eps, int min_pts,
                                const Eigen::Vector3d& origin,
                                bool yaw_only, const Eigen::Vector3d& max_extent, double max_volume, double min_volume,
                                const std::vector<FloorPlane>& planes, const SplitParams& split,
                                const std::vector<ExpectedPlace>& expected = {}) {
        SourceResult res;
        if (!cloud) return res;
        const auto t0 = std::chrono::steady_clock::now();
        res.valid = true;
        res.pts.reserve(static_cast<size_t>(cloud->width) * cloud->height);
        sensor_msgs::PointCloud2ConstIterator<float> ix(*cloud, "x"), iy(*cloud, "y"), iz(*cloud, "z");
        for (; ix != ix.end(); ++ix, ++iy, ++iz)
            if (std::isfinite(*ix) && std::isfinite(*iy) && std::isfinite(*iz)) res.pts.emplace_back(*ix, *iy, *iz);
        res.num_points = res.pts.size();
        res.point_cluster.assign(res.pts.size(), -1);

        std::vector<float> eps_i(res.pts.size()), epsz_i(res.pts.size());
        for (size_t i = 0; i < res.pts.size(); ++i) {
            const double r = (res.pts[i].cast<double>() - origin).norm();
            eps_i[i] = eps.at(r);
            epsz_i[i] = eps.atZ(r);
        }
        auto clusters = sins::dbscanGrid(res.pts, eps_i, epsz_i, min_pts);
        std::vector<int> parent;  // pre-split cluster of each cluster (-1 = not split)
        if (split.enabled && yaw_only && !planes.empty()) {
            std::vector<std::vector<int>> refined;
            for (size_t ci = 0; ci < clusters.size(); ++ci) {
                auto parts = splitTallColumns(res.pts, clusters[ci], eps_i, epsz_i, min_pts, planes, split);
                if (parts.size() > 1) ++res.splits;
                for (auto& pt : parts) {
                    refined.push_back(std::move(pt));
                    parent.push_back(parts.size() > 1 ? static_cast<int>(ci) : -1);
                }
            }
            clusters = std::move(refined);
        }
        parent.resize(clusters.size(), -1);
        res.num_clusters = clusters.size();
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            const auto& idx = clusters[ci];
            Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
            if (yaw_only && !planes.empty()) {
                Eigen::Vector3d c = Eigen::Vector3d::Zero();
                for (int i : idx) c += res.pts[i].cast<double>();
                up = localUp(planes, c / static_cast<double>(idx.size()));
            }
            Obb box = sins::computeObb(res.pts, idx, yaw_only, up);
            if (box.volume() > max_volume) continue;
            if (box.volume() < min_volume) {
                if (std::none_of(expected.begin(), expected.end(), [&](const ExpectedPlace& e) { return e.holds(box.center.x(), box.center.y()); })) continue;
                ++res.small_kept;
            }
            if (yaw_only) {
                // Box z axis = local up: size.z is the height above the local ground plane, x/y the footprint.
                const double h0 = std::max(box.size.x(), box.size.y()), h1 = std::min(box.size.x(), box.size.y());
                const double l0 = std::max(max_extent.x(), max_extent.y()), l1 = std::min(max_extent.x(), max_extent.y());
                if (h0 > l0 || h1 > l1 || box.size.z() > max_extent.z()) continue;
            } else {
                // pca3d orders axes by variance, not gravity: compare sorted extents and check the world z range.
                std::array<double, 3> sz{box.size.x(), box.size.y(), box.size.z()};
                std::array<double, 3> lim{max_extent.x(), max_extent.y(), max_extent.z()};
                std::sort(sz.begin(), sz.end(), std::greater<double>());
                std::sort(lim.begin(), lim.end(), std::greater<double>());
                if (sz[0] > lim[0] || sz[1] > lim[1] || sz[2] > lim[2]) continue;
                float zmin = std::numeric_limits<float>::max(), zmax = std::numeric_limits<float>::lowest();
                for (int i : idx) { zmin = std::min(zmin, res.pts[i].z()); zmax = std::max(zmax, res.pts[i].z()); }
                if (zmax - zmin > max_extent.z()) continue;
            }
            const int id = static_cast<int>(res.boxes.size());
            res.boxes.push_back(box);
            res.box_points.push_back(idx);
            res.box_split_parent.push_back(parent[ci]);
            if (std::max(box.size.x(), box.size.y()) > 1.5) ++res.large_boxes;
            if (yaw_only ? (box.size.z() < 0.2 && std::max(box.size.x(), box.size.y()) > 1.0) : false) ++res.flat_boxes;
            for (int i : idx) res.point_cluster[i] = id;
        }
        res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    vision_msgs::msg::Detection3DArray toDetections(const std::string& source, const std::vector<Obb>& boxes,
                                                    const std_msgs::msg::Header& header) const {
        vision_msgs::msg::Detection3DArray arr;
        arr.header = header;
        arr.header.frame_id = global_frame_;
        for (size_t i = 0; i < boxes.size(); ++i) {
            vision_msgs::msg::Detection3D d;
            d.header = arr.header;
            d.id = source + "_" + std::to_string(i);
            d.bbox.center.position.x = boxes[i].center.x();
            d.bbox.center.position.y = boxes[i].center.y();
            d.bbox.center.position.z = boxes[i].center.z();
            d.bbox.center.orientation.w = boxes[i].rotation.w();
            d.bbox.center.orientation.x = boxes[i].rotation.x();
            d.bbox.center.orientation.y = boxes[i].rotation.y();
            d.bbox.center.orientation.z = boxes[i].rotation.z();
            d.bbox.size.x = boxes[i].size.x();
            d.bbox.size.y = boxes[i].size.y();
            d.bbox.size.z = boxes[i].size.z();
            arr.detections.push_back(d);
        }
        return arr;
    }

    void appendMarkers(visualization_msgs::msg::MarkerArray& out, const std::string& source, int color_idx,
                       const std::vector<Obb>& boxes, const std_msgs::msg::Header& header) const {
        static const float palette[6][3] = {{0.f, 1.f, 0.f}, {0.f, 0.8f, 1.f}, {1.f, 0.6f, 0.f}, {1.f, 0.f, 1.f}, {0.6f, 0.3f, 1.f}, {1.f, 1.f, 1.f}};
        const float* c = palette[color_idx % 6];
        if (boxes.empty()) return;
        // One LINE_LIST marker per source holding all its boxes' 12 edges each: only the
        // borders are drawn (no filled cube), points are in the global frame.
        static const int edges[12][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}, {4, 5}, {5, 7},
                                         {7, 6}, {6, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        visualization_msgs::msg::Marker m;
        m.header = header;
        m.header.frame_id = global_frame_;
        m.ns = source;
        m.id = 0;
        m.type = visualization_msgs::msg::Marker::LINE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.03;
        m.color.r = c[0]; m.color.g = c[1]; m.color.b = c[2]; m.color.a = 1.0f;
        m.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);  // 0 = stay until replaced/deleted (survive a paused bag)
        m.points.reserve(boxes.size() * 24);
        for (const auto& box : boxes) {
            const Eigen::Matrix3d R = box.rotation.toRotationMatrix();
            Eigen::Vector3d corner[8];
            for (int k = 0; k < 8; ++k) {
                const Eigen::Vector3d local(((k & 1) ? 0.5 : -0.5) * box.size.x(),
                                            ((k & 2) ? 0.5 : -0.5) * box.size.y(),
                                            ((k & 4) ? 0.5 : -0.5) * box.size.z());
                corner[k] = box.center + R * local;
            }
            for (const auto& e : edges)
                for (int v : {e[0], e[1]}) {
                    geometry_msgs::msg::Point pt;
                    pt.x = corner[v].x(); pt.y = corner[v].y(); pt.z = corner[v].z();
                    m.points.push_back(pt);
                }
        }
        out.markers.push_back(m);
    }

    void publishClusterCloud(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr& pub,
                             const SourceResult& res, const std_msgs::msg::Header& header, int color_idx) const {
        if (pub->get_subscription_count() == 0) return;
        static const uint8_t palette[3][3] = {{0, 255, 0}, {0, 200, 255}, {255, 150, 0}};
        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header = header;
        cloud.header.frame_id = global_frame_;
        sensor_msgs::PointCloud2Modifier mod(cloud);
        mod.setPointCloud2FieldsByString(2, "xyz", "rgb");
        size_t kept = 0;
        for (int c : res.point_cluster) kept += (c >= 0);
        mod.resize(kept);
        sensor_msgs::PointCloud2Iterator<float> ox(cloud, "x"), oy(cloud, "y"), oz(cloud, "z");
        sensor_msgs::PointCloud2Iterator<uint8_t> r(cloud, "r"), g(cloud, "g"), b(cloud, "b");
        for (size_t i = 0; i < res.pts.size(); ++i) {
            if (res.point_cluster[i] < 0) continue;
            *ox = res.pts[i].x(); *oy = res.pts[i].y(); *oz = res.pts[i].z();
            *r = palette[color_idx % 3][0]; *g = palette[color_idx % 3][1]; *b = palette[color_idx % 3][2];
            ++ox; ++oy; ++oz; ++r; ++g; ++b;
        }
        pub->publish(cloud);
    }

    // One marker per source (ns = source, id 0) published by its own callback; an empty result deletes it
    // right away, and lifetime covers a source that stops publishing.
    void publishMarkers(const std::string& source, int color_idx, const std::vector<Obb>& boxes,
                        const std_msgs::msg::Header& header) {
        visualization_msgs::msg::MarkerArray markers;
        if (boxes.empty()) {
            visualization_msgs::msg::Marker del;
            del.header = header;
            del.header.frame_id = global_frame_;
            del.ns = source;
            del.id = 0;
            del.action = visualization_msgs::msg::Marker::DELETE;
            markers.markers.push_back(del);
        } else {
            appendMarkers(markers, source, color_idx, boxes, header);
        }
        pub_markers_->publish(markers);
    }

    void onCameraCloud(Camera& cam, int color_idx, const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud) {
        selectState(stampSec(cloud->header.stamp));
        EpsRange eps = camera_eps_;
        eps.near *= cam.eps_scale;
        eps.far *= cam.eps_scale;
        auto res = std::make_shared<SourceResult>(cluster(cloud, eps, camera_min_points_, origin_, yaw_only_, max_extent_,
                                                          max_volume_, min_volume_, floor_planes_, split_, expectedPlaces(stampSec(cloud->header.stamp))));
        small_kept_ += res->small_kept;
        cam.pub->publish(toDetections(cam.name, res->boxes, cloud->header));
        publishMarkers(cam.name, color_idx, res->boxes, cloud->header);
        publishClusterCloud(cam.cloud_pub, *res, cloud->header, color_idx);
        record(cam.name, *res);
        if (fusion_enabled_) {
            const double stamp = stampSec(cloud->header.stamp);
            const auto prev = last_cam_.find(cam.name);
            if (prev != last_cam_.end() && stamp - prev->second.first > 1e-3 && stamp - prev->second.first < 1.0) {
                cam.periods.push_back(stamp - prev->second.first);
                while (cam.periods.size() > 10) cam.periods.pop_front();
            }
            cam.cloud_seen = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            last_cam_[cam.name] = {stamp, res};
            noteArrival(cam.name, stamp);
            if (pending_.active && cameraUsable(stamp)) {
                const auto it = pending_.cam_stamp.find(cam.name);
                const bool nearer = fusion_camera_wait_ && it != pending_.cam_stamp.end() &&
                                    std::abs(stamp - pending_.stamp) < std::abs(it->second - pending_.stamp);
                if (!pending_.cams.count(cam.name) || nearer) {
                    pending_.cams[cam.name] = res;
                    pending_.cam_stamp[cam.name] = stamp;
                }
            }
            tryFuse();
        }
        logStats();
    }

    // YOLO semantic leaves (preprocessing_node): depth points inside each detection's box, one cluster per track id. They are not
    // clustered again — each id is a cluster — and are used only as REGION PRIORS to refine the fused objects (see fuseAndPublish).
    void onLeaves(Camera& cam, int color_idx, const sensor_msgs::msg::PointCloud2::ConstSharedPtr& cloud) {
        cam.leaves_seen = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        auto res = std::make_shared<SourceResult>();
        res->valid = true;
        // by_id groups points by the ORIGINAL detection's track id. This file only ever needed it to be
        // consistent WITHIN one PointCloud2 (grouping points into one leaf per id) — but the value itself,
        // inherited from preprocessing_node's own Leaf.id (which is the YOLO 2D detection's own persistent
        // ByteTrack id, "d.id", parsed as a number — see publishSemanticLeaves's own box/mask branches), is
        // genuinely stable ACROSS ticks for as long as YOLO's own 2D tracker keeps that identity. Carried into
        // box_track_id below (previously discarded here) so tracker_node can use 2D-track continuity as a
        // cross-check — see decaySemanticEvidence()'s own comment on why. class_idx travels alongside as the
        // same detection's class (an index into class_names_, -1 = unknown) — one value per id, read off its
        // first point since every point of one leaf shares its source detection's class by construction.
        std::map<int, std::vector<int>> by_id;
        std::map<int, int> class_by_id;
        std::map<int, char> edge_by_id;
        bool has_edge = false;
        for (const auto& fld : cloud->fields) has_edge |= fld.name == "edge";
        if (has_edge) {
            sensor_msgs::PointCloud2ConstIterator<float> iid2(*cloud, "track_id"), ie(*cloud, "edge");
            for (; iid2 != iid2.end(); ++iid2, ++ie) edge_by_id.emplace(static_cast<int>(*iid2), *ie > 0.5f ? 1 : 0);
        }
        sensor_msgs::PointCloud2ConstIterator<float> ix(*cloud, "x"), iy(*cloud, "y"), iz(*cloud, "z"), iid(*cloud, "track_id"),
            icls(*cloud, "class_idx");
        for (; ix != ix.end(); ++ix, ++iy, ++iz, ++iid, ++icls) {
            const int id = static_cast<int>(*iid);
            by_id[id].push_back(static_cast<int>(res->pts.size()));
            class_by_id.emplace(id, static_cast<int>(*icls));
            res->pts.emplace_back(*ix, *iy, *iz);
        }
        res->num_points = res->pts.size();
        res->point_cluster.assign(res->pts.size(), -1);
        for (auto& [id, idx] : by_id) {
            if (static_cast<int>(idx.size()) < camera_min_points_) continue;
            Eigen::Vector3d c = Eigen::Vector3d::Zero();
            for (int i : idx) c += res->pts[i].cast<double>();
            c /= static_cast<double>(idx.size());
            const Eigen::Vector3d up = yaw_only_ ? localUp(floor_planes_, c) : Eigen::Vector3d::UnitZ();
            Obb box = sins::computeObb(res->pts, idx, yaw_only_, up);
            if (!boxOk(box, res->pts)) continue;
            for (int i : idx) res->point_cluster[i] = static_cast<int>(res->boxes.size());
            res->boxes.push_back(box);
            res->box_points.push_back(idx);
            const int cidx = class_by_id.at(id);
            res->box_class.push_back(cidx >= 0 && cidx < static_cast<int>(class_names_.size()) ? class_names_[static_cast<size_t>(cidx)] : "");
            res->box_track_id.push_back(id);
            const auto e = edge_by_id.find(id);
            res->box_edge.push_back(e != edge_by_id.end() ? e->second : 0);
        }
        res->num_clusters = res->boxes.size();
        const std::string name = cam.name + "_yolo";
        publishMarkers(name, color_idx, res->boxes, cloud->header);
        record(name, *res);
        if (fusion_enabled_) {
            const double stamp = stampSec(cloud->header.stamp);
            last_cam_[name] = {stamp, res};
            noteArrival(name, stamp);
            if (pending_.active && leafUsable(name, stamp)) {
                const auto it = pending_.cam_stamp.find(name);
                if (!pending_.cams.count(name) || (fusion_late_leaves_max_age_ > 0.0 && it != pending_.cam_stamp.end() &&
                                                  std::abs(stamp - pending_.stamp) < std::abs(it->second - pending_.stamp))) {
                    pending_.cams[name] = res;      // none yet, or this one is nearer the scan
                    pending_.cam_stamp[name] = stamp;
                }
            }
            tryFuse();
        }
    }

    void onLidar(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar) {
        if (sins::dbscanCsrVerify() && sins::dbscanCsrThreads() > 0 && ++csr_log_ticks_ % 100 == 0) {
            auto& st = sins::dbscanVerifyStats();
            const long c = st.calls.load();
            RCLCPP_INFO(get_logger(), "dbscan csr verify: %ld calls, %ld mismatching (total) | mean per call: reference %.2f ms, fast %.2f ms",
                        c, st.mismatches.load(), c ? st.ref_us.load() / 1000.0 / c : 0.0, c ? st.fast_us.load() / 1000.0 / c : 0.0);
        }
        selectState(stampSec(lidar->header.stamp));
        auto res = std::make_shared<SourceResult>(cluster(lidar, lidar_eps_, lidar_min_points_, origin_, yaw_only_, max_extent_,
                                                          max_volume_, min_volume_, floor_planes_, split_, expectedPlaces(stampSec(lidar->header.stamp))));
        small_kept_ += res->small_kept;
        if (small_track_margin_ >= 0.0 && ++small_scans_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "small clusters kept where an agent is expected: %zu in %zu scans (total)", small_kept_, small_scans_);
        lidar_pub_->publish(toDetections("lidar", res->boxes, lidar->header));
        publishMarkers("lidar", 0, res->boxes, lidar->header);
        publishClusterCloud(lidar_cloud_pub_, *res, lidar->header, 0);
        record("lidar", *res);
        if (fusion_enabled_) {
            if (pending_.active) fuseAndPublish();  // the previous scan never got all its cameras: publish what it has
            pending_ = Pending();
            pending_.active = true;
            pending_.stamp = stampSec(lidar->header.stamp);
            pending_.header = lidar->header;
            pending_.lidar = res;
            pending_.arrived = std::chrono::steady_clock::now();
            scan_arrivals_.emplace_back(pending_.stamp, pending_.arrived);
            while (scan_arrivals_.size() > 20) scan_arrivals_.pop_front();
            for (const auto& [name, sc] : last_cam_)
                if (isLeafSource(name) ? leafUsable(name, sc.first) : cameraUsable(sc.first)) {
                    pending_.cams[name] = sc.second;
                    pending_.cam_stamp[name] = sc.first;
                }
            tryFuse();
        }
        logStats();
    }

    // ---- fusion -------------------------------------------------------------------------------------------

    bool fusion_adaptive_wait_{false};
    double fusion_late_leaves_max_age_{0.0};
    std::vector<double> late_leaf_age_ms_;
    size_t late_class_only_ = 0;   // late leaves that gave their class without a geometric cut (diagnostic)
    bool fusion_late_leaves_motion_comp_{false};
    bool fusion_retro_leaves_{false};
    double fusion_leaf_wait_sec_{0.0};
    bool fusion_camera_wait_{false};
    double fusion_camera_max_ahead_{0.03};
    bool cameraUsable(double stamp) const {
        return std::abs(stamp - pending_.stamp) <= fusion_stamp_tolerance_ &&
               (!fusion_camera_wait_ || stamp - pending_.stamp <= fusion_camera_max_ahead_);
    }
    size_t camera_wait_ticks_ = 0;   // checks that found the leaves there and a camera cloud still missing (diagnostic)
    bool fusion_edge_leaves_class_only_{false};
    bool yolo_refine_footprint_cut_{false};
    bool yolo_refine_rejoin_stacked_{false};
    double yolo_refine_rejoin_margin_{0.30};
    size_t rejoined_stacked_{0};
    bool yolo_refine_cut_gated_{false};
    double yolo_refine_cut_gate_min_out_{0.20}, yolo_refine_cut_gate_height_margin_{1.0};
    std::map<std::string, double> yolo_refine_cut_gate_max_len_;   // see yolo_refine_cut_gate_size_classes
    size_t cut_gate_kept_{0}, cut_gate_side_{0}, cut_gate_tall_{0}, cut_gate_multi_{0};
    size_t edge_class_only_ = 0, leaf_wait_ticks_ = 0, leaf_wait_missed_ = 0;   // diagnostics
    std::vector<double> leaf_wait_ms_;
    struct RetroScan { double stamp = -1.0; std::vector<std::vector<Eigen::Vector3f>> objs; } retro_prev_;
    size_t retro_seeded_leaves_ = 0, retro_splits_ = 0, retro_parts_ = 0;   // diagnostics
    double fusion_late_leaves_track_radius_{1.5};
    std::string tracks_topic_;
    bool yolo_refine_merge_fragments_{false};
    bool split_masked_{false};
    double pair_split_min_length_{0.0}, pair_split_max_length_{1.6}, pair_split_min_height_{1.0}, pair_split_max_height_{2.2};
    double pair_split_bin_{0.05}, pair_split_valley_ratio_{0.35}, pair_split_min_part_{0.3}, pair_split_max_part_{1.0};
    int pair_split_min_points_{15};
    double pair_split_moving_radius_{0.0};
    size_t pair_split_not_moving_ = 0;
    std::set<std::string> pair_split_classes_;
    size_t pair_split_seen_ = 0, pair_split_cut_ = 0, pair_split_candidates_ = 0;
    size_t splits_undone_ = 0, splits_seen_ = 0, split_masked_log_ = 0;
    double yolo_refine_merge_min_inside_{0.5};
    double fragment_merge_gap_ratio_{-1.0}, fragment_merge_max_gap_{1.0}, fragment_merge_min_z_overlap_{0.5}, fragment_merge_width_margin_{0.3};
    double fragment_merge_anchor_min_length_{-1.0};
    bool fragment_merge_vehicle_anchor_{false};
    double fragment_merge_vehicle_max_width_{2.8};
    size_t scale_merges_ = 0, scale_merge_ticks_ = 0;
    size_t csr_log_ticks_ = 0;
    bool occlusion_edge_check_{false};
    double occlusion_edge_min_angle_deg_{1.0}, occlusion_edge_range_margin_{0.5};
    size_t occ_ticks_ = 0, occ_objects_ = 0, occ_both_ = 0;
    double occ_ms_ = 0.0;
    double scale_merge_ms_ = 0.0;
    size_t late_compensated_ = 0, fragments_merged_ = 0;   // diagnostics
    struct TrackState {
        Eigen::Vector3d pos, vel; bool dynamic = false;
        Eigen::Vector3d size = Eigen::Vector3d::Zero(); Eigen::Quaterniond rot = Eigen::Quaterniond::Identity();
        double weight = 0.0;   // fusion_camera_to_lidar: share of the shift, 0..1
    };
    static constexpr double kShiftRamp = 1.0;   // [s]
    std::map<std::string, std::pair<double, double>> shift_weight_;   // track -> (weight, stamp)
    std::vector<TrackState> tracks_;
    static constexpr double kExpectedMaxAge = 0.5;   // [s] small_cluster_track_margin
    std::map<std::string, std::pair<TrackState, double>> agents_;   // published agents: track -> (last state, its stamp)
    double small_track_margin_{-1.0};
    size_t small_kept_ = 0, small_scans_ = 0;
    sins::StampHistory<std::vector<TrackState>> tracks_hist_;      // fusion_camera_motion_comp: tracks by scan stamp
    bool fusion_camera_announced_{false}, fusion_camera_motion_comp_{false};
    double fusion_camera_motion_margin_{0.3};
    std::set<std::string> fusion_camera_motion_cameras_;
    bool fusion_lidar_instant_{false}, fusion_camera_to_lidar_{false};
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr point_time_sub_;
    sins::StampHistory<sins::ScanTimeTable> scan_time_hist_;
    size_t cam_comp_no_table_ = 0;
    size_t li_seen_ = 0, li_moved_ = 0, li_scans_ = 0, li_late_ = 0;       // diagnostics
    double li_shift_ = 0.0;
    size_t cam_comp_moved_ = 0, cam_comp_seen_ = 0, cam_comp_scans_ = 0;       // diagnostics
    double cam_comp_shift_ = 0.0;
    double tracks_stamp_ = 0.0;
    rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr tracks_sub_;
    std::map<std::string, double> leaf_used_stamp_;   // newest leaf stamp already fused, per "<camera>_yolo" source
    static bool isLeafSource(const std::string& name) { return name.size() > 5 && name.compare(name.size() - 5, 5, "_yolo") == 0; }
    // a leaf joins the pending scan: in stamp tolerance, or (late leaves on) older than the scan within the max age
    // and newer than the last one fused
    bool leafUsable(const std::string& name, double stamp) const {
        if (std::abs(stamp - pending_.stamp) <= fusion_stamp_tolerance_) {
            const auto u = leaf_used_stamp_.find(name);
            return fusion_late_leaves_max_age_ <= 0.0 || u == leaf_used_stamp_.end() || stamp > u->second;
        }
        if (fusion_late_leaves_max_age_ <= 0.0 || stamp > pending_.stamp || pending_.stamp - stamp > fusion_late_leaves_max_age_) return false;
        const auto u = leaf_used_stamp_.find(name);
        return u == leaf_used_stamp_.end() || stamp > u->second;
    }
    std::deque<std::pair<double, std::chrono::steady_clock::time_point>> scan_arrivals_;   // (scan stamp, arrival)
    std::map<std::string, std::deque<double>> src_delay_;                                   // source -> recent delays [s]
    void noteArrival(const std::string& name, double stamp) {
        const auto now = std::chrono::steady_clock::now();
        double best = fusion_stamp_tolerance_; const std::chrono::steady_clock::time_point* at = nullptr;
        for (const auto& sa : scan_arrivals_)
            if (std::abs(sa.first - stamp) <= best) { best = std::abs(sa.first - stamp); at = &sa.second; }
        if (!at) return;
        auto& d = src_delay_[name];
        d.push_back(std::chrono::duration<double>(now - *at).count());
        while (d.size() > 30) d.pop_front();
    }
    bool sourceExpected(const std::string& name) const {
        if (!fusion_adaptive_wait_) return true;
        const auto it = src_delay_.find(name);
        if (it == src_delay_.end() || it->second.size() < 10) return true;   // not enough evidence yet: wait for it
        std::vector<double> v(it->second.begin(), it->second.end());
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2] <= fusion_timeout_sec_;
    }

    struct Pending {
        bool active = false;
        double stamp = 0.0;
        std_msgs::msg::Header header;
        std::shared_ptr<SourceResult> lidar;
        std::map<std::string, std::shared_ptr<SourceResult>> cams;
        std::map<std::string, double> cam_stamp;
        std::chrono::steady_clock::time_point arrived;
    };

    void tryFuse() {
        if (!pending_.active) return;
        // expected: every camera, plus the YOLO leaves of each camera whose leaves are alive (seen in the last second)
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        size_t expected = 0, present = 0;
        for (const auto& kv : cameras_) {
            for (const std::string& src : {kv.first, kv.first + "_yolo"}) {
                if (src != kv.first && !(wall - kv.second.leaves_seen < 1.0)) continue;   // leaves not alive
                if (src != kv.first && fusion_late_leaves_max_age_ > 0.0) continue;       // late leaves: never waited for
                if (!sourceExpected(src)) continue;
                ++expected;
                if (pending_.cams.count(src)) ++present;
            }
        }
        bool complete = present >= expected;
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - pending_.arrived).count();
        if (fusion_leaf_wait_sec_ > 0.0) {   // wait only for the leaves of this very scan
            bool all = true;
            for (const auto& kv : cameras_) {
                if (!(wall - kv.second.leaves_seen < 1.0)) continue;
                const auto it = pending_.cam_stamp.find(kv.first + "_yolo");
                if (it == pending_.cam_stamp.end() || std::abs(it->second - pending_.stamp) > 1e-3) { all = false; break; }
            }
            if (fusion_camera_wait_ && all)
                for (const auto& kv : cameras_) {
                    if (fusion_camera_announced_) {
                        const auto a = kv.second.scan_frame.lower_bound(pending_.stamp - 1e-3);
                        if (a == kv.second.scan_frame.end() || a->first > pending_.stamp + 1e-3) {   // not announced yet
                            if (!kv.second.scan_frame.empty() && pending_.stamp - kv.second.scan_frame.rbegin()->first < 1.0) { all = false; ++camera_wait_ticks_; break; }
                            continue;                                                                 // no such camera
                        }
                        const auto it = last_cam_.find(kv.first);
                        if (a->second > 0.0 && (it == last_cam_.end() || it->second.first < a->second - 1e-4)) { all = false; ++camera_wait_ticks_; break; }
                        continue;
                    }
                    if (!(wall - kv.second.cloud_seen < 1.0)) continue;   // no camera, or a dead one: not waited for
                    // the nearest frame is here when the newest one is after the scan or less than half a period before it
                    const auto it = last_cam_.find(kv.first);
                    const double half = kv.second.periods.empty() ? 0.0 : 0.5 * *std::min_element(kv.second.periods.begin(), kv.second.periods.end());
                    const bool nearer_coming = it != last_cam_.end() && it->second.first + 2.0 * half <= pending_.stamp + fusion_camera_max_ahead_;
                    if (it == last_cam_.end() || (it->second.first < pending_.stamp - half && nearer_coming)) { all = false; ++camera_wait_ticks_; break; }
                }
            if (all || waited > fusion_leaf_wait_sec_) {
                ++leaf_wait_ticks_; leaf_wait_missed_ += all ? 0 : 1; leaf_wait_ms_.push_back(1000.0 * waited);
                if (leaf_wait_ms_.size() >= 100) {
                    std::nth_element(leaf_wait_ms_.begin(), leaf_wait_ms_.begin() + 50, leaf_wait_ms_.end());
                    const double med = leaf_wait_ms_[50];
                    std::nth_element(leaf_wait_ms_.begin(), leaf_wait_ms_.begin() + 90, leaf_wait_ms_.end());
                    RCLCPP_INFO(get_logger(), "leaf wait: %zu scans, own-scan leaves missed %zu; waited median %.1f ms, p90 %.1f ms (last 100); "
                                "edge leaves class-only %zu; checks held back by a camera cloud %zu", leaf_wait_ticks_, leaf_wait_missed_, med,
                                leaf_wait_ms_[90], edge_class_only_, camera_wait_ticks_);
                    leaf_wait_ms_.clear();
                }
                fuseAndPublish();
                pending_.active = false;
            }
            return;
        }
        if (complete || waited > fusion_timeout_sec_) {
            fuseAndPublish();
            pending_.active = false;
        }
    }

    bool boxOk(const Obb& box, const std::vector<Eigen::Vector3f>& pts) const {
        if (box.volume() < min_volume_ || box.volume() > max_volume_) return false;
        if (yaw_only_) {
            const double h0 = std::max(box.size.x(), box.size.y()), h1 = std::min(box.size.x(), box.size.y());
            const double l0 = std::max(max_extent_.x(), max_extent_.y()), l1 = std::min(max_extent_.x(), max_extent_.y());
            return !(h0 > l0 || h1 > l1 || box.size.z() > max_extent_.z());
        }
        std::array<double, 3> sz{box.size.x(), box.size.y(), box.size.z()};
        std::array<double, 3> lim{max_extent_.x(), max_extent_.y(), max_extent_.z()};
        std::sort(sz.begin(), sz.end(), std::greater<double>());
        std::sort(lim.begin(), lim.end(), std::greater<double>());
        if (sz[0] > lim[0] || sz[1] > lim[1] || sz[2] > lim[2]) return false;
        float zmin = std::numeric_limits<float>::max(), zmax = std::numeric_limits<float>::lowest();
        for (const auto& p : pts) { zmin = std::min(zmin, p.z()); zmax = std::max(zmax, p.z()); }
        return zmax - zmin <= max_extent_.z();
    }

    struct Fused {
        Obb box;
        std::vector<Eigen::Vector3f> pts;
        unsigned mask = 0;  // bit 0 = LiDAR, bit k = camera k (in camera_names_ order)
        bool yolo_refined = false;  // true once a YOLO leaf's region refined this object (yolo_class may still be
                                    // empty — "unknown class name", e.g. not in class_names_ — that is different
                                    // from "never refined at all", which is what gates re-use below)
        std::string yolo_class;
        int yolo_track_id = -1;    // the refining leaf's own YOLO 2D (ByteTrack) track id, -1 = never refined —
                                    // see onLeaves()'s own comment on why this now survives past this file
        bool absorbed = false;     // merged into another object by yolo_refine_merge_fragments: dropped before publishing
    };

    // fused/clusters without what the tracker does not use. A box of more than 500 points abstains from the point motion vote
    // (track_point_vote_max_points), and the surface shift reads every (n / 150)-th point: such a box sends those points only, 150 to 200, and
    // its real number of points n in every point. Same vote and same shift as from the full cloud, in a fraction of the bytes.
    void publishByBox(const std_msgs::msg::Header& header, const std::vector<Fused>& fused) const {
        constexpr size_t kFull = 500, kSub = 150;
        const auto step = [](size_t n) { return n > kFull ? n / kSub : size_t{1}; };
        size_t total = 0;
        for (const auto& f : fused) total += (f.pts.size() + step(f.pts.size()) - 1) / step(f.pts.size());
        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header = header;
        sensor_msgs::PointCloud2Modifier mod(cloud);
        mod.setPointCloud2Fields(5, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "z", 1, sensor_msgs::msg::PointField::FLOAT32, "det_idx", 1, sensor_msgs::msg::PointField::UINT32,
                                 "n", 1, sensor_msgs::msg::PointField::UINT32);
        mod.resize(total);
        sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
        sensor_msgs::PointCloud2Iterator<uint32_t> i(cloud, "det_idx"), n(cloud, "n");
        for (size_t k = 0; k < fused.size(); ++k) {
            const auto& pts = fused[k].pts;
            for (size_t j = 0; j < pts.size(); j += step(pts.size())) {
                *x = pts[j].x(); *y = pts[j].y(); *z = pts[j].z(); *i = static_cast<uint32_t>(k); *n = static_cast<uint32_t>(pts.size());
                ++x; ++y; ++z; ++i; ++n;
            }
        }
        fused_by_box_pub_->publish(cloud);
    }

    void publishThin(const std_msgs::msg::Header& header, const std::vector<Fused>& fused) const {
        constexpr double kCell = 0.1;   // [m]
        std::unordered_set<int64_t> seen;
        std::vector<Eigen::Vector3f> pts;
        for (const auto& f : fused)
            for (const auto& q : f.pts) {
                const auto cell = [&](float x) { return static_cast<int64_t>(std::floor(static_cast<double>(x) / kCell)) + (int64_t{1} << 20); };
                if (seen.insert((cell(q.x()) << 42) | (cell(q.y()) << 21) | cell(q.z())).second) pts.push_back(q);   // +-104 km horizontally: no collisions
            }
        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header = header;
        sensor_msgs::PointCloud2Modifier mod(cloud);
        mod.setPointCloud2Fields(3, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                 "z", 1, sensor_msgs::msg::PointField::FLOAT32);
        mod.resize(pts.size());
        sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
        for (const auto& q : pts) { *x = q.x(); *y = q.y(); *z = q.z(); ++x; ++y; ++z; }
        fused_thin_pub_->publish(cloud);
    }

    std::string maskName(unsigned mask) const {
        std::string s;
        for (size_t k = 0; k <= 2 * camera_names_.size(); ++k) {
            if (!(mask & (1u << k))) continue;
            if (!s.empty()) s += "+";
            if (k == 0) s += "L";
            else if (k <= camera_names_.size()) s += std::string(1, static_cast<char>(std::toupper(camera_names_[k - 1][0])));
            else s += "Y" + std::string(1, static_cast<char>(std::toupper(camera_names_[k - camera_names_.size() - 1][0])));
        }
        return s;
    }

    // Clusters on a MOVING track, each taken dt(centre) before the scan's stamp, moved to the stamp along the track. nullptr = nothing moved
    // (the input is shared with others and never changed).
    template <typename Dt>
    std::shared_ptr<SourceResult> moveToScan(const SourceResult& in, const std::vector<TrackState>& tr, double t_tr, Dt dt_of,
                                             size_t& n_seen, size_t& n_moved, double& shift, bool ramp = false,
                                             const std::function<double(const Eigen::Vector3d&)>& target = nullptr) const {
        std::shared_ptr<SourceResult> moved;
        for (size_t b = 0; b < in.boxes.size(); ++b) {
            ++n_seen;
            const Eigen::Vector3d c = in.boxes[b].center;
            const double dt = dt_of(c), t_c = pending_.stamp - dt;
            const TrackState* on = nullptr;
            double best = std::numeric_limits<double>::max();
            for (const auto& t : tr) {
                if (ramp ? t.weight <= 0.0 : !t.dynamic) continue;
                const Eigen::Vector3d d = c - (t.pos + t.vel * (t_c - t_tr));
                const Eigen::Vector3d q = t.rot.conjugate() * Eigen::Vector3d(d.x(), d.y(), 0.0);
                if (std::abs(q.x()) > 0.5 * t.size.x() + fusion_camera_motion_margin_ || std::abs(q.y()) > 0.5 * t.size.y() + fusion_camera_motion_margin_ ||
                    std::abs(d.z()) > 0.5 * t.size.z() + fusion_camera_motion_margin_) continue;
                if (d.head<2>().norm() < best) { best = d.head<2>().norm(); on = &t; }
            }
            if (!on) continue;
            const double go = (target ? dt + target(c) : dt) * (ramp ? on->weight : 1.0);   // instant to reach - instant of the cluster
            if (std::abs(go) < 1e-3) continue;
            const Eigen::Vector3d sh(on->vel.x() * go, on->vel.y() * go, 0.0);
            if (!moved) moved = std::make_shared<SourceResult>(in);
            moved->boxes[b].center += sh;
            for (int p : moved->box_points[b]) moved->pts[static_cast<size_t>(p)] += sh.cast<float>();
            ++n_moved;
            shift += sh.norm();
        }
        return moved;
    }

    // see small_cluster_track_margin
    std::vector<ExpectedPlace> expectedPlaces(double stamp) const {
        std::vector<ExpectedPlace> out;
        for (const auto& [id, a] : agents_) {
            const TrackState& t = a.first;
            const double dt = stamp - a.second;
            if (std::abs(dt) > kExpectedMaxAge) continue;
            const Eigen::Vector3d q = t.dynamic ? Eigen::Vector3d(t.pos + t.vel * dt) : t.pos;
            const Eigen::Vector3d ax = t.rot.normalized().toRotationMatrix().col(0);
            const double n = std::max(1e-6, std::hypot(ax.x(), ax.y()));
            out.push_back({q.x(), q.y(), ax.x() / n, ax.y() / n, 0.5 * t.size.x() + small_track_margin_, 0.5 * t.size.y() + small_track_margin_});
        }
        return out;
    }

    // fusion_lidar_instant (see the parameter's comment)
    void moveLidarClusters() {
        const auto* tab = scan_time_hist_.at(pending_.stamp, 0.0);
        const auto* tr = tracks_hist_.at(pending_.stamp, 0.08);
        const double t_tr = tracks_hist_.stampAt(pending_.stamp, 0.08), t_tab = scan_time_hist_.stampAt(pending_.stamp, 0.0);
        if (++li_scans_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "LiDAR clusters moved to the stamp: %zu of %zu, %.1f cm on average; table of an earlier scan used in %zu of %zu scans (total)", li_moved_, li_seen_,
                        li_moved_ ? 100.0 * li_shift_ / static_cast<double>(li_moved_) : 0.0, li_late_, li_scans_);
        if (!tab || tab->empty() || pending_.stamp - t_tab > 0.35) { ++li_late_; return; }
        if (pending_.stamp - t_tab > 1e-3) ++li_late_;
        if (!tr || pending_.stamp - t_tr > 0.35) return;
        const auto dt = [&](const Eigen::Vector3d& c) { return -tab->at(c.x() - origin_.x(), c.y() - origin_.y()); };
        if (pending_.lidar)
            if (const auto m = moveToScan(*pending_.lidar, *tr, t_tr, dt, li_seen_, li_moved_, li_shift_)) pending_.lidar = m;
        for (auto& [name, res] : pending_.cams) {          // leaves cut from this same scan (yolo_scan_leaf): its points, its instants
            const auto st = pending_.cam_stamp.find(name);
            if (!isLeafSource(name) || !res || st == pending_.cam_stamp.end() || std::abs(st->second - pending_.stamp) > 1e-3) continue;
            size_t a = 0, b = 0; double x = 0.0;
            if (const auto m = moveToScan(*res, *tr, t_tr, dt, a, b, x)) res = m;
        }
    }

    // fusion_camera_motion_comp, fusion_camera_to_lidar (see the parameters' comments)
    void moveCameraClusters() {
        const auto* tab = fusion_camera_to_lidar_ ? scan_time_hist_.at(pending_.stamp, 0.0) : nullptr;
        if (tab && (tab->empty() || pending_.stamp - scan_time_hist_.stampAt(pending_.stamp, 0.0) > 0.35)) tab = nullptr;
        cam_comp_no_table_ += fusion_camera_to_lidar_ && !tab;
        const auto* tr = tracks_hist_.at(pending_.stamp, 0.08);
        const double t_tr = tracks_hist_.stampAt(pending_.stamp, 0.08);
        if (!tr || pending_.stamp - t_tr > 0.35) return;
        for (const auto& name : camera_names_) {
            if (!fusion_camera_motion_cameras_.empty() && !fusion_camera_motion_cameras_.count(name)) continue;
            const auto src = pending_.cams.find(name);
            const auto st = pending_.cam_stamp.find(name);
            if (src == pending_.cams.end() || !src->second || st == pending_.cam_stamp.end()) continue;
            const double dt = pending_.stamp - st->second;
            if (!tab && std::abs(dt) < 1e-3) continue;
            // moveToScan takes (stamp - instant of the cluster) for the prediction of the track; the shift stops at the LiDAR's instant there
            const auto lidar_at = [&](const Eigen::Vector3d& c) { return tab ? tab->at(c.x() - origin_.x(), c.y() - origin_.y()) : 0.0; };
            const auto moved = moveToScan(*src->second, *tr, t_tr, [&](const Eigen::Vector3d&) { return dt; }, cam_comp_seen_, cam_comp_moved_, cam_comp_shift_,
                                          fusion_camera_to_lidar_, lidar_at);
            if (moved) src->second = moved;
        }
        if (++cam_comp_scans_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "camera clusters moved to the scan: %zu of %zu, %.1f cm on average; %zu scans without a table of instants (total)", cam_comp_moved_, cam_comp_seen_,
                        cam_comp_moved_ ? 100.0 * cam_comp_shift_ / static_cast<double>(cam_comp_moved_) : 0.0, cam_comp_no_table_);
    }

    // pair_split (see the parameter's comment)
    void splitPairs(std::vector<Fused>& fused, double stamp) {
        std::vector<Fused> extra;
        std::vector<Eigen::Vector2d> moving;   // predicted positions of the DYNAMIC tracks (pair_split_moving_radius)
        const auto* by_stamp = tracks_hist_.at(stamp, 0.08);         // filled only with fusion_camera_motion_comp
        const double t_tr = by_stamp ? tracks_hist_.stampAt(stamp, 0.08) : tracks_stamp_;
        if (pair_split_moving_radius_ > 0.0 && std::abs(stamp - t_tr) <= 0.5)
            for (const auto& t : by_stamp ? *by_stamp : tracks_)
                if (t.dynamic) { const Eigen::Vector3d q = t.pos + t.vel * (stamp - t_tr); moving.emplace_back(q.x(), q.y()); }
        for (auto& f : fused) {
            ++pair_split_seen_;
            if (!f.yolo_class.empty() && !pair_split_classes_.count(f.yolo_class)) continue;
            const double L = std::max(f.box.size.x(), f.box.size.y());
            if (L < pair_split_min_length_ || L > pair_split_max_length_) continue;
            if (f.box.size.z() < pair_split_min_height_ || f.box.size.z() > pair_split_max_height_) continue;
            if (static_cast<int>(f.pts.size()) < 2 * pair_split_min_points_) continue;
            if (pair_split_moving_radius_ > 0.0) {
                bool near = false;
                for (const auto& m : moving)
                    if (std::hypot(m.x() - f.box.center.x(), m.y() - f.box.center.y()) <= pair_split_moving_radius_) { near = true; break; }
                if (!near) { ++pair_split_not_moving_; continue; }
            }
            ++pair_split_candidates_;
            const Eigen::Matrix3d R = f.box.rotation.toRotationMatrix();
            const Eigen::Vector3d u = f.box.size.x() >= f.box.size.y() ? R.col(0) : R.col(1);
            const int nb = std::max(1, static_cast<int>(std::ceil(L / pair_split_bin_)));
            std::vector<int> h(nb, 0);
            std::vector<double> sv(f.pts.size());
            for (size_t i = 0; i < f.pts.size(); ++i) {
                sv[i] = (f.pts[i].cast<double>() - f.box.center).dot(u) + 0.5 * L;
                ++h[std::clamp(static_cast<int>(sv[i] / pair_split_bin_), 0, nb - 1)];
            }
            std::vector<int> cum(nb + 1, 0);
            for (int k = 0; k < nb; ++k) cum[k + 1] = cum[k] + h[k];
            const int kmin = static_cast<int>(std::ceil(pair_split_min_part_ / pair_split_bin_));
            double best = pair_split_valley_ratio_; int bk = -1;
            for (int k = kmin; k < nb - kmin; ++k) {
                const int nl = cum[k], nr = cum[nb] - cum[k + 1];
                if (nl < pair_split_min_points_ || nr < pair_split_min_points_) continue;
                const double side = std::min(static_cast<double>(nl) / k, static_cast<double>(nr) / (nb - k - 1));
                const double r = h[k] / std::max(side, 1e-9);
                if (r <= best) { best = r; bk = k; }
            }
            if (bk < 0) continue;
            const double cut = (bk + 0.5) * pair_split_bin_;
            std::vector<Eigen::Vector3f> a, b;
            for (size_t i = 0; i < f.pts.size(); ++i) (sv[i] < cut ? a : b).push_back(f.pts[i]);
            if (static_cast<int>(a.size()) < pair_split_min_points_ || static_cast<int>(b.size()) < pair_split_min_points_) continue;
            auto fit = [&](const std::vector<Eigen::Vector3f>& p) {
                std::vector<int> idx(p.size());
                std::iota(idx.begin(), idx.end(), 0);
                Eigen::Vector3d c = Eigen::Vector3d::Zero();
                for (const auto& q : p) c += q.cast<double>();
                c /= static_cast<double>(p.size());
                return sins::computeObb(p, idx, yaw_only_, yaw_only_ ? localUp(floor_planes_, c) : Eigen::Vector3d::UnitZ());
            };
            const Obb ba = fit(a), bbx = fit(b);
            if (!boxOk(ba, a) || !boxOk(bbx, b)) continue;
            if (std::max(ba.size.x(), ba.size.y()) > pair_split_max_part_ || std::max(bbx.size.x(), bbx.size.y()) > pair_split_max_part_) continue;
            const bool a_big = a.size() >= b.size();
            Fused g;
            g.mask = f.mask; g.yolo_refined = f.yolo_refined; g.yolo_class = f.yolo_class; g.yolo_track_id = -1;
            g.box = a_big ? bbx : ba; g.pts = a_big ? std::move(b) : std::move(a);
            f.box = a_big ? ba : bbx; f.pts = a_big ? std::move(a) : std::move(b);
            extra.push_back(std::move(g));
            ++pair_split_cut_;
        }
        for (auto& g : extra) fused.push_back(std::move(g));
        if (pair_split_seen_ / 2000 != (pair_split_seen_ - fused.size() + extra.size()) / 2000)
            RCLCPP_INFO(get_logger(), "pair split: %zu of %zu candidates cut (%zu objects seen, %zu skipped: no moving track)", pair_split_cut_, pair_split_candidates_, pair_split_seen_, pair_split_not_moving_);
    }

    // see fragment_merge_gap_ratio's own comment
    void mergeAtObjectScale(std::vector<Fused>& fused) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t n = fused.size();
        struct Info { double len, wid, z0, z1; Eigen::Vector2d c; std::vector<Eigen::Vector2f> xy; };
        std::vector<Info> in(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& f = fused[i];
            in[i].len = std::max(f.box.size.x(), f.box.size.y());
            in[i].wid = std::min(f.box.size.x(), f.box.size.y());
            in[i].c = f.box.center.head<2>();
            in[i].z0 = std::numeric_limits<double>::max(); in[i].z1 = std::numeric_limits<double>::lowest();
            const size_t step = std::max<size_t>(1, f.pts.size() / 150);
            for (size_t q = 0; q < f.pts.size(); ++q) {
                in[i].z0 = std::min(in[i].z0, static_cast<double>(f.pts[q].z()));
                in[i].z1 = std::max(in[i].z1, static_cast<double>(f.pts[q].z()));
                if (q % step == 0) in[i].xy.push_back(f.pts[q].head<2>());
            }
        }
        auto vetoed = [&](size_t i) { return fused[i].yolo_class == "person"; };
        auto isVeh = [](const std::string& c) { return c == "car" || c == "truck" || c == "bus"; };
        struct Pair { double gap; size_t i, j; };
        std::vector<Pair> pairs;
        for (size_t i = 0; i < n; ++i) {
            if (vetoed(i) || fused[i].pts.empty()) continue;
            for (size_t j = i + 1; j < n; ++j) {
                if (vetoed(j) || fused[j].pts.empty()) continue;
                if (!fused[i].yolo_class.empty() && !fused[j].yolo_class.empty() && fused[i].yolo_class != fused[j].yolo_class) continue;
                if (fragment_merge_vehicle_anchor_) {   // see the parameter's own comment
                    if (!fused[i].yolo_class.empty() && !fused[j].yolo_class.empty()) continue;   // classed + classed: never
                    if (!fused[i].yolo_class.empty() && !isVeh(fused[i].yolo_class)) continue;    // a non-vehicle class never anchors
                    if (!fused[j].yolo_class.empty() && !isVeh(fused[j].yolo_class)) continue;
                }
                double allow = std::min(fragment_merge_max_gap_, fragment_merge_gap_ratio_ * std::min(in[i].len, in[j].len));
                if (fragment_merge_anchor_min_length_ > 0.0) {   // see the parameter's own comment
                    const Info& an = in[i].len >= in[j].len ? in[i] : in[j];
                    if (an.len < fragment_merge_anchor_min_length_ || an.len < 2.0 * an.wid) continue;
                    allow = std::min(fragment_merge_max_gap_, fragment_merge_gap_ratio_ * an.len);
                }
                if (fragment_merge_vehicle_anchor_) allow = fragment_merge_max_gap_;
                if ((in[i].c - in[j].c).norm() > 0.5 * (in[i].len + in[j].len) + allow) continue;
                const double ov = std::min(in[i].z1, in[j].z1) - std::max(in[i].z0, in[j].z0);
                if (ov < fragment_merge_min_z_overlap_ * std::min(in[i].z1 - in[i].z0, in[j].z1 - in[j].z0)) continue;
                double g2 = std::numeric_limits<double>::max();
                for (const auto& a : in[i].xy)
                    for (const auto& b : in[j].xy) g2 = std::min(g2, static_cast<double>((a - b).squaredNorm()));
                const double gap = std::sqrt(g2);
                if (gap <= allow) pairs.push_back({gap, i, j});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.gap < b.gap; });
        std::vector<size_t> root(n);
        std::iota(root.begin(), root.end(), 0);
        std::function<size_t(size_t)> find = [&](size_t x) { return root[x] == x ? x : root[x] = find(root[x]); };
        std::vector<double> gwid(n);
        for (size_t i = 0; i < n; ++i) gwid[i] = in[i].wid;
        size_t merged = 0;
        // vehicle-anchored mode: a pair of two unclassified pieces may only join once one side's group became a vehicle,
        // so the (gap-sorted) list is passed again while merges happen (at most 3 passes)
        for (int pass = 0, before = -1; pass < (fragment_merge_vehicle_anchor_ ? 3 : 1) && static_cast<int>(merged) != before; ++pass) {
        before = static_cast<int>(merged);
        for (const auto& pr : pairs) {
            const size_t a = find(pr.i), b = find(pr.j);
            if (a == b) continue;
            auto& A = fused[a]; auto& B = fused[b];
            if (!A.yolo_class.empty() && !B.yolo_class.empty() && A.yolo_class != B.yolo_class) continue;
            if (fragment_merge_vehicle_anchor_ && (isVeh(A.yolo_class) == isVeh(B.yolo_class) || (!A.yolo_class.empty() && !B.yolo_class.empty()))) continue;
            std::vector<Eigen::Vector3f> up = A.pts;
            up.insert(up.end(), B.pts.begin(), B.pts.end());
            std::vector<int> idx(up.size());
            std::iota(idx.begin(), idx.end(), 0);
            Eigen::Vector3d uc = Eigen::Vector3d::Zero();
            for (const auto& q : up) uc += q.cast<double>();
            uc /= static_cast<double>(up.size());
            const Obb ub = sins::computeObb(up, idx, yaw_only_, yaw_only_ ? localUp(floor_planes_, uc) : Eigen::Vector3d::UnitZ());
            const double uw = std::min(ub.size.x(), ub.size.y());
            if (fragment_merge_vehicle_anchor_ ? uw > fragment_merge_vehicle_max_width_
                                               : uw > std::max(gwid[a], gwid[b]) + fragment_merge_width_margin_) continue;
            if (!boxOk(ub, up)) continue;
            A.pts = std::move(up);
            A.box = ub;
            A.mask |= B.mask;
            if (A.yolo_class.empty() && !B.yolo_class.empty()) { A.yolo_class = B.yolo_class; A.yolo_track_id = B.yolo_track_id; A.yolo_refined = true; }
            B.absorbed = true;
            B.pts.clear();
            gwid[a] = std::max(gwid[a], gwid[b]);
            root[b] = a;
            ++merged;
        }
        }
        if (merged) fused.erase(std::remove_if(fused.begin(), fused.end(), [](const Fused& f) { return f.absorbed; }), fused.end());
        scale_merges_ += merged;
        scale_merge_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (++scale_merge_ticks_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "object-scale fragment merge: %.2f merges/scan, %.3f ms/scan (last 100 scans)",
                        scale_merges_ / 100.0, scale_merge_ms_ / 100.0);
        if (scale_merge_ticks_ % 100 == 0) { scale_merges_ = 0; scale_merge_ms_ = 0.0; }
    }

    // see occlusion_edge_check's own comment; returns, per object, how many of its two side edges are occluded
    std::vector<int> occludedEdges(const std::vector<Fused>& fused) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t n = fused.size();
        struct Ang { double ac = 0.0, lo = 0.0, hi = 0.0, r_lo = 0.0, r_hi = 0.0, rmin = 0.0; bool ok = false; };
        std::vector<Ang> A(n);
        auto wrap = [](double a) { while (a > M_PI) a -= 2 * M_PI; while (a < -M_PI) a += 2 * M_PI; return a; };
        for (size_t i = 0; i < n; ++i) {
            const auto& f = fused[i];
            if (f.pts.empty()) continue;
            auto& a = A[i];
            a.ac = std::atan2(f.box.center.y() - origin_.y(), f.box.center.x() - origin_.x());
            a.lo = std::numeric_limits<double>::max(); a.hi = std::numeric_limits<double>::lowest();
            a.rmin = std::numeric_limits<double>::max();
            for (const auto& q : f.pts) {
                const double rel = wrap(std::atan2(q.y() - origin_.y(), q.x() - origin_.x()) - a.ac);
                const double rr = std::hypot(q.x() - origin_.x(), q.y() - origin_.y());
                a.rmin = std::min(a.rmin, rr);
                if (rel < a.lo) { a.lo = rel; a.r_lo = rr; }
                if (rel > a.hi) { a.hi = rel; a.r_hi = rr; }
            }
            a.ok = true;
        }
        std::vector<int> out(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (!A[i].ok) continue;
            const auto& a = A[i];
            const double r = std::max(0.5, a.rmin);
            const double delta = std::max(occlusion_edge_min_angle_deg_ * M_PI / 180.0, std::atan2(lidar_eps_.at(r), r));
            bool occ_lo = false, occ_hi = false;
            for (size_t j = 0; j < n && !(occ_lo && occ_hi); ++j) {
                if (j == i || !A[j].ok) continue;
                const auto& b = A[j];
                // quick reject: j's angular span (relative to i's centre) must touch i's extended span, and j must be nearer
                const double bc = wrap(b.ac - a.ac);
                if (bc + b.hi < a.lo - delta || bc + b.lo > a.hi + delta) continue;
                if (b.rmin > std::max(a.r_lo, a.r_hi) - occlusion_edge_range_margin_) continue;
                for (const auto& q : fused[j].pts) {
                    const double rel = wrap(std::atan2(q.y() - origin_.y(), q.x() - origin_.x()) - a.ac);
                    const double rr = std::hypot(q.x() - origin_.x(), q.y() - origin_.y());
                    if (!occ_lo && rel < a.lo + 0.5 * delta && rel >= a.lo - delta && rr < a.r_lo - occlusion_edge_range_margin_) occ_lo = true;
                    if (!occ_hi && rel > a.hi - 0.5 * delta && rel <= a.hi + delta && rr < a.r_hi - occlusion_edge_range_margin_) occ_hi = true;
                    if (occ_lo && occ_hi) break;
                }
            }
            out[i] = (occ_lo ? 1 : 0) + (occ_hi ? 1 : 0);
            occ_both_ += out[i] == 2;
        }
        occ_objects_ += n;
        occ_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (++occ_ticks_ % 100 == 0) {
            RCLCPP_INFO(get_logger(), "occlusion edges: %.1f%% of objects seen through a gap (both edges occluded), %.3f ms/scan (last 100 scans)",
                        occ_objects_ ? 100.0 * occ_both_ / occ_objects_ : 0.0, occ_ms_ / 100.0);
            occ_objects_ = occ_both_ = 0; occ_ms_ = 0.0;
        }
        return out;
    }

    // split_masked: rejoin the parts of a split LiDAR cluster that one YOLO instance covers (see the parameter's comment).
    void undoMaskedSplits() {
        const SourceResult& L = *pending_.lidar;
        std::map<int, std::vector<size_t>> groups;
        for (size_t b = 0; b < L.box_split_parent.size(); ++b)
            if (L.box_split_parent[b] >= 0) groups[L.box_split_parent[b]].push_back(b);
        std::vector<std::vector<size_t>> joins;
        for (const auto& [par, parts] : groups) {
            if (parts.size() < 2) continue;
            ++splits_seen_;
            int covering = 0, blocking = 0;
            for (const auto& [name, src] : pending_.cams) {
                if (!isLeafSource(name) || !src) continue;
                for (size_t li = 0; li < src->boxes.size(); ++li) {
                    const Obb& lb = src->boxes[li];
                    const Eigen::Matrix3d Rl = lb.rotation.toRotationMatrix().transpose();
                    bool covers_all = true, touches = false;
                    for (size_t b : parts) {
                        size_t n = 0;
                        for (int q : L.box_points[b]) {
                            const Eigen::Vector3d d = Rl * (L.pts[q].cast<double>() - lb.center);
                            if (std::abs(d.x()) <= lb.size.x() * 0.5 + yolo_refine_margin_ && std::abs(d.y()) <= lb.size.y() * 0.5 + yolo_refine_margin_ &&
                                std::abs(d.z()) <= lb.size.z() * 0.5 + yolo_refine_margin_) ++n;
                        }
                        if (static_cast<int>(n) >= camera_min_points_) touches = true;
                        if (n < yolo_refine_merge_min_inside_ * L.box_points[b].size()) covers_all = false;
                    }
                    if (covers_all) ++covering;
                    else if (touches) ++blocking;
                }
            }
            if (covering >= 1 && blocking == 0) joins.push_back(parts);
        }
        if (++split_masked_log_ % 100 == 0)   // every 100 fusions, whether or not this one rejoined anything
            RCLCPP_INFO(get_logger(), "split_masked: %zu of %zu split clusters rejoined (one YOLO instance covers them)", splits_undone_ + joins.size(), splits_seen_);
        if (joins.empty()) return;
        auto R = std::make_shared<SourceResult>(L);
        std::vector<char> drop(L.boxes.size(), 0);
        for (const auto& parts : joins) {
            std::vector<int> uni;
            for (size_t b : parts) uni.insert(uni.end(), L.box_points[b].begin(), L.box_points[b].end());
            Eigen::Vector3d c = Eigen::Vector3d::Zero();
            for (int q : uni) c += L.pts[q].cast<double>();
            c /= static_cast<double>(uni.size());
            Obb box = sins::computeObb(L.pts, uni, yaw_only_, yaw_only_ ? localUp(floor_planes_, c) : Eigen::Vector3d::UnitZ());
            if (!boxOk(box, L.pts)) continue;
            R->boxes[parts[0]] = box;
            R->box_points[parts[0]] = uni;
            R->box_split_parent[parts[0]] = -1;
            for (size_t k = 1; k < parts.size(); ++k) drop[parts[k]] = 1;
            ++splits_undone_;
        }
        SourceResult& O = *R;
        std::vector<Obb> boxes;
        std::vector<std::vector<int>> bp;
        std::vector<int> sp;
        for (size_t b = 0; b < O.boxes.size(); ++b) {
            if (drop[b]) continue;
            boxes.push_back(O.boxes[b]); bp.push_back(std::move(O.box_points[b])); sp.push_back(O.box_split_parent[b]);
        }
        O.boxes = std::move(boxes); O.box_points = std::move(bp); O.box_split_parent = std::move(sp);
        O.point_cluster.assign(O.pts.size(), -1);
        for (size_t b = 0; b < O.box_points.size(); ++b) for (int q : O.box_points[b]) O.point_cluster[q] = static_cast<int>(b);
        pending_.lidar = R;
    }

    void fuseAndPublish() {
        selectState(pending_.stamp);
        for (const auto& [name, st] : pending_.cam_stamp)
            if (isLeafSource(name)) {
                auto& u = leaf_used_stamp_[name];
                if (st < u - 1.0) u = st;          // clock jumped back (bag loop)
                u = std::max(u, st);
                late_leaf_age_ms_.push_back((pending_.stamp - st) * 1000.0);
            }
        if (late_leaf_age_ms_.size() >= 100) {
            std::sort(late_leaf_age_ms_.begin(), late_leaf_age_ms_.end());
            RCLCPP_INFO(get_logger(), "fused leaves: scan - leaf stamp median %.1f ms, p90 %.1f ms (100 leaf sets); late leaves class-only so far: %zu, "
                        "motion-compensated: %zu; fragments merged into a leaf: %zu; retro: %zu seeded leaves, %zu clusters split into %zu parts; stacked pieces rejoined: %zu; "
                        "gated cut: kept whole %zu, cut sideways %zu / tall %zu / multi-leaf %zu",
                        late_leaf_age_ms_[50], late_leaf_age_ms_[90], late_class_only_, late_compensated_, fragments_merged_,
                        retro_seeded_leaves_, retro_splits_, retro_parts_, rejoined_stacked_,
                        cut_gate_kept_, cut_gate_side_, cut_gate_tall_, cut_gate_multi_);
            late_leaf_age_ms_.clear();
        }
        if (split_masked_ && pending_.lidar) undoMaskedSplits();
        if (fusion_camera_motion_comp_ || fusion_camera_to_lidar_) moveCameraClusters();
        if (fusion_lidar_instant_) moveLidarClusters();
        struct Item { unsigned src; const SourceResult* res; size_t idx; };
        std::vector<Item> items;
        if (pending_.lidar) for (size_t i = 0; i < pending_.lidar->boxes.size(); ++i) items.push_back({0, pending_.lidar.get(), i});
        for (size_t k = 0; k < camera_names_.size(); ++k) {
            const auto it = pending_.cams.find(camera_names_[k]);
            if (it != pending_.cams.end())
                for (size_t i = 0; i < it->second->boxes.size(); ++i) items.push_back({static_cast<unsigned>(k + 1), it->second.get(), i});
        }
        namespace obf = sins;

        // One object candidate: its points, OBB and which sources contributed.
        struct Group {
            Obb box;
            std::vector<Eigen::Vector3f> pts;
            unsigned mask = 0;
            double area = 0.0;
        };
        auto itemGroup = [&](const Item& it) {
            Group g;
            g.box = it.res->boxes[it.idx];
            for (int q : it.res->box_points[it.idx]) g.pts.push_back(it.res->pts[q]);
            g.mask = 1u << it.src;
            return g;
        };
        size_t pts_before = 0, pts_after = 0, merges_done = 0, split_residuals = 0, no_evidence = 0, merge_failed = 0, merged_groups = 0, nested_absorbed = 0, nested_split = 0, matched_pairs = 0;

        // Union of groups: union of points -> range-banded voxel centroid (same density as the sensors) -> OBB refit.
        // Returns false (and leaves `out` untouched) when the merged box is not a plausible object.
        auto mergeGroups = [&](const std::vector<const Group*>& gs, Group& out) {
            std::vector<Eigen::Vector3f> uni;
            unsigned mask = 0;
            for (const Group* g : gs) { uni.insert(uni.end(), g->pts.begin(), g->pts.end()); mask |= g->mask; }
            const size_t before = uni.size();
            uni = obf::voxelCentroidBands(uni, origin_, fusion_voxel_near_, fusion_voxel_far_, fusion_voxel_split_);
            std::vector<int> idx(uni.size());
            std::iota(idx.begin(), idx.end(), 0);
            Eigen::Vector3d c = Eigen::Vector3d::Zero();
            for (const auto& q : uni) c += q.cast<double>();
            c /= static_cast<double>(std::max<size_t>(1, uni.size()));
            const Eigen::Vector3d up = yaw_only_ ? localUp(floor_planes_, c) : Eigen::Vector3d::UnitZ();
            Obb box = obf::computeObb(uni, idx, yaw_only_, up);
            if (!boxOk(box, uni)) return false;
            pts_before += before;
            pts_after += uni.size();
            ++merges_done;
            out.box = box;
            out.pts = std::move(uni);
            out.mask = mask;
            return true;
        };

        // ---- Phase 1: one-to-one MUTUAL best match between sources (as jo_detector's BboxesMerger does) ----
        // Two boxes of different sources are the same object only if each is the other's best footprint-IoU match
        // (within that other source) and the IoU and the height overlap are high enough. Unlike linking everything
        // that overlaps, one big box can never swallow two neighbouring objects of the other source through a chain.
        const size_t n = items.size();
        const unsigned nsrc = static_cast<unsigned>(camera_names_.size() + 1);
        std::vector<std::vector<double>> iou(n, std::vector<double>(n, 0.0));
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j) {
                const Obb &a = items[i].res->boxes[items[i].idx], &b = items[j].res->boxes[items[j].idx];
                if (fusion_footprint_metric_) {
                    // footprint IoU (inflated by fusion_margin) gated by the height overlap
                    if (obf::zOverlapFraction(a, b) < fusion_z_overlap_) continue;
                    iou[i][j] = iou[j][i] = obf::footprintIoU(a, b, fusion_margin_);
                } else {
                    iou[i][j] = iou[j][i] = obf::obbOverlap3D(a, b, fusion_margin_).iou;
                }
            }
        // best partner of item i inside source `src` (for src == the item's own source: another box of that source)
        auto bestIn = [&](size_t i, unsigned src) {
            int best = -1;
            double bv = 0.0;
            for (size_t j = 0; j < n; ++j)
                if (j != i && items[j].src == src && iou[i][j] > bv) { bv = iou[i][j]; best = static_cast<int>(j); }
            return best;
        };
        std::vector<size_t> parent(n);
        std::iota(parent.begin(), parent.end(), 0);
        std::function<size_t(size_t)> find = [&](size_t x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
        for (size_t i = 0; i < n; ++i)
            for (unsigned s = 0; s < nsrc; ++s) {
                if (s == items[i].src && fusion_iou_same_ <= 0.0) continue;  // no peer matching inside one source
                const int j = bestIn(i, s);
                if (j < 0) continue;
                const double thr = (s == items[i].src) ? fusion_iou_same_ : fusion_iou_thresh_;  // peers within one source use the lower threshold
                if (iou[i][j] < thr) continue;
                if (bestIn(static_cast<size_t>(j), items[i].src) != static_cast<int>(i)) continue;  // not mutual
                parent[find(i)] = find(static_cast<size_t>(j));
                ++matched_pairs;
            }
        std::map<size_t, std::vector<size_t>> roots;
        for (size_t i = 0; i < n; ++i) roots[find(i)].push_back(i);
        std::vector<Group> groups;
        for (const auto& [root, members] : roots) {
            (void)root;
            std::vector<Group> mem;
            for (size_t m : members) mem.push_back(itemGroup(items[m]));
            if (mem.size() == 1) { groups.push_back(std::move(mem[0])); continue; }
            std::vector<const Group*> ptrs;
            for (const auto& g : mem) ptrs.push_back(&g);
            Group merged;
            if (mergeGroups(ptrs, merged)) { ++merged_groups; groups.push_back(std::move(merged)); }
            else for (auto& g : mem) groups.push_back(std::move(g));  // implausible union: keep them apart
        }
        for (auto& g : groups) g.area = obf::polygonArea(obf::obbFootprint(g.box, 0.0));

        // ---- Phase 2: NESTING as a parent/child hierarchy ----
        // A group is nested in a bigger one when (almost) all of its footprint lies inside it and their heights overlap.
        // It is a CHILD of that parent only with evidence that they are the same object: it brings a source the parent
        // lacks (two sensors see the same thing), or — same sources — its points are attached to the parent's points
        // (closest pair <= fusion_nest_attach_dist: a fragment of it). A small object that just sits in the empty interior
        // of a bigger box (the notch of an L-shaped cluster) has no such evidence and stays a separate object.
        // Each child picks its best parent (highest containment); parents are resolved bottom-up:
        //   - 1 child                      -> absorbed (union of points, voxel, OBB refit)
        //   - >=2 children, mutually disjoint, and fusion_nested_multi_child == "leaves"
        //                                  -> the parent was an over-merged cluster: replaced by its leaves
        //   - otherwise                    -> all absorbed.
        const size_t g = groups.size();
        std::vector<int> best_parent(g, -1);
        std::vector<std::vector<size_t>> children(g);
        for (size_t c = 0; c < g; ++c) {
            double best_cont = 0.0;
            for (size_t pp = 0; pp < g; ++pp) {
                if (pp == c) continue;
                if (!(groups[pp].area > groups[c].area * 1.02 || (groups[pp].area >= groups[c].area * 0.98 && pp < c))) continue;
                const bool new_source = (groups[c].mask & ~groups[pp].mask) != 0;
                double iov;
                if (fusion_footprint_metric_) {
                    // footprint containment >= fusion_nest_thresh AND height containment >= fusion_nest_z
                    const auto nr = obf::obbNested(groups[c].box, groups[pp].box, fusion_nest_thresh_, fusion_nest_z_);
                    if (!nr.nested) continue;
                    iov = nr.containment;
                } else {
                    // v1's thresholds: IOV (intersection / volume of the smaller box) between sensors / within one
                    iov = obf::obbOverlap3D(groups[c].box, groups[pp].box, 0.0).iov;
                    if (iov < (new_source ? fusion_iov_cross_ : fusion_iov_same_)) continue;
                }
                if (iov <= best_cont) continue;
                const bool attached = obf::minPointDistance(groups[c].pts, groups[pp].pts, fusion_nest_attach_dist_) <= fusion_nest_attach_dist_;
                if (!new_source && !attached) { ++no_evidence; continue; }
                best_cont = iov;
                best_parent[c] = static_cast<int>(pp);
            }
            if (best_parent[c] >= 0) children[static_cast<size_t>(best_parent[c])].push_back(c);
        }
        std::function<std::vector<Group>(size_t)> resolve = [&](size_t idx) -> std::vector<Group> {
            if (children[idx].empty()) return {groups[idx]};
            std::vector<std::vector<Group>> kids;
            for (size_t c : children[idx]) kids.push_back(resolve(c));
            std::vector<Group> flat;
            for (auto& k : kids) for (auto& x : k) flat.push_back(std::move(x));
            bool disjoint = flat.size() >= 2;
            for (size_t i = 0; i < flat.size() && disjoint; ++i)
                for (size_t j = i + 1; j < flat.size() && disjoint; ++j)
                    if (obf::footprintIoU(flat[i].box, flat[j].box, 0.0) >= fusion_child_overlap_) disjoint = false;
            if (disjoint && fusion_nested_leaves_) {
                // The parent was an over-merged cluster: it is replaced by its leaves and its points are PARTITIONED among
                // them (each point goes to the nearest leaf box), so no point is lost and the refit leaves do not overlap
                // (a residual box around the leaves would have re-created the overlap).
                ++nested_split;
                std::vector<std::vector<Eigen::Vector3f>> assigned(flat.size());
                for (const auto& q : groups[idx].pts) {
                    size_t best = 0;
                    double bd = std::numeric_limits<double>::max();
                    for (size_t k = 0; k < flat.size(); ++k) {
                        const Eigen::Vector3d d = flat[k].box.rotation.toRotationMatrix().transpose() * (q.cast<double>() - flat[k].box.center);
                        const Eigen::Vector3d out = (d.cwiseAbs() - flat[k].box.size * 0.5).cwiseMax(0.0);
                        if (out.norm() < bd) { bd = out.norm(); best = k; }
                    }
                    assigned[best].push_back(q);
                }
                for (size_t k = 0; k < flat.size(); ++k) {
                    if (assigned[k].empty()) continue;
                    Group extra;
                    extra.pts = std::move(assigned[k]);
                    extra.mask = groups[idx].mask;
                    Group refit;
                    if (mergeGroups({&flat[k], &extra}, refit)) { refit.area = flat[k].area; flat[k] = std::move(refit); ++split_residuals; }
                }
                return flat;
            }
            std::vector<const Group*> ptrs{&groups[idx]};
            for (const auto& x : flat) ptrs.push_back(&x);
            Group merged;
            if (mergeGroups(ptrs, merged)) { ++nested_absorbed; return {merged}; }
            ++merge_failed;
            std::vector<Group> all{groups[idx]};
            for (auto& x : flat) all.push_back(std::move(x));
            return all;
        };
        std::vector<Fused> fused;
        for (size_t i = 0; i < g; ++i) {
            if (best_parent[i] >= 0) continue;  // resolved through its parent
            for (auto& r : resolve(i)) fused.push_back({r.box, std::move(r.pts), r.mask});
        }
        const size_t nested_links = nested_absorbed + nested_split;
        (void)matched_pairs;
        // Check: output boxes that are STILL nested in another output box (no evidence that they belong together)
        size_t nested_left = 0;
        for (size_t i = 0; i < fused.size(); ++i)
            for (size_t j = i + 1; j < fused.size(); ++j)
            {
                const bool cross = ((fused[i].mask & ~fused[j].mask) | (fused[j].mask & ~fused[i].mask)) != 0;
                const auto ov = obf::obbOverlap3D(fused[i].box, fused[j].box, 0.0);
                if (ov.iov >= (cross ? fusion_iov_cross_ : fusion_iov_same_)) {
                    ++nested_left;
                }
            }

        // ---- RETRO FUSION of late leaves (fusion_retro_leaves): see the parameter's comment ----
        std::set<std::pair<size_t, size_t>> retro_used;   // (camera, leaf) consumed here: skipped by the refinement below
        if (fusion_retro_leaves_ && yolo_refine_enabled_) {
            struct Seed { Eigen::Vector2d c; int leaf_cam = -1; int leaf = -1; };   // leaf_cam -1 = rest of a cluster
            std::vector<Seed> seeds;
            const double e = yolo_refine_margin_;
            auto key = [e](const Eigen::Vector3f& q, int dx, int dy, int dz) {
                const long long ix = static_cast<long long>(std::floor(q.x() / e)) + dx, iy = static_cast<long long>(std::floor(q.y() / e)) + dy,
                                iz = static_cast<long long>(std::floor(q.z() / e)) + dz;
                return (ix * 73856093LL) ^ (iy * 19349663LL) ^ (iz * 83492791LL);
            };
            auto centroid2 = [](const std::vector<Eigen::Vector3f>& v) {
                Eigen::Vector2d c = Eigen::Vector2d::Zero();
                for (const auto& q : v) c += q.head<2>().cast<double>();
                return Eigen::Vector2d(c / static_cast<double>(std::max<size_t>(1, v.size())));
            };
            // per previous object: which of its points any retro leaf selected
            std::map<size_t, std::vector<char>> taken;
            for (size_t k = 0; k < camera_names_.size() && retro_prev_.stamp > 0.0; ++k) {
                const std::string src = camera_names_[k] + "_yolo";
                const auto ly = pending_.cams.find(src);
                const auto ls = pending_.cam_stamp.find(src);
                if (ly == pending_.cams.end() || !ly->second || ls == pending_.cam_stamp.end()) continue;
                if (pending_.stamp - ls->second <= fusion_stamp_tolerance_) continue;               // on time: normal refinement
                if (std::abs(ls->second - retro_prev_.stamp) > fusion_stamp_tolerance_) continue;   // not from the kept scan
                const SourceResult& leaves = *ly->second;
                for (size_t li = 0; li < leaves.boxes.size(); ++li) {
                    std::unordered_map<long long, std::vector<Eigen::Vector3f>> grid;
                    for (int pi : leaves.box_points[li]) { const auto& q = leaves.pts[static_cast<size_t>(pi)]; grid[key(q, 0, 0, 0)].push_back(q); }
                    auto shared = [&](const Eigen::Vector3f& q) {
                        for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
                            const auto it = grid.find(key(q, dx, dy, dz));
                            if (it == grid.end()) continue;
                            for (const auto& l : it->second) if ((l - q).squaredNorm() <= e * e) return true;
                        }
                        return false;
                    };
                    size_t best_n = 0; int best = -1; std::vector<char> best_m;
                    for (size_t oi = 0; oi < retro_prev_.objs.size(); ++oi) {
                        const auto& op = retro_prev_.objs[oi];
                        std::vector<char> m(op.size(), 0); size_t n = 0;
                        for (size_t q = 0; q < op.size(); ++q) if (shared(op[q])) { m[q] = 1; ++n; }
                        if (n > best_n) { best_n = n; best = static_cast<int>(oi); best_m = std::move(m); }
                    }
                    if (best < 0 || static_cast<int>(best_n) < camera_min_points_) continue;
                    std::vector<Eigen::Vector3f> part;
                    const auto& op = retro_prev_.objs[static_cast<size_t>(best)];
                    auto& tk = taken[static_cast<size_t>(best)];
                    if (tk.empty()) tk.assign(op.size(), 0);
                    for (size_t q = 0; q < op.size(); ++q) if (best_m[q]) { part.push_back(op[q]); tk[q] = 1; }
                    seeds.push_back({centroid2(part), static_cast<int>(k), static_cast<int>(li)});
                    ++retro_seeded_leaves_;
                }
            }
            for (const auto& [oi, tk] : taken) {   // the rest of each cluster a leaf selected from: one more seed
                std::vector<Eigen::Vector3f> rest;
                for (size_t q = 0; q < tk.size(); ++q) if (!tk[q]) rest.push_back(retro_prev_.objs[oi][q]);
                if (static_cast<int>(rest.size()) >= lidar_min_points_) seeds.push_back({centroid2(rest), -1, -1});
            }
            // split every current cluster holding two or more seeds (nearest seed per point)
            std::vector<Fused> added;
            for (auto& o : fused) {
                if (o.pts.empty()) continue;
                const Eigen::Matrix3d R = o.box.rotation.toRotationMatrix().transpose();
                std::vector<size_t> in;
                for (size_t si = 0; si < seeds.size(); ++si) {
                    const Eigen::Vector3d d = R * (Eigen::Vector3d(seeds[si].c.x(), seeds[si].c.y(), o.box.center.z()) - o.box.center);
                    if (std::abs(d.x()) <= 0.5 * o.box.size.x() + e && std::abs(d.y()) <= 0.5 * o.box.size.y() + e) in.push_back(si);
                }
                if (in.size() < 2) continue;
                std::vector<std::vector<Eigen::Vector3f>> parts(in.size());
                for (const auto& q : o.pts) {
                    size_t bi = 0; double bd = std::numeric_limits<double>::max();
                    for (size_t j = 0; j < in.size(); ++j) {
                        const double d = (q.head<2>().cast<double>() - seeds[in[j]].c).squaredNorm();
                        if (d < bd) { bd = d; bi = j; }
                    }
                    parts[bi].push_back(q);
                }
                std::vector<Fused> out; bool ok = true;
                for (size_t j = 0; j < in.size() && ok; ++j) {
                    const Seed& sd = seeds[in[j]];
                    const int minp = sd.leaf_cam >= 0 ? camera_min_points_ : lidar_min_points_;
                    if (static_cast<int>(parts[j].size()) < minp) { ok = false; break; }
                    std::vector<int> idx(parts[j].size()); std::iota(idx.begin(), idx.end(), 0);
                    Eigen::Vector3d c = Eigen::Vector3d::Zero();
                    for (const auto& q : parts[j]) c += q.cast<double>();
                    c /= static_cast<double>(parts[j].size());
                    Obb b = obf::computeObb(parts[j], idx, yaw_only_, yaw_only_ ? localUp(floor_planes_, c) : Eigen::Vector3d::UnitZ());
                    if (!boxOk(b, parts[j])) { ok = false; break; }
                    Fused f{b, std::move(parts[j]), o.mask};
                    if (sd.leaf_cam >= 0) {
                        const SourceResult& lv = *pending_.cams.at(camera_names_[static_cast<size_t>(sd.leaf_cam)] + "_yolo");
                        f.yolo_refined = true;
                        f.yolo_class = lv.box_class[static_cast<size_t>(sd.leaf)];
                        f.yolo_track_id = lv.box_track_id[static_cast<size_t>(sd.leaf)];
                    }
                    out.push_back(std::move(f));
                }
                if (!ok) continue;   // an implausible part: keep the cluster whole (the leaf falls back to the class-only rule)
                for (size_t j = 0; j < in.size(); ++j)
                    if (seeds[in[j]].leaf_cam >= 0) retro_used.insert({static_cast<size_t>(seeds[in[j]].leaf_cam), static_cast<size_t>(seeds[in[j]].leaf)});
                ++retro_splits_; retro_parts_ += out.size();
                o = std::move(out[0]);
                for (size_t j = 1; j < out.size(); ++j) added.push_back(std::move(out[j]));
            }
            for (auto& a : added) fused.push_back(std::move(a));
        }
        if (fusion_retro_leaves_) {   // keep this scan's clusters for the leaves of its own image, which arrive later
            retro_prev_.stamp = pending_.stamp;
            retro_prev_.objs.clear();
            for (const auto& f : fused) retro_prev_.objs.push_back(f.pts);
        }

        // ---- YOLO REFINEMENT (never enlarges a box) ----
        // Each YOLO leaf (the depth points of a detection, foreground only) is a REGION PRIOR: the fused object that overlaps it most
        // is cut to the points that fall inside the leaf's oriented box (plus yolo_refine_margin). Those points become the
        // person's box — rebuilt from the object's OWN points, so it can only shrink or split — and the remaining points are
        // re-clustered into separate objects (the boxes / clutter the person was merged with). The leaf's own points are never
        // added, which is what made the boxes 2x too big when they were fused as another source.
        size_t refined = 0;
        if (yolo_refine_enabled_) {
            // Flat list of every (camera, leaf) pair this tick, to be processed in GLOBAL best-match-first
            // order rather than fixed camera-list-then-leaf-index order (not a v1 concern — v1 never claims a
            // fused object at all, so it has no equivalent ordering problem). The loop below claims a fused
            // object (fused[fi].yolo_refined = true) the moment one leaf accepts it, so whichever leaf is
            // processed FIRST gets first pick — with the old fixed order, a mediocre match (just above
            // yolo_refine_min_iou_) for leaf A processed early could claim an object that leaf B, processed
            // later, would have matched far more convincingly (much higher IoU) — leaving B to settle for its
            // own second-best candidate, or nothing. Ranking every leaf by its own best achievable IoU BEFORE
            // any claiming starts, and processing strongest-match-first, means the leaf with the clearest claim
            // on an object always gets it, independent of which camera or array position it happened to be in.
#define REFINE_WARN(...) do { if (yolo_refine_log_all_) RCLCPP_WARN(this->get_logger(), __VA_ARGS__); \
    else RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000, __VA_ARGS__); } while (0)
            // Late leaves moved to the scan instant with their track's velocity (fusion_late_leaves_motion_comp):
            // per "<camera>_yolo" source, 1 = this leaf is geometrically valid for this scan (on time, or compensated).
            std::map<std::string, std::vector<char>> leaf_geom_ok;
            for (size_t k = 0; k < camera_names_.size(); ++k) {
                const std::string src = camera_names_[k] + "_yolo";
                const auto ly = pending_.cams.find(src);
                if (ly == pending_.cams.end() || !ly->second) continue;
                const auto ls = pending_.cam_stamp.find(src);
                const double age = ls == pending_.cam_stamp.end() ? 0.0 : pending_.stamp - ls->second;
                auto& ok = leaf_geom_ok[src];
                const bool late = std::abs(age) > fusion_stamp_tolerance_;
                ok.assign(ly->second->boxes.size(), late ? 0 : 1);
                if (fusion_edge_leaves_class_only_)
                    for (size_t li = 0; li < ok.size() && li < ly->second->box_edge.size(); ++li)
                        if (ly->second->box_edge[li]) { ok[li] = 0; ++edge_class_only_; }
                if (!late || !fusion_late_leaves_motion_comp_ || tracks_.empty()) continue;
                auto comp = std::make_shared<SourceResult>(*ly->second);   // pending_ owns a shared copy: never mutate the original
                for (size_t li = 0; li < comp->boxes.size(); ++li) {
                    const Eigen::Vector3d lc = comp->boxes[li].center;
                    // tracks are at tracks_stamp_; predict each back to the leaf's image stamp before matching
                    const double t_img = ls->second;
                    double best_d = fusion_late_leaves_track_radius_;
                    const TrackState* bt = nullptr;
                    for (const auto& t : tracks_) {
                        const Eigen::Vector3d p = t.pos - t.vel * (tracks_stamp_ - t_img);
                        const double d = (p - lc).head<2>().norm();
                        if (d < best_d) { best_d = d; bt = &t; }
                    }
                    if (!bt) continue;   // unknown motion: class only
                    const Eigen::Vector3d sh(bt->vel.x() * age, bt->vel.y() * age, 0.0);   // horizontal motion only
                    comp->boxes[li].center += sh;
                    for (int pi : comp->box_points[li]) comp->pts[static_cast<size_t>(pi)] += sh.cast<float>();
                    ok[li] = 1;
                    ++late_compensated_;
                }
                ly->second = comp;
            }
            struct LeafRef { size_t k, li; double rank_iou; };
            std::vector<LeafRef> leaf_refs;
            for (size_t k = 0; k < camera_names_.size(); ++k) {
                const auto ly = pending_.cams.find(camera_names_[k] + "_yolo");
                if (ly == pending_.cams.end()) continue;
                const SourceResult& leaves = *ly->second;
                for (size_t li = 0; li < leaves.boxes.size(); ++li) {
                    double rank_iou = -1.0;
                    for (const auto& f : fused) rank_iou = std::max(rank_iou, obf::obbOverlap3D(leaves.boxes[li], f.box, 0.0).iou);
                    leaf_refs.push_back({k, li, rank_iou});
                }
            }
            std::stable_sort(leaf_refs.begin(), leaf_refs.end(),
                [](const LeafRef& a, const LeafRef& b) { return a.rank_iou > b.rank_iou; });

            for (const auto& ref : leaf_refs) {
                const size_t k = ref.k, li = ref.li;
                if (retro_used.count({k, li})) { ++refined; continue; }   // already applied by the retro fusion
                {
                    const auto ly = pending_.cams.find(camera_names_[k] + "_yolo");
                    const SourceResult& leaves = *ly->second;
                    const Obb& lb = leaves.boxes[li];
                    int best = -1;
                    double best_iou = -1.0, second_iou = -1.0;
                    int best_any = -1;       // DIAGNOSTIC ONLY: best candidate ignoring yolo_refine_min_iou
                    double best_any_iou = -1.0;
                    for (size_t fi = 0; fi < fused.size(); ++fi) {
                        if (fused[fi].yolo_refined) continue;  // already used by another detection
                        const double v = obf::obbOverlap3D(lb, fused[fi].box, 0.0).iou;
                        if (v > best_any_iou) { best_any_iou = v; best_any = static_cast<int>(fi); }
                        if (v < yolo_refine_min_iou_) continue;  // not a real candidate at all
                        if (v > best_iou) { second_iou = best_iou; best_iou = v; best = static_cast<int>(fi); }
                        else if (v > second_iou) { second_iou = v; }
                    }
                    // yolo_refine_assoc == "points": the fused object sharing the most of the leaf's own points (within
                    // yolo_refine_margin; leaf and object points come from the same scan). Replaces the 3D IoU / ambiguity /
                    // distance tests: a bike merged with its rack shares all of its leaf's points with the merged
                    // cluster even though their boxes' IoU is tiny; the cut below then keeps exactly those points.
                    bool by_points = false;
                    std::vector<char> leaf_member;  // per point of the chosen object: shared with the leaf
                    if (yolo_refine_points_) {
                        const double e = yolo_refine_margin_;
                        std::unordered_map<long long, std::vector<Eigen::Vector3f>> grid;
                        auto key = [e](const Eigen::Vector3f& q, int dx, int dy, int dz) {
                            const long long ix = static_cast<long long>(std::floor(q.x() / e)) + dx, iy = static_cast<long long>(std::floor(q.y() / e)) + dy,
                                            iz = static_cast<long long>(std::floor(q.z() / e)) + dz;
                            return (ix * 73856093LL) ^ (iy * 19349663LL) ^ (iz * 83492791LL);
                        };
                        for (int pi : leaves.box_points[li]) { const auto& q = leaves.pts[static_cast<size_t>(pi)]; grid[key(q, 0, 0, 0)].push_back(q); }
                        auto shared = [&](const Eigen::Vector3f& q) {
                            for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
                                const auto it = grid.find(key(q, dx, dy, dz));
                                if (it == grid.end()) continue;
                                for (const auto& l : it->second) if ((l - q).squaredNorm() <= e * e) return true;
                            }
                            return false;
                        };
                        double best_ratio = 0.0; size_t best_n = 0;
                        best = -1;
                        for (size_t fi = 0; fi < fused.size(); ++fi) {
                            if (fused[fi].yolo_refined) continue;
                            std::vector<char> m(fused[fi].pts.size(), 0);
                            size_t n = 0;
                            for (size_t q = 0; q < fused[fi].pts.size(); ++q) if (shared(fused[fi].pts[q])) { m[q] = 1; ++n; }
                            if (static_cast<int>(n) < camera_min_points_) continue;
                            const double ratio = static_cast<double>(n) / static_cast<double>(fused[fi].pts.size());
                            // the object that explains the MOST of the leaf (most shared points); the share of the object
                            // only breaks ties — ranking by it favoured small objects lying next to the leaf (a bollard
                            // beside a parked bike, entirely within the margin of a few leaf points)
                            if (n > best_n || (n == best_n && ratio > best_ratio)) {
                                best_ratio = ratio; best_n = n; best = static_cast<int>(fi); leaf_member = std::move(m);
                            }
                        }
                        if (best >= 0) { by_points = true; best_iou = obf::obbOverlap3D(lb, fused[static_cast<size_t>(best)].box, 0.0).iou; second_iou = -1.0; }
                    }
                    // Nested leaf (yolo_refine_nested): no object overlaps the leaf enough by IoU, but one CONTAINS it
                    // — a parked bike merged with its rack and neighbours into one larger cluster, whose IoU with the
                    // bike's small leaf is far below yolo_refine_min_iou. That object is cut to the leaf as below.
                    bool nested = by_points;
                    if (!by_points && best < 0 && yolo_refine_nested_) {
                        double best_vol = std::numeric_limits<double>::max();
                        const double lvol = lb.size.x() * lb.size.y() * lb.size.z();
                        for (size_t fi = 0; fi < fused.size(); ++fi) {
                            if (fused[fi].yolo_refined) continue;
                            const auto& fb = fused[fi].box;
                            const double fvol = fb.size.x() * fb.size.y() * fb.size.z();
                            const Eigen::Vector3d dl = fb.rotation.toRotationMatrix().transpose() * (lb.center - fb.center);
                            const bool inside = std::abs(dl.x()) <= 0.5 * fb.size.x() && std::abs(dl.y()) <= 0.5 * fb.size.y() &&
                                                std::abs(dl.z()) <= 0.5 * fb.size.z() + yolo_refine_margin_;
                            if (inside && fvol > lvol && obf::obbOverlap3D(lb, fb, 0.0).iov >= 0.5 && fvol < best_vol) {
                                best_vol = fvol; best = static_cast<int>(fi);
                            }
                        }
                        if (best >= 0) { nested = true; best_iou = obf::obbOverlap3D(lb, fused[static_cast<size_t>(best)].box, 0.0).iou; second_iou = -1.0; }
                    }
                    if (best < 0) {
                        if (best_any >= 0) {
                            const auto& bf = fused[static_cast<size_t>(best_any)];
                            const double d = (lb.center - bf.box.center).norm();
                            REFINE_WARN(
                                "yolo_refine: no candidate at all (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] leaf_size=[%.2f,%.2f,%.2f]) — "
                                "closest fused obj: iou=%.3f dist=%.2fm pos=[%.2f,%.2f,%.2f] size=[%.2f,%.2f,%.2f] mask=%s",
                                camera_names_[k].c_str(), li, leaves.box_class[li].c_str(),
                                lb.center.x(), lb.center.y(), lb.center.z(), lb.size.x(), lb.size.y(), lb.size.z(),
                                best_any_iou, d, bf.box.center.x(), bf.box.center.y(), bf.box.center.z(),
                                bf.box.size.x(), bf.box.size.y(), bf.box.size.z(), maskName(bf.mask).c_str());
                        } else {
                            REFINE_WARN(
                                "yolo_refine: no candidate at all (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] leaf_size=[%.2f,%.2f,%.2f]) — "
                                "ZERO unclaimed fused objects exist at all this tick (all already yolo_refined, or fused[] is empty)",
                                camera_names_[k].c_str(), li, leaves.box_class[li].c_str(), lb.center.x(), lb.center.y(), lb.center.z(),
                                lb.size.x(), lb.size.y(), lb.size.z());
                        }
                        continue;
                    }
                    // ambiguous: a near-tied runner-up means this could easily be the wrong (merely adjacent)
                    // object — skip rather than risk tagging a generic neighbor with the person's class.
                    if (second_iou >= 0.0 && (best_iou - second_iou) < yolo_refine_min_iou_margin_) {
                        REFINE_WARN(
                            "yolo_refine: skipped ambiguous match (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] best_iou=%.2f second_iou=%.2f) — "
                            "would have risked tagging the wrong nearby object", camera_names_[k].c_str(), li, leaves.box_class[li].c_str(), lb.center.x(), lb.center.y(), lb.center.z(), best_iou, second_iou);
                        continue;
                    }
                    // sanity: the leaf and its true match are built from overlapping views of the SAME object,
                    // so their centers should be near-coincident — reject a "best" that is really just adjacent.
                    const double center_dist = (lb.center - fused[static_cast<size_t>(best)].box.center).norm();
                    const double allowed = 0.5 * lb.size.norm() + yolo_refine_margin_;
                    if (!nested && center_dist > allowed) {
                        REFINE_WARN(
                            "yolo_refine: skipped distant match (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] center_dist=%.2fm > allowed=%.2fm, iou=%.2f, leaf_size=[%.2f,%.2f,%.2f], fused_size=[%.2f,%.2f,%.2f]) — "
                            "closest-IoU candidate was not actually co-located with the leaf", camera_names_[k].c_str(), li, leaves.box_class[li].c_str(), lb.center.x(), lb.center.y(), lb.center.z(), center_dist, allowed, best_iou,
                            lb.size.x(), lb.size.y(), lb.size.z(),
                            fused[static_cast<size_t>(best)].box.size.x(), fused[static_cast<size_t>(best)].box.size.y(), fused[static_cast<size_t>(best)].box.size.z());
                        continue;
                    }
                    // physical size check: a class with a minimum height (vehicles) cannot land on a lower object —
                    // a bollard in front of a van falls inside the van's YOLO box/mask but is not 1.5 m tall
                    if (const auto mh = yolo_class_min_height_.find(leaves.box_class[li]); mh != yolo_class_min_height_.end() &&
                        fused[static_cast<size_t>(best)].box.size.z() < mh->second) {
                        REFINE_WARN(
                            "yolo_refine: skipped too low for its class (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] object height %.2f m < %.2f m)",
                            camera_names_[k].c_str(), li, leaves.box_class[li].c_str(), lb.center.x(), lb.center.y(), lb.center.z(),
                            fused[static_cast<size_t>(best)].box.size.z(), mh->second);
                        continue;
                    }
                    Fused& o = fused[static_cast<size_t>(best)];
                    // Successful-match diagnostic (the failure-path warnings above only cover rejections — this
                    // is the one that actually matters for tracing a WRONG-but-accepted match, e.g. the leaf
                    // genuinely landing near a different, already-separate fused object rather than the real
                    // one — no merge required at all, see tracker_node.cpp's own "class_source" diagnostic for
                    // the downstream half of this trace).
                    // NOT throttled on purpose: a 1s per-call-site throttle was hiding events from a SECOND
                    // camera/leaf firing in the same window as a first one — rare enough (bounded by camera
                    // count x leaves/tick) that every one is worth seeing while tracing this.
                    RCLCPP_WARN(this->get_logger(),
                        "yolo_refine: ACCEPTED (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] leaf_size=[%.2f,%.2f,%.2f]) "
                        "-> fused obj BEFORE cut: pos=[%.2f,%.2f,%.2f] size=[%.2f,%.2f,%.2f] mask=%s, iou=%.2f dist=%.2fm",
                        camera_names_[k].c_str(), li, leaves.box_class[li].c_str(),
                        lb.center.x(), lb.center.y(), lb.center.z(), lb.size.x(), lb.size.y(), lb.size.z(),
                        o.box.center.x(), o.box.center.y(), o.box.center.z(), o.box.size.x(), o.box.size.y(), o.box.size.z(),
                        maskName(o.mask).c_str(), best_iou, center_dist);
                    // A LATE leaf (fusion_late_leaves_max_age: built from an image older than this scan beyond the stamp
                    // tolerance) only gives its class to the object it overlaps: its points are where the object WAS
                    // (a car at 10 m/s moves 2.5 m in 250 ms), so cutting this scan's object to them would carve it at
                    // the old position. The geometric cut needs leaf and object from the same instant.
                    {
                        const auto& gok = leaf_geom_ok[camera_names_[k] + "_yolo"];
                        if (li < gok.size() && !gok[li]) {
                            o.yolo_refined = true;
                            o.yolo_class = leaves.box_class[li];
                            o.yolo_track_id = leaves.box_track_id[li];
                            ++refined;
                            ++late_class_only_;
                            continue;
                        }
                    }
                    const Eigen::Matrix3d Rl = lb.rotation.toRotationMatrix().transpose();
                    auto inLeaf = [&](const Eigen::Vector3f& q) {
                        const Eigen::Vector3d d = Rl * (q.cast<double>() - lb.center);
                        return std::abs(d.x()) <= lb.size.x() * 0.5 + yolo_refine_margin_ && std::abs(d.y()) <= lb.size.y() * 0.5 + yolo_refine_margin_ &&
                               (yolo_refine_footprint_cut_ || std::abs(d.z()) <= lb.size.z() * 0.5 + yolo_refine_margin_);
                    };
                    // Fragments of the same object inside this leaf join it before the cut (see yolo_refine_merge_fragments).
                    // Merged into a candidate copy first: if the cut below rejects it, the fragments stay as they were.
                    std::vector<size_t> absorb;
                    std::vector<Eigen::Vector3f> merged_pts;
                    if (yolo_refine_merge_fragments_ && !by_points) {
                        for (size_t fj = 0; fj < fused.size(); ++fj) {
                            if (fj == static_cast<size_t>(best) || fused[fj].yolo_refined || fused[fj].absorbed || fused[fj].pts.empty()) continue;
                            if ((lb.center - fused[fj].box.center).norm() > 0.5 * (lb.size.norm() + fused[fj].box.size.norm()) + yolo_refine_margin_) continue;
                            size_t n = 0;
                            for (const auto& q : fused[fj].pts) if (inLeaf(q)) ++n;
                            if (static_cast<int>(n) >= camera_min_points_ && n >= yolo_refine_merge_min_inside_ * fused[fj].pts.size())
                                absorb.push_back(fj);
                        }
                        if (!absorb.empty()) {
                            merged_pts = o.pts;
                            for (size_t fj : absorb) merged_pts.insert(merged_pts.end(), fused[fj].pts.begin(), fused[fj].pts.end());
                        }
                    }
                    const std::vector<Eigen::Vector3f>& opts = absorb.empty() ? o.pts : merged_pts;
                    std::vector<Eigen::Vector3f> inside, rest;
                    // yolo_refine_cut_gated: cut only with evidence of a merge (see the parameter's comment)
                    bool do_cut = true;
                    if (yolo_refine_cut_gated_ && !by_points && !nested) {
                        size_t out_h = 0;
                        for (const auto& q : opts) {
                            const Eigen::Vector3d d = Rl * (q.cast<double>() - lb.center);
                            if (std::abs(d.x()) > lb.size.x() * 0.5 + yolo_refine_margin_ || std::abs(d.y()) > lb.size.y() * 0.5 + yolo_refine_margin_) ++out_h;
                        }
                        const auto ml = yolo_refine_cut_gate_max_len_.find(leaves.box_class[li]);
                        const bool side = static_cast<int>(out_h) >= camera_min_points_ &&
                                          static_cast<double>(out_h) >= yolo_refine_cut_gate_min_out_ * static_cast<double>(opts.size()) &&
                                          (ml == yolo_refine_cut_gate_max_len_.end() || std::max(o.box.size.x(), o.box.size.y()) > ml->second);
                        const bool tall = o.box.size.z() > lb.size.z() + yolo_refine_cut_gate_height_margin_;
                        bool multi = false;
                        const Eigen::Matrix3d Ro = o.box.rotation.toRotationMatrix().transpose();
                        for (size_t lj = 0; lj < leaves.boxes.size() && !multi; ++lj) {
                            if (lj == li) continue;
                            const Eigen::Vector3d d = Ro * (leaves.boxes[lj].center - o.box.center);
                            multi = std::abs(d.x()) <= o.box.size.x() * 0.5 && std::abs(d.y()) <= o.box.size.y() * 0.5;
                        }
                        do_cut = side || tall || multi;
                        if (side) ++cut_gate_side_;
                        if (tall) ++cut_gate_tall_;
                        if (multi) ++cut_gate_multi_;
                        if (!do_cut) ++cut_gate_kept_;
                    }
                    if (!do_cut) inside = opts;   // labelled and joined with its fragments, no point removed
                    else if (by_points) {
                        for (size_t q = 0; q < o.pts.size(); ++q) (leaf_member[q] ? inside : rest).push_back(o.pts[q]);
                    } else for (const auto& q : opts) (inLeaf(q) ? inside : rest).push_back(q);
                    // Absolute floor (camera_min_points_) AND relative retention floor (see
                    // yolo_refine_min_retention_'s own comment) — a cut that keeps few points outright, or
                    // keeps plenty in absolute terms but only a thin sliver of what the fused object actually
                    // was pre-cut, is rejected the same way: skip this tick, never publish a marginal match.
                    const double retention = opts.empty() ? 0.0 :
                        static_cast<double>(inside.size()) / static_cast<double>(opts.size());
                    // (a nested cut keeps by construction a small part of the larger object: only the absolute floor)
                    if (static_cast<int>(inside.size()) < camera_min_points_ || (!nested && retention < yolo_refine_min_retention_)) {
                        REFINE_WARN(
                            "yolo_refine: skipped low-retention cut (%s leaf %zu class=%s, leaf_pos=[%.2f,%.2f,%.2f] inside=%zu rest=%zu "
                            "of %zu pre-cut, retention=%.0f%% < %.0f%%)", camera_names_[k].c_str(), li,
                            leaves.box_class[li].c_str(), lb.center.x(), lb.center.y(), lb.center.z(), inside.size(), rest.size(), opts.size(),
                            retention * 100.0, yolo_refine_min_retention_ * 100.0);
                        continue;
                    }
                    std::vector<int> iidx(inside.size());
                    std::iota(iidx.begin(), iidx.end(), 0);
                    Eigen::Vector3d ic = Eigen::Vector3d::Zero();
                    for (const auto& q : inside) ic += q.cast<double>();
                    ic /= static_cast<double>(inside.size());
                    Obb pbox = obf::computeObb(inside, iidx, yaw_only_, yaw_only_ ? localUp(floor_planes_, ic) : Eigen::Vector3d::UnitZ());
                    if (!boxOk(pbox, inside)) continue;
                    // the size check above on the object that is actually kept (a nested cut keeps only a part)
                    if (const auto mh = yolo_class_min_height_.find(leaves.box_class[li]); mh != yolo_class_min_height_.end() &&
                        pbox.size.z() < mh->second)
                        continue;
                    if (yolo_refine_class_only_) {   // ablation: the leaf labels the object but does not cut it (no absorb)
                        o.yolo_refined = true;
                        o.yolo_class = leaves.box_class[li];
                        o.yolo_track_id = leaves.box_track_id[li];
                        ++refined;
                        continue;
                    }
                    unsigned omask = o.mask;
                    for (size_t fj : absorb) omask |= fused[fj].mask;
                    // Re-clustered with the LiDAR's own radii/min-points — correct for any object that went
                    // through mergeGroups (Phase 1 mutual-match, split-residual, or Phase 2 nested-absorb, all
                    // three call the SAME lambda): its points are already range-banded voxel-centroided to
                    // LiDAR density at merge time (see mergeGroups's own comment and the file header), so
                    // lidar_eps_ matches what's actually in `rest` regardless of which sources contributed.
                    // The one case that's NOT true: omask has exactly one bit set and it ISN'T LiDAR's (bit 0)
                    // — a camera-only object that was never merged with anything "passes through untouched"
                    // (same file-header comment) at the depth camera's own, denser native resolution, so
                    // lidar_eps_/lidar_min_points_ would be too tight for it (and camera_eps_/camera_min_points_
                    // already exist for exactly this purpose, used elsewhere for camera-only clustering).
                    const bool cameraOnlySingleSource = omask != 0 && (omask & (omask - 1)) == 0 && (omask & 1u) == 0;
                    const EpsRange& rest_eps = cameraOnlySingleSource ? camera_eps_ : lidar_eps_;
                    const int rest_min_points = cameraOnlySingleSource ? camera_min_points_ : lidar_min_points_;
                    std::vector<Fused> remainder;
                    std::vector<Eigen::Vector3f> rejoin;   // yolo_refine_rejoin_stacked: leftover pieces over the kept footprint
                    if (yolo_keep_rest_ && static_cast<int>(rest.size()) >= rest_min_points) {
                        std::vector<float> re(rest.size()), rez(rest.size());
                        for (size_t q = 0; q < rest.size(); ++q) {
                            const double r = (rest[q].cast<double>() - origin_).norm();
                            re[q] = rest_eps.at(r);
                            rez[q] = rest_eps.atZ(r);
                        }
                        for (const auto& comp : obf::dbscanGrid(rest, re, rez, rest_min_points)) {
                            std::vector<Eigen::Vector3f> cp;
                            for (int q : comp) cp.push_back(rest[static_cast<size_t>(q)]);
                            std::vector<int> cidx(cp.size());
                            std::iota(cidx.begin(), cidx.end(), 0);
                            Eigen::Vector3d cc = Eigen::Vector3d::Zero();
                            for (const auto& q : cp) cc += q.cast<double>();
                            cc /= static_cast<double>(cp.size());
                            if (yolo_refine_rejoin_stacked_) {   // stacked over the kept object's footprint: part of it
                                const Eigen::Matrix3d Rp = pbox.rotation.toRotationMatrix().transpose();
                                const Eigen::Vector3d dl = Rp * (cc - pbox.center);
                                if (std::abs(dl.x()) <= pbox.size.x() * 0.5 + yolo_refine_rejoin_margin_ &&
                                    std::abs(dl.y()) <= pbox.size.y() * 0.5 + yolo_refine_rejoin_margin_) {
                                    rejoin.insert(rejoin.end(), cp.begin(), cp.end());
                                    ++rejoined_stacked_;
                                    continue;
                                }
                            }
                            Obb cb = obf::computeObb(cp, cidx, yaw_only_, yaw_only_ ? localUp(floor_planes_, cc) : Eigen::Vector3d::UnitZ());
                            if (boxOk(cb, cp)) remainder.push_back({cb, std::move(cp), omask, false, ""});
                        }
                    }
                    if (!rejoin.empty()) {   // the kept object grows by the stacked pieces (box recomputed; kept as is if no longer plausible)
                        std::vector<Eigen::Vector3f> grown = inside;
                        grown.insert(grown.end(), rejoin.begin(), rejoin.end());
                        std::vector<int> gidx(grown.size());
                        std::iota(gidx.begin(), gidx.end(), 0);
                        Eigen::Vector3d gc = Eigen::Vector3d::Zero();
                        for (const auto& q : grown) gc += q.cast<double>();
                        gc /= static_cast<double>(grown.size());
                        Obb gb = obf::computeObb(grown, gidx, yaw_only_, yaw_only_ ? localUp(floor_planes_, gc) : Eigen::Vector3d::UnitZ());
                        if (boxOk(gb, grown)) { pbox = gb; inside = std::move(grown); }
                    }
                    for (size_t fj : absorb) {   // the cut was accepted: the fragments are now part of this object
                        o.mask |= fused[fj].mask;
                        fused[fj].absorbed = true;
                        fused[fj].yolo_refined = true;
                        fused[fj].pts.clear();
                        ++fragments_merged_;
                    }
                    o.box = pbox;
                    o.pts = std::move(inside);
                    o.yolo_refined = true;
                    o.yolo_class = leaves.box_class[li];
                    o.yolo_track_id = leaves.box_track_id[li];
                    for (auto& rr : remainder) fused.push_back(std::move(rr));
                    ++refined;
                }
            }
        }

        fused.erase(std::remove_if(fused.begin(), fused.end(), [](const Fused& f) { return f.absorbed; }), fused.end());
        if (fragment_merge_gap_ratio_ > 0.0) mergeAtObjectScale(fused);
        if (pair_split_min_length_ > 0.0 && yaw_only_) splitPairs(fused, pending_.stamp);

        // ---- publish ----
        vision_msgs::msg::Detection3DArray arr;
        arr.header = pending_.header;
        arr.header.frame_id = global_frame_;
        std::map<std::string, std::vector<Obb>> by_name;
        const std::vector<int> occ_edges = occlusion_edge_check_ ? occludedEdges(fused) : std::vector<int>(fused.size(), 0);
        for (size_t i = 0; i < fused.size(); ++i) {
            const Obb& b = fused[i].box;
            vision_msgs::msg::Detection3D d;
            d.header = arr.header;
            d.id = "fused_" + std::to_string(i);
            d.bbox.center.position.x = b.center.x(); d.bbox.center.position.y = b.center.y(); d.bbox.center.position.z = b.center.z();
            d.bbox.center.orientation.w = b.rotation.w(); d.bbox.center.orientation.x = b.rotation.x();
            d.bbox.center.orientation.y = b.rotation.y(); d.bbox.center.orientation.z = b.rotation.z();
            d.bbox.size.x = b.size.x(); d.bbox.size.y = b.size.y(); d.bbox.size.z = b.size.z();
            vision_msgs::msg::ObjectHypothesisWithPose h;
            h.hypothesis.class_id = maskName(fused[i].mask);  // which sources contributed, e.g. "L+B"
            h.hypothesis.score = static_cast<double>(fused[i].pts.size());
            h.pose.pose.position.x = static_cast<double>(occ_edges[i]);   // occluded side edges (occlusion_edge_check)
            d.results.push_back(h);
            if (fused[i].yolo_refined && !fused[i].yolo_class.empty()) {
                vision_msgs::msg::ObjectHypothesisWithPose y;
                y.hypothesis.class_id = fused[i].yolo_class;  // this tick's YOLO class for this object (see tracker_node for the per-track vote across ticks)
                // Repurposed from a constant 1.0 (unread anywhere) to the refining leaf's own YOLO 2D track id —
                // see tracker_node.cpp's detectionYoloTrackId()/decaySemanticEvidence() for the consumer.
                y.hypothesis.score = static_cast<double>(fused[i].yolo_track_id);
                d.results.push_back(y);
            }
            arr.detections.push_back(d);
            by_name[maskName(fused[i].mask)].push_back(b);
        }
        // the per-point cloud goes out BEFORE the boxes: tracker_node processes a tick when the boxes arrive and reads
        // the latest cloud by det_idx, so a cloud published after them paired every box with the previous tick's points
        if (fused_cloud_pub_->get_subscription_count() > 0) {
            sensor_msgs::msg::PointCloud2 cloud;
            cloud.header = arr.header;
            sensor_msgs::PointCloud2Modifier mod(cloud);
            // det_idx: which fused[i]/detections[i] (SAME index, no filtering between the two loops above) each
            // point belongs to — tracker_node's own point-cloud motion voting (PATH 3b) reads this to recover,
            // per tick, which points are this detection's own, the same "stash an index as a float field"
            // convention preprocessing_node's own class_idx/track_id fields already use.
            mod.setPointCloud2Fields(7, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                                     "z", 1, sensor_msgs::msg::PointField::FLOAT32, "r", 1, sensor_msgs::msg::PointField::UINT8,
                                     "g", 1, sensor_msgs::msg::PointField::UINT8, "b", 1, sensor_msgs::msg::PointField::UINT8,
                                     "det_idx", 1, sensor_msgs::msg::PointField::FLOAT32);
            size_t n = 0;
            for (const auto& f : fused) n += f.pts.size();
            mod.resize(n);
            sensor_msgs::PointCloud2Iterator<float> ox(cloud, "x"), oy(cloud, "y"), oz(cloud, "z"), oidx(cloud, "det_idx");
            sensor_msgs::PointCloud2Iterator<uint8_t> r(cloud, "r"), g(cloud, "g"), b(cloud, "b");
            for (size_t i = 0; i < fused.size(); ++i) {
                const uint8_t cr = static_cast<uint8_t>((i * 97) % 200 + 55), cg = static_cast<uint8_t>((i * 57) % 200 + 55),
                              cb = static_cast<uint8_t>((i * 137) % 200 + 55);
                const float fi = static_cast<float>(i);
                for (const auto& q : fused[i].pts) {
                    *ox = q.x(); *oy = q.y(); *oz = q.z(); *r = cr; *g = cg; *b = cb; *oidx = fi;
                    ++ox; ++oy; ++oz; ++r; ++g; ++b; ++oidx;
                }
            }
            fused_cloud_pub_->publish(cloud);
        }
        if (fused_thin_pub_->get_subscription_count() > 0) publishThin(arr.header, fused);   // before the boxes, as above
        if (fused_by_box_pub_->get_subscription_count() > 0) publishByBox(arr.header, fused);
        fused_pub_->publish(arr);

        // All fused boxes share ONE colour (fused_color); which sources built each is in the detection's class_id.
        visualization_msgs::msg::MarkerArray markers;
        if (fused.empty()) {
            visualization_msgs::msg::Marker del;
            del.header = arr.header;
            del.ns = "fused";
            del.id = 0;
            del.action = visualization_msgs::msg::Marker::DELETE;
            markers.markers.push_back(del);
        } else {
            std::vector<Obb> boxes;
            for (const auto& f : fused) boxes.push_back(f.box);
            visualization_msgs::msg::MarkerArray tmp;
            appendMarkers(tmp, "fused", 0, boxes, arr.header);
            for (auto& m : tmp.markers) {
                m.scale.x = 0.05;
                m.color.r = fused_color_[0]; m.color.g = fused_color_[1]; m.color.b = fused_color_[2];
                markers.markers.push_back(m);
            }
        }
        fused_markers_pub_->publish(markers);


        fusion_stats_.refined += refined;
        fusion_stats_.nested += nested_absorbed;
        fusion_stats_.nested_left += nested_left;
        for (const auto& it : items) if (it.src == 0) ++fusion_stats_.lidar_in;
        for (const auto& fo : fused) if (fo.mask & 1u) ++fusion_stats_.lidar_out;
        fusion_stats_.nested_split += nested_split;
        (void)nested_links;
        fusion_stats_.ticks++;
        fusion_stats_.sources += items.size();
        fusion_stats_.fused += fused.size();
        fusion_stats_.merged += merged_groups;
        fusion_stats_.merges += merges_done;
        fusion_stats_.residuals += split_residuals;
        fusion_stats_.no_evidence += no_evidence;
        fusion_stats_.merge_failed += merge_failed;
        fusion_stats_.pts_before += pts_before;
        fusion_stats_.pts_after += pts_after;
        fusion_stats_.cams += pending_.cams.size();
        fusion_stats_.latency_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - pending_.arrived).count();
    }

    void appendFusedMarkers(visualization_msgs::msg::MarkerArray& out, const std::string& name, int color_idx,
                            const std::vector<Obb>& boxes, const std_msgs::msg::Header& header) const {
        // LiDAR green, camera 1 cyan, camera 2 orange, boxes merged from several sources yellow
        static const float palette[4][3] = {{0.f, 1.f, 0.f}, {0.f, 0.8f, 1.f}, {1.f, 0.6f, 0.f}, {1.f, 1.f, 0.f}};
        const float* c = palette[std::min(color_idx, 3)];
        // reuse the per-source marker builder with a dedicated namespace and a thicker line
        visualization_msgs::msg::MarkerArray tmp;
        appendMarkers(tmp, name, 0, boxes, header);
        for (auto& m : tmp.markers) {
            m.scale.x = 0.05;
            m.color.r = c[0]; m.color.g = c[1]; m.color.b = c[2];
            out.markers.push_back(m);
        }
    }

    void record(const std::string& source, const SourceResult& r) {
        if (!r.valid) return;
        Stats& s = stats_[source];
        s.ms += r.ms; s.points += r.num_points; s.clusters += r.num_clusters; s.boxes += r.boxes.size(); s.large += r.large_boxes; s.flat += r.flat_boxes; s.splits += r.splits; ++s.n;
    }

    void logStats() {
        if ((now() - last_log_).seconds() < stats_period_) return;
        last_log_ = now();
        std::string line = "dbscan | floor planes=" + std::to_string(floor_planes_.size());
        for (const auto& pl : floor_planes_)
            line += " (tilt " + fmt(std::acos(std::min(1.0, pl.normal.z())) * 180.0 / M_PI) + "deg)";
        line += " |";
        for (auto& [name, s] : stats_) {
            if (s.n == 0) continue;
            line += " " + name + ": pts=" + fmt(s.points / s.n) + " clusters=" + fmt(s.clusters / s.n) +
                    " boxes=" + fmt(s.boxes / s.n) + " (>1.5m: " + fmt(s.large / s.n) + ", flat: " + fmt(s.flat / s.n) + ", tall/low splits: " + fmt(s.splits / s.n) + ") " + fmt(s.ms / s.n) + "ms |";
        }
        if (fusion_enabled_ && fusion_stats_.ticks > 0) {
            const auto& f = fusion_stats_;
            line += " FUSION: " + fmt(1.0 * f.sources / f.ticks) + " boxes -> " + fmt(1.0 * f.fused / f.ticks) + " objects (" +
                    fmt(1.0 * f.merged / f.ticks) + " merged, " + fmt(1.0 * f.nested / f.ticks) + " nested parents absorbed a child, " + fmt(1.0 * f.nested_split / f.ticks) + " over-merged parents split into leaves (" + fmt(1.0 * f.residuals / f.ticks) + " leaves refit with the parent's points); YOLO-refined objects: " + fmt(1.0 * f.refined / f.ticks) + "; nested-but-not-merged: " + fmt(1.0 * f.no_evidence / f.ticks) + " without evidence, " + fmt(1.0 * f.merge_failed / f.ticks) + " merge rejected by the size filter; " + fmt(1.0 * f.nested_left / f.ticks) + " nested pairs left in the output), merged pts " + fmt(f.merges ? 1.0 * f.pts_before / f.merges : 0.0) +
                    " -> " + fmt(f.merges ? 1.0 * f.pts_after / f.merges : 0.0) + " | LiDAR boxes in " + fmt(1.0 * f.lidar_in / f.ticks) + ", objects containing LiDAR out " + fmt(1.0 * f.lidar_out / f.ticks) + " per group, cameras/tick " +
                    fmt(1.0 * f.cams / f.ticks) + ", wait " + fmt(f.latency_ms / f.ticks) + "ms |";
        }
        fusion_stats_ = FusionStats();
        RCLCPP_INFO(get_logger(), "%s", line.c_str());
        stats_.clear();
    }

    static std::string fmt(double v) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f", v);
        return buf;
    }

    std::string global_frame_, lidar_topic_, camera_topic_template_;
    std::vector<std::string> camera_names_;
    EpsRange lidar_eps_, camera_eps_;
    std::string odom_topic_;
    Eigen::Vector3d origin_{Eigen::Vector3d::Zero()};
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    int lidar_min_points_{8}, camera_min_points_{8};
    bool yaw_only_{false};
    Eigen::Vector3d max_extent_{3.0, 3.0, 2.5};
    double max_volume_{12.0}, min_volume_{1e-3}, stats_period_{5.0};

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr wall_markers_sub_;
    std::vector<FloorPlane> floor_planes_;
    bool state_at_stamp_{false};
    double static_min_age_{-1.0};
    sins::StampHistory<Eigen::Vector3d> origin_hist_{128};
    std::map<int, sins::StampHistory<FloorPlane>> floor_hist_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_markers_;
    rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr lidar_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_cloud_pub_;
    std::map<std::string, Camera> cameras_;

    // fusion state
    double marker_lifetime_sec_{0.0};
    SplitParams split_;
    bool yolo_refine_enabled_{true}, yolo_keep_rest_{true}, yolo_refine_class_only_{false};
    std::map<std::string, double> yolo_class_min_height_;  // see yolo_class_min_height_classes
    bool yolo_refine_nested_{false};  // see the nested-leaf case in the refinement loop
    bool yolo_refine_points_{false};  // yolo_refine_assoc == "points"
    double yolo_refine_min_iou_{0.12}, yolo_refine_margin_{0.10}, yolo_refine_min_iou_margin_{0.05};
    double yolo_refine_min_retention_{0.35};
    bool yolo_refine_log_all_{false};
    bool leaves_enabled_{true};
    std::string leaves_topic_template_;
    std::vector<std::string> class_names_;
    std::array<float, 3> fused_color_{1.f, 1.f, 0.f};
    bool fusion_enabled_{true};
    bool fusion_footprint_metric_{true};
    double fusion_z_overlap_{0.3}, fusion_nest_thresh_{0.8}, fusion_nest_z_{0.6};
    bool fusion_nested_leaves_{true};
    double fusion_iou_thresh_{0.6}, fusion_iou_same_{0.4}, fusion_iov_cross_{0.7}, fusion_iov_same_{0.5}, fusion_child_overlap_{0.1}, fusion_margin_{0.0}, fusion_stamp_tolerance_{0.08},
        fusion_timeout_sec_{0.12}, fusion_nest_attach_dist_{0.4}, fusion_voxel_near_{0.05}, fusion_voxel_far_{0.03}, fusion_voxel_split_{6.0};
    Pending pending_;
    std::map<std::string, std::pair<double, std::shared_ptr<SourceResult>>> last_cam_;
    rclcpp::TimerBase::SharedPtr fusion_timer_;
    rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr fused_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr fused_markers_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fused_cloud_pub_, fused_thin_pub_, fused_by_box_pub_;
    std::set<std::string> fused_last_names_;
    struct FusionStats {
        size_t ticks = 0, sources = 0, fused = 0, merged = 0, pts_before = 0, pts_after = 0, cams = 0, nested = 0, nested_split = 0, nested_left = 0, merges = 0, refined = 0, residuals = 0, no_evidence = 0, merge_failed = 0, lidar_in = 0, lidar_out = 0;
        double latency_ms = 0.0;
    } fusion_stats_;

    rclcpp::Time last_log_;
    std::map<std::string, Stats> stats_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DbscanDetectorNode>());
    rclcpp::shutdown();
    return 0;
}
