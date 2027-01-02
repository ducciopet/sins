/*
    FILE: tracker_node.cpp
    ---------------------------------
    Tracks dbscan_detector_node's fused objects (.../fused/detections3d) across scans — a reimplementation of
    jo_detector's own dynamicDetector tracking core (kalmanFilterMatrixAccV2 / boxAssociation /
    computeAssociationScore / assignMatchesGlobally), carried over as closely as that core generalizes to v2's
    already-fused, oriented boxes:

      - KALMAN FILTER: same constant-ACCELERATION model and position-only observation as v1's
        kalmanFilterMatrixAccV2 (state per axis = position, velocity, acceleration; only position is observed,
        velocity/acceleration are estimated internally) — EXTENDED to z (v1 only ever tracked x,y), per explicit
        request: state = [x,y,z, vx,vy,vz, ax,ay,az], 9-dim, observation = [x,y,z]. dt is the REAL elapsed time
        between two fused messages' own stamps (v1 used a fixed nominal time_step instead — this is the one
        deliberate improvement over v1, not a v1 quirk worth copying). Q/R are constant, not dt-scaled, matching
        kalmanFilterMatrixAccV2 literally.

      - ASSOCIATION: the same multi-term weighted score v1's computeAssociationScore builds — distance to the
        KALMAN-PREDICTED position, distance to the track's PREVIOUS raw observation, 2D IoU against each of those
        two references, and a relative-size-difference term — each with its own weight, gated by a hard reject on
        max match distance/speed/size (track_max_match_dist/speed/size_diff, same names/values as v1's
        max_match_range/max_match_speed/max_relative_size_diff_match). IoU2D uses each OBB's AXIS-ALIGNED
        world-frame footprint (the bounding rectangle of its rotated corners) — the natural generalization of
        v1's own x_width/y_width formula, which was already axis-aligned since v1's boxes carried no orientation.
        Global assignment is a max-weight bipartite matching (Hungarian, hungarianMinCost) over the scored
        candidates; v1's own augmenting-path matching (Kuhn's algorithm, best-score-first) stays available as
        track_assignment_method: greedy_kuhn — not just a greedy nearest-neighbour pick either way.

      - LIFECYCLE: hits accumulate on every match (never reset by a miss, matching v1's own hitStreak_ handling);
        a track is CONFIRMED once hits >= track_min_hits AND (found during the broader v1 review that produced
        the next two bullets, a deliberate BEHAVIOR CHANGE from this file's own earlier bare-hit-count gate —
        v1: shouldConfirmTrack) it is EITHER classified (this tick, ever, or via the LiDAR-only pixel fallback —
        confirms immediately, no motion needed, same as before) OR shows actual observed motion above
        track_stationary_speed_thresh (a non-classified track that's simply been reliably re-detected while
        dead still does not confirm) — and STAYS confirmed until deleted once reached (v1's own "no active
        de-confirmation" comment) — dropped after track_max_missed consecutive missed ticks (track_max_missed_classified,
        longer, for a track carrying a whitelisted class — v1: maxMissedFramesYolo_ vs maxMissedFrames_, see the
        constructor's own comment). A track propagated only by KALMAN PREDICTION this tick (no match) is never
        published, matching v1's own "internal propagation, never in output" — true whether it's coasting on the
        plain or the classified bar. Size is the LATEST matched detection's own size, not smoothed or max-held
        (v1 does the same: currDetectedBBox.x_width/y_width/z_width copied straight through each match).

      - DUPLICATE-TRACK SUPPRESSION (v1's isCloseToExistingTrack/isDetectionDuplicateOfPrediction, found during
        the broader v1 review): before spawning a brand-new track for an UNMATCHED detection, check it isn't
        actually a second, fragmented candidate for an object that already has a track — the main association
        is a GLOBAL one-to-one assignment, so when two detections this tick are both plausible for the same
        real object, only one wins it, and without this check the leftover would spawn a spurious duplicate.

      - TWO SPEED BARS, not one: v1 itself never compares a single speed against a single threshold — dynaVelThresh_
        (0.35, the DYNAMIC label) and stationarySpeedThresh_ (0.10, "is this moving AT ALL") are two separate v1
        params. An earlier version of this file collapsed them into one (0.2) and, combined with process noise
        picked without checking v1's own real defaults, let a lot of ordinary per-tick OBB-refit jitter cross
        straight into "dynamic" — see track_dynamic_speed_thresh_/stationary_speed_thresh_ and the Kalman noise
        constructor comment below for the actual fix. A track between the two bars still publishes ("static"),
        it just isn't labelled dynamic and isn't aged toward death either (see next point).

      - DYNAMIC LABEL DEBOUNCE + CLASSIFICATION ROBUSTNESS (v1's classificationCB, PATHs 1-3, ALL FOUR pieces
        ported per explicit request — see onFused()'s matched-branch comment and publish()'s own): speed must
        stay >= track_dynamic_speed_thresh for track_dynamic_confirm_ticks CONSECUTIVE ticks (dynamic_ticks)
        before the label flips — v1's PATH 3c anti-flicker consistency check. The motion-evidence test feeding
        dynamic_ticks itself mirrors v1's own PATH 1/3 split: a CLASSIFIED track (this tick or ever) needs only
        the plain speed check (PATH 1 — YOLO-certified tracks classify on KF speed alone); an UNCLASSIFIED track
        additionally needs corroboration from EITHER of:
          - KF-VELOCITY CONFIDENCE (v1 PATH 3a, dynaKfVelStdRatio_): a track's recent speed samples having a
            mean above the bar AND a small std relative to that mean — a genuinely moving object's single noisy
            dip doesn't reset the streak.
          - POINT-CLOUD MOTION VOTING (v1 PATH 3b, pointCloudVoteRatio()): per-point nearest-neighbor voting
            between this track's own points now and from the last matched tick, corroborating the KF estimate
            with the raw geometry directly. Needed plumbing dbscan_detector_node's fused/clusters cloud through
            to this node (a det_idx field identifying which points belong to which detection — see that node's
            own comment on it) and subscribing to it here — the one piece of this whole port that IS a real
            architecture change, not just a classification tweak, done because it was explicitly asked for.
        STICKY DYNAMIC / HISTORICAL CONTINUITY (v1 PATH 2, forceDynaFrames_/forceDynaCheckRange_) is the
        equivalent of PATH 2's bypass: once enough of a track's recent history was dynamic, the label
        re-confirms on continued motion evidence without re-running the full fresh debounce after one bad tick.
        SIZE-SANITY GATE (v1's constrainSize_/targetObjectSize_, defaulted OFF in v1, ON here — this session's
        whole arc has been about false "dynamic" positives): an implausibly-sized moving blob never gets the
        DYNAMIC label. Scoped to UNCLASSIFIED tracks only (a v2 addition beyond v1's own design, enabled by
        having semantic classification v1 never did): a track YOLO has already identified doesn't need a
        generic size heuristic and shouldn't be second-guessed by one.

      - DISOCCLUSION-ARTIFACT SUPPRESSION (isDisocclusionArtifact() — NOT from v1, the user's own design from a
        separate discussion, applying ERASOR/DUFOMap's free/occupied/unknown distinction as one targeted
        geometric check instead of a full occupancy grid): when a track moves away from a spot, whatever was
        BEHIND it along the LiDAR's own line of sight becomes newly visible and can read as an apparent jump/
        velocity for something that is actually static — the classic "person walks past a wall, the wall patch
        behind them reappears and looks like it moved" artifact. A candidate is flagged when it lies close to
        the same LiDAR ray through some OTHER track's own recent position AND is noticeably farther from the
        LiDAR than that position was. When flagged, this tick simply does not count toward dynamic_ticks (the
        match/track itself is unaffected — the object is almost certainly real and static, just newly visible).
        Exempted (on top of classified_now) whenever the track's own dynamic_hist shows it was moving before
        this tick — a crowded-scene refinement: the SAME geometric signature (same ray, farther range, occluder
        moving) is produced when a real dynamic/potentially-dynamic object D/PD is revealed again after a
        different dynamic object D walked in front of it, not just by a revealed static wall, and classified_now
        alone doesn't catch a D/PD track whose class was cleared by the FOV-based decay trigger during a long
        enough occlusion.

      - OCCLUSION-AWARE MISSED-TICKS BUDGET (isOcclusionExplained() — the mirror check, not from v1 either): a
        track that misses this tick because some OTHER, currently-matched track is physically standing between
        it and the LiDAR along roughly the same ray (same crowded D-in-front-of-D/PD scenario as above, from the
        occluded side instead of the revealed side) does not burn its missed_in_a_row budget for that tick —
        without this, an occlusion that happens to outlast max_missed_classified_ kills the occluded track
        outright and forces a brand-new id once the occluder moves on, even though the miss had a known, benign
        physical cause the tracker could see for itself. Scoped to tracks "worth protecting" (classified now, or
        with any dynamic_hist entry) so a run-of-the-mill static/noise track sitting near another track's ray
        still ages out normally.

      - STATIC TRACKS MUST DIE: this detector's whole purpose is finding dynamic/potentially-dynamic objects, so
        a track that settles for good must stop being published and eventually be deleted, not linger forever.
        The trigger condition is v1's own ("suppress stationary non-YOLO tracks", kalmanFilterAndUpdateHist):
        a CONFIRMED, matched-this-tick track is only published if its horizontal speed exceeds
        track_stationary_speed_thresh (the LOWER bar) OR it has semantic evidence of a potentially-dynamic class
        (best_class non-empty — this v2's equivalent of v1's is_yolo_candidate exemption), unless
        track_publish_stationary overrides the whole rule (v1's trackSteadyObjects_). What v1 itself does NOT do:
        v1 keeps a suppressed track's Kalman state alive forever, unbounded. Here, consecutive suppressed ticks
        are counted (stationary_ticks, reset the instant it moves or gets a class vote) and the track is fully
        deleted past track_stationary_max_ticks — the one deliberate addition beyond v1 in this file, made
        explicitly because never freeing a settled object's track/id contradicts the point of a DYNAMIC-object
        detector.

      - HORIZONTAL-ONLY SPEED: both bars above and the reported speed use sqrt(vx^2+vy^2) only — see
        planarSpeed()'s own comment on why vz is excluded (sensor shadow-cone noise, not real vertical motion).
        vz is still estimated and still published raw in results[0]'s pose field, just never used for
        classification.

      - ID-SWAP GUARD (brought back from v1's match_yolo_class_consistency_weight/yolo_track_assoc_bonus, which
        an earlier version of this file dropped along with the rest of v1's FOV-specific machinery — this one
        piece generalizes fine and the user asked for it explicitly): in the association loop, a candidate
        pairing a detection classified as X against a track already carrying a DIFFERENT class Y is a HARD
        reject, not a soft penalty — see the association loop's own comment. A person track can not be stolen by
        a nearby differently-classified object (or a generic unclassified one, when a differently-classified
        detection is actually the better match) while both are visible to a camera; agreement instead adds
        track_class_match_bonus so the correct pairing wins the global assignment over an unclassified competitor
        at similar distance.

      - SEMANTIC DECAY (v1's own two-part mechanism, dynamicDetector.cpp's "YOLO decay (FOV-based)" / "YOLO decay
        (base size mismatch)", brought back closely per explicit request — see decaySemanticEvidence()): the ID-
        swap guard above only stops a BAD match from happening; this stops a track that already HAS a class from
        going stale and keeping it forever once v1-style voting alone no longer agrees it should. Three
        triggers (v1 has the first two; the third has no v1 equivalent at all and has been removed and
        re-added once already — see decaySemanticEvidence()'s own comment for the full back-and-forth):
          1. INSIDE any camera's FOV (own per-camera pinhole projection, replicated from v1's isInCameraFOV, OR'd
             across front_camera/back_camera since v1 only ever had one camera): if a classified track goes
             track_max_non_yolo_in_fov_frames consecutive MATCHED ticks with NO fresh YOLO evidence while
             plainly visible to a camera, its class is cleared (not just unpublished — the vote history resets
             too, so a later re-classification starts clean). This is exactly what the user asked for: a track
             cannot keep being "semantic" on old evidence alone while in FOV and YOLO is silently not confirming
             it tick after tick.
          2. Against the largest size ever seen WITH real YOLO evidence (a high-water mark, never shrunk):
             flags GROWTH past it for track_max_yolo_base_mismatch_frames consecutive ticks as an ID swap onto a
             bigger object (wall, vehicle, noisy merged cluster) — v1 only ever ran this outside FOV (see this
             trigger's own comment in decaySemanticEvidence() for why it now runs inside FOV too).
          3. The SAME high-water mark, but for SHRINKAGE, GATED on the YOLO 2D (ByteTrack) track id instead of
             running unconditionally: a box smaller than its own baseline is only trusted as a real ID swap when
             YOLO's OWN 2D tracker also disagrees (this tick's track id differs from — or is absent vs. — the
             one the baseline was built on); when the id matches, the shrink is treated as v1 would treat any
             shrink — a normal physical artifact (occlusion, LiDAR shadow cone, viewing angle), not an ID swap.
        Whitelist-gated like everything else that treats class evidence as "potentially-dynamic" (see
        isDynamicClass()/semantic_dynamic_classes_'s own comment) only in the sense that a track only HAS a
        class to decay in the first place if isDynamicClass() let it become best_class's winner via voteClass()
        being called at all — decaySemanticEvidence() itself runs for ANY non-empty best_class, whitelisted or
        not, same as v1 would if it tracked a specific class string (it doesn't). No v1 equivalent exists for
        WHEN this runs on a missed tick either way — it only runs on a MATCHED tick, same as v1 (verified
        against dynamicDetector.cpp's own kalmanFilterAndUpdateHist: the YOLO-decay block lives entirely inside
        its "1) Track matchate" loop, not its separate "2) Track non matchate" propagation-only one).

      - VELOCITY-DIRECTION GATE (v1's computeVelocityDirectionError/passesVelocityDirectionGate, ported per
        explicit request — see velocityDirectionError() and the constructor's own comment on the three
        collapsed tiers): a candidate whose IMPLIED motion points in a very different direction (or magnitude)
        than the KF's own PREDICTED velocity is suspicious — orthogonal to and independent of the position/
        size/IoU/class terms, both a hard gate (tiered: strict for an unconfirmed track, looser once confirmed,
        further relaxed when semantically classified or outside every camera's FOV) and a soft score penalty.

      - LIDAR-ONLY-OUTSIDE-FOV RELAXATION (v1's isLidarOnlyOutsideFovAssociation + its outside-FOV-specific
        gates/bonuses, ported per explicit request — see the association loop's own comment on the three
        outside_fov_* params): pure LiDAR tracking (both predicted and current position outside every camera's
        FOV, neither side classified) has a noisier DBSCAN centroid with no camera to corroborate it, so v1
        trades a WIDER position/size match tolerance for a NARROWER speed tolerance there (a large implied
        speed is more likely a bad match than genuine fast motion in this regime) plus a stability bonus
        against losing a legitimate track's identity to ordinary centroid jitter.

      - ID-SWAP GUARD (brought back from v1's match_yolo_class_consistency_weight/yolo_track_assoc_bonus, which
        an earlier version of this file dropped along with the rest of v1's FOV-specific machinery — this one
        piece generalizes fine and the user asked for it explicitly): in the association loop, a candidate
        pairing a detection classified as X against a track already carrying a DIFFERENT class Y is a HARD
        reject, not a soft penalty — see the association loop's own comment. A person track can not be stolen by
        a nearby differently-classified object (or a generic unclassified one, when a differently-classified
        detection is actually the better match) while both are visible to a camera; agreement instead adds
        track_class_match_bonus so the correct pairing wins the global assignment over an unclassified competitor
        at similar distance. FOV-gated (v1's own matchYoloClassConsistencyWeight_ behavior): the continuity
        penalty for an unclassified-vs-classified pairing only applies when the track's PREDICTED position is
        inside a camera's FOV — outside it, absence of fresh evidence isn't suspicious, since YOLO could not
        have confirmed anything there anyway.

      - NATURAL-MOTION GATE (v1's isNaturalMotion, ported per explicit request — see isNaturalMotion() and the
        association loop's own comment): a track not yet confirmed AND not semantically classified either side
        has no identity evidence of its own yet, so its very first few matches are held to a stricter bar — the
        implied move must clear a minimum (inside FOV only) and never exceed an outright-implausible maximum,
        and the KF's own prediction innovation must stay within an adaptive bound. An already-confirmed or
        classified track skips this entirely — it has stronger evidence this gate can't improve on.

      - CONFIRMED-TRACK STABILITY BONUS (v1's confirmedTrackAssocBonus_, ported per explicit request): a flat
        score bonus for any already-confirmed track, independent of class or FOV, on top of (not instead of)
        the LiDAR-only-outside-FOV bonus above — a newer or more tentative competitor needs a real edge, not
        just a marginal one, to win a confirmed track's rightful match.

      Orientation (yaw) is carried through unfiltered from the latest matched detection (not Kalman-tracked) —
      v1 had no orientation at all (axis-aligned boxes); the user cares about position/velocity/z, not yaw
      precision, so a plain pass-through is enough.

    SEMANTIC CLASS (voteClass): dbscan_detector_node tags a fused object with a YOLO class name (results[1]) only
    on ticks where a YOLO leaf actually refined it (see that node's own header) — the class is otherwise absent,
    not "unknown". Each such tick casts one vote for that class on whichever TRACK the object matched to this
    tick; the published class is the argmax of the track's own vote histogram, so a single misclassified frame
    doesn't flip the label, and it is what STATIC TRACKS MUST DIE above uses as its "potentially dynamic" evidence
    (a person standing still is still a person). No 2D-track-id matching happens anywhere: a camera handoff
    (front_camera's YOLO id disappearing, back_camera's appearing) is invisible here, because the vote is cast
    against the already-persistent 3D track (matched by position/motion, camera-agnostic), never against any 2D
    id — SEMANTIC DECAY above is what keeps this vote history honest over time instead of accumulating forever.

    LIDAR-ONLY SEMANTIC FALLBACK (pixelCandidates + onFused()'s own resolution block, no v1 equivalent — v1 only
    ever had the one depth-coupled camera, so "LiDAR-only beyond the camera's range" wasn't a reachable state for
    it the way it is here): the depth-leaf mechanism above requires a DEPTH point at the detection's pixels to
    deproject in the first place — a person beyond the depth camera's own range (typically 4.5-5m) produces zero
    leaf points no matter how confidently YOLO sees them on the plain COLOR image, so results[0]'s mask is "L"
    (LiDAR contributed, no camera did) and results[1] never gets set by dbscan_detector_node. For exactly that
    case (mask == "L" AND no results[1] this tick), each such detection's own position is projected straight into
    each camera's pixel space — unlike insideAnyCameraFov's FOV test, no depth_min/depth_max range gate here,
    since a color-image detection isn't limited by the depth sensor's range either — and checked against each
    camera's RAW 2D YOLO boxes (vision_msgs/Detection2DArray, latest message per camera, discarded past
    yolo2d_max_age) directly.
      Monocular projection is depth-blind, though: two genuinely different LiDAR-only objects at different real
    depths along roughly the same camera ray can BOTH land inside the SAME YOLO box — a first version of this
    fallback matched per-track independently and let exactly that happen (a far-away box getting tagged through
    whichever box a near one legitimately matched). A YOLO box can only ever be ONE physical object, so this is
    now resolved GLOBALLY, once per tick, across every fallback-eligible detection at once (matched-track or
    about-to-become-a-new-track, before that distinction is even made): each (camera, YOLO box) pair is awarded
    to its single closest-to-box-center candidate only, everyone else gets nothing from that box this tick.
      A box that already has SOME camera depth coverage never uses this path (deliberately): it already has the
    stronger, depth-corroborated mechanism above, and widening this fallback to it would trade that corroboration
    for a weaker, projection-only match — exactly what this whole session's ID-swap hardening has been guarding
    against.

    Subscribes:  /sins/dbscan_detector/fused/detections3d   vision_msgs/Detection3DArray
    Publishes:   /sins/tracker/tracks                       vision_msgs/Detection3DArray
                 (id = "track_<n>", results[0] = {class_id: "dynamic"|"static", score: horizontal speed [m/s]},
                 results[0].pose.pose.position = (vx, vy, vz) [m/s], vz unused for classification — same "stash
                 extra numbers in the unused pose field" convention jo_detector's own YOLO detection callback
                 uses for pixel coords; results[1] = {class_id: <YOLO class name>, score: vote fraction}, present
                 only once a YOLO leaf has ever refined this track. Only CONFIRMED, matched-this-tick, non-static
                 (or class-exempt) tracks are published — see STATIC TRACKS MUST DIE above.
                 /sins/tracker/tracks_markers                visualization_msgs/MarkerArray
                 (box edges + a velocity arrow + an id/[DYN|POT|STA] tag/class/speed label — dynamic=blue,
                 potentially_dynamic=green, static=neutral grey, v1 parity, see appendTrackMarkers()'s own
                 comment)
                 /perception/tracked_dynamic_obstacles                 jo_msgs/ObstacleArray
                 (pub_obstacles_ — the pre-existing, stable interface glim_ros2's own BBOX dynamic-rejection
                 mode (dynamic_rejection_type=="BBOX" in config_ros.json) already subscribes to; v1's own
                 jo_detector published this same topic/type, GLIM-side needs no change at all to pick v2
                 up instead. Only dynamic/potentially_dynamic tracks are published here — v1's own
                 publishDynamicObstacleArray() skips static tracks outright, matched here. See publish()'s own
                 comment on the field mapping.)
*/
#include <rclcpp/rclcpp.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <jo_msgs/msg/obstacle_array.hpp>
#include <std_msgs/msg/float64.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2/exceptions.h>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <array>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <functional>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "sins/stamp_history.hpp"
#include "sins/scan_time.hpp"
#include "sins/range_image.hpp"
#include "sins/vehicle_box.hpp"

namespace {

// Constant-acceleration Kalman filter, state = [x,y,z, vx,vy,vz, ax,ay,az]; observation = [x,y,z]. Mirrors
// jo_detector's kalmanFilterMatrixAccV2 (there: x,y only) — same A/H/Q/R structure, extended to z.
class TrackKF {
public:
    void init(const Eigen::Vector3d& pos, double p_init) {
        x_ = Eigen::VectorXd::Zero(9);
        x_.head<3>() = pos;
        P_ = Eigen::MatrixXd::Identity(9, 9) * p_init;
    }

    // two-point initialisation (track_two_point_init): position and velocity from the first two observations
    void initWithVelocity(const Eigen::Vector3d& pos, const Eigen::Vector3d& vel, double p_pos, double p_vel, double p_acc) {
        x_ = Eigen::VectorXd::Zero(9);
        x_.head<3>() = pos;
        x_.segment<3>(3) = vel;
        P_ = Eigen::MatrixXd::Zero(9, 9);
        P_.diagonal().segment<3>(0).setConstant(p_pos);
        P_.diagonal().segment<3>(3).setConstant(p_vel);
        P_.diagonal().segment<3>(6).setConstant(p_acc);
    }

    void predict(double dt, double q_pos, double q_vel, double q_acc) {
        Eigen::MatrixXd A = Eigen::MatrixXd::Identity(9, 9);
        const double dt2 = 0.5 * dt * dt;
        for (int i = 0; i < 3; ++i) {
            A(i, i + 3) = dt;
            A(i, i + 6) = dt2;
            A(i + 3, i + 6) = dt;
        }
        x_ = A * x_;
        P_ = A * P_ * A.transpose() + Q(q_pos, q_vel, q_acc);
    }

    // constant velocity (track_kf_constant_velocity): zero acceleration known with certainty, so no observation can move it
    void dropAcceleration() {
        x_.segment<3>(6).setZero();
        P_.middleRows<3>(6).setZero();
        P_.middleCols<3>(6).setZero();
    }

    void update(const Eigen::Vector3d& z, double r_pos) {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 9);
        H.block<3, 3>(0, 0) = Eigen::MatrixXd::Identity(3, 3);
        const Eigen::MatrixXd R = Eigen::MatrixXd::Identity(3, 3) * r_pos;
        const Eigen::Vector3d y = z - H * x_;
        const Eigen::MatrixXd S = H * P_ * H.transpose() + R;
        const Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();
        x_ += K * y;
        P_ = (Eigen::MatrixXd::Identity(9, 9) - K * H) * P_;
    }

    static Eigen::MatrixXd Q(double q_pos, double q_vel, double q_acc) {
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(9, 9);
        Q.diagonal().segment<3>(0).setConstant(q_pos);
        Q.diagonal().segment<3>(3).setConstant(q_vel);
        Q.diagonal().segment<3>(6).setConstant(q_acc);
        return Q;
    }

    Eigen::Vector3d pos() const { return x_.head<3>(); }
    Eigen::Vector3d vel() const { return x_.segment<3>(3); }
    Eigen::Vector3d acc() const { return x_.segment<3>(6); }

    Eigen::VectorXd x_;
    Eigen::MatrixXd P_;
};

// Axis-aligned world-frame footprint of an OBB (bounding rectangle of its 4 rotated corners) — the natural
// generalization of jo_detector's own x_width/y_width, which were already axis-aligned.
struct Footprint {
    double xmin, xmax, ymin, ymax, zmin, zmax;
};

Footprint footprintOf(const geometry_msgs::msg::Point& c, const geometry_msgs::msg::Quaternion& q,
                      const vision_msgs::msg::BoundingBox3D::_size_type& s) {
    const double w = q.w, x = q.x, y = q.y, z = q.z;
    Eigen::Matrix3d R;
    R << 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y);
    double xmin = 1e18, xmax = -1e18, ymin = 1e18, ymax = -1e18, zmin = 1e18, zmax = -1e18;
    for (int cx : {-1, 1})
        for (int cy : {-1, 1})
            for (int cz : {-1, 1}) {
                const Eigen::Vector3d local(cx * 0.5 * s.x, cy * 0.5 * s.y, cz * 0.5 * s.z);
                const Eigen::Vector3d p = Eigen::Vector3d(c.x, c.y, c.z) + R * local;
                xmin = std::min(xmin, p.x()); xmax = std::max(xmax, p.x());
                ymin = std::min(ymin, p.y()); ymax = std::max(ymax, p.y());
                zmin = std::min(zmin, p.z()); zmax = std::max(zmax, p.z());
            }
    return {xmin, xmax, ymin, ymax, zmin, zmax};
}

double iou2D(const Footprint& a, const Footprint& b) {
    const double ix = std::max(0.0, std::min(a.xmax, b.xmax) - std::max(a.xmin, b.xmin));
    const double iy = std::max(0.0, std::min(a.ymax, b.ymax) - std::max(a.ymin, b.ymin));
    const double inter = ix * iy;
    const double areaA = std::max(0.0, a.xmax - a.xmin) * std::max(0.0, a.ymax - a.ymin);
    const double areaB = std::max(0.0, b.xmax - b.xmin) * std::max(0.0, b.ymax - b.ymin);
    const double uni = areaA + areaB - inter;
    return uni > 1e-9 ? inter / uni : 0.0;
}

// floor: a purely relative diff (|dx|/max(a,b)) punishes small objects far more than large ones for the
// SAME absolute jitter (3cm on a 15cm box is 20%, on a 1.5m box is 2%) — and a small DBSCAN cluster's
// extent is inherently noisier tick-to-tick (a couple of boundary points appearing/disappearing swings it
// a lot in percentage terms) since Track::size is copied raw from each match with no smoothing. Clamping
// the denominator to at least `floor` makes the gate compare against a realistic minimum object scale
// instead of the box's own (possibly tiny, possibly noisy) size — this is what actually protects small
// objects from spurious match rejection -> fallback to a nearby wrong candidate, not the DBSCAN radius.
// HORIZONTAL-ONLY, like planarSpeed()'s own vz exclusion (see its own comment): Z is dominated by sensor
// shadow-cone artifacts, not just in the noise-floor sense that justifies dropping vz from speed, but
// systematically near the robot — the LiDAR's own near-field blind cone cuts into a close object's own LOWER
// extent (e.g. a person's legs), shrinking its box's Z size specifically as it gets close, regardless of
// whether the object itself changed at all. Averaging that into a 3-axis size-difference score (the original
// (dx+dy+dz)/3) could inflate the match-rejection gate right as an object nears the robot — exactly the worst
// moment to lose a track. X/Y footprint is comparatively robust to this (the shadow cone acts along Z, not
// radially), so it alone carries this comparison now, same as every other association-time X/Y-vs-Z split in
// this file.
double relSizeDiff(const vision_msgs::msg::BoundingBox3D::_size_type& a, const vision_msgs::msg::BoundingBox3D::_size_type& b, double floor) {
    const double dx = std::abs(a.x - b.x) / std::max({a.x, b.x, floor});
    const double dy = std::abs(a.y - b.y) / std::max({a.y, b.y, floor});
    return (dx + dy) / 2.0;
}

struct Track {
    int id = 0;
    TrackKF kf;
    vision_msgs::msg::BoundingBox3D::_size_type size;   // latest matched detection's own size (no smoothing)
    std::deque<std::pair<double, double>> extent_hist;   // (stamp, footprint long side) of the recent matches (track_jitter_extent_memory)
    geometry_msgs::msg::Quaternion orientation;          // latest matched detection's own orientation (unfiltered)
    geometry_msgs::msg::Point last_obs;                  // last matched detection's RAW position (v1's "previous observation" reference)
    double last_obs_stamp = 0.0;                         // [s] stamp of last_obs — see velocityDirectionError()
    int hits = 0;               // total matches since creation (never reset by a miss)
    int missed_in_a_row = 0;
    bool matched_last_tick = false;   // matched to a detection on the previous tick (not missed, not occlusion-explained)
    bool matched_prev = false;        // matched_last_tick as it was BEFORE this tick's update
    bool confirmed = false;

    // Consecutive ticks this (confirmed, matched) track was slow AND had no semantic evidence of being a
    // potentially-dynamic class — see the file header's own section on why static tracks must actually die.
    // Reset to 0 the moment it moves fast enough, or gets a class vote. v1 itself never resets this to 0 in the
    // sense of ever deleting the track — this counter and the death it triggers are the one deliberate addition
    // beyond v1 (see the header).
    int stationary_ticks = 0;
    // diagnostic (track_log_motion_block): this tick's motion-evidence flags, see the matched branch
    bool dbg_speed_ok = false, dbg_kf_conf = false, dbg_vote = false, dbg_disocc = false;
    double dbg_vote_ratio = -1.0;
    // diagnostic (track_debug_csv): rules N / C of this tick, and the point-to-surface displacement measure
    // (pointSurfaceShift(): median distance of this tick's points from the track's own points >= baseline ago)
    bool dbg_left_ok = true, dbg_cons_ok = true, dbg_motion_ev = false;
    double dbg_pm_dist = -1.0, dbg_pm_dt = 0.0, dbg_pm_frac = -1.0;
    int dbg_pm_n = 0;
    bool pm_long_moved = false;   // track_point_shift_long_sec: off its own surface of that long ago
    std::deque<std::pair<double, std::vector<Eigen::Vector3f>>> pts_hist;   // (stamp, subsampled points), last ~1 s
    std::deque<std::array<double, 3>> nat_hist;   // (stamp, x, y) of the observed centre, last track_natural_motion_window s
    double nat_first = -1.0;  // stamp of its first entry ever
    std::deque<std::array<double, 2>> height_hist;   // (stamp, box height) of the last second seen (track_class_doubt_low_return)
    int natural_streak = 0;   // matched scans in a row with a natural motion
    double doubt_height = -1.0;   // > 0: came back under half of this height, the class does not count until it is back to half
    int natural = -1;         // naturalMotion(): 1 natural, 0 not, -1 cannot tell
    int free_ticks = 0;       // track_free_before_share: consecutive ticks on which the place was seen empty before the object came
    double dbg_free = -1.0;   // share of the points whose place was seen empty; -1 = not asked or cannot tell
    int dynamic_ticks = 0;   // consecutive ticks with (horizontal) speed >= track_dynamic_speed_thresh — see dynamic_confirm_ticks_

    // Semantic class: a majority vote across every tick that carried a YOLO class for this track (see
    // dbscan_detector_node's own "yolo_refined"/"yolo_class" fields on its fused objects), NOT tied to any
    // particular camera or 2D track id — whichever camera currently sees the object just adds a vote, so a
    // handoff from one camera's FOV to the other's is a non-event here: the 3D track's own identity (from
    // position/motion association) is what persists, the class label just keeps getting re-confirmed onto it.
    std::map<std::string, int> class_votes;
    std::string best_class;
    // First-classification debounce (no v1 equivalent — see voteClass()'s own comment): candidate class/streak
    // for a track that has NEVER been classified yet, kept separate from class_votes/best_class so a single
    // contaminated tick can't set best_class outright.
    std::string pending_class;
    int pending_class_ticks = 0;
    int pending_strong_ticks = 0;  // consecutive pending votes from depth-leaf-direct evidence — see voteClass()
    // Class handover (see handOverClass()): this track was born from a detection that a nearby CLASSIFIED track
    // passed over for another one — if that track turns out to have swapped identity, its class comes here.
    // Smoothed TOP height (box max z, global frame) of the matched detections — see the association's height term.
    double top_z = 0.0;
    int top_samples = 0;
    int heir_of = -1;
    std::string heir_class;
    double heir_stamp = 0.0;
    geometry_msgs::msg::Point pending_class_start_pos;  // raw position when the current streak began — see voteClass()

    // FOV-aware semantic decay state (v1: nonYoloInFovStreak_ / yoloXWidth_ / yoloYWidth_ / yoloBaseMismatchStreak_
    // — see decaySemanticEvidence()'s own comment and the file header's SEMANTIC DECAY section).
    int non_yolo_in_fov_streak = 0;
    // diagnostics only (track_debug_csv, track_debug_pd): where the class came from, this scan's evidence, why and when it was last lost
    const char *cls_from = "-", *cls_ev = "-", *cls_lost = "-", *motion_pd_lost = "-";
    double cls_lost_stamp = -1.0;
    int class_seen = 0;                        // track_class_carry_min_seen: scans with a YOLO box while it carried a class
    int looks = 0;                             // track_class_recognition_min_share: images with this object in view...
    std::map<std::string, int> look_hits;      // ...and in how many YOLO had a box of that kind on it
    // MOTION-EARNED PD: published-dynamic ticks of a track that never had a class, and whether that history has
    // earned it the potentially_dynamic label once it stops (see publish()). Revoked like a class (decay below).
    int motion_dynamic_ticks = 0;
    bool motion_pd = false;
    int motion_pd_fov_streak = 0;
    double yolo_x_width = 0.0, yolo_y_width = 0.0;  // high-water mark: largest size seen WITH fresh YOLO evidence
    int yolo_base_mismatch_streak = 0;
    int last_yolo_track_id = -1;  // the YOLO 2D track id active when yolo_x_width/yolo_y_width were last updated — see decaySemanticEvidence()'s own comment

    // Historical continuity ("sticky dynamic") + KF-velocity confidence — v1's PATH 2
    // (forceDynaFrames_/forceDynaCheckRange_) and PATH 3a (dynaKfVelStdRatio_) of its classification
    // machinery, see the constructor's own comment. dynamic_hist holds this track's last N post-debounce
    // dynamic/static decisions (pushed once per matched tick); speed_hist holds its last N raw horizontal-
    // speed samples, for the mean/std confidence check.
    std::deque<bool> dynamic_hist;
    std::deque<double> speed_hist;

    // Point-cloud motion voting (v1 PATH 3b) + disocclusion-artifact detection (not from v1, see
    // isDisocclusionArtifact()'s own comment) — see pointCloudVoteRatio()'s own comment for prev_points, and
    // the constructor's own comment for pos_hist (a short window of this track's own recent raw observations).
    std::vector<Eigen::Vector3f> prev_points;
    bool prev_points_reduced = false;   // track_points_by_box: prev_points is a part of a box too large for the vote
    std::deque<Eigen::Vector3d> pos_hist;
    // (stamp, raw xy) of this track's matched observations over the last track_disocclusion_travel_window s
    std::deque<std::pair<double, Eigen::Vector2d>> travel_hist;
    // Track breaks (track_publish_coasting_ticks / track_inherit_motion_*): consecutive unmatched ticks, whether the
    // last publish labelled it dynamic, and whether it was retired because a new track took over its motion state.
    // (stamp, object xy, lidar xy) of the matched observations over track_size_gate_travel_window s, and the result
    std::deque<std::array<double, 5>> ego_hist;
    bool large_travel = false;
    // (stamp, object xy, lidar xy) over track_travel_proof_window s and the result (motion proven by the path itself)
    std::deque<std::array<double, 5>> proof_hist;
    bool travel_proof = false;
    double proof_ext = 0.0;
    // motion-coherent group of this tick (track_motion_group_ticks): representative id (-1 = none), whether a member
    // proved motion by its path, and the representative's union box (centre/size in its own yaw frame)
    int group_rep = -1;
    bool group_proven = false;
    Eigen::Vector3d group_center = Eigen::Vector3d::Zero();
    geometry_msgs::msg::Vector3 group_size;   // extent of the object whose path history this track inherited (track_travel_proof_inherit_min_dist)
    // birth position and whether the observed centre has ever left it (track_motion_min_net_footprints)
    double birth_x = 0.0, birth_y = 0.0;
    bool left_birth = false;
    bool net_motion = false;            // at the last match the centre had left the birth spot and its net path agreed with the KF speed
    Eigen::VectorXd state_before;       // KF state before this tick's prediction (track_coast_needs_motion)
    std::deque<std::array<double, 3>> cons_hist;   // (stamp, x, y) of the observed centre, track_motion_consistency_window
    int unmatched_streak = 0;
    bool pub_dynamic = false;
    std::vector<Eigen::Vector2d> shape_hull;   // track_shape_assoc: ground occupied while still (convex hull of footprints)
    std::deque<std::pair<double, double>> shape_diam_hist;   // (stamp, hull diameter): the shape is settled once it stops growing
    bool retired = false;
    // inherited motion state on probation (track_inherit_motion_probation): stamp and inherited speed, < 0 = none
    double inherit_stamp = -1.0, inherit_speed = 0.0;
    // track_vehicle_memory: (stamp, long side, short side, long-axis yaw) of the matched detections that carried a vehicle
    // class from the camera (on-time leaf), i.e. the views where the box is backed by the mask; and the duplicate streak
    std::deque<std::array<double, 5>> veh_hist;   // + the view's class length cap
    int dup_ticks = 0, dup_host = -1;
};

// A dynamic track that just died, kept for track_inherit_motion_age s (see the parameter's own comment).
// the path history of a track that just died, kept for a successor on the same object (track_travel_proof_inherit_min_dist)
struct ProofGrave {
    double stamp;
    std::deque<std::array<double, 5>> hist;
    Eigen::Vector3d pos, vel;
    double ext;
};

struct Grave {
    double stamp;
    Track tr;
};

// A track with a movable YOLO class that just died, kept for track_exit_class_heir_age s (see the parameter's own comment).
struct ClassGrave {
    double last_obs_stamp;
    Eigen::Vector3d last_obs;
    geometry_msgs::msg::Vector3 size;
    std::string cls;
    int id;
    int class_seen = 0;
};

// Kuhn's algorithm augmenting-path search — mirrors jo_detector's own tryAugmentDetectionMatch/
// assignMatchesGlobally: candidates arrive best-score-first, each detection tries its candidate tracks in that
// order and steals one from a worse-matched detection if needed.
bool tryAugment(size_t det, const std::vector<std::vector<size_t>>& candidates_by_det, std::vector<int>& track_to_det,
                std::vector<int>& det_to_track, std::vector<int>& visited, int token) {
    for (size_t tr : candidates_by_det[det]) {
        if (visited[tr] == token) continue;
        visited[tr] = token;
        if (track_to_det[tr] == -1 || tryAugment(static_cast<size_t>(track_to_det[tr]), candidates_by_det, track_to_det, det_to_track, visited, token)) {
            track_to_det[tr] = static_cast<int>(det);
            det_to_track[det] = static_cast<int>(tr);
            return true;
        }
    }
    return false;
}

// Weighted bipartite matching (Kuhn-Munkres/Hungarian, O(n^3)) — the default assignment; alternative to tryAugment's
// max-CARDINALITY heuristic above (see track_assignment_method and its call site's own comment). Minimizes
// total cost over a SQUARE matrix; the caller pads a rectangular (nt x nd) problem to n = max(nt, nd) and
// marks non-candidate pairs with a sentinel the real -score costs never reach, so the solver only uses one
// when truly forced to (never, once padding rows/columns give it a free zero-cost way to leave a real
// track/detection unmatched instead). Standard textbook formulation (see e.g. cp-algorithms.com/graph/hungarian-algorithm.html) — not
// specific to this codebase, reproduced here instead of adding a dependency for one O(n^3) routine over
// a handful of tracks/detections.
std::vector<int> hungarianMinCost(const std::vector<std::vector<double>>& cost) {
    const int n = static_cast<int>(cost.size());
    const double INF = std::numeric_limits<double>::max() / 4;
    std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(n + 1, INF);
        std::vector<bool> used(n + 1, false);
        do {
            used[j0] = true;
            const int i0 = p[j0];
            int j1 = -1;
            double delta = INF;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                const double cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                if (minv[j] < delta) { delta = minv[j]; j1 = j; }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else { minv[j] -= delta; }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    std::vector<int> row_to_col(n, -1);
    for (int j = 1; j <= n; ++j) {
        if (p[j] > 0) row_to_col[p[j] - 1] = j - 1;
    }
    return row_to_col;
}

}  // namespace

// Per-camera pinhole model + live pose, for the FOV test SEMANTIC DECAY needs (v1's own isInCameraFOV, here OR'd
// across however many cameras are configured instead of v1's single camera). Intrinsics come from that camera's
// own color CameraInfo (YOLO runs on the color image, same frame convention as dbscan_detector_node's leaves);
// pose is a plain TF lookup against the SAME "<camera>_refined" frame the rest of this package already aligns
// into (calibration_icp_node), refreshed once per tick (refreshCameraTf()), not per track.
struct CamFov {
    std::string name, frame_id;
    // the color CameraInfo's own frame (the camera's raw optical frame from the robot/bag TF chain): used when
    // frame_id (<camera>_refined) has no TF, i.e. before calibration_icp_node converges or with enable_calibration
    // false (CODa, JRDB), the same fallback preprocessing_node uses. Without it the camera was never usable there:
    // no FOV test (every track "outside FOV") and no LiDAR-only pixel fallback.
    std::string info_frame;
    bool use_info_frame = false;   // which frame the pose came from this tick (logged once on change)
    double last_2d_stamp = -1.0;   // stamp of the 2D YOLO message seen at the previous tick
    bool fresh_2d = false;         // a new 2D YOLO frame arrived since the previous tick (track_decay_fresh_frames_only)
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    int width = 0, height = 0;
    bool has_info = false;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub;
    // per-tick cache
    bool tf_ok = false;
    Eigen::Isometry3d T_cam_global = Eigen::Isometry3d::Identity();  // maps a GLOBAL-frame point into this camera's frame
    Eigen::Isometry3d T_cam_global_2d = Eigen::Isometry3d::Identity();  // the same at the stamp of latest_2d (yolo2d_time_compensation)
    bool tf_2d_at_stamp = false;

    // Raw 2D YOLO detections (pixel boxes, no depth involved) — see yoloClassAtPixel()'s own comment for why
    // this exists alongside the depth-leaf mechanism. Just the latest message, like preprocessing_node's own
    // yolo_ring but simpler: this is a fallback path only, not the primary (depth-corroborated) one.
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr sub_2d;
    vision_msgs::msg::Detection2DArray::ConstSharedPtr latest_2d;
    double image_offset = 0.0;   // yolo2d_image_offset: real instant of the images - their stamp [s], as measured by the preprocessing
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_image_offset;
};

class TrackerNode : public rclcpp::Node {
public:
    TrackerNode() : Node("tracker_node"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_) {
        global_frame_ = declare_parameter<std::string>("global_frame", "odom");

        max_match_dist_ = declare_parameter<double>("track_max_match_dist", 2.0);       // v1: max_match_range
        max_match_speed_ = declare_parameter<double>("track_max_match_speed", 8.0);      // v1: max_match_speed
        max_size_diff_ = declare_parameter<double>("track_max_size_diff", 0.8);          // v1: max_relative_size_diff_match
        // Absolute floor for relSizeDiff's denominator (see its own comment) — v1 has no equivalent (its
        // real-world objects were rarely this small), a deliberate v2 addition against small-object ID swaps.
        min_size_diff_floor_ = declare_parameter<double>("track_min_size_diff_floor", 0.15);
        w_pos_ = declare_parameter<double>("track_match_pos_weight", 1.0);               // v1: match_pos_score_weight
        w_size_ = declare_parameter<double>("track_match_size_weight", 0.35);            // v1: match_size_score_weight
        w_iou_ = declare_parameter<double>("track_match_iou_weight", 0.15);              // v1: match_iou2d_score_weight
        w_prev_pos_ = declare_parameter<double>("track_match_prev_pos_weight", 0.25);    // v1: match_prev_obs_pos_score_weight
        w_prev_iou_ = declare_parameter<double>("track_match_prev_iou_weight", 0.10);    // v1: match_prev_obs_iou2d_score_weight
        min_match_score_ = declare_parameter<double>("track_min_match_score", -2.5);     // v1: min_match_score

        min_hits_ = declare_parameter<int>("track_min_hits", 4);                         // v1: min_confirm_hits
        // track_min_hits_semantic (< 0 = off = track_min_hits): matches needed to confirm a track whose detection THIS tick
        // carries a YOLO class from a camera leaf (not the LiDAR-only fallback). track_min_hits protects against LiDAR
        // noise (a cluster that appears for a scan or two); a camera instance of a movable class on the same object is an
        // independent sensor's evidence that the object exists, so the wait (4 x 100 ms) only costs the first frames of
        // every person or vehicle that enters the view.
        min_hits_semantic_ = declare_parameter<int>("track_min_hits_semantic", -1);
        max_missed_ = declare_parameter<int>("track_max_missed", 5);                     // v1: max_missed_frames
        // Classified tracks coast longer (v1: maxMissedFramesYolo_ vs maxMissedFrames_, a 3x ratio there —
        // kept here applied to THIS file's own max_missed_ above, whatever it's set to): a track with a
        // WHITELISTED class (isDynamicClass(), same whitelist as everywhere else that treats class evidence as
        // "potentially-dynamic" — v1's own is_yolo_candidate is itself whitelist-filtered at ingestion, so this
        // is exact parity, not a new design choice) represents a known dynamic-class object that may
        // temporarily leave the FOV or be occluded, and deserves more patience than generic unclassified
        // clutter before its track id/history is actually dropped. Still purely internal coasting either way —
        // see the association loop's own kf.predict() and publish()'s own "predicted-only this tick (missed)
        // never published" gate: a coasting track is never visible in RViz regardless of this value.
        max_missed_classified_ = declare_parameter<int>("track_max_missed_classified", max_missed_ * 3);

        // TWO separate speed bars, exactly like v1's own two separate params (dynaVelThresh_ vs
        // stationarySpeedThresh_ — these were NOT the same threshold in v1, collapsing them into one was an
        // earlier mistake here that let a lot of ordinary position jitter cross straight into "dynamic"):
        //   - track_dynamic_speed_thresh (v1: dynamic_velocity_threshold, default 0.35): the DYNAMIC label bar.
        //   - track_stationary_speed_thresh (v1: stationarySpeedThresh_, default 0.10): the much lower bar below
        //     which a track counts as "not moving at all" for suppression/aging-to-death. A track between the two
        //     (0.10-0.35 m/s here) is published as "static" (not suppressed, some real jitter/creep) but not yet
        //     labelled "dynamic" — v1's own middle ground, lost when this was a single threshold.
        dynamic_speed_thresh_ = declare_parameter<double>("track_dynamic_speed_thresh", 0.35);
        stationary_speed_thresh_ = declare_parameter<double>("track_stationary_speed_thresh", 0.10);
        // Debounce before the DYNAMIC label is granted: speed must stay >= track_dynamic_speed_thresh for this
        // many CONSECUTIVE ticks (reset to 0 the instant it drops below, UNLESS kf_vel_confident below also
        // holds — see the matched-branch comment). This is v1's PATH 3c anti-flicker consistency check; the
        // three params right after it port v1's remaining classification machinery (PATH 2 historical
        // continuity, PATH 3a KF-velocity confidence) — point-cloud motion voting (PATH 3b) is the one piece
        // NOT ported: it needs raw per-object points over time, which this node doesn't receive (only already-
        // fused boxes) — plumbing that through would be a real architecture change, not a classification tweak.
        dynamic_confirm_ticks_ = declare_parameter<int>("track_dynamic_confirm_ticks", 3);
        // Same debounce for a track with NO semantic evidence of a dynamic class that is inside a camera's FOV
        // (see publish()): unrecognized "motion" there must persist longer (8 ticks = 0.8 s at 10 Hz) before it
        // is believed. Set equal to track_dynamic_confirm_ticks to disable.
        dynamic_confirm_ticks_unclassified_ = declare_parameter<int>("track_dynamic_confirm_ticks_unclassified", 8);
        // ...and outside every camera FOV, where nothing can be classified and a long wait only delays real movers.
        dynamic_confirm_ticks_unclassified_out_fov_ = declare_parameter<int>("track_dynamic_confirm_ticks_unclassified_out_fov", 5);
        // >= 0 (default -1 = off, 21/11): an unclassified track whose box has the size of a standing person (track_dynamic_target_size
        // +- track_dynamic_size_tolerance, the size gate below) needs only this many ticks of motion evidence, in or out of a camera
        // FOV. The evidence itself is unchanged (net displacement from birth, consistency window, KF/point checks): only the wait is
        // shorter. For persons the cameras never see (CODa: 71% of the lost moving persons out of FOV).
        person_size_confirm_ticks_ = declare_parameter<int>("track_person_size_confirm_ticks", -1);
        // MOTION-EARNED PD: an unclassified track that has been published dynamic for this many ticks is
        // potentially_dynamic when it stops, instead of static — the camera never saw it (e.g. a person walking
        // behind a robot with no rear camera), but it has shown it moves. Kept while the track lives; revoked,
        // like a class, after track_max_non_yolo_in_fov_frames ticks in the reliable FOV with no YOLO class.
        // 0 disables.
        motion_pd_min_dynamic_ticks_ = declare_parameter<int>("track_motion_pd_min_dynamic_ticks", 20);
        // track_motion_pd_through_class (default false; 31/12): true = the published-dynamic ticks count also while
        // the track HAS a class, and the PD they earned survives the loss of that class. false: a class resets both,
        // so a person who walked for a minute in view, stopped and then lost the class out of a clean view is
        // dropped as if they had never moved. While a class is there it alone decides the label, as before; once it
        // is gone, the same revocation in the reliable FOV applies.
        motion_pd_through_class_ = declare_parameter<bool>("track_motion_pd_through_class", false);

        // Historical continuity / "sticky dynamic" (v1: forceDynaFrames_/forceDynaCheckRange_, PATH 2) — once a
        // track has been dynamic for a good fraction of its recent history, re-confirm it immediately on
        // continued motion evidence instead of re-running the full debounce from scratch after one noisy dip.
        // Protects a genuinely moving object from flickering back to "static" from a single bad tick.
        dynamic_sticky_frames_ = declare_parameter<int>("track_dynamic_sticky_frames", 20);  // v1: forceDynaFrames_
        dynamic_sticky_window_ = declare_parameter<int>("track_dynamic_sticky_window", 30);  // v1: forceDynaCheckRange_

        // KF-velocity confidence (v1: PATH 3a, dynaKfVelStdRatio_) — an ADDITIONAL way to count as "moving
        // evidence" each tick, alongside the plain instantaneous speed check: the track's own recent speed
        // samples have a MEAN above the dynamic bar AND a standard deviation small relative to that mean (the
        // KF has been CONSISTENTLY estimating real motion, not one noisy spike) — catches a genuinely moving
        // object whose single-tick speed estimate briefly dips from measurement noise.
        dynamic_kf_confidence_window_ = declare_parameter<int>("track_dynamic_kf_confidence_window", 5);
        dynamic_kf_std_ratio_ = declare_parameter<double>("track_dynamic_kf_std_ratio", 0.50);  // v1: dynaKfVelStdRatio_

        // Size-sanity gate on the DYNAMIC label (v1: constrainSize_/targetObjectSize_ — a general post-filter
        // against an implausibly-sized moving blob, e.g. a noisy wide LiDAR cluster or a swinging door's sweep,
        // crossing the speed bar and getting the label anyway). v1 defaults this OFF and supports a LIST of
        // target sizes (it has no semantic classification of its own to lean on instead); here it defaults ON
        // — this session's whole arc has been about false "dynamic" positives, and this is a cheap, well-
        // targeted guard — but is deliberately scoped to UNCLASSIFIED tracks only (best_class empty): a track
        // YOLO has already identified has stronger, specific identity evidence that a single generic person-
        // sized box can't improve on (and would actively hurt for anything else YOLO might ever classify).
        dynamic_constrain_size_ = declare_parameter<bool>("track_dynamic_constrain_size", true);
        dynamic_target_size_ = Eigen::Vector3d(declare_parameter<double>("track_dynamic_target_size_x", 0.5),
                                               declare_parameter<double>("track_dynamic_target_size_y", 0.5),
                                               declare_parameter<double>("track_dynamic_target_size_z", 1.7));
        dynamic_size_tolerance_ = Eigen::Vector3d(declare_parameter<double>("track_dynamic_size_tolerance_x", 0.8),
                                                  declare_parameter<double>("track_dynamic_size_tolerance_y", 0.8),
                                                  declare_parameter<double>("track_dynamic_size_tolerance_z", 1.0));

        // Point-cloud motion voting (v1 PATH 3b, ported per explicit request — see pointCloudVoteRatio()'s own
        // comment): per-point nearest-neighbor voting between this tick's and the LAST matched tick's own
        // points, corroborating (not replacing) the plain speed check for a track with no classification
        // evidence of its own — see the matched-branch comment on how this, kf_vel_confident, and the plain
        // speed check combine. Needs dbscan_detector_node's fused/clusters cloud (det_idx field).
        fused_clusters_topic_ = declare_parameter<std::string>("fused_clusters_topic", "/sins/dbscan_detector/fused/clusters");
        point_vote_thresh_ = declare_parameter<double>("track_point_vote_thresh", 0.7);         // v1: dynaVoteThresh_
        point_vote_max_points_ = declare_parameter<int>("track_point_vote_max_points", 500);    // cap — brute-force nearest-neighbor is O(n*m); v1 never capped this (its own clusters were smaller), this file's can be larger (LiDAR walls, etc.)
        point_vote_max_age_ = declare_parameter<double>("point_vote_max_age", 0.5);
        // POINT-TO-SURFACE MOTION EVIDENCE (track_point_shift_min_frac, < 0 = off: the v1 point vote is used). The
        // track's points now are compared with its own points >= 0.5 s earlier (odom frame: the robot's motion is
        // already removed). A point counts as moved when its nearest old point is farther than
        // track_dynamic_speed_thresh x elapsed time (it moved faster than the dynamic bar); the tick is motion
        // evidence when at least this fraction of the points moved. A still object seen from another angle keeps
        // most of its points on its old surface. Replaces the v1 point vote as the corroboration of an unclassified
        // track's KF speed (the vote compared consecutive scans, 0.035 m at the bar: sensor noise).
        point_shift_min_frac_ = declare_parameter<double>("track_point_shift_min_frac", -1.0);
        // ...and this evidence also lifts the C rule (displacement-confirmed speed) / the disocclusion block for the tick
        point_shift_lifts_cons_ = declare_parameter<bool>("track_point_shift_lifts_consistency", false);
        point_shift_lifts_disocc_ = declare_parameter<bool>("track_point_shift_lifts_disocclusion", false);
        // ...or as a VETO (track_point_shift_veto): an unclassified track whose points are, for the most part, still on
        // the surface they described >= 0.5 s ago gets no motion evidence this tick, whatever its KF speed says
        // (ticks without the measure, e.g. a track younger than 0.3 s, are not vetoed)
        point_shift_veto_ = declare_parameter<bool>("track_point_shift_veto", false);
        // true: the point-to-surface veto applies only to tracks WITHOUT a dynamic class (as it was meant: a blob whose
        // points mostly sit where its surface was is not moving). An articulated body YOLO recognises as mobile always
        // has still parts while it advances (the stance leg of a walking person, the lower body of a cyclist): its
        // fraction of displaced surface is no evidence of standing still. Classified tracks under
        // track_classified_corroboration_all keep the KF-confidence OR point-vote corroboration. Default false = as before.
        point_shift_veto_unclassified_only_ = declare_parameter<bool>("track_point_shift_veto_unclassified_only", false);  // [s] ignore a stale clusters cloud (same convention as yolo2d_max_age)

        // track_point_shift_long_sec (default 0 = off; 1/1/2027): a second look before the veto. The nearest-point distance of a body that slides along
        // itself is shorter than its displacement, so 0.5 s ago a person walking at 0.3-0.5 m/s still covers most of their own surface and is
        // vetoed. > 0: the veto is lifted when the same share of points has left, by the same speed bar x elapsed time, the surface of at least
        // this long ago; a still object is on its old surface at any distance in time. No points that old: the veto stays.
        point_shift_long_sec_ = declare_parameter<double>("track_point_shift_long_sec", 0.0);
        // Natural motion (1/1/2027): a dynamic object advances all along the window, a piece that jumps advances in one part of it only.
        // See naturalMotion(). ..._long_natural: the lift above also needs a natural motion (cannot tell: the veto stays).
        // track_dynamic_natural_unclassified: a track without a class whose motion is known not to be natural gives no dynamic evidence
        // (cannot tell: as before). Both default false = as before.
        natural_window_ = declare_parameter<double>("track_natural_motion_window", 2.0);
        point_shift_long_natural_ = declare_parameter<bool>("track_point_shift_long_natural", false);
        dynamic_natural_ = declare_parameter<bool>("track_dynamic_natural_unclassified", false);

        // Disocclusion-artifact detection — NOT from v1 (the user's own design, from a separate discussion, see
        // isDisocclusionArtifact()'s own comment): when a track moves away from a spot, whatever was BEHIND it
        // (occluded until then) becomes newly visible and can read as an apparent jump/velocity for something
        // that is actually static and was simply never visible before. lidar_frame is the sensor origin used
        // for the ray-alignment test (LiDAR: 360 degrees, covers the general case; a camera-only occlusion
        // release is not covered by this first pass).
        lidar_frame_ = declare_parameter<std::string>("lidar_frame", "velodyne");
        disocclusion_pos_hist_window_ = declare_parameter<int>("track_disocclusion_pos_hist_window", 10);
        disocclusion_min_cos_angle_ = declare_parameter<double>("track_disocclusion_min_cos_angle", 0.97);   // ~14 degrees
        disocclusion_min_range_margin_ = declare_parameter<double>("track_disocclusion_min_range_margin", 0.3);  // [m]
        // [m] < 0 = off (only the fixed cone above). >= 0: the background revealed by a moving track can only lie
        // behind that track's own silhouette, so the angular window is ALSO limited to the angle its footprint
        // (half of max(size.x, size.y)) plus this lateral margin subtends at the recorded range. The fixed cone
        // (~14 deg) is several metres wide at 10-20 m and, in a crowd, blocks any person walking behind another.
        disocclusion_lateral_margin_ = declare_parameter<double>("track_disocclusion_lateral_margin", -1.0);
        // true: a track matched on the previous tick is never a disocclusion artifact (it was visible, not hidden)
        // track_disocclusion_natural_lift (default false; 1/1/2027): a runner tracked at 3.8 m/s was held static for 5 s. True: the check is lifted for a
        // track whose motion has been natural (naturalMotion) on every matched scan for as long as the trail the check remembers
        // (track_disocclusion_pos_hist_window): what a passer-by has just uncovered cannot have been advancing by itself all that time.
        disocc_natural_lift_ = declare_parameter<bool>("track_disocclusion_natural_lift", false);
        disocclusion_require_unseen_ = declare_parameter<bool>("track_disocclusion_require_unseen", false);
        // [m] < 0 = no innovation condition on the rule above
        disocclusion_seen_max_innov_ = declare_parameter<double>("track_disocclusion_seen_max_innovation", -1.0);
        // [s] < 0 = off. A track whose own matched observations, over this window, moved at least
        // track_disocclusion_travel_min_dist in a nearly straight line (net/path >= ..._min_straightness) is not
        // blocked as a disocclusion artifact: background revealed behind a passer-by, or a pole partly covered by
        // one, only shifts its cluster centre by a fraction of its own width and then falls back, a person walking
        // behind another covers metres in one direction.
        // A walker-shaped observation (cluster height and footprint in the ranges below) moving at walking speed (KF
        // planar speed in [min,max]) is not blocked as a disocclusion artifact: on CODa seq 10, of the blocked
        // unclassified tracks that otherwise had motion evidence, 82% of those passing this test were annotated
        // pedestrians, against 11% overall. Revealed background is a wall/fence/vegetation fragment of arbitrary
        // shape; a pole partly covered by a passer-by is too thin. false = off.
        disocclusion_person_exempt_ = declare_parameter<bool>("track_disocclusion_person_exempt", false);
        disocclusion_person_speed_ = {declare_parameter<double>("track_disocclusion_person_min_speed", 0.8),
                                      declare_parameter<double>("track_disocclusion_person_max_speed", 2.2)};
        disocclusion_person_height_ = {declare_parameter<double>("track_disocclusion_person_min_height", 1.0),
                                       declare_parameter<double>("track_disocclusion_person_max_height", 1.9)};
        disocclusion_person_footprint_ = {declare_parameter<double>("track_disocclusion_person_min_footprint", 0.3),
                                          declare_parameter<double>("track_disocclusion_person_max_footprint", 0.9)};
        // TRACK BREAKS. A walker's track is lost for a tick when its cluster is briefly missing or merged with a
        // neighbour's; the new track then repeats confirmation and the motion debounce (~1 s unpublished).
        // track_publish_coasting_ticks: a confirmed track published dynamic on its last tick keeps being published
        // (dynamic, at its KF prediction) for up to this many consecutive unmatched ticks. 0 = off (v1: never).
        publish_coasting_ticks_ = declare_parameter<int>("track_publish_coasting_ticks", 0);
        // track_publish_coasting_established (default false): coasting publication only for a track with established motion
        // (dynamic class, or dynamic on >= track_dynamic_sticky_frames of its sticky window) and not where a matched
        // track's footprint now is (20/11: with plain coasting 3 the persons found rose 82.3 -> 85.2% but FP +47%).
        publish_coasting_established_ = declare_parameter<bool>("track_publish_coasting_established", false);
        // track_publish_coasting_pd_ticks (default 0 = off): a confirmed STILL track of a movable class (potentially
        // dynamic) stays published as potentially_dynamic, at its last position, for up to this many consecutive
        // unmatched ticks. A still object cannot have gone anywhere because one scan missed it (occluded by a passer-by,
        // cluster merged or dropped for a tick); without it every missed tick is a missed PD (19/11 audit: coasting
        // = 8-20% of the lost PD rows on CODa).
        publish_coasting_pd_ticks_ = declare_parameter<int>("track_publish_coasting_pd_ticks", 0);
        // track_shape_assoc (default off): association of a STILL track against the ground it has occupied. A still
        // object seen from a moving robot shows a different part each scan (front, side, whole) and often arrives in
        // pieces, so the centre of its box jumps by up to half its length while the object does not move; the hard
        // gates on the centre (distance, implied speed, velocity direction, top height, size, natural motion) read
        // those jumps as motion and refuse the match, and the object is re-born as a new track without class (19/11
        // audit: 13-33 re-births per vehicle per CODa window, PD lost out of FOV mostly by re-birth). Here a still
        // track keeps the convex hull of the footprints it was matched with while still; a detection whose centre and
        // at least 3 of its 4 footprint corners lie within track_shape_assoc_margin of that hull is the same object
        // seen differently: those gates are skipped and the score uses distance 0 to the shape. A detection outside
        // the shape is gated as before. The hull is reset when the track moves, and when it would grow beyond
        // track_shape_assoc_max_length (the largest movable class: a bus).
        shape_assoc_ = declare_parameter<bool>("track_shape_assoc", false);
        shape_assoc_margin_ = declare_parameter<double>("track_shape_assoc_margin", 0.3);
        shape_assoc_max_length_ = declare_parameter<double>("track_shape_assoc_max_length", 12.0);
        // ...and only once the shape is settled (a still object, not a mover not yet declared dynamic): it grew less than
        // track_shape_settle_growth [m] over the last track_shape_settle_window [s]
        shape_settle_window_ = declare_parameter<double>("track_shape_settle_window", 1.0);
        shape_settle_growth_ = declare_parameter<double>("track_shape_settle_growth", 0.3);
        // SIZE GATE FOR LARGE MOVERS. The size gate (track_dynamic_constrain_size) keeps an unclassified object larger
        // than the target from ever being dynamic, so a car, cart or bus outside every camera FOV is never reported as
        // moving. track_size_gate_travel_window [s] (< 0 = off): an over-sized unclassified track passes the gate when,
        // over this window, (a) its displacement NOT explained by the sensor's own displacement is at least
        // track_size_gate_travel_min_dist (the centre of a wall or hedge seen side-on slides along WITH the robot), and
        // (b) its path is straight: net/path >= min(max, base + slope * footprint) -- the larger an object, the
        // straighter it moves, while a segmentation artifact's centre wanders back and forth.
        size_travel_window_ = declare_parameter<double>("track_size_gate_travel_window", -1.0);
        size_travel_min_dist_ = declare_parameter<double>("track_size_gate_travel_min_dist", 2.0);
        size_travel_straight_ = {declare_parameter<double>("track_size_gate_travel_straightness_base", 0.7),
                                 declare_parameter<double>("track_size_gate_travel_straightness_slope", 0.05),
                                 declare_parameter<double>("track_size_gate_travel_straightness_max", 0.95)};
        // track_size_gate_body_lengths (< 0 = off; needs track_size_gate_travel_window): the over-sized track passes as
        // soon as its ego-compensated travel within the window reaches this many of its OWN footprints (same
        // straightness test), instead of track_size_gate_travel_min_dist after a full window. Scale-free: a car has
        // moved once it has covered its own length; the centre of a partly seen static object slides by a fraction of it.
        size_travel_body_lengths_ = declare_parameter<double>("track_size_gate_body_lengths", -1.0);
        // MOTION PROVEN BY THE PATH (track_travel_proof_window [s], < 0 = off). Within the window the observed centre
        // has travelled, in the world frame AND net of the sensor's own displacement, at least
        // max(track_travel_proof_min_dist, track_travel_proof_body_lengths x the track's own remembered extent), along a
        // nearly straight path (net >= track_travel_proof_straightness x path length). A static object cannot do this
        // (its centre wanders within a fraction of its own size, or slides WITH the robot), so such a track is a mover
        // whatever the rules for unclassified objects say: it is exempt from the disocclusion block, the motion
        // consistency/birth-spot rules (C/N), the KF-confidence/point-vote corroboration, the size gate and the
        // consecutive-tick debounce (it still needs its KF speed above the dynamic bar on the current tick and track_travel_proof_min_coverage of the
        // window observed).
        travel_proof_window_ = declare_parameter<double>("track_travel_proof_window", -1.0);
        travel_proof_body_lengths_ = declare_parameter<double>("track_travel_proof_body_lengths", 1.0);
        travel_proof_min_dist_ = declare_parameter<double>("track_travel_proof_min_dist", 1.0);
        travel_proof_straightness_ = declare_parameter<double>("track_travel_proof_straightness", 0.8);
        // regular advance: at least this fraction of the window's ticks move at a speed within
        // [ratio, 1/ratio] x the median tick speed (a track hopping between static objects moves in jumps)
        travel_proof_step_ratio_ = declare_parameter<double>("track_travel_proof_step_ratio", 0.33);
        travel_proof_regular_frac_ = declare_parameter<double>("track_travel_proof_regular_frac", 0.7);
        // the window must be observed for at least this fraction of its length, with at least min_obs detections
        // (a vehicle passing the robot can stay in view for less than the window: lower these to let it prove motion)
        travel_proof_min_coverage_ = declare_parameter<double>("track_travel_proof_min_coverage", 0.8);
        travel_proof_min_obs_ = declare_parameter<int>("track_travel_proof_min_obs", 5);
        // PATH HISTORY OF THE OBJECT, NOT OF THE TRACK (-1 = off). A fragmenting object (a car splitting into pieces,
        // its centroid jumping) loses its track and gets a new one several times per passage (street: passages last 4 s
        // in median but the track on a vehicle is 1.6 s old in median), and each new track restarted the proof from zero,
        // so it never filled the window. A newborn track now takes over the path history of the track it replaces: the
        // nearest track (alive, or died within track_travel_proof_inherit_age s, coasted with its velocity) whose
        // predicted centre is within max(this, half the donor's extent) of the new detection and that was observed within
        // the age limit. The proof itself is unchanged (same window, coverage, straightness, distance): it is
        // measured on the object instead of on one of its fragments.
        travel_proof_inherit_min_dist_ = declare_parameter<double>("track_travel_proof_inherit_min_dist", -1.0);
        travel_proof_inherit_age_ = declare_parameter<double>("track_travel_proof_inherit_age", 1.0);
        // the newborn track also starts from the donor's velocity instead of zero (same object): otherwise its KF speed
        // needs several ticks to pass the dynamic bar, which the proof also requires
        travel_proof_inherit_velocity_ = declare_parameter<bool>("track_travel_proof_inherit_velocity", false);
        // MOTION-COHERENT GROUPS (-1 = off). One object seen in pieces (a car: a 2.7 m body plus a ~1 m end piece, LiDAR
        // only, no YOLO) gets one track per piece; no single-scan geometric rule tells those pieces from two different
        // objects that touch (merging them at the detector or by footprint lost pedestrians walking next to walls and
        // each other). Pieces of one rigid object MOVE TOGETHER: two matched, confirmed tracks both above the dynamic
        // speed bar, within half their summed extents + track_motion_group_gap of each other, with the same velocity
        // (difference <= max(track_motion_group_vel_tol, 30% of the speed)) and a constant distance (within
        // track_motion_group_rigid_tol of the distance when the pair started) for this many consecutive ticks form
        // a group. A group publishes ONE box (the union of its members, on the largest member's track id), and a path
        // proof (track_travel_proof_window) of any member counts for the group. A wall never qualifies (below the
        // speed bar); two pedestrians walking side by side can, then they publish one box only while they stay rigid.
        motion_group_ticks_ = declare_parameter<int>("track_motion_group_ticks", -1);
        motion_group_gap_ = declare_parameter<double>("track_motion_group_gap", 0.5);
        motion_group_vel_tol_ = declare_parameter<double>("track_motion_group_vel_tol", 0.4);
        motion_group_rigid_tol_ = declare_parameter<double>("track_motion_group_rigid_tol", 0.3);
        // CODa seq 0 (campus, people walking in pairs): grouping two classified persons cost 9 points of moving recall
        motion_group_person_veto_ = declare_parameter<bool>("track_motion_group_person_veto", true);
        // a detection the detector saw through a gap (both side edges occluded, dbscan_detector occlusion_edge_check)
        // cannot prove motion by its path: its centre slides with the viewpoint
        travel_proof_occlusion_veto_ = declare_parameter<bool>("track_travel_proof_occlusion_veto", false);
        // the point-shift veto (track_point_shift_veto) also cancels the proof. Default off: the point test cannot see
        // motion ALONG a surface (a car passing side-on lands its new points on its own old side: street vehicle
        // recall 67 -> 51 with this on), the very case the path proof exists for
        travel_proof_point_veto_ = declare_parameter<bool>("track_travel_proof_point_veto", false);
        // TWO-POINT INITIALISATION (track_two_point_init, default off). A new track has no velocity estimate (its KF
        // starts at v = 0), so the velocity-based checks on its SECOND observation (implied speed against the
        // prediction, velocity direction, natural-motion innovation) only test "is the object slower than the gate":
        // anything faster than ~3 m/s (a cyclist, a car) was re-born on every scan and never confirmed. With this on,
        // the second observation is checked only against the physical bound track_max_natural_motion_dist per scan,
        // and the KF velocity is then initialised from the two observations (variance 2 R / dt^2): from the third
        // observation on the usual gates test the innovation of a moving prediction, whatever the object's speed or size.
        two_point_init_ = declare_parameter<bool>("track_two_point_init", false);
        // MOTION ONLY AFTER LEAVING THE BIRTH SPOT (track_motion_min_net_footprints, < 0 = off). A track counts motion
        // evidence only once its observed centre has been, at least once, farther from where the track was born than
        // max(track_motion_min_net_floor, this many of its own footprints) (world frame, so ego-motion compensated).
        // The centre of a partly seen static object (a wall fragment, a parked car seen from a moving robot) wanders
        // within a fraction of its own footprint whatever its KF velocity says; a real mover leaves that zone.
        // Scale-free like track_size_gate_body_lengths: the same rule for a person and a car.
        motion_min_net_fp_ = declare_parameter<double>("track_motion_min_net_footprints", -1.0);
        motion_min_net_floor_ = declare_parameter<double>("track_motion_min_net_floor", 0.3);
        // PARTIAL-VIEW JITTER ALLOWANCE (track_jitter_footprint_scale, < 0 = off). The centre of a partly seen object
        // (one face of a car, a car split by a glass window) can jump by up to half its footprint from one scan to the
        // next while the object itself moves smoothly. The association gates that measure a jump against the
        // prediction (distance, implied speed, velocity direction, natural-motion innovation, per-scan displacement) first
        // subtract this allowance = scale * half the TRACK's footprint (the detection may be one fragment of it): ~0.15-0.3 m for
        // a person, ~2 m for a car. Replaces the fixed large-object gates (track_large_object_*) with one scale-free rule.
        jitter_fp_scale_ = declare_parameter<double>("track_jitter_footprint_scale", -1.0);
        // track_jitter_extent_memory [s] (<= 0 = off): the footprint in the allowance above is the LARGEST one the track
        // showed in this window, not the latest detection's. A car seen in pieces (1.3 m boxes of a 3.9 m car on the
        // street) gave a fragment-sized allowance (~0.65 m) instead of the ~2 m the rule is meant for, and its track
        // broke and respawned ~8 times per passage (velocity-direction / implied-speed gates).
        jitter_extent_memory_ = declare_parameter<double>("track_jitter_extent_memory", -1.0);
        // FRAGMENT MERGE (track_fragment_merge_margin [m], < 0 = off). A moving object can reach the tracker in several
        // clusters (a car split by its glass windows or by a parked car in front: 33% of the car frames on the Marina
        // di Pisa street bag, half of them with gaps > 2x the DBSCAN eps), and the track then follows whichever piece
        // wins, its centre jumping by metres. Before association, the detections whose centres lie inside the
        // predicted footprint (grown by this margin) of a confirmed track that is MOVING (KF speed >= the dynamic bar:
        // a wall or a parked car never absorbs a passer-by) are merged into one box, their points pooled. A piece
        // carrying a dynamic class other than the track's own is never absorbed.
        fragment_merge_margin_ = declare_parameter<double>("track_fragment_merge_margin", -1.0);
        // ORPHAN PIECES (track_absorb_pieces, default false). The association is one-to-one, so when an object reaches
        // the tracker in two pieces (a car split by its windows or dark paint: 32% of the moving-car scans on the Marina
        // di Pisa street) the track takes one and the other starts a NEW track (78% of the track births on moving cars).
        // After the assignment, a detection left unmatched joins the piece a track did take when the two form one rigid
        // body along the track's heading: union no longer than the track's remembered extent (track_jitter_extent_memory)
        // plus the partial-view allowance (track_jitter_footprint_scale), and no wider than the wider piece plus
        // track_absorb_pieces_lateral_margin. Two people side by side (too wide) or walking in file (too long for a
        // person's extent) stay apart; a piece carrying a dynamic class other than the track's own is never absorbed.
        absorb_pieces_ = declare_parameter<bool>("track_absorb_pieces", false);
        absorb_lateral_margin_ = declare_parameter<double>("track_absorb_pieces_lateral_margin", 0.3);
        // VEHICLE MEMORY (track_vehicle_memory, default false; 14/12, user: one box per vehicle from a size memory built over
        // several views). A vehicle reaches the tracker in pieces (glass, dark paint, occlusion, a low part split off) and the
        // pieces become tracks of their own: on CODa seq 10 the ID switches of the on-time scan leaf were two vehicles, one with
        // a 0.6 m fragment track riding inside a moving car for 11 s, one parked car carried by two alternating tracks.
        // Each track keeps the long/short side and long-axis yaw of the matched detections that carried a vehicle class
        // (track_vehicle_memory_classes) from the camera, i.e. the mask-backed views; its remembered footprint is the
        // track_vehicle_memory_quantile of the last track_vehicle_memory_views of them (>= 2 views, long side capped at
        // track_vehicle_memory_max_len), oriented along the KF velocity when the track moves (>= the dynamic bar), else along
        // the long axis of its longest view. Unlike track_fragment_merge_margin (moving tracks only, latest size, world-axis
        // footprint) it also holds for a still vehicle and survives partial views.
        //  (a) before association the detections whose centre lies inside that footprint (+ track_vehicle_memory_margin) of
        //      the predicted position are merged into one (>= 2 pieces); a piece carrying another dynamic class (a person
        //      next to a car) is never taken, nor a piece longer than the footprint;
        //  (b) a confirmed track whose position stays inside the footprint of another track with memory, with no other
        //      dynamic class and no larger than it, for track_vehicle_memory_dup_ticks consecutive ticks (one of the two
        //      matched on each of them: two tracks taking turns on one parked car count too) is a duplicate of the same
        //      vehicle: a piece (< 60% of the remembered length) is retired, between two vehicle-sized tracks the one with fewer
        //      hits (the other keeps its id and takes its class if it had none). 0 = (b) off.
        veh_mem_ = declare_parameter<bool>("track_vehicle_memory", false);
        {
            const auto v = declare_parameter<std::vector<std::string>>("track_vehicle_memory_classes", std::vector<std::string>{"car", "truck", "bus"});
            veh_mem_classes_ = std::set<std::string>(v.begin(), v.end());
            // 15/12 (VM diagnosis: ~3000 merges per run on 10_w1, moving pedestrians out of FOV lost): a view longer than its
            // class can be (same table as the detector's cut gate) is an over-merged cluster, not the vehicle; it is not
            // remembered, and the footprint never exceeds the class length
            const auto cap = declare_parameter<std::vector<double>>("track_vehicle_memory_class_max_len", std::vector<double>{5.5, 12.0, 14.0});
            for (size_t i = 0; i < v.size() && i < cap.size(); ++i) veh_mem_cap_[v[i]] = cap[i];
        }
        veh_mem_views_ = declare_parameter<int>("track_vehicle_memory_views", 20);
        veh_mem_quantile_ = declare_parameter<double>("track_vehicle_memory_quantile", 0.8);
        veh_mem_max_len_ = declare_parameter<double>("track_vehicle_memory_max_len", 14.0);
        veh_mem_margin_ = declare_parameter<double>("track_vehicle_memory_margin", 0.3);
        veh_mem_dup_ticks_ = declare_parameter<int>("track_vehicle_memory_dup_ticks", 3);
        // VEHICLE BOX COMPLETION (track_vehicle_box, default false; 23/12): only on the published ObstacleArray and its box
        // markers, see sins/vehicle_box.hpp. /sins/tracker/tracks keeps the tracks' own boxes (dbscan_detector_node reads it).
        vehicle_box_ = declare_parameter<bool>("track_vehicle_box", false);
        vehicle_box_fit_ = declare_parameter<bool>("track_vehicle_box_fit", false);      // L-shape refit on this scan's cluster points
        vehicle_box_reach_ = declare_parameter<bool>("track_vehicle_box_reach", false);  // + length along the visible flank (needs _fit)
        vehicle_boxes_.unite = declare_parameter<bool>("track_vehicle_box_unite", false);
        // [m] 0 = off (23/12): a STILL obstacle of a vehicle class is published only once its box has been at least this long. A thin fixed
        // object at the image edge takes "truck" on a few wrong votes, then leaves the view, where nothing can clear the class. Output only.
        vehicle_min_length_ = declare_parameter<double>("track_vehicle_min_length", 0.0);
        // [m] 0 = off (24/12): a STILL obstacle of a two-wheeler class taller than this is not published: a bicycle, motorcycle or scooter without
        // its rider stays below ~1.4 m, a sign post beside parked ones does not. Output only.
        bike_max_height_ = declare_parameter<double>("track_bike_max_height", 0.0);
        // [share] 0 = off (24/12): a DYNAMIC box that claims to have left its place in the last second (speed x 1 s > its longest side) while at
        // least this share of its points already had a point in the scan 1 s earlier is a piece of static structure whose visible part slides
        // as the robot passes: unclassified -> not published, classified -> potentially dynamic. Output only. Needs /sins/lidar/above_ground.
        occupied_share_ = declare_parameter<double>("track_occupied_share", 0.0);
        // [share] 0 = off (24/12): "the place was seen empty". An unclassified track that passes every motion test may still be held back by the
        // disocclusion check (background revealed behind a mover) or by the person-size gate. In the scan taken when the box was one length back
        // (0.5-3 s) a revealed background was HIDDEN and a sliding piece of wall was already THERE, while the place a real mover has just reached was
        // EMPTY: the sensor saw past it. When at least this share of its points was seen empty on as many ticks in a row as the track needs to be
        // called dynamic, neither check holds it back. Needs /sins/lidar/above_ground and /sins/lidar/range_image.
        free_share_ = declare_parameter<double>("track_free_before_share", 0.0);
        // track_free_before_scans (default false; 30/12): HOW "seen empty" is measured. false: one scan, one body length back, a point hidden from it counts as
        // not empty. true: the scans 1, 2 and 3 s earlier; in each only the points it could tell (seen past, or a return where the point is) are counted, and it
        // answers if it tells at least 30% of them (4 at least); the best answer is taken: the place was empty at SOME time. Judged on raw scans, boxes on
        // things that stand still were "empty" for the first measure and "occupied" for this one.
        free_scans_ = declare_parameter<bool>("track_free_before_scans", false);
        // false = off (24/12): the sensor, floor and camera poses of a tick are the robot's pose AT THE SCAN'S STAMP, not the latest one received. The
        // latest one is already the next scan's when the tick runs late, so the result depended on the machine's timing. No waiting: when the pose
        // at the stamp is not there, the latest one is used and counted in the log.
        pose_at_stamp_ = declare_parameter<bool>("track_pose_at_scan_stamp", false);
        // DISPLACEMENT-CONFIRMED SPEED (track_motion_consistency_window [s], < 0 = off). The KF speed of a static
        // object seen in part from a moving robot settles at a few tenths of m/s (its centre wanders), enough to pass
        // track_dynamic_speed_thresh; a mover's observed centre actually covers its speed x time. A tick counts as
        // motion evidence only if the net displacement of the observed centre over the last window (world frame,
        // at least half the window covered) is >= track_motion_consistency_ratio x KF speed x elapsed time.
        motion_cons_window_ = declare_parameter<double>("track_motion_consistency_window", -1.0);
        motion_cons_ratio_ = declare_parameter<double>("track_motion_consistency_ratio", 0.5);
        // track_inherit_motion_dist [m] (< 0 = off): a new track born within this distance of the KF prediction of a
        // track that was published dynamic and is now unmatched, or died less than track_inherit_motion_age s ago,
        // takes over its motion state (confirmed, dynamic streak/history, KF velocity, speed history); an unmatched
        // donor is retired so the same object is not reported twice.
        inherit_motion_dist_ = declare_parameter<double>("track_inherit_motion_dist", -1.0);
        inherit_motion_age_ = declare_parameter<double>("track_inherit_motion_age", 1.0);
        // INHERITANCE GUARDS (default off). An heir is published dynamic from its first tick, so a static piece born
        // near a moving object (a pole, a parked bike or car the person walks past) inherits a motion it does not
        // have: on the Marina di Pisa street (robot still) inheritance 0.6 m / 0.5 s added +11% person FP with the
        // same TP (lab 17/11). track_inherit_motion_size_check: the donor must pass the association size gate
        // against the heir's detection (track_max_size_diff), i.e. be the same body. track_inherit_motion_probation
        // [s] (< 0 = off): after this time the heir's observed centre must have moved at least
        // track_inherit_motion_probation_ratio x inherited speed x elapsed time from its birth point, otherwise the
        // inherited state (dynamic streak/history, speed history, consistency history, velocity) is dropped and the
        // track has to earn its motion like any new one.
        inherit_size_check_ = declare_parameter<bool>("track_inherit_motion_size_check", false);
        // EXIT CLASS HEIR (track_exit_class_heir_dist [m], < 0 = off; 7/12, post paper-v2). A track that carries a movable
        // YOLO class and is lost after leaving the camera FOV (unmatched, coasting or just dead) is often replaced by a NEW
        // track born on the same object, which has no class and is therefore held static (CODa: 7-27% of the exit losses,
        // jo_sim limitations_5dec.md). Here a new track that is born OUTSIDE every camera FOV, from a detection without a
        // class, within this distance of the last observed position of such a track, at most track_exit_class_heir_age s
        // after that observation and passing the outside-FOV size gate, inherits ONLY the class (so it can be PD instead
        // of static). Association, identity, motion state and confirmation are untouched (unlike track_reacquire_radius).
        // An alive donor is retired so the object is not reported twice. Class-agnostic: the class comes from the camera.
        exit_class_heir_dist_ = declare_parameter<double>("track_exit_class_heir_dist", -1.0);
        exit_class_heir_age_ = declare_parameter<double>("track_exit_class_heir_age", 2.0);
        inherit_probation_ = declare_parameter<double>("track_inherit_motion_probation", -1.0);
        inherit_probation_ratio_ = declare_parameter<double>("track_inherit_motion_probation_ratio", 0.5);
        // OUT-OF-FOV RE-ACQUISITION (track_reacquire_radius, < 0 = off; 27/11, post paper-v1). After the global
        // assignment, a track worth keeping (confirmed, and classified with a movable class or published dynamic)
        // that is unmatched this tick and predicted OUTSIDE every camera FOV gets a second chance on the detections
        // nobody took: the nearest one within track_reacquire_radius + track_reacquire_speed x (time since its last
        // observation), capped at track_reacquire_max_radius, measured from the closer of its KF prediction and its
        // last observation (the object may have stopped), with the outside-FOV size gate. Without this, on the
        // unseen CODa windows 72% of the losses after a camera exit happened with the object still there: a new
        // unclassified track born on it (38%), a detection left without a track (16%), the old track unpublished or
        // pulled > 1 m away (19%); the new track restarts with no class and no history and is not published.
        // Class-agnostic: one radius and one reach speed for every object; physical meaning: how far an object
        // can have moved while unseen. Outside the FOV only (inside, YOLO re-establishes identity).
        reacquire_radius_ = declare_parameter<double>("track_reacquire_radius", -1.0);
        reacquire_speed_ = declare_parameter<double>("track_reacquire_speed", 1.5);
        reacquire_max_radius_ = declare_parameter<double>("track_reacquire_max_radius", 2.5);
        // diagnostic only (27/11): tick-timing report every N ticks (default 50 = previous behaviour); 1 = every tick
        tick_report_every_ = std::max<int64_t>(1, declare_parameter<int64_t>("tick_report_every", 50));
        disocclusion_travel_window_ = declare_parameter<double>("track_disocclusion_travel_window", -1.0);
        disocclusion_travel_min_dist_ = declare_parameter<double>("track_disocclusion_travel_min_dist", 1.5);
        disocclusion_travel_min_straightness_ = declare_parameter<double>("track_disocclusion_travel_min_straightness", 0.8);

        // Dynamic-class whitelist (v1's own yoloDynamicClasses_, see dynamicDetector.cpp's own ingestion filter
        // — a detection whose class isn't in this list is never even considered a "YOLO candidate" there). v1
        // default reused as-is. v2's best_class/class_votes (SEMANTIC CLASS, see the file header) vote on and
        // display ANY class YOLO reports — richer than v1's plain boolean is_yolo_candidate — but everywhere
        // that class evidence is used as "potentially-dynamic" EXEMPTION (static-track-death below, the
        // potentially_dynamic label itself, the dynamic_constrain_size_ gate, and the classified-track fast
        // paths for confirmation/dynamic-label-debounce) now goes through isDynamicClass() first, so a
        // correctly-recognized but definitely-static object (e.g. "chair", "tv") behaves exactly as it would
        // if YOLO had never classified it at all — same as v1. The association loop's own ID-swap guard
        // (class_match_bonus_/class_continuity_weight_ below) deliberately stays class-agnostic: avoiding an
        // identity swap between two DIFFERENT recognized objects is useful regardless of whether either one's
        // class is in this whitelist, and v1 has no equivalent concept to match against there anyway (it never
        // carried a specific class string per track to begin with).
        {
            const auto v = declare_parameter<std::vector<std::string>>("track_semantic_dynamic_classes",
                {"person", "car", "bus", "truck", "motorbike", "bicycle", "dog", "cat", "horse", "cow", "sheep"});
            semantic_dynamic_classes_ = std::set<std::string>(v.begin(), v.end());
        }

        // Static-track death (v1's own "suppress stationary non-YOLO tracks" trigger, see the file header): a
        // CONFIRMED track with no semantic evidence of being a potentially-dynamic-WHITELISTED class (see
        // isDynamicClass() above) and below track_stationary_speed_thresh is not published — v1's exact rule,
        // "kept alive internally so it re-enters the output immediately if it starts moving again".
        // track_publish_stationary escapes the whole rule (publish static tracks too, v1's trackSteadyObjects_).
        // track_stationary_max_ticks is the one thing v1 does NOT do: after this many CONSECUTIVE suppressed
        // ticks the track is actually deleted (not just hidden) — this detector exists to find
        // dynamic/potentially-dynamic objects, so an object that settles for good should stop costing a track
        // slot and an id, not linger forever the way v1's own tracks do.
        track_publish_stationary_ = declare_parameter<bool>("track_publish_stationary", false);
        // diagnostic only (default off): log every confirmed, unclassified, moving (KF speed >= the dynamic bar)
        // track that is NOT labelled dynamic this tick, with the motion-evidence flags that held it back
        log_motion_block_ = declare_parameter<bool>("track_log_motion_block", false);
        // diagnostic: one CSV row per track per tick (every track, also unconfirmed/missed/suppressed) to this file; "" = off
        {
            const auto path = declare_parameter<std::string>("track_debug_csv", "");
            if (!path.empty()) {
                dbg_csv_ = std::fopen(path.c_str(), "w");
                if (dbg_csv_) setvbuf(dbg_csv_, nullptr, _IOLBF, 0);
                if (dbg_csv_) std::fprintf(dbg_csv_, "t,id,x,y,ox,oy,confirmed,matched,hits,missed,speed,dyn_ticks,confirm_ticks,"
                                                     "speed_ok,kf_conf,vote,disocc,size_ok,sticky,fov,cls,status,sx,sy,sz,"
                                                     "vote_ratio,left_ok,cons_ok,large_travel,motion_ev,pm_dist,pm_dt,pm_frac,pm_n,free,free_ticks,long_moved,natural,"
                                                     "cls_from,cls_ev,cls_seen,cls_lost,lost_ago,pending,motion_ticks,motion_pd,motion_pd_lost,why\n");
            }
        }
        track_stationary_max_ticks_ = declare_parameter<int>("track_stationary_max_ticks", 50);

        // First-classification debounce (no v1 equivalent — see voteClass()'s own comment): how many CONSECUTIVE
        // ticks the SAME class must be voted before a track that has never been classified gets best_class set
        // for the first time at all. 1 = no debounce (old behavior, immediate). Guards against a single
        // contaminated tick (e.g. dbscan_detector_node's own nested-cluster merge briefly fusing a person with
        // nearby static clutter) painting a long-lived static track with a passing person's class.
        first_class_confirm_ticks_ = declare_parameter<int>("track_first_class_confirm_ticks", 2);
        // false: any weak (pixel-fallback) vote restarts the strong-evidence streak of an established still track;
        // true: only a vote for a DIFFERENT class does (see voteClass)
        first_class_weak_keeps_streak_ = declare_parameter<bool>("track_first_class_weak_keeps_streak", false);
        // Established-track motion corroboration (no v1 equivalent — see voteClass()'s own comment): a track
        // with at least this many matched hits (and still unclassified) uses its own debounce window
        // (track_first_class_established_confirm_ticks) and additionally requires NET displacement across
        // that whole window to clear track_first_class_min_jump (reusing min_natural_motion_dist_'s own "is
        // this real motion" bar for consistency) before accepting the class — this displacement check, not a
        // longer tick count, is what actually distinguishes real directed walking from centroid jitter now
        // that the upstream root cause (a bad leaf occasionally bleeding into nearby static clutter — see
        // preprocessing_node's own yolo_leaf_valley_fraction/yolo_leaf_depth_tolerance) is fixed at the source.
        first_class_established_hits_ = declare_parameter<int>("track_first_class_established_hits", 10);
        first_class_established_confirm_ticks_ = declare_parameter<int>("track_first_class_established_confirm_ticks", 2);
        first_class_min_jump_ = declare_parameter<double>("track_first_class_min_jump", 0.08);
        // ...unless the class comes from depth-corroborated (depth-leaf-direct) evidence on this many CONSECUTIVE
        // votes (5 = 0.5 s at 10 Hz): then a standing person can be classified without moving. See voteClass().
        first_class_static_confirm_ticks_ = declare_parameter<int>("track_first_class_static_confirm_ticks", 5);
        // In-FOV semantic decay only counts a tick when the track's projected centre is at least this fraction
        // of the image size away from the border (see decaySemanticEvidence()).
        decay_fov_border_frac_ = declare_parameter<double>("track_decay_fov_border_frac", 0.10);
        // ...within that border band the same absence-of-evidence streak clears the class after this many ticks
        // instead (1.5 s: enough for a person to cross the band, not for clutter sitting in it).
        max_non_yolo_fov_border_frames_ = declare_parameter<int>("track_max_non_yolo_fov_border_frames", 15);
        // Class handover (see handOverClass()): a new track born within this distance [m] of a classified track's
        // prediction, from a detection that track passed over, inherits its class if within this window [s] the
        // classified track gives the class up or dies.
        class_handover_dist_ = declare_parameter<double>("track_class_handover_dist", 0.5);
        class_handover_window_ = declare_parameter<double>("track_class_handover_window", 3.0);
        // Class memory of still objects (0 = off): a strong (depth-leaf) vote of a dynamic class on a STILL track
        // leaves an anchor at that spot; a still track there inherits the class once the anchor has
        // track_class_anchor_min_votes votes, until track_class_anchor_ttl seconds pass with no new vote. A parked
        // object does not move, so its identity at that spot holds between sparse YOLO sightings (far objects:
        // one vote every ~2 s) and across track fragmentation; anchors only come from still tracks, so a person
        // walking past a static object never leaves one there.
        {   // per-class minimum height for the LiDAR-only fallback (dbscan_detector_node's yolo_class_min_height_*)
            const auto cls = declare_parameter<std::vector<std::string>>("track_class_min_height_classes", std::vector<std::string>{});
            const auto hgt = declare_parameter<std::vector<double>>("track_class_min_height_values", std::vector<double>{});
            for (size_t i = 0; i < std::min(cls.size(), hgt.size()); ++i) class_min_height_[cls[i]] = hgt[i];
        }
        classified_corroboration_min_size_ = declare_parameter<double>("track_classified_corroboration_min_size", 0.0);
        // true: EVERY classified track needs KF-confidence or point-vote corroboration to be dynamic (outdoors far
        // still objects are seen in part and their cluster centre slides with the viewpoint, whatever their size)
        classified_corroboration_all_ = declare_parameter<bool>("track_classified_corroboration_all", false);
        // LiDAR-only semantic fallback (a LiDAR box projected onto the raw 2D YOLO boxes, see pixelCandidates): off
        // when the leaves already reach beyond the depth range (masks + LiDAR points) and its monocular box overlap
        // only adds wrong classes (outdoors: a bollard next to the many small boxes of a bike rack)
        lidar_fallback_ = declare_parameter<bool>("track_lidar_fallback", true);
        class_anchor_ttl_ = declare_parameter<double>("track_class_anchor_ttl", 0.0);
        class_anchor_min_votes_ = declare_parameter<int>("track_class_anchor_min_votes", 2);
        class_anchor_radius_ = declare_parameter<double>("track_class_anchor_radius", 0.6);
        // Anchor as a stand-in for a LOST class carrier, never a second one (default false = as before). true: the
        // anchor remembers the track that voted last (its carrier); while the carrier is alive and within
        // track_class_anchor_radius of the anchor, the anchor gives its class to no other track (one object, one
        // classified track: pieces next to a standing person or a parked car stay unclassified); when the carrier
        // leaves the radius the object has gone from that spot and the anchor is erased; only when the carrier dies
        // on the spot (occlusion, lost fragment) the anchor stays valid for track_class_anchor_ttl, as before.
        class_anchor_carrier_ = declare_parameter<bool>("track_class_anchor_carrier", false);
        // A class held in memory must have been recognised in a minimum share of the looks (0 = off, as before; 29/12). The memory of
        // a place counts as evidence of the class even while the camera looks there and YOLO sees nothing, so it gives back a
        // class that the decay has just cleared, and once out of view the class stays until the track dies. Every new YOLO image with the
        // track in it is a look, a 2D box of the same kind on it a hit (see countLook). From track_class_recognition_min_looks
        // looks on, with fewer hits than this share: the place neither holds nor gives the class (its memory there is void), and an object
        // leaving the image without evidence loses it. Fewer looks: as before.
        class_rec_min_share_ = declare_parameter<double>("track_class_recognition_min_share", 0.0);
        // track_class_carry_min_seen (default 0 = off; 2/1/2027): in the images a class that YOLO does not confirm is cleared after
        // track_max_non_yolo_in_fov_frames scans, out of them nothing can clear it any more. So an object leaves the images with its class
        // only if at least this many scans gave it a YOLO box: one or two boxes of somebody else would otherwise last until the track dies.
        class_carry_min_seen_ = declare_parameter<int>("track_class_carry_min_seen", 0);
        // track_coast_needs_motion (default false; 30/12): a track not seen is carried on with its KF velocity. On a still object seen in pieces
        // that velocity is the slide of the box centre, not a motion: a parked truck seen three times, then hidden behind another track (its misses
        // do not count), was carried 10 m in 7 s and matched to foliage there. True: an unseen confirmed track is carried on only if its motion is proven,
        // that is published dynamic at its last match, or moved away from its birth spot as far as its speed says (track_motion_min_net_* and
        // track_motion_consistency_*); otherwise it is looked for where it was, with the uncertainty growing as before. An unconfirmed track has not
        // had the time to prove anything and dies after a few misses: as before (on dev, 228 of the 279 scans in which a walking person would
        // have been held wrongly were of unconfirmed tracks).
        coast_needs_motion_ = declare_parameter<bool>("track_coast_needs_motion", false);
        // track_coast_no_acceleration (default false = as before; 1/1/2027): the last acceleration, taken from box centres that jitter, was applied at
        // every prediction of a track not seen, so its speed grew with no observation (up to 10 m/s in a room). True: it goes on at its last speed.
        coast_no_acc_ = declare_parameter<bool>("track_coast_no_acceleration", false);
        // track_kf_constant_velocity (default false = constant acceleration, as before; 1/1/2027): the same filter without the acceleration state.
        kf_cv_ = declare_parameter<bool>("track_kf_constant_velocity", false);
        // track_return_not_where_stood (default false; 1/1/2027): a track not seen for a while was given any box near its prediction, also a thing that had
        // stood there while the track itself was being seen elsewhere, and kept the class person on it. That box cannot be the object that comes back.
        // track_class_doubt_low_return (default false): a track with a movable class that comes back under half its own height is not potentially dynamic
        // by its class until the box is back to half or YOLO gives a class again.
        // track_inherit_motion_class (default false; 1/1/2027): a new track that takes over the motion of an unmatched one (track_inherit_motion_dist) retires it,
        // and the class was lost with it: a person became a thing without a class. True: the class passes with the motion.
        inherit_class_ = declare_parameter<bool>("track_inherit_motion_class", false);
        return_not_stood_ = declare_parameter<bool>("track_return_not_where_stood", false);
        doubt_low_return_ = declare_parameter<bool>("track_class_doubt_low_return", false);
        // track_stay_if_occupied (default false; 30/12): two tracks compete for one object, one takes its box and the other, left without, was matched
        // to a different object metres away. The object is still there, so its track has no reason to leave. True: a confirmed track that is not published
        // dynamic is not matched to a box that does not touch its last one (centres farther apart than half the two longest sides together, and than 0.5 m)
        // while another box of this scan stands on its place (centre within half its longest side, at least 0.3 m, of its last observation). It counts a miss.
        // The two distances are those with which the hops were counted (jo_sim eval/scripts/analysis/fragments/hop_hop.py), not tuned.
        stay_if_occupied_ = declare_parameter<bool>("track_stay_if_occupied", false);
        class_rec_min_looks_ = declare_parameter<int>("track_class_recognition_min_looks", 10);
        // Height term of the association (see the candidate loop): penalty per metre of difference between the
        // candidate's box top and the track's smoothed top, hard reject beyond track_max_top_diff, active once the
        // track has track_height_min_samples matched ticks; the smoothing is an EMA with this alpha.
        w_height_ = declare_parameter<double>("track_match_height_weight", 0.5);
        max_top_diff_ = declare_parameter<double>("track_max_top_diff", 1.0);
        height_min_samples_ = declare_parameter<int>("track_height_min_samples", 5);
        // > 0 (default -1 = off, 23/11): a candidate whose top is LOWER than the track's, within this radius [m] of the
        // track's last observed centre, gets no height reject and no height penalty: a person crouching or sitting keeps
        // the footprint and the place, only the top drops (lab seq 1950: a crouch 1.7 -> 0.8 m re-born the track as static).
        // Clutter that a track could slide onto stands BESIDE the object, not on its own last centre.
        height_same_place_r_ = declare_parameter<double>("track_height_drop_same_place_radius", -1.0);
        // > 0 (default -1 = off, 23/11): a confirmed track that never showed motion (no dynamic class, never published
        // dynamic, empty dynamic history) re-acquires only within max(this radius, half its footprint) [m] of its last
        // observed centre. Physical: a still object does not move; lab seq 1950 / CODa: a static neighbour track whose
        // object lost its cluster took over a passing person's cluster 1.3 m away (pre-existing-track takeovers 14 -> 27).
        static_anchor_r_ = declare_parameter<double>("track_static_anchor_radius", -1.0);
        // ABLATION switches (default false, 25/11; for the paper's leave-one-out only, never in a profile):
        // track_ablate_occlusion_explained: a miss is never excused by an occluder on the ray (isOcclusionExplained off);
        // track_ablate_persistence: no persistence outside the camera FOV: classified tracks get the plain missed budget
        // and the class decays everywhere as it does inside the FOV (with no YOLO outside, it is lost there).
        ablate_occlusion_explained_ = declare_parameter<bool>("track_ablate_occlusion_explained", false);
        ablate_persistence_ = declare_parameter<bool>("track_ablate_persistence", false);
        // >= 0 (default -1 = off, 24/11): a detection whose centre lies inside the predicted box (+ this margin [m]) of a
        // confirmed MOVING track (published dynamic or dynamic class) and is smaller than it is a PIECE of that object:
        // (1) it may associate to the track with the centre-based hard gates waived (like track_shape_assoc), and
        // (2) if unmatched it spawns no new track. CODa seq 10 (24/11): a missed vehicle holds ~6 debug tracks of pieces
        // (1.6 x 0.3 m, static or re-born every scan) while the whole-vehicle track coasts unmatched 27% of the time.
        extent_assoc_margin_ = declare_parameter<double>("track_extent_assoc_margin", -1.0);
        // ...and the reject applies only when the candidate lies within this radius [m] of a moving confirmed track's
        // prediction (published dynamic or of a dynamic class): it blocks the takeover, not a still object's own sliding
        // centroid (first version without it, chain E 0_w1: -9 MOTA, static tracks re-born on every partial view).
        static_anchor_claim_r_ = declare_parameter<double>("track_static_anchor_claim_radius", 1.0);
        height_ema_alpha_ = declare_parameter<double>("track_height_ema_alpha", 0.3);
        // Output box completion for "person" tracks (see completePersonBox()).
        person_box_completion_ = declare_parameter<bool>("track_person_box_completion", true);
        floor_frame_ = declare_parameter<std::string>("floor_frame", "base_footprint");
        person_min_height_ = declare_parameter<double>("track_person_min_height", 1.7);   // [m]
        person_ray_offset_ = declare_parameter<double>("track_person_ray_offset", 0.07);  // [m]

        // Class-conflict guard against ID swaps (v1's own match_yolo_class_consistency_weight /
        // yolo_track_assoc_bonus, brought back specifically for this — see the association loop): a candidate
        // pairing a detection classified as X against a track already carrying a DIFFERENT class is a HARD reject
        // (not just a penalty), and a pairing where they AGREE gets a bonus so it wins the global assignment over
        // an unclassified competitor at similar distance.
        class_match_bonus_ = declare_parameter<double>("track_class_match_bonus", 0.25);  // v1: yolo_track_assoc_bonus
        // Extra guard for the far more common case: this tick's TRUE match for a classified track is itself
        // unclassified (YOLO doesn't refine every tick). See the association loop's own comment. FOV-gated per
        // v1's own matchYoloClassConsistencyWeight_ (which only penalizes when the predicted box is actually
        // inside the camera FOV — outside it, YOLO cannot confirm anything anyway, so absence of evidence isn't
        // suspicious there and this term is simply not applied, see the association loop).
        class_continuity_weight_ = declare_parameter<double>("track_class_continuity_weight", 0.5);
        // Camera-only fragment guard (see the association loop): a candidate with NO LiDAR point (provenance mask
        // without "L") is dropped for a track that also has a LiDAR-backed candidate within this distance [m] of
        // it this tick — the two are one object split by the fusion, and the camera-only half is YOLO-mask depth
        // that landed on the background. 0 disables.
        camera_fragment_dist_ = declare_parameter<double>("track_camera_fragment_dist", 0.6);
        // Class ownership guard (see the association loop): a detection carrying a class is kept from any
        // unclassified track that scores it lower than the best track already classified with that class.
        class_ownership_ = declare_parameter<bool>("track_class_ownership", true);
        // Diagnostics, output only (default false): the reason of every label in the marker text and, in the periodic log, how many per reason.
        // The same word is the last column of track_debug_csv, for every track and scan. See whyStatus().
        debug_pd_ = declare_parameter<bool>("track_debug_pd", false);
        followed_ownership_ = declare_parameter<bool>("track_followed_ownership", false);   // see its own block in onFused()

        // Velocity-direction gate + soft penalty (v1: computeVelocityDirectionError/passesVelocityDirectionGate),
        // ported per explicit request — a candidate whose IMPLIED motion (from the track's last raw observation
        // to this candidate) points in a very different direction (or magnitude) than the KF's own PREDICTED
        // velocity is suspicious, independent of and complementary to the position/size/IoU/class terms above.
        // v1 has FIVE threshold tiers (Confirm/Tracked x normal/"Dynamic" + a separate outside-FOV-Confirm one);
        // collapsed here to THREE for a sane param surface: a strict tier for a not-yet-confirmed track, a
        // looser one once confirmed (v1's own "Tracked" is looser than "Confirm" — an established track earns
        // more benefit of the doubt), and a single further-relaxed tier applied whenever EITHER side carries
        // semantic evidence (v1's "Dynamic" variants: a YOLO-confirmed object, e.g. a person, can legitimately
        // change direction more abruptly than a generic physics prior expects) OR the predicted position is
        // outside every camera's FOV (v1's own outside-FOV allowance — LiDAR-only tracking there is noisier,
        // and a genuine sharp turn is harder to tell from that noise).
        match_veldir_weight_ = declare_parameter<double>("track_match_veldir_weight", 0.12);  // v1: matchVelocityDirectionScoreWeight_
        max_veldir_error_unconfirmed_ = declare_parameter<double>("track_max_veldir_error_unconfirmed", 1.20);  // v1: maxVelocityDirectionErrorConfirm_
        max_veldir_error_confirmed_ = declare_parameter<double>("track_max_veldir_error_confirmed", 2.50);      // v1: maxVelocityDirectionErrorTracked_
        max_veldir_error_relaxed_ = declare_parameter<double>("track_max_veldir_error_relaxed", 3.00);          // v1: the "Dynamic"/outside-FOV tiers, collapsed
        // [m] no hard velocity-direction rejection for a candidate this close to the KF prediction (see the
        // association loop): ~half a person's width, the centroid shift between a partial and a full box of
        // the same object.
        veldir_gate_min_innovation_ = declare_parameter<double>("track_veldir_gate_min_innovation", 0.30);

        // LiDAR-only-outside-FOV association relaxation (v1: isLidarOnlyOutsideFovAssociation + the
        // outside-FOV-specific gates/bonuses) — ported per explicit request. When BOTH the predicted and the
        // current position are outside every camera's FOV AND neither the track nor this tick's detection
        // carries any semantic evidence (a classified pairing already has its own, separate FOV-aware handling
        // above), this is pure LiDAR-only tracking: DBSCAN's cluster centroid is noisier there (no camera
        // corroboration), so v1 trades a WIDER position/size tolerance for a NARROWER speed tolerance (a large
        // IMPLIED speed is more likely a bad match than genuine fast motion in this noisier regime) plus a
        // stability bonus so a legitimate track doesn't lose its identity to ordinary centroid jitter. v1's own
        // numbers are relative to ITS OWN (much smaller, fixed-dt) base gates; the values below instead keep
        // v1's RATIOS (~2.4x wider distance, ~0.5x narrower speed, ~1.4x wider size) applied to this file's own
        // (real-dt, already-recalibrated-against-the-bag) base gates, documented per-field below.
        outside_fov_max_match_dist_ = declare_parameter<double>("track_outside_fov_max_match_dist", 3.5);   // v1 ratio: ~2.4x track_max_match_dist
        outside_fov_max_match_speed_ = declare_parameter<double>("track_outside_fov_max_match_speed", 4.0); // v1 ratio: ~0.5x track_max_match_speed (TIGHTER, not looser)
        outside_fov_max_size_diff_ = declare_parameter<double>("track_outside_fov_max_size_diff", 1.2);     // v1 ratio: ~1.4x track_max_size_diff
        outside_fov_confirmed_bonus_ = declare_parameter<double>("track_outside_fov_confirmed_bonus", 0.75); // v1: outsideFovConfirmedAssocBonus_ (same value — pure score-space bonus, scale-independent)
        outside_fov_tentative_bonus_ = declare_parameter<double>("track_outside_fov_tentative_bonus", 0.35); // v1: outsideFovTentativeAssocBonus_

        // Natural-motion gate (v1: isNaturalMotion, ported per explicit request) — guards a track's very FIRST
        // few matches, before it has any identity evidence of its own: not yet confirmed AND not semantically
        // classified. Three checks against a candidate: (1) inside a camera's FOV, the implied move must clear
        // a minimum (near-zero motion proves nothing about identity yet, unless track_publish_stationary says
        // keep it anyway) — NOT required outside FOV, where even real motion can be tiny between ticks;
        // (2) the move must never exceed an outright-implausible maximum, any FOV; (3) the KF's own innovation
        // (distance from the PURE prediction) must stay within an adaptive bound, tighter inside FOV than out.
        // v1's own values are physical per-tick distances at a comparable (~10Hz) tick rate and this file's KF
        // now matches v1's real process-noise numbers (see below), so these are v1's raw values, not a ratio.
        min_natural_motion_dist_ = declare_parameter<double>("track_min_natural_motion_dist", 0.08);  // v1: minNaturalMotionDist_
        max_natural_motion_dist_ = declare_parameter<double>("track_max_natural_motion_dist", 1.50);  // v1: maxNaturalMotionDist_
        max_natural_innovation_ = declare_parameter<double>("track_max_natural_innovation", 0.60);               // v1: maxNaturalInnovation_
        max_natural_innovation_outside_fov_ = declare_parameter<double>("track_max_natural_innovation_outside_fov", 1.00);  // v1: maxNaturalInnovationOutsideFov_
        // Large-object association gates (default off). Every gate above is sized for people (8 m/s implied speed,
        // 4 m/s outside FOV, 0.6 m innovation and 1.2 m/s velocity error before confirmation): a car passing at
        // 5-14 m/s is rejected tick after tick and re-born as a new unconfirmed track (Marina di Pisa "street":
        // 94% of moving-vehicle rows have a cluster, 20% a track). A pairing whose track AND detection both have a
        // footprint >= track_large_object_footprint gets the wider bounds below; the size gate on "dynamic"
        // (track_size_gate_travel_window) still decides whether such an object is published as moving.
        large_object_footprint_ = declare_parameter<double>("track_large_object_footprint", -1.0);
        large_object_max_match_speed_ = declare_parameter<double>("track_large_object_max_match_speed", 20.0);
        large_object_max_veldir_error_ = declare_parameter<double>("track_large_object_max_veldir_error", 15.0);
        large_object_max_natural_innovation_ = declare_parameter<double>("track_large_object_max_natural_innovation", 2.0);

        // Generic confirmed-track stability bonus (v1: confirmedTrackAssocBonus_, ported per explicit request) —
        // independent of class/FOV, simply rewards being matched to an already-established track so a newer or
        // more tentative competitor doesn't win purely on a marginal score edge.
        confirmed_track_bonus_ = declare_parameter<double>("track_confirmed_bonus", 0.20);  // v1: confirmedTrackAssocBonus_

        // Duplicate-track suppression (v1: isCloseToExistingTrack/isDetectionDuplicateOfPrediction — found
        // during the broader v1 review, not originally in the earlier port list, but directly relevant: the
        // main association is a GLOBAL one-to-one assignment, so if TWO detections this tick are both
        // plausible for the SAME real object (e.g. a fragmented/split cluster), only one wins it — the other
        // reaches the "new track" loop unmatched. Without this check it would spawn a spurious SECOND track
        // for an object that already has one. v1's own shipped default for the size-similarity leg
        // (duplicateSizeRelThresh_=0) makes that leg permanently false (relSizeDiff can never be < 0), which
        // looks like an oversight rather than intent — track_duplicate_size_thresh below uses a working value
        // instead (this file's own min_size_diff_floor_-consistent scale) so the check actually functions.
        duplicate_track_dist_thresh_ = declare_parameter<double>("track_duplicate_dist_thresh", 0.5);   // v1: duplicateTrackDistThresh_
        duplicate_track_iou_thresh_ = declare_parameter<double>("track_duplicate_iou_thresh", 0.3);     // v1: duplicateTrackIou2DThresh_
        duplicate_track_size_thresh_ = declare_parameter<double>("track_duplicate_size_thresh", 0.5);   // v1 ships 0 here (effectively disabled) — see comment above

        // Motion-gated confirmation (v1: shouldConfirmTrack — found during the broader v1 review): v2's own
        // confirmation gate was bare hit-count (track_min_hits matches, any speed, even dead stationary from
        // birth). v1 is stricter for a NON-classified track: it must show ACTUAL motion (observed speed above
        // track_stationary_speed_thresh) AND pass the velocity-direction gate, on top of the hit count — a
        // track that has simply been reliably re-detected while never moving does not confirm. A classified
        // track (either side, this tick or ever) still confirms immediately on its first hit, same as before —
        // YOLO evidence is already strong identity, these extra checks don't add anything there. This is a
        // deliberate BEHAVIOR CHANGE from this file's own earlier bare-hit-count gate, ported because it
        // directly continues this session's "false dynamic/spurious track" hardening.
        min_confirm_obs_speed_ = declare_parameter<double>("track_min_confirm_obs_speed", -1.0);  // < 0 = reuse track_stationary_speed_thresh (v1: stationarySpeedThresh_)

        // v1's own real defaults (eP_v2_/eQPos_v2_/eQVel_v2_/eQAcc_v2_/eRPos_v2_ — found in dynamicDetector.cpp's
        // parameter loading, NOT in its sample yaml, which doesn't override them): this file's own earlier
        // defaults (0.5/1.0 process noise) were picked without checking those and left the filter far more
        // reactive to ordinary per-tick centroid jitter (OBB refit noise) than v1's — a second, compounding
        // source of the same false-"dynamic" problem the split thresholds above address.
        q_pos_ = declare_parameter<double>("track_kf_pos_process_var", 0.05);    // v1: eQPos_v2_
        q_vel_ = declare_parameter<double>("track_kf_vel_process_var", 0.15);    // v1: eQVel_v2_
        q_acc_ = declare_parameter<double>("track_kf_acc_process_var", 0.10);    // v1: eQAcc_v2_
        r_pos_ = declare_parameter<double>("track_kf_pos_meas_var", 0.02);       // v1: eRPos_v2_
        p_init_ = declare_parameter<double>("track_kf_pos_init_var", 0.25);      // v1: eP_v2_

        marker_lifetime_sec_ = declare_parameter<double>("marker_lifetime_sec", 0.0);

        // SEMANTIC DECAY (see the file header's own section) — v1's own isInCameraFOV (PIXEL frustum only, no
        // depth-range gate — see insideAnyCameraFov's own comment on why) + the two decay streak limits, carried
        // over closely. Camera list/topic/frame naming mirrors dbscan_detector_node's own camera_names +
        // {camera} template convention.
        camera_names_ = declare_parameter<std::vector<std::string>>("camera_names", {"front_camera", "back_camera"});
        camera_info_topic_template_ = declare_parameter<std::string>("camera_info_topic_template", "/{camera}/camera/color/camera_info");
        camera_frame_template_ = declare_parameter<std::string>("camera_frame_template", "{camera}_refined");
        // see CamFov::info_frame (false = the old behaviour: no camera at all until <camera>_refined exists)
        camera_info_frame_fallback_ = declare_parameter<bool>("camera_info_frame_fallback", true);
        max_non_yolo_in_fov_frames_ = declare_parameter<int>("track_max_non_yolo_in_fov_frames", 5);
        decay_fresh_only_ = declare_parameter<bool>("track_decay_fresh_frames_only", false);     // v1: maxNonYoloInFovFrames_
        max_yolo_base_mismatch_frames_ = declare_parameter<int>("track_max_yolo_base_mismatch_frames", 5); // v1: maxYoloBaseMismatchFrames_
        yolo_base_mismatch_thresh_ = declare_parameter<double>("track_yolo_base_mismatch_thresh", 0.50);  // v1: yoloBaseMismatchThresh_
        // No v1 equivalent — re-added after being removed and then found to be worth keeping after all, now
        // gated on the YOLO 2D track id instead of running unconditionally; see decaySemanticEvidence()'s own
        // comment for the full back-and-forth.
        yolo_base_shrink_thresh_ = declare_parameter<double>("track_yolo_base_shrink_thresh", 0.60);

        // Raw-2D-projection semantic fallback (see yoloClassAtPixel()'s own comment): a LiDAR-only box (no camera
        // depth points at all, e.g. a person beyond the depth camera's own range) can never get a depth leaf —
        // dbscan_detector_node's refinement has nothing to deproject. YOLO on the COLOR image has no such range
        // limit, so this projects the TRACK's own 3D position straight into the image and checks it against the
        // RAW 2D YOLO boxes directly, bypassing the depth-leaf step entirely for this one case.
        yolo2d_topic_template_ = declare_parameter<std::string>("yolo2d_topic_template", "/yolo_semantic_seg/{camera}/detections");
        yolo2d_max_age_ = declare_parameter<double>("yolo2d_max_age", 0.5);  // [s] ignore a camera's latest 2D detections once this stale
        // The raw 2D boxes come from an image taken BEFORE this tick (YOLO time + transport: ~0-50 ms on CODa, ~190 ms
        // on the robot's compressed topics). true: a LiDAR box is projected with the camera pose AT THE IMAGE STAMP (TF
        // history) and moved back to that instant with the velocity of the nearest confirmed track, so the IoU compares
        // the same instant. false: current pose and position (previous behaviour).
        yolo2d_time_compensation_ = declare_parameter<bool>("yolo2d_time_compensation", false);
        // yolo2d_image_offset (default false; 30/12): the 2D detections are taken at stamp + the camera's time offset in use in the preprocessing
        // (/sins/<camera>/image_time_offset, needs its yolo_leaf_sync_image_offset), not at a stamp known to be wrong.
        yolo2d_image_offset_ = declare_parameter<bool>("yolo2d_image_offset", false);
        // 0 = off. A YOLO person box is no candidate for an object at whose range that person would be taller than this [m]:
        // the box belongs to someone nearer and the object is only behind him. A box cut by the image edge looks shorter, never taller.
        projection_person_max_height_ = declare_parameter<double>("track_projection_person_max_height", 0.0);
        yolo2d_min_iou_ = declare_parameter<double>("yolo2d_min_iou", 0.2);  // min IoU between the box's PROJECTED footprint and a YOLO box — see pixelCandidates()'s own comment

        cams_.reserve(camera_names_.size());  // each camera's subscription callback captures &cams_.back() below —
                                               // without reserving upfront, a later push_back can reallocate the
                                               // vector and dangle every pointer captured by an earlier camera's
                                               // callback (exactly what silently broke front_camera's FOV intrinsics)
        for (const auto& name : camera_names_) {
            CamFov cam;
            cam.name = name;
            cam.frame_id = camera_frame_template_;
            if (const auto p = cam.frame_id.find("{camera}"); p != std::string::npos) cam.frame_id.replace(p, 8, name);
            std::string topic = camera_info_topic_template_;
            if (const auto p = topic.find("{camera}"); p != std::string::npos) topic.replace(p, 8, name);
            cams_.push_back(std::move(cam));
            CamFov* cam_ptr = &cams_.back();
            cam_ptr->sub = create_subscription<sensor_msgs::msg::CameraInfo>(
                topic, rclcpp::SensorDataQoS(),
                [this, cam_ptr](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
                    if (cam_ptr->has_info) return;  // intrinsics don't change at runtime — latch the first one
                    cam_ptr->fx = msg->k[0]; cam_ptr->fy = msg->k[4]; cam_ptr->cx = msg->k[2]; cam_ptr->cy = msg->k[5];
                    cam_ptr->width = static_cast<int>(msg->width); cam_ptr->height = static_cast<int>(msg->height);
                    if (camera_info_frame_fallback_) cam_ptr->info_frame = msg->header.frame_id;
                    cam_ptr->has_info = true;
                    RCLCPP_INFO(get_logger(), "[%s] FOV intrinsics: fx=%.2f fy=%.2f cx=%.2f cy=%.2f %dx%d (frame=%s)",
                                cam_ptr->name.c_str(), cam_ptr->fx, cam_ptr->fy, cam_ptr->cx, cam_ptr->cy,
                                cam_ptr->width, cam_ptr->height, cam_ptr->frame_id.c_str());
                });
            std::string topic2d = yolo2d_topic_template_;
            if (const auto p = topic2d.find("{camera}"); p != std::string::npos) topic2d.replace(p, 8, name);
            if (yolo2d_image_offset_)
                cam_ptr->sub_image_offset = create_subscription<std_msgs::msg::Float64>("/sins/" + name + "/image_time_offset", rclcpp::QoS(1).transient_local().reliable(),
                    [cam_ptr](const std_msgs::msg::Float64::ConstSharedPtr& msg) { cam_ptr->image_offset = msg->data; });
            cam_ptr->sub_2d = create_subscription<vision_msgs::msg::Detection2DArray>(
                topic2d, rclcpp::QoS(10),
                [cam_ptr](const vision_msgs::msg::Detection2DArray::ConstSharedPtr& msg) {
                    if (cam_ptr->image_offset == 0.0) { cam_ptr->latest_2d = msg; return; }
                    auto m = std::make_shared<vision_msgs::msg::Detection2DArray>(*msg);   // yolo2d_image_offset: stamped at its real instant
                    m->header.stamp = rclcpp::Time(msg->header.stamp) + rclcpp::Duration::from_nanoseconds(std::llround(cam_ptr->image_offset * 1e9));
                    cam_ptr->latest_2d = m;
                });
        }

        pub_tracks_ = create_publisher<vision_msgs::msg::Detection3DArray>("/sins/tracker/tracks", rclcpp::QoS(10));
        pub_markers_ = create_publisher<visualization_msgs::msg::MarkerArray>("/sins/tracker/tracks_markers", rclcpp::QoS(10));
        // jo_msgs/ObstacleArray — see the file header's own comment: the pre-existing stable interface
        // glim_ros2's BBOX dynamic-rejection mode already subscribes to (its own bbox_topic config, default
        // matches this default exactly) to strip dynamic/potentially-dynamic points out of its own map.
        obstacles_topic_ = declare_parameter<std::string>("track_obstacles_topic", "/perception/tracked_dynamic_obstacles");
        // Diagnostics only: log every track birth (with nearby tracks and why each did not take the detection)
        // and every deletion (with the reason). Off by default.
        debug_lifecycle_ = declare_parameter<bool>("track_debug_lifecycle", false);
        // "hungarian" (default): true max-weight bipartite matching (hungarianMinCost) over the SAME
        // per-pair scores/gates above. On the mocap benchmark it matches greedy_kuhn's MOTA/IDF1 within
        // replay noise and has 2 fewer ID switches in every comparison (eval/STATUS.md, 2026-10-14).
        // "greedy_kuhn": v1-compatible max-CARDINALITY augmenting-path heuristic (tryAugment), kept for
        // the ablation. See this file's header and hungarianMinCost's own comment.
        assignment_method_ = declare_parameter<std::string>("track_assignment_method", "hungarian");
        // Compute only, same optimum: solve the Hungarian separately on each connected component of the
        // candidate graph (tracks and detections linked by a pair that passed the gates) instead of one dense
        // max(nt, nd)^2 matrix. Pairs outside the candidates are forbidden anyway, so the max-weight matching
        // decomposes over components; only exact score ties may resolve differently. Motivation: KITTI 0018
        // (~370 detections, up to ~1700 live tracks) took 1-4.6 s per tick in the dense O(n^3) solve, so scans were
        // skipped, predictions went stale and tracks piled up (lab_queue 48). Default off = paper-v1.
        assignment_components_ = declare_parameter<bool>("track_assignment_components", false);
        pub_obstacles_ = create_publisher<jo_msgs::msg::ObstacleArray>(obstacles_topic_, rclcpp::QoS(10));
        // Point-cloud motion voting's own input (see the constructor's own comment above) — just the latest
        // message cached, matched against each tick's own detections by stamp (see parsePointsByDetection()).
        // dbscan_detector_node only actually publishes this cloud when it has a subscriber, so subscribing here
        // is what turns that publishing on.
        // track_points_by_box (default false = off, the full cloud fused/clusters): the vote and the surface shift read fused/points_by_box, the
        // same points without those they do not use (dbscan_detector_node::publishByBox), delivered reliably and looked up by the stamp of the
        // boxes. fused/clusters is best effort and up to 1 MB and more: a receive buffer that is too small loses it, and the vote then
        // abstains in silence. track_points_wait_sec: the cloud leaves before the boxes, but over another reader; wait for it at most this long.
        points_by_box_ = declare_parameter<bool>("track_points_by_box", false);
        points_wait_sec_ = declare_parameter<double>("track_points_wait_sec", 0.005);
        if (points_by_box_ && (fragment_merge_margin_ >= 0.0 || absorb_pieces_ || veh_mem_)) {
            RCLCPP_WARN(get_logger(), "track_points_by_box ignored: merging pieces pools their points and needs all of them");
            points_by_box_ = false;
        }
        if (points_by_box_)
            sub_by_box_ = create_subscription<sensor_msgs::msg::PointCloud2>(
                "/sins/dbscan_detector/fused/points_by_box", rclcpp::QoS(10).reliable(),
                [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { by_box_[rclcpp::Time(msg->header.stamp).nanoseconds()] = msg; });
        else
            sub_clusters_ = create_subscription<sensor_msgs::msg::PointCloud2>(
                fused_clusters_topic_, rclcpp::SensorDataQoS(),
                [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { latest_clusters_ = msg; });
        if (vehicle_box_ && vehicle_box_fit_)
            sub_thin_ = create_subscription<sensor_msgs::msg::PointCloud2>(
                "/sins/dbscan_detector/fused/points_thin", rclcpp::SensorDataQoS(),
                [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { latest_thin_ = msg; });
        if (free_share_ > 0.0)
            sub_range_ = create_subscription<sensor_msgs::msg::Image>(
                "/sins/lidar/range_image", rclcpp::QoS(10),
                [this](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { keepRangeImage(msg); });
        if (occupied_share_ > 0.0 || free_share_ > 0.0)
            sub_above_ = create_subscription<sensor_msgs::msg::PointCloud2>(
                "/sins/lidar/above_ground", rclcpp::QoS(10),
                [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { keepAboveGround(msg); });
        // track_publish_at_stamp (default false = off; needs lidar_point_time in preprocessing): the LiDAR saw each object when its turn passed there,
        // up to 100 ms before the stamp the message carries. The published box of a moving track is carried on by its velocity to the stamp.
        // Output only (ObstacleArray and its markers), last of all: /sins/tracker/tracks, which other nodes read back, stays where it was measured.
        publish_at_stamp_ = declare_parameter<bool>("track_publish_at_stamp", false);
        if (publish_at_stamp_)
            sub_point_time_ = create_subscription<sensor_msgs::msg::LaserScan>("/sins/lidar/point_time", rclcpp::QoS(10),
                [this](const sensor_msgs::msg::LaserScan::ConstSharedPtr m) { point_time_hist_.push(stampSec(m->header.stamp), sins::ScanTimeTable::fromMsg(*m)); });
        sub_ = create_subscription<vision_msgs::msg::Detection3DArray>(
            "/sins/dbscan_detector/fused/detections3d", rclcpp::QoS(10),
            [this](const vision_msgs::msg::Detection3DArray::ConstSharedPtr& msg) { onFused(msg); });

        RCLCPP_INFO(get_logger(), "tracker_node ready: max_match_dist=%.2f max_match_speed=%.2f min_hits=%d max_missed=%d max_missed_classified=%d",
                    max_match_dist_, max_match_speed_, min_hits_, max_missed_, max_missed_classified_);
    }

private:
    static double stampSec(const builtin_interfaces::msg::Time& t) { return t.sec + t.nanosec * 1e-9; }

    // Horizontal-only speed: z-velocity is left OUT of the dynamic/static decision and the reported speed
    // (though it is still estimated in the Kalman state and published raw in vz) — the z estimate is much
    // noisier than x/y, driven by how much of an object's vertical extent each sensor's shadow cone happens to
    // see this tick, not by real vertical motion.
    static double planarSpeed(const Eigen::Vector3d& v) { return std::hypot(v.x(), v.y()); }

    // dbscan_detector_node's fused detections carry results[0] = provenance mask (always) and, only when a YOLO
    // leaf refined that object THIS tick, results[1] = {class_id: <name>, ...} (see that node's own header) —
    // empty when there is none this tick (most ticks, for most objects: YOLO only refines a fraction each tick).
    static std::string detectionClass(const vision_msgs::msg::Detection3D& d) {
        return d.results.size() < 2 ? std::string() : d.results[1].hypothesis.class_id;
    }

    // results[1].hypothesis.score, when detectionClass(d) is non-empty, is the refining YOLO leaf's own 2D
    // (ByteTrack) track id — see dbscan_detector_node.cpp's publish loop, which repurposed this field from an
    // unread constant 1.0. -1 means "no id" (never refined this tick, or the original YOLO id string failed to
    // parse as a number upstream in preprocessing_node — see that file's own box/mask branches).
    static int detectionYoloTrackId(const vision_msgs::msg::Detection3D& d) {
        return d.results.size() < 2 ? -1 : static_cast<int>(d.results[1].hypothesis.score);
    }

    // results[0] is ALWAYS the provenance mask (e.g. "L", "L+F", "L+B" — which sources contributed points, see
    // dbscan_detector_node's maskName()); "L" alone means LiDAR-only — no camera depth point at all went into
    // this box, which is exactly when yoloClassAtPixel()'s fallback applies (see its own comment).
    static std::string detectionMask(const vision_msgs::msg::Detection3D& d) {
        return d.results.empty() ? std::string() : d.results[0].hypothesis.class_id;
    }

    // target <- source for this tick: the latest one, or with track_pose_at_scan_stamp the robot's pose at the scan's stamp. The mounting of the sensor on
    // the robot stays the latest one (online calibration re-publishes it with its own stamps), hence the lookup through floor_frame_.
    geometry_msgs::msg::TransformStamped tickTransform(const std::string& target, const std::string& source, const rclcpp::Time& stamp, bool global_is_target) {
        if (pose_at_stamp_) {
            ++pose_asked_;
            try {
                const tf2::TimePoint at = tf2_ros::fromRclcpp(stamp), latest = tf2::TimePointZero;
                return tf_buffer_.lookupTransform(target, global_is_target ? at : latest, source, global_is_target ? latest : at, floor_frame_, tf2::durationFromSec(0.0));
            } catch (const tf2::TransformException&) {
                ++pose_missing_;   // not there (start-up, a gap, no floor_frame): the latest one
            }
        }
        return tf_buffer_.lookupTransform(target, source, tf2::TimePointZero);
    }

    // Refreshes each configured camera's live pose (global_frame_ -> camera) ONCE per tick, not per track —
    // see CamFov's own comment. Failure (TF not yet available) just marks that camera unusable this tick; FOV
    // checks fall back to whichever camera(s) ARE available, matching v1's own graceful degradation.
    void refreshCameraTf(const rclcpp::Time& stamp) {
        for (auto& cam : cams_) {
            cam.tf_ok = false;
            {
                const double s2d = cam.latest_2d ? stampSec(cam.latest_2d->header.stamp) : -1.0;
                cam.fresh_2d = s2d >= 0.0 && s2d != cam.last_2d_stamp;
                cam.last_2d_stamp = s2d;
            }
            if (!cam.has_info) continue;
            // <camera>_refined when it exists, else the camera's own optical frame (camera_info_frame_fallback)
            std::string frame = cam.frame_id;
            if (!cam.info_frame.empty() && !tf_buffer_.canTransform(cam.frame_id, global_frame_, tf2::TimePointZero))
                frame = cam.info_frame;
            if ((frame != cam.frame_id) != cam.use_info_frame) {
                cam.use_info_frame = frame != cam.frame_id;
                RCLCPP_INFO(get_logger(), "[%s] FOV pose from frame '%s'", cam.name.c_str(), frame.c_str());
            }
            try {
                const auto tf = tickTransform(frame, global_frame_, stamp, false);
                const auto& t = tf.transform;
                Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
                T.linear() = Eigen::Quaterniond(t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z).toRotationMatrix();
                T.translation() = Eigen::Vector3d(t.translation.x, t.translation.y, t.translation.z);
                cam.T_cam_global = T;
                cam.tf_ok = true;
                cam.T_cam_global_2d = T;
                cam.tf_2d_at_stamp = false;
                if (yolo2d_time_compensation_ && cam.latest_2d) {
                    try {
                        const auto tf2d = tf_buffer_.lookupTransform(frame, global_frame_, rclcpp::Time(cam.latest_2d->header.stamp),
                                                                     rclcpp::Duration::from_seconds(0.0));
                        const auto& u = tf2d.transform;
                        Eigen::Isometry3d T2 = Eigen::Isometry3d::Identity();
                        T2.linear() = Eigen::Quaterniond(u.rotation.w, u.rotation.x, u.rotation.y, u.rotation.z).toRotationMatrix();
                        T2.translation() = Eigen::Vector3d(u.translation.x, u.translation.y, u.translation.z);
                        cam.T_cam_global_2d = T2;
                        cam.tf_2d_at_stamp = true;
                    } catch (const tf2::TransformException&) {
                        // no TF history at that instant (startup, or a gap): the current pose
                    }
                }
            } catch (const tf2::TransformException&) {
                // not yet available (e.g. calibration_icp_node hasn't published "<camera>_refined" yet) — skip
            }
        }
    }

    // LiDAR origin in global_frame_ — the sensor origin isDisocclusionArtifact() rays from. Refreshed once per
    // tick, same pattern as refreshCameraTf().
    void refreshLidarTf(const rclcpp::Time& stamp) {
        lidar_tf_ok_ = false;
        try {
            const auto tf = tickTransform(global_frame_, lidar_frame_, stamp, true);
            lidar_origin_ = Eigen::Vector3d(tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z);
            lidar_tf_ok_ = true;
        } catch (const tf2::TransformException&) {
            // not yet available — skip this tick
        }
        floor_ok_ = false;
        try {
            floor_z_ = tickTransform(global_frame_, floor_frame_, stamp, true).transform.translation.z;
            floor_ok_ = true;
        } catch (const tf2::TransformException&) {
        }
    }

    // v1's own isInCameraFOV, OR'd across every camera with a usable pose this tick (v1 only ever had one) — PIXEL
    // frustum only, deliberately NOT gated by track_depth_min_/track_depth_max_ (the DEPTH CAMERA's own effective
    // range). That gate made sense when it did, back when the only way to reconfirm a class was the depth-leaf
    // mechanism, which genuinely cannot see past it — but now pixelCandidates()'s raw-2D fallback CAN reconfirm a
    // class all the way out to wherever YOLO can still see the object on the plain color image, which has no
    // such limit. Gating decay's own "can this still be reconfirmed" test by the depth camera's range was
    // exactly why a wrongly-tagged, beyond-depth-range track never decayed: this function said "outside FOV" for
    // it, so the inside-FOV absence-of-evidence trigger below never even looked at it.
    // border_frac > 0: the centre must also stay that fraction of the image width/height away from every border
    // — see decaySemanticEvidence(): near the border YOLO only sees part of the object and cannot be expected to
    // keep re-confirming it.
    // image_vel (yolo2d_time_compensation): the question is "was it inside the latest YOLO IMAGE" (semantic decay,
    // fallback eligibility), so the object is moved back to the image stamp with this velocity and seen from the
    // camera pose at that stamp; nullptr = "is it inside the camera's view now" (current pose and position)
    bool insideAnyCameraFov(const Eigen::Vector3d& pos_global, double border_frac = 0.0, bool fresh_only = false,
                            const Eigen::Vector3d* image_vel = nullptr) const {
        for (const auto& cam : cams_) {
            if (!cam.has_info || !cam.tf_ok) continue;
            if (fresh_only && !cam.fresh_2d) continue;
            const bool at_image = image_vel && yolo2d_time_compensation_ && cam.latest_2d;
            Eigen::Vector3d q = pos_global;
            if (at_image) {
                const double age = last_stamp_ - stampSec(cam.latest_2d->header.stamp);
                if (age > 0.0 && age < yolo2d_max_age_) { q.x() -= image_vel->x() * age; q.y() -= image_vel->y() * age; }
            }
            const Eigen::Vector3d p = (at_image ? cam.T_cam_global_2d : cam.T_cam_global) * q;  // p.z() = depth along the optical axis
            if (p.z() <= 1e-3) continue;  // behind the camera
            const double u = cam.fx * p.x() / p.z() + cam.cx;
            const double v = cam.fy * p.y() / p.z() + cam.cy;
            const double mu = border_frac * cam.width, mv = border_frac * cam.height;
            if (u >= mu && u < cam.width - mu && v >= mv && v < cam.height - mv) return true;
        }
        return false;
    }

    // v1's computeVelocityDirectionError, horizontal-only (vx,vy) — consistent with this file's own "vz
    // excluded" convention (see planarSpeed's own comment). Combines a magnitude-difference term with a
    // (1 - cosine-similarity) direction term between a candidate's OBSERVED velocity (implied by the track's
    // last RAW observation -> this candidate) and the KF's own PREDICTED velocity (already computed this tick,
    // before any update — same "fresh predict()-only" comparison v1 makes). Near-stationary on both sides is
    // never an error (0.0) — direction is undefined for a near-zero vector, and small jitter around standing
    // still shouldn't look like a direction mismatch; one side stationary and the other not still contributes
    // the magnitude-difference term, just no direction term.
    // The implied ("observed") velocity is the displacement from last_obs over the time ELAPSED SINCE last_obs,
    // not over this tick's dt: after k missed ticks the displacement spans k+1 ticks, and dividing it by one dt
    // inflated the implied speed k+1-fold, so a briefly-occluded track rejected its own object on reappearance.
    double velocityDirectionError(const Track& tr, const Eigen::Vector3d& obs_pos, double now, double dt) const {
        const double elapsed = tr.last_obs_stamp > 0.0 ? now - tr.last_obs_stamp : dt;
        const double idt = 1.0 / std::max(elapsed > 0.0 ? elapsed : dt, 1e-3);
        const double obs_vx = (obs_pos.x() - tr.last_obs.x) * idt, obs_vy = (obs_pos.y() - tr.last_obs.y) * idt;
        const double pred_vx = tr.kf.vel().x(), pred_vy = tr.kf.vel().y();
        const double obs_speed = std::hypot(obs_vx, obs_vy), pred_speed = std::hypot(pred_vx, pred_vy);
        if (obs_speed < stationary_speed_thresh_ && pred_speed < stationary_speed_thresh_) return 0.0;
        const double vel_diff = std::hypot(obs_vx - pred_vx, obs_vy - pred_vy);
        double dir_err = 0.0;
        if (obs_speed >= stationary_speed_thresh_ && pred_speed >= stationary_speed_thresh_) {
            const double dot = obs_vx * pred_vx + obs_vy * pred_vy;
            const double cos_sim = std::max(-1.0, std::min(1.0, dot / std::max(obs_speed * pred_speed, 1e-6)));
            dir_err = 1.0 - cos_sim;
        }
        return vel_diff + dir_err;
    }

    // v1's isNaturalMotion — see the constructor's own comment. Only meant to be called where v1 calls it: the
    // track not yet confirmed AND not semantically exempt (an already-confirmed or classified track has
    // stronger identity evidence and skips this gate entirely — see the association loop).
    bool isNaturalMotion(const Track& tr, const Eigen::Vector3d& obs_pos, const Eigen::Vector3d& pred_pos,
                         bool inside_fov_curr, bool large = false, bool no_vel = false, double jitter = 0.0) const {
        const double obsDist = std::hypot(obs_pos.x() - tr.last_obs.x, obs_pos.y() - tr.last_obs.y);
        if (inside_fov_curr && !track_publish_stationary_ && obsDist < min_natural_motion_dist_) return false;
        if (no_vel) return true;  // displacement bound already checked (elapsed-scaled); no prediction to innovate against
        if (obsDist > max_natural_motion_dist_ + jitter) return false;
        const double innovation = std::max(0.0, std::hypot(obs_pos.x() - pred_pos.x(), obs_pos.y() - pred_pos.y()) - jitter);
        double maxInnovation = inside_fov_curr ? max_natural_innovation_ : max_natural_innovation_outside_fov_;
        if (large) maxInnovation = std::max(maxInnovation, large_object_max_natural_innovation_);
        return innovation <= maxInnovation;
    }

    // v1's isCloseToExistingTrack/isDetectionDuplicateOfPrediction — see the constructor's own comment on why
    // this matters. Checked before spawning a brand-new track for an unmatched detection: is it actually a
    // near-duplicate of some OTHER, already-existing track's own prediction this same tick?
    // track_extent_assoc_margin: is detection d a PIECE of track tr's object? Its centre lies inside tr's box at the KF
    // prediction (tr's last size and orientation, + margin), it is smaller than tr, and tr is a confirmed object that moves
    // (published dynamic or of a dynamic class).
    bool inTrackExtent(const Track& tr, const Eigen::Vector3d& pred, const vision_msgs::msg::Detection3D& d) const {
        if (extent_assoc_margin_ < 0.0 || !tr.confirmed || !(tr.pub_dynamic || isDynamicClass(tr.best_class))) return false;
        if (std::max(d.bbox.size.x, d.bbox.size.y) >= std::max(tr.size.x, tr.size.y)) return false;
        const double yaw = yawOf(tr.orientation), cs = std::cos(yaw), sn = std::sin(yaw);
        const double dx = d.bbox.center.position.x - pred.x(), dy = d.bbox.center.position.y - pred.y();
        return std::abs(dx * cs + dy * sn) <= 0.5 * tr.size.x + extent_assoc_margin_ &&
               std::abs(-dx * sn + dy * cs) <= 0.5 * tr.size.y + extent_assoc_margin_;
    }

    bool isDuplicateOfExistingTrack(const vision_msgs::msg::Detection3D& d, const std::vector<int>& track_ids,
                                    const std::vector<Eigen::Vector3d>& predicted_pos) const {
        const auto& c = d.bbox.center.position;
        for (size_t ti = 0; ti < track_ids.size(); ++ti) {
            const Track& tr = tracks_.at(track_ids[ti]);
            if (inTrackExtent(tr, predicted_pos[ti], d)) return true;   // a piece of a moving object: no new track
            const double centerDist = std::hypot(predicted_pos[ti].x() - c.x, predicted_pos[ti].y() - c.y);
            if (centerDist >= duplicate_track_dist_thresh_) continue;
            const Footprint predFp{predicted_pos[ti].x() - tr.size.x * 0.5, predicted_pos[ti].x() + tr.size.x * 0.5,
                                   predicted_pos[ti].y() - tr.size.y * 0.5, predicted_pos[ti].y() + tr.size.y * 0.5, 0, 0};
            const Footprint curFp = footprintOf(c, d.bbox.center.orientation, d.bbox.size);
            const double iou = iou2D(predFp, curFp);
            const double sizeDiff = relSizeDiff(tr.size, d.bbox.size, min_size_diff_floor_);
            if (iou > duplicate_track_iou_thresh_ && sizeDiff < duplicate_track_size_thresh_) return true;
        }
        return false;
    }

    // track_points_by_box: the cloud of these very boxes, by stamp. reduced = boxes of which only a part of the points was sent.
    std::map<size_t, std::vector<Eigen::Vector3f>> pointsByBox(const builtin_interfaces::msg::Time& stamp, std::set<size_t>& reduced) {
        std::map<size_t, std::vector<Eigen::Vector3f>> out;
        const int64_t key = rclcpp::Time(stamp).nanoseconds();
        const auto t0 = std::chrono::steady_clock::now();
        const auto waited = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        auto it = by_box_.find(key);
        while (it == by_box_.end()) {
            sensor_msgs::msg::PointCloud2 m;
            rclcpp::MessageInfo info;
            if (sub_by_box_->take(m, info)) {
                const int64_t k = rclcpp::Time(m.header.stamp).nanoseconds();
                by_box_[k] = std::make_shared<sensor_msgs::msg::PointCloud2>(std::move(m));
                it = by_box_.find(key);
                continue;
            }
            if (waited() > points_wait_sec_) break;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        by_box_wait_max_ms_ = std::max(by_box_wait_max_ms_, waited() * 1000.0);
        const bool found = it != by_box_.end();
        ++(found ? by_box_found_ : by_box_missing_);
        if (found) {
            by_box_max_bytes_ = std::max(by_box_max_bytes_, it->second->data.size());
            sensor_msgs::PointCloud2ConstIterator<float> x(*it->second, "x"), y(*it->second, "y"), z(*it->second, "z");
            sensor_msgs::PointCloud2ConstIterator<uint32_t> i(*it->second, "det_idx"), n(*it->second, "n");
            std::map<size_t, uint32_t> total;
            for (; x != x.end(); ++x, ++y, ++z, ++i, ++n) { out[*i].emplace_back(*x, *y, *z); total[*i] = *n; }
            for (const auto& [k, v] : total) if (out[k].size() < v) reduced.insert(k);
        }
        // drop what can no longer be asked for; a clock that jumps back (bag loop) starts afresh
        by_box_.erase(by_box_.begin(), by_box_.upper_bound(key));
        while (by_box_.size() > 20) by_box_.erase(by_box_.begin());
        if ((by_box_found_ + by_box_missing_) % 50 == 0)
            RCLCPP_INFO(get_logger(), "points by box: found %ld, missing %ld, wait max %.2f ms, largest %.0f kB (total)", by_box_found_, by_box_missing_,
                        by_box_wait_max_ms_, by_box_max_bytes_ / 1e3);
        return out;
    }

    // Parses the cached fused/clusters cloud's det_idx field (dbscan_detector_node's own addition, see that
    // file's own comment on it) into one point list per THIS tick's detection index — empty if the cloud is
    // missing, stale (older than point_vote_max_age_ relative to this tick's own stamp), or its own stamp
    // doesn't match this tick's detections (dbscan_detector_node publishes both from the SAME processing tick,
    // so a mismatch means the cloud lagged behind or a subscriber only just appeared).
    std::map<size_t, std::vector<Eigen::Vector3f>> parsePointsByDetection(double now_sec) const {
        std::map<size_t, std::vector<Eigen::Vector3f>> out;
        if (!latest_clusters_) return out;
        if (std::abs(now_sec - stampSec(latest_clusters_->header.stamp)) > point_vote_max_age_) return out;
        // det_idx indexes THIS tick's detections only: a cloud of another tick would pair boxes with other objects' points
        if (std::abs(now_sec - stampSec(latest_clusters_->header.stamp)) > 1e-4) { ++clusters_stamp_mismatch_; return out; }
        ++clusters_stamp_match_;
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 10000, "clusters cloud of the same tick: %ld, other tick: %ld",
                             clusters_stamp_match_, clusters_stamp_mismatch_);
        sensor_msgs::PointCloud2ConstIterator<float> ix(*latest_clusters_, "x"), iy(*latest_clusters_, "y"),
            iz(*latest_clusters_, "z"), iidx(*latest_clusters_, "det_idx");
        for (; ix != ix.end(); ++ix, ++iy, ++iz, ++iidx) {
            out[static_cast<size_t>(*iidx + 0.5f)].emplace_back(*ix, *iy, *iz);
        }
        return out;
    }

    // v1 PATH 3b, ported per explicit request: per-point nearest-neighbor motion voting between this track's
    // points NOW and its points from the LAST matched tick (brute-force nearest-neighbor, same as v1 — clusters
    // are small enough, tens to a few hundred points, that this is cheap; v1 does the same with no KD-tree,
    // see track_point_vote_max_points for the safety cap this file adds on top for larger LiDAR-only clusters).
    // For each current point, find its nearest neighbor in the previous cloud, derive a per-point velocity, and
    // check its alignment (cosine similarity) with the track's own KF velocity (v1 uses a box-centroid finite-
    // difference instead; the KF estimate is this file's own established "box velocity", used everywhere else
    // here too): a point moving OPPOSITE the track is excluded (background/noise bleeding into the cluster),
    // one moving WITH it and fast enough votes "dynamic". Returns the vote ratio, or a negative value when
    // there isn't enough data to have an opinion (no previous points, too many points to bother, or the track
    // isn't moving at all) — the caller treats a negative return as "abstain", not "not dynamic".
    // How far this tick's points of the track lie from
    // the SURFACE its points described >= 0.5 s ago (both sets in the odom frame, so the robot's own motion is
    // already removed). Median nearest-neighbour distance (robust to a part of the object seen for the first time)
    // and the fraction of points farther than track_dynamic_speed_thresh x elapsed. A still object seen from another angle stays on its old
    // surface; a mover at v m/s leaves it by ~v * dt. Points subsampled to <= 150 per set.
    void pointSurfaceShift(Track& tr, const std::vector<Eigen::Vector3f>* pts, double stamp) const {
        tr.dbg_pm_dist = -1.0; tr.dbg_pm_dt = 0.0; tr.dbg_pm_frac = -1.0; tr.dbg_pm_n = 0; tr.pm_long_moved = false;
        if (!pts || pts->empty()) return;
        std::vector<Eigen::Vector3f> sub;
        const size_t step = std::max<size_t>(1, pts->size() / 150);
        for (size_t k = 0; k < pts->size(); k += step) sub.push_back((*pts)[k]);
        // reference: the newest stored set at least 0.5 s old (else the oldest one if >= 0.3 s)
        const std::vector<Eigen::Vector3f>* ref = nullptr; double ref_t = 0.0;
        for (auto it = tr.pts_hist.rbegin(); it != tr.pts_hist.rend(); ++it)
            if (stamp - it->first >= 0.5) { ref = &it->second; ref_t = it->first; break; }
        if (!ref && !tr.pts_hist.empty() && stamp - tr.pts_hist.front().first >= 0.3) {
            ref = &tr.pts_hist.front().second; ref_t = tr.pts_hist.front().first;
        }
        if (ref && !ref->empty()) {
            std::vector<double> dmin; dmin.reserve(sub.size());
            for (const auto& cp : sub) {
                double best = std::numeric_limits<double>::max();
                for (const auto& rp : *ref) best = std::min(best, static_cast<double>((cp - rp).squaredNorm()));
                dmin.push_back(std::sqrt(best));
            }
            std::nth_element(dmin.begin(), dmin.begin() + dmin.size() / 2, dmin.end());
            tr.dbg_pm_dist = dmin[dmin.size() / 2];
            tr.dbg_pm_dt = stamp - ref_t; tr.dbg_pm_n = static_cast<int>(sub.size());
            // moved = farther from the old surface than the dynamic bar covers in the elapsed time
            const double moved = dynamic_speed_thresh_ * tr.dbg_pm_dt;
            tr.dbg_pm_frac = static_cast<double>(std::count_if(dmin.begin(), dmin.end(), [moved](double v) { return v > moved; })) / dmin.size();
        }
        if (point_shift_long_sec_ > 0.0 && tr.dbg_pm_frac >= 0.0 && tr.dbg_pm_frac < point_shift_min_frac_)   // about to be vetoed: look further back
            for (auto it = tr.pts_hist.rbegin(); it != tr.pts_hist.rend(); ++it) {
                if (stamp - it->first < point_shift_long_sec_ || it->second.empty()) continue;
                const double far2 = std::pow(dynamic_speed_thresh_ * (stamp - it->first), 2);
                size_t off = 0;
                for (const auto& cp : sub)
                    off += std::none_of(it->second.begin(), it->second.end(), [&](const Eigen::Vector3f& rp) { return (cp - rp).squaredNorm() <= far2; });
                tr.pm_long_moved = off >= point_shift_min_frac_ * sub.size();
                break;
            }
        tr.pts_hist.emplace_back(stamp, std::move(sub));
        while (!tr.pts_hist.empty() && stamp - tr.pts_hist.front().first > std::max(1.0, point_shift_long_sec_ + 0.5)) tr.pts_hist.pop_front();
    }

    // The window cut in 4 equal parts, mean observed centre of each. Natural: each of the 3 advances, along the line from the first mean to the
    // last, is at least half of an equal share (a single jump advances in two at most), and the whole agrees with the claimed speed
    // (track_motion_consistency_ratio's 0.5) and clears the dynamic bar. Less history than the window, or an empty part: cannot tell.
    void naturalMotion(Track& tr, double x, double y, double speed, double stamp) const {
        if (tr.nat_first < 0.0) tr.nat_first = stamp;
        tr.nat_hist.push_back({stamp, x, y});
        while (tr.nat_hist.front()[0] < stamp - natural_window_ - 1e-6) tr.nat_hist.pop_front();
        tr.natural = -1;
        if (stamp - tr.nat_first < natural_window_ - 0.15) return;   // 1-2 scans of slack
        std::array<Eigen::Vector3d, 4> m; m.fill(Eigen::Vector3d::Zero());
        std::array<int, 4> n{};
        for (const auto& h : tr.nat_hist) {
            const int k = 3 - std::min(3, static_cast<int>((stamp - h[0]) / (natural_window_ / 4.0)));
            m[k] += Eigen::Vector3d(h[1], h[2], h[0] - stamp); ++n[k];
        }
        for (int k = 0; k < 4; ++k) { if (n[k] == 0) return; m[k] /= n[k]; }
        const Eigen::Vector2d d = (m[3] - m[0]).head<2>();
        const double net = d.norm(), el = m[3].z() - m[0].z();
        bool ok = net >= std::max(0.5 * speed, dynamic_speed_thresh_) * el;
        for (int k = 1; k < 4; ++k) ok = ok && (m[k] - m[k - 1]).head<2>().dot(d) >= net * net / 6.0;
        tr.natural = ok ? 1 : 0;
    }

    double pointCloudVoteRatio(const std::vector<Eigen::Vector3f>& curr, const std::vector<Eigen::Vector3f>& prev,
                               const Eigen::Vector3d& box_vel, double dt) const {
        if (curr.empty() || prev.empty() || dt <= 1e-3) return -1.0;
        if (static_cast<int>(curr.size()) > point_vote_max_points_ || static_cast<int>(prev.size()) > point_vote_max_points_) return -1.0;
        const double boxSpeed = std::hypot(box_vel.x(), box_vel.y());
        if (boxSpeed < 1e-6) return -1.0;
        int numPoints = static_cast<int>(curr.size());
        int votes = 0;
        for (const auto& cp : curr) {
            double minDist = std::numeric_limits<double>::max();
            Eigen::Vector3f nearest = Eigen::Vector3f::Zero();
            for (const auto& pp : prev) {
                const double dist = (cp - pp).norm();
                if (dist < minDist) { minDist = dist; nearest = cp - pp; }
            }
            const double vx = nearest.x() / dt, vy = nearest.y() / dt;
            const double vNorm = std::hypot(vx, vy);
            if (vNorm < 1e-6) continue;
            const double velSim = (vx * box_vel.x() + vy * box_vel.y()) / (vNorm * boxSpeed);
            if (velSim < 0.0) { --numPoints; continue; }
            if (vNorm > dynamic_speed_thresh_) ++votes;
        }
        return numPoints > 0 ? static_cast<double>(votes) / static_cast<double>(numPoints) : 0.0;
    }

    // Disocclusion-artifact detection — NOT from v1 (the user's own design, from a separate discussion, applying
    // the same free/occupied/unknown distinction ERASOR/DUFOMap use for map cleaning, as a single targeted
    // geometric check hung on this file's existing gate architecture instead of a full occupancy grid): when a
    // track moves away from a spot, whatever was BEHIND it along the LiDAR's own line of sight (occluded until
    // then) becomes newly visible — a wall patch, furniture — and can get matched to a track, reading as an
    // apparent jump/velocity for something that is actually static and was simply never visible before.
    // Candidate position C is a probable disocclusion artifact if, for SOME other ACTIVELY MOVING track (see the
    // dynamic_ticks check below — a static track's history is never a valid reference) with a recent position P
    // in its own history window, C lies close to the same LiDAR line of sight through P (small angular
    // deviation) AND is noticeably FARTHER from the LiDAR than P was — exactly the signature of "the wall
    // behind where that other track recently was is now visible". Scoped to the LiDAR (360 degrees, covers the
    // general indoor/outdoor case); a camera-only occlusion release is not covered by this first pass.
    bool isDisocclusionArtifact(const Eigen::Vector3d& cand_pos, int exclude_track_id,
                                const std::vector<int>& track_ids) const {
        if (!lidar_tf_ok_) return false;
        const Eigen::Vector3d toCand = cand_pos - lidar_origin_;
        const double candRange = toCand.norm();
        if (candRange < 1e-3) return false;
        for (int other_id : track_ids) {
            if (other_id == exclude_track_id) continue;
            const auto it = tracks_.find(other_id);
            if (it == tracks_.end()) continue;
            // Only a track that has ITSELF actually been moving recently (dynamic_ticks > 0) can have revealed
            // anything by moving away — a static track's own historical positions are not a disocclusion
            // reference at all (nothing left there, so nothing was ever hidden behind it). Added after an
            // empirical failure: without this, a room with many tracks (including ordinary static clutter —
            // furniture, DBSCAN noise fragments) gave a genuinely walking, correctly-classified person's own
            // CURRENT position hundreds of chances per run to coincidentally fall within the angular/range
            // window of SOME static track's stored history, permanently wiping its dynamic_ticks streak and
            // keeping it stuck at "potentially_dynamic" (green) despite plainly moving — confirmed on a live
            // bag: 425 such resets in one 99s run, almost entirely against tracks that had never moved at all.
            if (it->second.dynamic_ticks <= 0) continue;
            for (const auto& P : it->second.pos_hist) {
                const Eigen::Vector3d toP = P - lidar_origin_;
                const double pRange = toP.norm();
                if (pRange < 1e-3) continue;
                const double cosAngle = toCand.dot(toP) / (candRange * pRange);
                if (cosAngle < disocclusion_min_cos_angle_) continue;
                if (disocclusion_lateral_margin_ >= 0.0) {
                    const double half = 0.5 * std::max(it->second.size.x, it->second.size.y) + disocclusion_lateral_margin_;
                    if (cosAngle < std::cos(std::atan2(half, pRange))) continue;   // outside the occluder's silhouette
                }
                if (candRange <= pRange + disocclusion_min_range_margin_) continue;
                dbg_occ_id_ = other_id; dbg_occ_p_ = P; dbg_occ_cand_ = cand_pos;   // diagnostic only
                return true;
            }
        }
        return false;
    }

    // Mirror of isDisocclusionArtifact() above, checked the other way round: a track that MISSED this tick (no
    // detection matched it) might simply be occluded RIGHT NOW by some OTHER, currently-matched track lying
    // closer to the LiDAR along roughly the same ray — e.g. a crowded scene where a dynamic object D walks
    // between the LiDAR and a dynamic/potentially-dynamic object D/PD it's about to pass in front of. Without
    // this, every miss counts equally toward missed_in_a_row/max_missed_classified_ regardless of WHY the
    // object wasn't seen — a plain sensor occlusion (explainable: something the tracker itself is already
    // tracking is physically in the way) is treated identically to an unexplained disappearance, so an
    // occlusion that happens to outlast the flat missed-ticks budget kills the occluded track and forces a
    // brand-new id on reappearance (a real-world crowded-scene failure, not a false-positive concern like
    // isDisocclusionArtifact's own — hence no dynamic_ticks>0-style gate on the OCCLUDER here: literally any
    // currently-matched detection standing in the way is a valid physical occluder, moving or not).
    bool isOcclusionExplained(const Eigen::Vector3d& predicted_pos, int exclude_track_id,
                              const std::vector<int>& track_ids, const std::vector<int>& track_to_det,
                              const vision_msgs::msg::Detection3DArray::ConstSharedPtr& msg) const {
        if (!lidar_tf_ok_) return false;
        const Eigen::Vector3d toPred = predicted_pos - lidar_origin_;
        const double predRange = toPred.norm();
        if (predRange < 1e-3) return false;
        for (size_t ti2 = 0; ti2 < track_ids.size(); ++ti2) {
            if (track_ids[ti2] == exclude_track_id) continue;
            const int di2 = track_to_det[ti2];
            if (di2 < 0) continue;  // only a track with a REAL detection this tick can physically occlude anything
            const auto& occ = msg->detections[static_cast<size_t>(di2)];
            const Eigen::Vector3d toOcc(occ.bbox.center.position.x - lidar_origin_.x(),
                                        occ.bbox.center.position.y - lidar_origin_.y(),
                                        occ.bbox.center.position.z - lidar_origin_.z());
            const double occRange = toOcc.norm();
            if (occRange < 1e-3) continue;
            const double cosAngle = toPred.dot(toOcc) / (predRange * occRange);
            if (cosAngle < disocclusion_min_cos_angle_) continue;
            if (occRange >= predRange - disocclusion_min_range_margin_) continue;  // occluder must be CLOSER than the predicted position
            return true;
        }
        return false;
    }

    // One candidate match of a 3D box against a camera's raw 2D YOLO boxes — see pixelCandidates()'s own comment
    // for why this returns EVERY match instead of picking one itself.
    struct PixelCandidate { int cam_idx; size_t det2d_idx; double iou; std::string cls; };

    // Semantic fallback for a box built from LiDAR points ONLY, with no camera depth contribution at all (e.g. a
    // person beyond the depth camera's own range — depth_max is typically 4.5-5m, the LiDAR sees much farther).
    // dbscan_detector_node's own YOLO refinement works by deprojecting a 2D detection into DEPTH points and
    // matching that leaf against a fused box — with no depth at that pixel, there is no leaf, so that mechanism
    // structurally cannot reach this object no matter how confidently YOLO sees it on the plain COLOR image.
    // This instead projects a 3D box straight into each camera's pixel space — no depth/range limit here, unlike
    // insideAnyCameraFov's old depth_min/depth_max gate, since a color-image detection has no such limit either —
    // and checks it against the RAW 2D YOLO boxes for that camera directly.
    //
    // A simple "does the projected CENTER point fall inside the YOLO box" test (this function's first version)
    // is too permissive: it accepts ANY box whose center happens to land inside, regardless of whether that box
    // is remotely the right SIZE/SHAPE for its distance — a wall segment, a piece of furniture, or anything else
    // near the same ray can satisfy it just as easily as the real object, which is exactly why unrelated/far-away
    // boxes kept getting tagged "person". Real depth is known here (it's a LiDAR-built box), so rather than
    // collapsing the box into one orientation-agnostic size number (this function's SECOND version — still wrong:
    // these are OBBs, not axis-aligned, so a box seen edge-on projects narrow and the same box seen face-on
    // projects wide; a single size estimate gets both cases wrong the same way footprintOf() would if it ignored
    // orientation), all 8 of the OBB's own corners (center + orientation + size, the same rotation convention
    // footprintOf() uses for the WORLD-frame footprint) are projected through the camera's pinhole model
    // individually, and their axis-aligned bounding rectangle IN PIXEL SPACE is what gets compared — this
    // correctly captures foreshortening/viewing-angle the way a flat size-to-pixels formula cannot. That
    // rectangle's 2D IoU against the YOLO box is required to clear yolo2d_min_iou_ — an object of the wrong real
    // size/shape for its distance and viewing angle, or merely a center-aligned coincidence, now fails this on
    // footprint SHAPE, not just position.
    //
    // Monocular projection is still depth-blind for objects of similar apparent footprint, though: TWO different
    // LiDAR-only boxes of comparable projected size at different depths along roughly the same ray can still
    // both pass the IoU bar. A YOLO box can only ever be ONE physical object, so this returns every passing
    // candidate — rather than picking one itself — and lets the CALLER resolve this globally across every
    // fallback-eligible detection this tick, awarding each (camera, 2D box) pair to its single HIGHEST-IoU
    // candidate only (see onFused()'s own resolution block).
    // KF velocity of the confirmed track nearest to p (within 1.5 m), zero if none: the motion of a detection that is
    // not associated yet (yolo2d_time_compensation)
    Eigen::Vector3d nearestTrackVelocity(const Eigen::Vector3d& p) const {
        double best = 1.5 * 1.5;
        Eigen::Vector3d v = Eigen::Vector3d::Zero();
        for (const auto& [id, t] : tracks_) {
            if (!t.confirmed) continue;
            const Eigen::Vector3d d = t.kf.pos() - p;
            const double d2 = d.x() * d.x() + d.y() * d.y();
            if (d2 < best) { best = d2; v = t.kf.vel(); }
        }
        return v;
    }

    std::vector<PixelCandidate> pixelCandidates(const geometry_msgs::msg::Point& center,
                                                const geometry_msgs::msg::Quaternion& q,
                                                const vision_msgs::msg::BoundingBox3D::_size_type& size,
                                                double now_sec) const {
        std::vector<PixelCandidate> out;
        if (size.x <= 1e-3 || size.y <= 1e-3 || size.z <= 1e-3) return out;
        Eigen::Matrix3d R;
        R << 1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.z * q.w), 2 * (q.x * q.z + q.y * q.w),
            2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.x * q.w),
            2 * (q.x * q.z - q.y * q.w), 2 * (q.y * q.z + q.x * q.w), 1 - 2 * (q.x * q.x + q.y * q.y);
        const Eigen::Vector3d c(center.x, center.y, center.z);
        Eigen::Vector3d corners[8];
        int ni = 0;
        for (int sx : {-1, 1})
            for (int sy : {-1, 1})
                for (int sz : {-1, 1})
                    corners[ni++] = c + R * Eigen::Vector3d(sx * 0.5 * size.x, sy * 0.5 * size.y, sz * 0.5 * size.z);

        for (size_t ci = 0; ci < cams_.size(); ++ci) {
            const auto& cam = cams_[ci];
            if (!cam.has_info || !cam.tf_ok || !cam.latest_2d) continue;
            if (std::abs(now_sec - stampSec(cam.latest_2d->header.stamp)) > yolo2d_max_age_) continue;  // stale

            // yolo2d_time_compensation: the box where it was when the image was taken, seen from where the camera was
            Eigen::Vector3d back = Eigen::Vector3d::Zero();
            if (yolo2d_time_compensation_) {
                const double age = now_sec - stampSec(cam.latest_2d->header.stamp);
                if (age > 0.0) {
                    back = -nearestTrackVelocity(c) * age;
                    back.z() = 0.0;
                }
            }
            const Eigen::Isometry3d& T_cg = yolo2d_time_compensation_ ? cam.T_cam_global_2d : cam.T_cam_global;
            double ax0 = 1e18, ax1 = -1e18, ay0 = 1e18, ay1 = -1e18;
            bool behind = false;
            for (const auto& corner : corners) {
                const Eigen::Vector3d p = T_cg * (corner + back);
                if (p.z() <= 1e-3) { behind = true; break; }  // box straddles/behind the camera plane — skip
                ax0 = std::min(ax0, cam.fx * p.x() / p.z() + cam.cx);
                ax1 = std::max(ax1, cam.fx * p.x() / p.z() + cam.cx);
                ay0 = std::min(ay0, cam.fy * p.y() / p.z() + cam.cy);
                ay1 = std::max(ay1, cam.fy * p.y() / p.z() + cam.cy);
            }
            if (behind || ax1 < 0.0 || ax0 >= cam.width || ay1 < 0.0 || ay0 >= cam.height) continue;
            for (size_t di2 = 0; di2 < cam.latest_2d->detections.size(); ++di2) {
                const auto& d2 = cam.latest_2d->detections[di2];
                if (d2.results.empty()) continue;
                const double bx0 = d2.bbox.center.position.x - d2.bbox.size_x * 0.5;
                const double bx1 = d2.bbox.center.position.x + d2.bbox.size_x * 0.5;
                const double by0 = d2.bbox.center.position.y - d2.bbox.size_y * 0.5;
                const double by1 = d2.bbox.center.position.y + d2.bbox.size_y * 0.5;
                const double ix = std::max(0.0, std::min(ax1, bx1) - std::max(ax0, bx0));
                const double iy = std::max(0.0, std::min(ay1, by1) - std::max(ay0, by0));
                const double inter = ix * iy;
                const double uni = std::max(0.0, ax1 - ax0) * std::max(0.0, ay1 - ay0) +
                                   std::max(0.0, bx1 - bx0) * std::max(0.0, by1 - by0) - inter;
                const double iou = uni > 1e-6 ? inter / uni : 0.0;
                if (iou >= yolo2d_min_iou_ && projection_person_max_height_ > 0.0 && d2.results[0].hypothesis.class_id == "person" &&
                    d2.bbox.size_y * (T_cg * (c + back)).z() / cam.fy > projection_person_max_height_) {
                    ++projection_too_tall_;
                    continue;
                }
                if (iou >= yolo2d_min_iou_)
                    out.push_back({static_cast<int>(ci), di2, iou, d2.results[0].hypothesis.class_id});
            }
        }
        return out;
    }

    // SEMANTIC DECAY — see the file header's own section for the full rationale. Only called for a track that
    // was MATCHED this tick (a missed tick leaves semantic state untouched, like everything else in this file).
    // CLASS HANDOVER (no v1 equivalent). When a classified track passes over a detection right next to its own
    // prediction for a different one, and that detection then starts a new track, one of the two is the real
    // object. If within track_class_handover_window the classified track gives its class up (ID-swap evidence or
    // decay) or dies, the evidence was that it swapped identity: the class belongs to the newborn track, which
    // inherits it instead of the semantic information being lost. Observed on a lab bag: a person leaving the
    // camera FOV sideways lost their (fused) camera points, their centroid jumped, and the "person" track slid
    // onto static clutter at the image border while the person continued — unclassified — behind the robot.
    void handOverClass(int from_id, const std::string& cls) {
        if (!isDynamicClass(cls)) return;
        Track* heir = nullptr;
        for (auto& [id, t] : tracks_) {
            if (id == from_id || t.heir_of != from_id || !t.best_class.empty() || t.hits < min_hits_) continue;
            if (last_stamp_ - t.heir_stamp > class_handover_window_) continue;
            if (!heir || t.heir_stamp > heir->heir_stamp) heir = &t;
        }
        if (!heir) return;
        heir->best_class = cls;
        heir->cls_from = "handover";
        heir->class_votes[cls] = 1;
        if (const auto f = tracks_.find(from_id); f != tracks_.end()) heir->class_seen = std::max(heir->class_seen, f->second.class_seen);
        heir->confirmed = true;  // a classified track confirms on its first classified hit anyway
        heir->heir_of = -1;
        RCLCPP_INFO(get_logger(), "track #%d: inherited class '%s' from track #%d (identity swap: #%d gave the class up)",
                    heir->id, cls.c_str(), from_id, from_id);
    }

    // A track that may move even when still: semantic evidence of a dynamic class, or motion-earned PD.
    bool potentiallyDynamic(const Track& tr) const { return (isDynamicClass(tr.best_class) && tr.doubt_height <= 0.0) || (tr.motion_pd && (tr.best_class.empty() || !motion_pd_through_class_)); }

    void noteLost(Track& tr, const char* why) const { tr.cls_lost = why; tr.cls_lost_stamp = last_stamp_; tr.cls_from = "-"; }

    void decaySemanticEvidence(int id, Track& tr, const std::string& det_class_this_tick,
                               const vision_msgs::msg::BoundingBox3D::_size_type& det_size, int det_track_id,
                               bool camera_covered) {
        if (tr.best_class.empty()) {
            tr.non_yolo_in_fov_streak = 0;
            tr.yolo_base_mismatch_streak = 0;
            tr.last_yolo_track_id = -1;
            // motion-earned PD: in the reliable FOV YOLO is trusted, so a "mover" it does not recognize loses it
            const Eigen::Vector3d v_img = tr.kf.vel();
            if (tr.motion_pd && det_class_this_tick.empty() &&
                insideAnyCameraFov(tr.kf.pos(), decay_fov_border_frac_, false, &v_img)) {
                if (++tr.motion_pd_fov_streak >= max_non_yolo_in_fov_frames_) {
                    tr.motion_pd = false;
                    tr.motion_pd_lost = "in_view_no_yolo";
                    tr.motion_pd_fov_streak = 0;
                    if (debug_lifecycle_)
                        RCLCPP_INFO(get_logger(), "[lifecycle] track #%d: motion-earned PD revoked (in FOV, no YOLO)", id);
                }
            } else {
                tr.motion_pd_fov_streak = 0;
            }
            return;
        }
        const Eigen::Vector3d v_img = tr.kf.vel();
        const bool inside_fov = ablate_persistence_ || insideAnyCameraFov(tr.kf.pos(), 0.0, false, &v_img);
        // Absence-of-evidence only counts away from the image border: a person crossing it is only partly
        // visible and routinely not detected for a few ticks, and with a short max_non_yolo_in_fov_frames_ that
        // used to strip the class right as they left the FOV. (A border margin on the CENTRE, not the object's
        // full extent: requiring the whole box inside exempted wrongly-classified static objects that merely sit
        // near the image edge from ever decaying.)
        const bool in_reliable_fov = insideAnyCameraFov(tr.kf.pos(), decay_fov_border_frac_, false, &v_img);
        const std::string cleared_class = tr.best_class;  // for logging, in case this tick clears it

        // (1) inside-FOV: sustained absence of fresh 2D confirmation clears the class outright.
        if (debug_lifecycle_)
            RCLCPP_INFO(get_logger(), "[lifecycle] decay #%d cls='%s' pos=(%.2f,%.2f) in_fov=%d reliable=%d det_cls='%s' streak=%d",
                        id, tr.best_class.c_str(), tr.kf.pos().x(), tr.kf.pos().y(), inside_fov, in_reliable_fov,
                        det_class_this_tick.c_str(), tr.non_yolo_in_fov_streak);
        // Near the border the streak still runs, against a longer limit: a person crossing the border band is
        // through it in well under a second, while an object that SITS there unconfirmed (e.g. a track that slid
        // onto static clutter at the image edge as the person left) must not keep its class forever.
        const int decay_limit = in_reliable_fov ? max_non_yolo_in_fov_frames_ : max_non_yolo_fov_border_frames_;
        // track_decay_fresh_frames_only: a tick counts only if a camera that sees the track produced a NEW YOLO
        // frame since the previous tick (a camera slower than the LiDAR, or YOLO with a frame stride, gives YOLO
        // no chance to confirm on the other ticks); otherwise the streak is left as it is
        const bool yolo_looked = !decay_fresh_only_ || insideAnyCameraFov(tr.kf.pos(), 0.0, true, &v_img);
        if (inside_fov && det_class_this_tick.empty() && !yolo_looked) {
            // no new YOLO frame this tick: neither counts nor resets
        } else if (inside_fov && det_class_this_tick.empty()) {
            if (++tr.non_yolo_in_fov_streak >= decay_limit) {
                tr.best_class.clear();
                noteLost(tr, in_reliable_fov ? "in_view_no_yolo" : "border_no_yolo");
                tr.class_votes.clear();
                tr.pending_class.clear();
                tr.pending_class_ticks = 0;
                tr.non_yolo_in_fov_streak = 0;
                tr.yolo_base_mismatch_streak = 0;
                tr.yolo_x_width = tr.yolo_y_width = 0.0;
                tr.last_yolo_track_id = -1;
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                    "track #%d: cleared class '%s' — in camera FOV with no fresh YOLO evidence for %d ticks, "
                    "pos=[%.2f,%.2f,%.2f] size=[%.2f,%.2f,%.2f]",
                    id, cleared_class.c_str(), decay_limit,
                    tr.last_obs.x, tr.last_obs.y, tr.last_obs.z, tr.size.x, tr.size.y, tr.size.z);
                handOverClass(id, cleared_class);
                return;  // class just cleared — nothing left to check below this tick
            }
        } else {
            tr.non_yolo_in_fov_streak = 0;
        }
        // out of the images nothing can clear a class any more: one that YOLO hardly ever recognised does not go there
        // (no handover: the class itself is not believed, no identity swap)
        const bool too_few = class_carry_min_seen_ > 0 && tr.class_seen < class_carry_min_seen_;   // see track_class_carry_min_seen
        if (!inside_fov && det_class_this_tick.empty() && (too_few || poorlyRecognised(tr, tr.best_class))) {
            tr.best_class.clear();
            noteLost(tr, too_few ? "out_of_view_few_boxes" : "out_of_view_rarely_recognised");
            tr.class_votes.clear();
            tr.pending_class.clear();
            tr.pending_class_ticks = 0;
            tr.yolo_base_mismatch_streak = 0;
            tr.yolo_x_width = tr.yolo_y_width = 0.0;
            tr.last_yolo_track_id = -1;
            if (too_few) {
                ++class_carry_cleared_;
                RCLCPP_INFO(get_logger(), "track #%d: cleared class '%s' out of the images: a YOLO box in %d scans only", id, cleared_class.c_str(), tr.class_seen);
                return;
            }
            ++class_rec_cleared_;
            RCLCPP_INFO(get_logger(), "track #%d: cleared class '%s' out of the images: recognised in %d of %d looks", id,
                        cleared_class.c_str(), tr.look_hits[objectKind(cleared_class)], tr.looks);
            return;
        }

        // high-water mark: largest size ever seen on a tick WITH real YOLO evidence, never shrunk — plus the
        // YOLO 2D (ByteTrack) track id active at that moment (prev_track_id below is the value from BEFORE this
        // tick's own update, i.e. the id the current baseline was actually built on).
        const int prev_track_id = tr.last_yolo_track_id;
        if (!det_class_this_tick.empty()) {
            tr.yolo_x_width = std::max(tr.yolo_x_width, det_size.x);
            tr.yolo_y_width = std::max(tr.yolo_y_width, det_size.y);
            tr.last_yolo_track_id = det_track_id;
        }

        // (2) GROWTH (v1 parity: dynamicDetector.cpp's own "YOLO decay (base size mismatch)" flags growth, never
        // shrinkage — v1's own comment there: "Shrinkage is ignored — it is a physical artifact, not an ID
        // swap") against the high-water mark — v1 only ever ran this outside FOV (trigger (1) above was assumed
        // sufficient inside it), but that assumption broke in practice: a track can keep MATCHING every tick via
        // LiDAR-only/depth-only association (no fresh 2D YOLO re-confirmation needed for that) while its own box
        // silently grows onto nearby static clutter, INSIDE camera FOV, for as long as trigger (1)'s own
        // max_non_yolo_in_fov_frames_ window allows before it fires — confirmed on a live bag: a person's track,
        // correctly classified "person" at spawn (size ~0.8x0.5x1.6), grew to ~1.6x0.5x1.9 (furniture-sized)
        // over the following ~9 ticks before trigger (1) finally cleared it. So this now runs regardless of
        // inside_fov.
        //
        // PLUS a SHRINK trigger, GATED on the YOLO 2D track id (track_yolo_base_shrink_thresh): a round trip on
        // this one. It originally ran unconditionally and was removed after a live-bag diagnostic (negative-X
        // "person" misclassification report) traced it clearing "person" off a track that was, in fact, still
        // the SAME real person the whole time — the box legitimately shrinks for a handful of ticks (LiDAR
        // shadow cone up close, a nearby fused object intermittently winning the Kuhn assignment, viewing-angle
        // changes...). But removing it outright brought back a DIFFERENT failure the unconditional version used
        // to catch: a track's identity genuinely drifting onto a smaller, different object. The fix is neither
        // "always trust shrink" nor "never trust it" — it's "trust it only when YOLO's OWN 2D tracker also says
        // this is a different box": det_track_id (this tick's own YOLO 2D track id, from
        // dbscan_detector_node's yolo_refine) vs. prev_track_id (the id the current high-water mark was built
        // on, captured above BEFORE this tick's update). Same real object, momentarily smaller for a sensor
        // reason -> det_track_id stays the SAME as prev_track_id (YOLO's own tracker never lost it) -> shrink is
        // ignored, exactly like the fix that removed the false positives. Genuinely a different, smaller object
        // -> either a brand-new det_track_id (YOLO itself re-acquired/switched identity) or no fresh YOLO
        // evidence at all this tick (det_track_id < 0, e.g. LiDAR-only) -> shrink is NOT ignored, restoring the
        // original protection. Only ever evaluated with BOTH ids known (>= 0) — a LiDAR-only tick has nothing to
        // compare and falls through to "not ignored" by the id_changed test below, same as before this fix.
        if (tr.yolo_x_width > 0.0 && tr.yolo_y_width > 0.0) {
            const double growth_x = (det_size.x - tr.yolo_x_width) / std::max(tr.yolo_x_width, 0.01);
            const double growth_y = (det_size.y - tr.yolo_y_width) / std::max(tr.yolo_y_width, 0.01);
            const bool grew = growth_x > yolo_base_mismatch_thresh_ || growth_y > yolo_base_mismatch_thresh_;
            const bool id_known_same = det_track_id >= 0 && prev_track_id >= 0 && det_track_id == prev_track_id;
            // Shrink only counts inside the FOV, where YOLO can tell a different object from the same one seen
            // smaller. Outside it nothing can adjudicate, and a close person's LiDAR box shrinks routinely
            // (shadow cone, seen from behind) — that cleared "person" off people standing behind the robot.
            // v1 ignores shrinkage altogether for the same reason ("a physical artifact, not an ID swap").
            // ...and only for a box that has camera points this tick: the baseline is built on camera-covered
            // (L+camera) boxes, and the LiDAR-only box of the same person is far narrower. On the benchmark bags
            // the depth stream drops frames for up to 0.6 s; each gap made the person's box "LiDAR-only", the
            // shrink fired and stripped "person" off a person standing in front of the camera.
            const bool shrank = inside_fov && camera_covered && !id_known_same &&
                                 (growth_x < -yolo_base_shrink_thresh_ || growth_y < -yolo_base_shrink_thresh_);
            if (grew || shrank) {
                if (++tr.yolo_base_mismatch_streak >= max_yolo_base_mismatch_frames_) {
                    tr.best_class.clear();
                    noteLost(tr, grew ? "box_grew" : "box_shrank");
                    tr.class_votes.clear();
                    tr.pending_class.clear();
                    tr.pending_class_ticks = 0;
                    tr.yolo_base_mismatch_streak = 0;
                    tr.yolo_x_width = tr.yolo_y_width = 0.0;
                    tr.last_yolo_track_id = -1;
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                        "track #%d: cleared class '%s' — box %s %.0f%%/%.0f%% past its YOLO baseline for %d "
                        "ticks (%s FOV, yolo_id %d->%d)",
                        id, cleared_class.c_str(), grew ? "grew" : "shrank", growth_x * 100.0, growth_y * 100.0,
                        max_yolo_base_mismatch_frames_, inside_fov ? "inside" : "outside",
                        prev_track_id, det_track_id);
                    handOverClass(id, cleared_class);
                }
            } else {
                tr.yolo_base_mismatch_streak = 0;
            }
        } else {
            tr.yolo_base_mismatch_streak = 0;
        }
    }

    // A vote is cast whenever a detection carries a class, regardless of which camera produced it — see
    // Track::class_votes. Takes the class directly (not a Detection3D) since the caller may have substituted
    // yoloClassAtPixel()'s fallback for the primary depth-leaf class — see the call sites' own comments.
    //
    // FIRST-CLASSIFICATION DEBOUNCE (no v1 equivalent): a track that already HAS a class keeps the original
    // immediate argmax behavior below — by then its identity is well-established and SEMANTIC DECAY already
    // guards against staleness. A track that has NEVER been classified requires the SAME class on
    // track_first_class_confirm_ticks CONSECUTIVE ticks before best_class is set for the first time at all.
    // Added after an observed failure: dbscan_detector_node's own nested-cluster merge/absorb can, for exactly
    // one tick, fuse a person's cluster with a nearby STATIC object's (e.g. a person brushing past furniture) —
    // YOLO refinement correctly re-splits them back into two boxes most of the time, but when the leftover
    // (static-object-only) points fall below its own minimum-point floor that tick, no residual box is
    // produced at all, and the single merged "person"-refined box can end up matched to the FURNITURE's own
    // long-confirmed, previously-unclassified track if its predicted position happens to be the closer one —
    // one single-tick voteClass() call was enough to paint it "person" (green) outright, with nothing but the
    // (much slower, up-to-track_max_non_yolo_in_fov_frames-tick) SEMANTIC DECAY to eventually clear it again.
    // Requiring the SAME class to repeat is a real bar: a one-off contamination tick essentially never repeats
    // identically on the SAME track the very next tick (the merge/split is itself usually different then) — BUT
    // empirically (live-bag diagnostic logging, see the first-classification RCLCPP_WARN at the call site) this
    // alone was NOT enough: a long-lived, previously-unclassified track (hundreds of matched ticks — almost
    // certainly a static object, never a brand-new detection) was observed repeatedly winning "person" over
    // several consecutive ticks. A first attempt gated each INDIVIDUAL tick's raw jump against a minimum — this
    // was STILL not enough: it can't tell real directed walking apart from ordinary centroid JITTER, since a
    // static cluster's noisy centroid can easily clear a modest per-tick threshold on 2-3 ticks in a row without
    // the track ever actually going anywhere net (confirmed on the live bag: one track accumulated three
    // individually-qualifying ~0.1m ticks while its NET displacement across the whole window was ~0.28m over 5
    // SECONDS — essentially stationary; a genuinely walking person covers that in under a second). Fixed by
    // checking NET displacement over the whole debounce window instead of any single tick: pending_class_ticks
    // counts how long the SAME class has been pending, pending_class_start_pos is the raw position when that
    // streak began. For an ESTABLISHED track (hits >= first_class_established_hits_ — a brand-new track is
    // never old enough to trigger any of this, so a genuinely freshly-visible real object is unaffected): the
    // debounce window is first_class_established_confirm_ticks (its own tunable, independent of the plain
    // first_class_confirm_ticks_ above even though both currently default to the same value), and when that
    // many ticks are reached the NET displacement from pending_class_start_pos to right now must clear
    // first_class_min_jump — if it hasn't, the window simply restarts from here (not rejected outright: if this
    // IS a real, just-slower-than-usual person, sustained real motion will eventually clear the bar over a
    // later window; a genuinely static object sitting in a contamination hot-spot never will, by construction).
    // strong: the class came from dbscan_detector_node's own depth-leaf refinement (YOLO mask corroborated by
    // the depth points inside it), not from the monocular LiDAR-only pixel fallback.
    void voteClass(Track& tr, const std::string& cls, const geometry_msgs::msg::Point& cur_pos, bool strong) const {
        if (cls.empty()) return;
        if (tr.best_class.empty()) {
            if (cls != tr.pending_class) {
                tr.pending_class = cls;
                tr.pending_class_ticks = 0;
                tr.pending_strong_ticks = 0;
                tr.pending_class_start_pos = cur_pos;
            }
            ++tr.pending_class_ticks;
            // a weak vote of the SAME class agrees with the strong ones: with first_class_weak_keeps_streak it leaves
            // the streak as is (a far parked bike alternates depth-leaf and pixel-fallback evidence tick by tick)
            if (strong) ++tr.pending_strong_ticks;
            else if (!first_class_weak_keeps_streak_) tr.pending_strong_ticks = 0;
            const bool established = tr.hits >= first_class_established_hits_;
            const int need_ticks = established ? first_class_established_confirm_ticks_ : first_class_confirm_ticks_;
            if (tr.pending_class_ticks < need_ticks) return;
            if (established) {
                const double net = std::hypot(cur_pos.x - tr.pending_class_start_pos.x, cur_pos.y - tr.pending_class_start_pos.y);
                // An established, never-classified track must have MOVED to take its first class (contamination
                // guard, see above) — except when the evidence is strong and keeps repeating: a person who was
                // already standing there before YOLO first saw them (robot start-up, or reappearing after an
                // occlusion long enough to lose the class) would otherwise never become potentially_dynamic
                // until they walked. A static object can still be painted by a one-off depth-leaf mistake, but
                // not for track_first_class_static_confirm_ticks consecutive ticks.
                const bool repeated_strong = tr.pending_strong_ticks >= first_class_static_confirm_ticks_;
                if (net < first_class_min_jump_ && !repeated_strong) {
                    if (!strong) {  // weak evidence: restart the displacement window, as before
                        tr.pending_class_ticks = 0;
                        tr.pending_class_start_pos = cur_pos;
                    }
                    return;
                }
            }
            tr.pending_class.clear();
            tr.pending_class_ticks = 0;
            tr.pending_strong_ticks = 0;
        }
        if (tr.best_class.empty()) tr.cls_from = strong ? "leaf" : "projection";
        const int votes = ++tr.class_votes[cls];
        if (tr.best_class.empty() || votes > tr.class_votes[tr.best_class]) tr.best_class = cls;
    }

    // Whitelist membership check (see semantic_dynamic_classes_'s own constructor comment, v1 parity): ANY
    // class still gets voted/displayed via voteClass() above, but only a class in this list counts as
    // "potentially-dynamic" semantic EVIDENCE — i.e. is allowed to exempt a track from static-death, grant the
    // potentially_dynamic label, or fast-path confirmation/dynamic-label-debounce the way v1's is_yolo_candidate
    // (itself already whitelist-filtered at ingestion) does.
    bool isDynamicClass(const std::string& cls) const {
        return !cls.empty() && semantic_dynamic_classes_.count(cls) > 0;
    }

    // track_fragment_merge_margin: see the parameter's own comment. Rewrites msg (a merged copy) and points_by_det.
    void mergeFragments(vision_msgs::msg::Detection3DArray::ConstSharedPtr& msg,
                        std::map<size_t, std::vector<Eigen::Vector3f>>& points_by_det,
                        const std::vector<int>& track_ids, const std::vector<Eigen::Vector3d>& predicted_pos) const {
        const size_t nd = msg->detections.size();
        std::vector<int> owner(nd, -1);
        // biggest moving tracks first: a car claims its pieces before a fragment track sitting on one of them
        std::vector<size_t> order(track_ids.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        auto fpOf = [&](size_t ti) { const Track& t = tracks_.at(track_ids[ti]); return std::max(t.size.x, t.size.y); };
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return fpOf(a) > fpOf(b); });
        bool any = false;
        for (size_t ti : order) {
            const Track& tr = tracks_.at(track_ids[ti]);
            if (!tr.confirmed || planarSpeed(tr.kf.vel()) < dynamic_speed_thresh_) continue;
            const double hx = 0.5 * tr.size.x + fragment_merge_margin_, hy = 0.5 * tr.size.y + fragment_merge_margin_;
            std::vector<size_t> in;
            for (size_t di = 0; di < nd; ++di) {
                if (owner[di] >= 0) continue;
                const auto& c = msg->detections[di].bbox.center.position;
                if (std::abs(c.x - predicted_pos[ti].x()) > hx || std::abs(c.y - predicted_pos[ti].y()) > hy) continue;
                const std::string cls = detectionClass(msg->detections[di]);
                if (isDynamicClass(cls) && cls != tr.best_class) continue;
                in.push_back(di);
            }
            if (in.size() < 2) continue;
            for (size_t di : in) owner[di] = static_cast<int>(ti);
            any = true;
        }
        if (!any) return;
        applyOwnerMerge(msg, points_by_det, owner);
    }
    // the detections sharing an owner (>= 0) become one axis-aligned union box, points pooled; msg/points_by_det rewritten
    static void applyOwnerMerge(vision_msgs::msg::Detection3DArray::ConstSharedPtr& msg,
                                std::map<size_t, std::vector<Eigen::Vector3f>>& points_by_det, const std::vector<int>& owner) {
        const size_t nd = msg->detections.size();
        auto out = std::make_shared<vision_msgs::msg::Detection3DArray>();
        out->header = msg->header;
        std::map<size_t, std::vector<Eigen::Vector3f>> pts;
        std::map<int, size_t> merged_idx;   // track index -> index of its merged detection in out
        for (size_t di = 0; di < nd; ++di) {
            const auto& d = msg->detections[di];
            const auto pit = points_by_det.find(di);
            if (owner[di] < 0) {
                const size_t k = out->detections.size(); out->detections.push_back(d);
                if (pit != points_by_det.end()) pts[k] = pit->second;
                continue;
            }
            const auto mit = merged_idx.find(owner[di]);
            if (mit == merged_idx.end()) {
                const size_t k = out->detections.size(); out->detections.push_back(d);
                auto& b = out->detections.back().bbox;   // axis-aligned from here on (union of pieces)
                const double ex = boxHalfExtentX(d.bbox), ey = boxHalfExtentY(d.bbox);
                b.size.x = 2.0 * ex; b.size.y = 2.0 * ey;
                b.center.orientation = geometry_msgs::msg::Quaternion();
                merged_idx[owner[di]] = k;
                if (pit != points_by_det.end()) pts[k] = pit->second;
                continue;
            }
            auto& m = out->detections[mit->second];
            auto& b = m.bbox;
            const double ex = boxHalfExtentX(d.bbox), ey = boxHalfExtentY(d.bbox);
            const double x0 = std::min(b.center.position.x - 0.5 * b.size.x, d.bbox.center.position.x - ex);
            const double x1 = std::max(b.center.position.x + 0.5 * b.size.x, d.bbox.center.position.x + ex);
            const double y0 = std::min(b.center.position.y - 0.5 * b.size.y, d.bbox.center.position.y - ey);
            const double y1 = std::max(b.center.position.y + 0.5 * b.size.y, d.bbox.center.position.y + ey);
            const double z0 = std::min(b.center.position.z - 0.5 * b.size.z, d.bbox.center.position.z - 0.5 * d.bbox.size.z);
            const double z1 = std::max(b.center.position.z + 0.5 * b.size.z, d.bbox.center.position.z + 0.5 * d.bbox.size.z);
            b.center.position.x = 0.5 * (x0 + x1); b.center.position.y = 0.5 * (y0 + y1); b.center.position.z = 0.5 * (z0 + z1);
            b.size.x = x1 - x0; b.size.y = y1 - y0; b.size.z = z1 - z0;
            if (m.results.empty() && !d.results.empty()) m.results = d.results;
            if (pit != points_by_det.end()) { auto& v = pts[mit->second]; v.insert(v.end(), pit->second.begin(), pit->second.end()); }
        }
        msg = out;
        points_by_det.swap(pts);
    }
    // track_vehicle_memory (a): see the parameter's own comment
    void mergeVehiclePieces(vision_msgs::msg::Detection3DArray::ConstSharedPtr& msg,
                            std::map<size_t, std::vector<Eigen::Vector3f>>& points_by_det,
                            const std::vector<int>& track_ids, const std::vector<Eigen::Vector3d>& predicted_pos) {
        const size_t nd = msg->detections.size();
        std::vector<int> owner(nd, -1);
        struct Fp { size_t ti; double hl, hw, ux, uy; };
        std::vector<Fp> fps;
        for (size_t ti = 0; ti < track_ids.size(); ++ti) {
            const Track& tr = tracks_.at(track_ids[ti]);
            Fp f{ti, 0, 0, 0, 0};
            if (!tr.confirmed || tr.retired || !vehicleFootprint(tr, f.hl, f.hw, f.ux, f.uy)) continue;
            fps.push_back(f);
        }
        // largest remembered vehicle first
        std::sort(fps.begin(), fps.end(), [](const Fp& a, const Fp& b) { return a.hl > b.hl; });
        // 15/12: a vehicle never takes a piece that a track moving differently from it is about to claim (a pedestrian
        // walking past a parked car): confirmed tracks whose velocity differs from the host's by >= the dynamic bar
        std::vector<size_t> movers;
        for (size_t ti = 0; ti < track_ids.size(); ++ti) {
            const Track& t = tracks_.at(track_ids[ti]);
            if (t.confirmed && !t.retired && planarSpeed(t.kf.vel()) >= dynamic_speed_thresh_) movers.push_back(ti);
        }
        bool any = false;
        for (const auto& f : fps) {
            const Track& tr = tracks_.at(track_ids[f.ti]);
            const Eigen::Vector3d& c0 = predicted_pos[f.ti];
            const Eigen::Vector3d vh = tr.kf.vel();
            auto claimed = [&](const vision_msgs::msg::Detection3D& d) {
                for (size_t mi : movers) {
                    if (mi == f.ti) continue;
                    if (planarSpeed(tracks_.at(track_ids[mi]).kf.vel() - vh) < dynamic_speed_thresh_) continue;
                    if (std::hypot(predicted_pos[mi].x() - d.bbox.center.position.x, predicted_pos[mi].y() - d.bbox.center.position.y) <= 1.0) return true;
                }
                return false; };
            std::vector<size_t> in;
            for (size_t di = 0; di < nd; ++di) {
                if (owner[di] >= 0) continue;
                const auto& d = msg->detections[di];
                const std::string cls = detectionClass(d);
                if (isDynamicClass(cls) && !veh_mem_classes_.count(cls) && cls != tr.best_class) continue;
                if (std::max(d.bbox.size.x, d.bbox.size.y) > 2.0 * f.hl + veh_mem_margin_) continue;
                if (!insideFootprint(d.bbox.center.position.x, d.bbox.center.position.y, c0.x(), c0.y(), f.hl, f.hw, f.ux, f.uy, veh_mem_margin_)) continue;
                if (claimed(d)) { ++veh_mem_claimed_; continue; }
                in.push_back(di);
            }
            if (in.size() < 2) continue;
            for (size_t di : in) owner[di] = static_cast<int>(f.ti);
            veh_mem_merged_ += in.size() - 1;
            any = true;
        }
        if (any) applyOwnerMerge(msg, points_by_det, owner);
    }
    // track_vehicle_memory (b): duplicates of a vehicle (see the parameter's own comment); run after this tick's updates
    void retireVehicleDuplicates() {
        if (!veh_mem_ || veh_mem_dup_ticks_ <= 0) return;
        struct Fp { int id; double hl, hw, ux, uy; Eigen::Vector3d c; };
        std::vector<Fp> fps;
        for (auto& [id, tr] : tracks_) {
            Fp f{id, 0, 0, 0, 0, tr.kf.pos()};
            if (tr.confirmed && !tr.retired && vehicleFootprint(tr, f.hl, f.hw, f.ux, f.uy)) fps.push_back(f);
        }
        for (auto& [id, tr] : tracks_) {
            if (!tr.confirmed || tr.retired) continue;
            int host = -1;
            const Eigen::Vector3d p = tr.kf.pos();
            for (const auto& f : fps) {
                if (f.id == id) continue;
                const Track& h = tracks_.at(f.id);
                if (!tr.matched_last_tick && !h.matched_last_tick) continue;   // one of the two must be observed now
                if (planarSpeed(tr.kf.vel() - h.kf.vel()) >= dynamic_speed_thresh_) continue;   // moves differently: not a piece of it
                if (isDynamicClass(tr.best_class) && !veh_mem_classes_.count(tr.best_class) && tr.best_class != h.best_class) continue;
                if (std::max(tr.size.x, tr.size.y) > 2.0 * f.hl + veh_mem_margin_) continue;
                if (!insideFootprint(p.x(), p.y(), f.c.x(), f.c.y(), f.hl, f.hw, f.ux, f.uy, veh_mem_margin_)) continue;
                host = f.id; break;
            }
            if (host < 0 || host != tr.dup_host) tr.dup_ticks = 0;
            tr.dup_host = host;
            if (host >= 0) ++tr.dup_ticks;
        }
        for (auto& [id, tr] : tracks_) {
            if (tr.retired || tr.dup_host < 0 || tr.dup_ticks < veh_mem_dup_ticks_) continue;
            auto hit = tracks_.find(tr.dup_host);
            if (hit == tracks_.end() || hit->second.retired) continue;
            Track& h = hit->second;
            // a piece (shorter than 60% of the host's remembered length) always yields to the vehicle, whatever its
            // age; between two vehicle-sized tracks the one with fewer hits yields
            double hl = 0, hw = 0, ux = 0, uy = 0;
            const bool piece = vehicleFootprint(h, hl, hw, ux, uy) && std::max(tr.size.x, tr.size.y) < 0.6 * 2.0 * hl;
            Track& loser = (piece || tr.hits <= h.hits) ? tr : h;
            Track& keeper = (&loser == &tr) ? h : tr;
            if (keeper.best_class.empty() && !loser.best_class.empty()) { keeper.best_class = loser.best_class; keeper.cls_from = "duplicate"; keeper.class_votes = loser.class_votes; keeper.class_seen = std::max(keeper.class_seen, loser.class_seen); }
            loser.retired = true; loser.missed_in_a_row = 1 << 20;
            ++veh_mem_retired_;
            if (debug_lifecycle_)
                RCLCPP_INFO(get_logger(), "[lifecycle] vehicle duplicate: #%d retired, #%d kept (%d ticks inside)", loser.id, keeper.id, tr.dup_ticks);
        }
    }
    // track_absorb_pieces: see the parameter's own comment. Grows the box of each matched detection by the unmatched
    // pieces of the same rigid body (msg rewritten as a copy, same indices; points pooled); absorbed[di] = 1 for them.
    size_t absorbPieces(vision_msgs::msg::Detection3DArray::ConstSharedPtr& msg,
                        std::map<size_t, std::vector<Eigen::Vector3f>>& points_by_det,
                        const std::vector<int>& track_ids, const std::vector<int>& track_to_det,
                        const std::vector<int>& det_to_track, std::vector<char>& absorbed) const {
        const size_t nd = msg->detections.size();
        absorbed.assign(nd, 0);
        // corners of a box projected on a unit axis: [min, max]
        auto span = [](const vision_msgs::msg::BoundingBox3D& b, double ux, double uy) {
            const double yaw = yawOf(b.center.orientation), c = std::cos(yaw), s = std::sin(yaw);
            const double h = 0.5 * std::abs(b.size.x * (c * ux + s * uy)) + 0.5 * std::abs(b.size.y * (-s * ux + c * uy));
            const double m = b.center.position.x * ux + b.center.position.y * uy;
            return std::array<double, 2>{m - h, m + h};
        };
        std::shared_ptr<vision_msgs::msg::Detection3DArray> out;
        size_t n_abs = 0;
        for (size_t ti = 0; ti < track_ids.size(); ++ti) {
            const int dj = track_to_det[ti];
            if (dj < 0) continue;
            const Track& tr = tracks_.at(track_ids[ti]);
            if (!tr.confirmed) continue;
            // heading: the KF velocity when the track moves, else its last box's long axis
            const Eigen::Vector3d v = tr.kf.vel();
            double hx, hy;
            if (planarSpeed(v) >= dynamic_speed_thresh_) { const double n = std::hypot(v.x(), v.y()); hx = v.x() / n; hy = v.y() / n; }
            else {
                const double yaw = yawOf(tr.orientation) + (tr.size.y > tr.size.x ? M_PI_2 : 0.0);
                hx = std::cos(yaw); hy = std::sin(yaw);
            }
            const double ext = trackExtent(tr);
            const double max_len = ext + (jitter_fp_scale_ > 0.0 ? jitter_fp_scale_ * 0.5 * ext : 0.0);
            const auto& base = (out ? out->detections : msg->detections)[static_cast<size_t>(dj)].bbox;
            auto u = span(base, hx, hy), w = span(base, -hy, hx);
            double piece_w = w[1] - w[0];
            std::vector<size_t> take;
            for (size_t di = 0; di < nd; ++di) {
                if (det_to_track[di] >= 0 || absorbed[di]) continue;
                const auto& d = msg->detections[di];
                const std::string cls = detectionClass(d);
                if (isDynamicClass(cls) && cls != tr.best_class) continue;
                const auto du = span(d.bbox, hx, hy), dw = span(d.bbox, -hy, hx);
                const double len = std::max(u[1], du[1]) - std::min(u[0], du[0]);
                const double wid = std::max(w[1], dw[1]) - std::min(w[0], dw[0]);
                if (len > max_len || wid > std::max(piece_w, dw[1] - dw[0]) + absorb_lateral_margin_) continue;
                u = {std::min(u[0], du[0]), std::max(u[1], du[1])};
                w = {std::min(w[0], dw[0]), std::max(w[1], dw[1])};
                piece_w = w[1] - w[0];
                take.push_back(di);
            }
            if (take.empty()) continue;
            if (!out) out = std::make_shared<vision_msgs::msg::Detection3DArray>(*msg);
            auto& m = out->detections[static_cast<size_t>(dj)];
            double z0 = m.bbox.center.position.z - 0.5 * m.bbox.size.z, z1 = m.bbox.center.position.z + 0.5 * m.bbox.size.z;
            for (size_t di : take) {
                const auto& d = msg->detections[di].bbox;
                z0 = std::min(z0, d.center.position.z - 0.5 * d.size.z); z1 = std::max(z1, d.center.position.z + 0.5 * d.size.z);
                if (m.results.empty() && !msg->detections[di].results.empty()) m.results = msg->detections[di].results;
                const auto pit = points_by_det.find(di);
                if (pit != points_by_det.end()) { auto& pv = points_by_det[static_cast<size_t>(dj)]; pv.insert(pv.end(), pit->second.begin(), pit->second.end()); }
                absorbed[di] = 1;
                ++n_abs;
            }
            // union box in the heading frame
            const double cu = 0.5 * (u[0] + u[1]), cw = 0.5 * (w[0] + w[1]);
            m.bbox.center.position.x = cu * hx - cw * hy;
            m.bbox.center.position.y = cu * hy + cw * hx;
            m.bbox.center.position.z = 0.5 * (z0 + z1);
            m.bbox.size.x = u[1] - u[0]; m.bbox.size.y = w[1] - w[0]; m.bbox.size.z = z1 - z0;
            const double yaw = std::atan2(hy, hx);
            m.bbox.center.orientation.x = 0.0; m.bbox.center.orientation.y = 0.0;
            m.bbox.center.orientation.z = std::sin(0.5 * yaw); m.bbox.center.orientation.w = std::cos(0.5 * yaw);
        }
        if (out) msg = out;
        return n_abs;
    }
    // world-frame half extents of a (yawed) box
    static double boxHalfExtentX(const vision_msgs::msg::BoundingBox3D& b) {
        const double yaw = yawOf(b.center.orientation);
        return 0.5 * (std::abs(std::cos(yaw)) * b.size.x + std::abs(std::sin(yaw)) * b.size.y);
    }
    static double boxHalfExtentY(const vision_msgs::msg::BoundingBox3D& b) {
        const double yaw = yawOf(b.center.orientation);
        return 0.5 * (std::abs(std::sin(yaw)) * b.size.x + std::abs(std::cos(yaw)) * b.size.y);
    }
    static double yawOf(const geometry_msgs::msg::Quaternion& q) {
        return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    }

    // tick timing diagnostic: [prep, association, class fallback, matched updates, spawn, publish] ms, medians every 50 ticks
    std::vector<std::array<double, 7>> tick_ms_;
    double tick_age_ms_ = 0.0;
    std::vector<double> tick_ages_;
    std::chrono::steady_clock::time_point tick_t_[7];
    void tickMark(int k) { tick_t_[k] = std::chrono::steady_clock::now(); }
    void tickReport(size_t ntracks) {
        std::array<double, 7> v{};
        for (int k = 1; k < 7; ++k) v[k - 1] = std::chrono::duration<double, std::milli>(tick_t_[k] - tick_t_[k - 1]).count();
        v[6] = static_cast<double>(ntracks);
        tick_ms_.push_back(v);
        tick_ages_.push_back(tick_age_ms_);
        if (tick_ms_.size() < static_cast<size_t>(tick_report_every_)) return;
        std::nth_element(tick_ages_.begin(), tick_ages_.begin() + tick_ages_.size() / 2, tick_ages_.end());
        RCLCPP_INFO(get_logger(), "tick timing: detections age at callback start %.1f ms (median)", tick_ages_[tick_ages_.size() / 2]);
        tick_ages_.clear();
        auto med = [this](int k) { std::vector<double> x; for (const auto& a : tick_ms_) x.push_back(a[k]);
                                   std::nth_element(x.begin(), x.begin() + x.size() / 2, x.end()); return x[x.size() / 2]; };
        auto mx = [this](int k) { double m = 0; for (const auto& a : tick_ms_) m = std::max(m, a[k]); return m; };
        RCLCPP_INFO(get_logger(), "tick timing (median/max of 50, ms): prep %.1f/%.1f assoc %.1f/%.1f fallback %.1f/%.1f "
                    "matched %.1f/%.1f spawn %.1f/%.1f publish %.1f/%.1f | tracks %.0f",
                    med(0), mx(0), med(1), mx(1), med(2), mx(2), med(3), mx(3), med(4), mx(4), med(5), mx(5), med(6));
        if (inherit_motion_dist_ >= 0.0)
            RCLCPP_INFO(get_logger(), "inherited motion: %zu heirs, %zu revoked on probation (total)", inherit_count_, inherit_revoked_);
        if (exit_class_heir_dist_ >= 0.0)
            RCLCPP_INFO(get_logger(), "exit class heirs: %d new tracks took a lost track's class (total)", exit_class_heirs_);
        if (class_anchor_carrier_)
            RCLCPP_INFO(get_logger(), "class anchors: %zu, erased as the carrier left %zu, transfers blocked by a live carrier %zu (total)",
                        class_anchors_.size(), anchor_carrier_left_, anchor_carrier_blocked_);
        if (projection_person_max_height_ > 0.0)
            RCLCPP_INFO(get_logger(), "projection: %zu times a person box refused as too tall for the range (total)", projection_too_tall_);
        if (debug_pd_) {
            std::string w;
            for (const auto& [k, n] : why_count_) w += " " + k + "=" + std::to_string(n);
            RCLCPP_INFO(get_logger(), "labels published, by reason (total):%s", w.c_str());
        }
        if (followed_ownership_)
            RCLCPP_INFO(get_logger(), "followed ownership: %zu candidate pairs refused, the box belongs to a track that may move (total)", followed_refused_);
        if (class_carry_min_seen_ > 0)
            RCLCPP_INFO(get_logger(), "class carry: %zu classes cleared on leaving the images, too few YOLO boxes (total)", class_carry_cleared_);
        if (class_rec_min_share_ > 0.0)
            RCLCPP_INFO(get_logger(), "class recognition: memory of the place refused %zu times, class cleared on leaving the image %zu (total)",
                        class_rec_refused_, class_rec_cleared_);
        if (coast_needs_motion_)
            RCLCPP_INFO(get_logger(), "coast without proven motion: %zu misses held in place (total)", coast_held_);
        if (inherit_class_)
            RCLCPP_INFO(get_logger(), "inherit motion: the class passed too %zu times (total)", inherit_class_count_);
        if (return_not_stood_ || doubt_low_return_)
            RCLCPP_INFO(get_logger(), "return: %zu candidate pairs refused, the box stood there while the track was elsewhere; %zu returns under half the height (total)", stood_refused_, low_returns_);
        if (stay_if_occupied_)
            RCLCPP_INFO(get_logger(), "stay if occupied: %zu candidate pairs refused, the track's place still has its box (total)", stay_refused_);
        if (extent_assoc_margin_ >= 0.0)
            RCLCPP_INFO(get_logger(), "extent assoc: %zu candidate pairs inside a moving track's extent (total)", extent_matches_);
        if (pose_at_stamp_)
            RCLCPP_INFO(get_logger(), "pose at the scan's stamp: %ld asked, %ld not there, latest used (total)", pose_asked_, pose_missing_);
        if (static_anchor_r_ > 0.0)
            RCLCPP_INFO(get_logger(), "static anchor: %zu candidate pairs rejected (total)", static_anchor_rejects_);
        if (height_same_place_r_ > 0.0)
            RCLCPP_INFO(get_logger(), "posture: %zu height rejects waived on the track's own spot (total)", posture_waived_);
        if (shape_assoc_ || publish_coasting_pd_ticks_ > 0)
            RCLCPP_INFO(get_logger(), "shape assoc: %zu in-shape candidates, %zu hull resets; PD coasting publications %zu (total)",
                        shape_in_matches_, shape_hull_resets_, pd_coast_pubs_);
        if (travel_proof_inherit_min_dist_ > 0.0)
        {
            RCLCPP_INFO(get_logger(), "path history inherited by %d new tracks in the last 50 ticks", proof_inherits_);
            const auto& q = proof_diag_;
            RCLCPP_INFO(get_logger(), "path proof, tracks that inherited a >= 3 m object: evaluated %d | short window %d | distance %d | straightness %d | "
                        "regularity %d | occlusion veto %d | speed below bar %d | proven %d", q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
            proof_diag_.fill(0);
        }
        if (veh_mem_)
            RCLCPP_INFO(get_logger(), "vehicle memory: %zu pieces merged into a remembered vehicle, %zu duplicate tracks retired, %zu pieces left to a track moving differently (total)",
                        veh_mem_merged_, veh_mem_retired_, veh_mem_claimed_);
        if (motion_group_ticks_ > 0) {
            RCLCPP_INFO(get_logger(), "motion-coherent groups: %.2f/tick, %.1f members each, %.3f ms/tick (last 50 ticks)",
                        group_count_ / 50.0, group_count_ ? static_cast<double>(group_members_) / group_count_ : 0.0, group_ms_ / 50.0);
            group_count_ = 0; group_members_ = 0; group_ms_ = 0.0;
        }
        proof_inherits_ = 0;
        tick_ms_.clear();
    }
    void onFused(const vision_msgs::msg::Detection3DArray::ConstSharedPtr& in_msg) {
        tickMark(0);
        tick_age_ms_ = (now() - rclcpp::Time(in_msg->header.stamp)).seconds() * 1000.0;
        vision_msgs::msg::Detection3DArray::ConstSharedPtr msg = in_msg;
        const double stamp = stampSec(msg->header.stamp);
        double dt = last_stamp_ > 0.0 ? stamp - last_stamp_ : 0.1;
        if (dt <= 0.0 || dt > 1.0) dt = 0.1;  // clock jump (bag loop) or first message: fall back to the nominal LiDAR period
        last_stamp_ = stamp;
        class_anchors_.erase(std::remove_if(class_anchors_.begin(), class_anchors_.end(),
            [&](const ClassAnchor& an) {
                if (stamp - an.last > class_anchor_ttl_) return true;
                if (!class_anchor_carrier_ || an.carrier < 0) return false;
                // track_class_anchor_carrier: the carrier left the spot -> the object is gone, the memory is void
                const auto it = tracks_.find(an.carrier);
                if (it == tracks_.end()) return false;                     // carrier died on the spot: anchor holds
                const bool left = std::hypot(it->second.last_obs.x - an.x, it->second.last_obs.y - an.y) > class_anchor_radius_;
                if (left) ++anchor_carrier_left_;
                return left;
            }), class_anchors_.end());
        refreshCameraTf(msg->header.stamp);  // once per tick, not per track — see its own comment
        refreshLidarTf(msg->header.stamp);
        std::set<size_t> reduced;   // track_points_by_box
        std::map<size_t, std::vector<Eigen::Vector3f>> points_by_det = points_by_box_ ? pointsByBox(msg->header.stamp, reduced) : parsePointsByDetection(stamp);

        // Predicted position per track (this tick's Kalman prediction) + each track's own previous raw
        // observation — the same two reference points v1's computeAssociationScore compares a detection against.
        std::vector<int> track_ids;
        std::vector<Eigen::Vector3d> predicted_pos;
        for (auto& [id, tr] : tracks_) {
            if (coast_needs_motion_) tr.state_before = tr.kf.x_;
            if (coast_no_acc_ && tr.unmatched_streak > 0) tr.kf.x_.segment<3>(6).setZero();
            if (kf_cv_) tr.kf.dropAcceleration();
            tr.kf.predict(dt, q_pos_, q_vel_, kf_cv_ ? 0.0 : q_acc_);
            track_ids.push_back(id);
            predicted_pos.push_back(tr.kf.pos());
        }
        if (fragment_merge_margin_ >= 0.0) mergeFragments(msg, points_by_det, track_ids, predicted_pos);
        if (veh_mem_) mergeVehiclePieces(msg, points_by_det, track_ids, predicted_pos);

        const size_t nt = track_ids.size(), nd = msg->detections.size();
        // static anchor: predicted positions of the confirmed tracks that move (published dynamic or of a dynamic class)
        std::vector<std::pair<int, Eigen::Vector2d>> movers;
        if (static_anchor_r_ > 0.0)
            for (size_t k = 0; k < nt; ++k) {
                const Track& m = tracks_.at(track_ids[k]);
                if (m.confirmed && (m.pub_dynamic || isDynamicClass(m.best_class)))
                    movers.push_back({track_ids[k], Eigen::Vector2d(predicted_pos[k].x(), predicted_pos[k].y())});
            }
        struct Cand { size_t det, track; double score; };
        // track_debug_lifecycle: why each (track, detection) pair was NOT a candidate this tick
        std::map<std::pair<size_t, size_t>, const char*> reject_reason;
        auto noteReject = [&](size_t ti, size_t di, const char* why) {
            if (debug_lifecycle_) reject_reason[{ti, di}] = why;
        };
        // track_stay_if_occupied: tracks whose place is still taken by a box, and the pairs that would leave it
        std::vector<char> occupied(nt, 0);
        if (stay_if_occupied_)
            for (size_t ti = 0; ti < nt; ++ti) {
                const Track& o = tracks_.at(track_ids[ti]);
                if (!o.confirmed || o.pub_dynamic) continue;
                const double r = std::max(0.3, 0.5 * std::max(o.size.x, o.size.y));
                for (const auto& d : msg->detections)
                    if (std::hypot(d.bbox.center.position.x - o.last_obs.x, d.bbox.center.position.y - o.last_obs.y) < r) { occupied[ti] = 1; break; }
            }
        auto leavesOccupied = [&](size_t ti, const vision_msgs::msg::Detection3D& d) {
            if (!occupied[ti]) return false;
            const Track& o = tracks_.at(track_ids[ti]);
            const double reach = 0.5 * (std::max(o.size.x, o.size.y) + std::max(d.bbox.size.x, d.bbox.size.y));
            return std::hypot(d.bbox.center.position.x - o.last_obs.x, d.bbox.center.position.y - o.last_obs.y) >= std::max(0.5, reach);
        };
        // track_return_not_where_stood: per box, the scans in which the track was seen > 0.5 m from it, and in how many of them a box was already there
        auto stoodWhileElsewhere = [&](const Track& o, const geometry_msgs::msg::Point& c) {
            if (!return_not_stood_ || !o.confirmed || o.nat_hist.empty() || stamp - o.nat_hist.back()[0] <= kAbsentSec) return false;
            int elsewhere = 0, stood = 0;
            for (const auto& h : o.nat_hist) {
                if (h[0] < o.nat_hist.back()[0] - 2.0 || std::hypot(h[1] - c.x, h[2] - c.y) <= 0.5) continue;
                const auto it = std::lower_bound(boxes_past_.begin(), boxes_past_.end(), h[0] - 0.02, [](const auto& b, double t) { return b.first < t; });
                if (it == boxes_past_.end() || it->first > h[0] + 0.02) continue;
                ++elsewhere;
                for (const auto& b : it->second) if (std::hypot(b.x() - c.x, b.y() - c.y) < 0.3) { ++stood; break; }
            }
            return elsewhere >= 5 && 2 * stood >= elsewhere;
        };
        tickMark(1);
        std::vector<Cand> candidates;
        for (size_t ti = 0; ti < nt; ++ti) {
            Track& tr = tracks_.at(track_ids[ti]);
            const Footprint predFp{predicted_pos[ti].x() - tr.size.x * 0.5, predicted_pos[ti].x() + tr.size.x * 0.5,
                                   predicted_pos[ti].y() - tr.size.y * 0.5, predicted_pos[ti].y() + tr.size.y * 0.5, 0, 0};
            const Footprint prevFp{tr.last_obs.x - tr.size.x * 0.5, tr.last_obs.x + tr.size.x * 0.5,
                                   tr.last_obs.y - tr.size.y * 0.5, tr.last_obs.y + tr.size.y * 0.5, 0, 0};
            // Hoisted out of the per-detection loop below (doesn't depend on di) — used both to FOV-gate the
            // class-mismatch continuity penalty and as half of the LiDAR-only-outside-FOV relaxation test.
            const bool inside_fov_pred = insideAnyCameraFov(predicted_pos[ti]);
            for (size_t di = 0; di < nd; ++di) {
                const auto& d = msg->detections[di];
                const auto& c = d.bbox.center.position;
                const std::string det_class = detectionClass(d);

                // LiDAR-only-outside-FOV relaxation (v1: isLidarOnlyOutsideFovAssociation) — see this
                // constructor's own comment on the three outside_fov_* params. BOTH the predicted and the
                // current position must be outside every camera's FOV, and NEITHER side may carry semantic
                // evidence (a classified pairing already gets its own, separate FOV-aware handling below) —
                // this is the "pure LiDAR, nothing to corroborate against" case the relaxation targets.
                const bool inside_fov_curr = insideAnyCameraFov(Eigen::Vector3d(c.x, c.y, c.z));
                const bool lidar_only_outside_fov = !inside_fov_pred && !inside_fov_curr &&
                                                    det_class.empty() && tr.best_class.empty();
                const double gate_dist = lidar_only_outside_fov ? outside_fov_max_match_dist_ : max_match_dist_;
                const bool large_pair = large_object_footprint_ > 0.0 &&
                    std::max(tr.size.x, tr.size.y) >= large_object_footprint_ &&
                    std::max(d.bbox.size.x, d.bbox.size.y) >= large_object_footprint_;
                double gate_speed = lidar_only_outside_fov ? outside_fov_max_match_speed_ : max_match_speed_;
                if (large_pair) gate_speed = std::max(gate_speed, large_object_max_match_speed_);
                const double gate_size = lidar_only_outside_fov ? outside_fov_max_size_diff_ : max_size_diff_;

                const double predDist = std::hypot(c.x - predicted_pos[ti].x(), c.y - predicted_pos[ti].y());
                const bool in_extent = inTrackExtent(tr, predicted_pos[ti], d);   // track_extent_assoc_margin
                if (in_extent) ++extent_matches_;
                const bool in_shape = inShape(tr, d.bbox) || in_extent;   // track_shape_assoc: centre-based hard gates do not apply
                if (in_shape) ++shape_in_matches_;
                // partial-view jitter allowance (track_jitter_footprint_scale): see the parameter's own comment
                const double jitter = jitter_fp_scale_ > 0.0
                    ? jitter_fp_scale_ * 0.5 * trackExtent(tr) : 0.0;
                if (!in_shape && predDist >= gate_dist + jitter) { noteReject(ti, di, "dist"); continue; }
                // static anchor (track_static_anchor_radius): a confirmed track that has never shown motion (no dynamic
                // class, not dynamic now or in its recent history) stands where its object stands; it re-acquires only
                // within this radius (or half its footprint) of its last observation, so it cannot slide onto a person
                // walking past after its own object lost its cluster (lab 1950: a static neighbour jumped 1.3 m onto a person)
                if (static_anchor_r_ > 0.0 && tr.confirmed && !isDynamicClass(tr.best_class) && !tr.pub_dynamic &&
                    tr.dynamic_ticks == 0 && std::none_of(tr.dynamic_hist.begin(), tr.dynamic_hist.end(), [](bool b) { return b; })) {
                    const double r = std::max(static_anchor_r_, 0.5 * std::max(tr.size.x, tr.size.y));
                    if (std::hypot(c.x - tr.last_obs.x, c.y - tr.last_obs.y) > r) {
                        // only where the candidate is a moving track's object (its prediction within the claim radius):
                        // the takeover case; elsewhere a still object's sliding centroid (partial views) is still followed
                        bool claimed = false;
                        for (const auto& [mid, mp] : movers)
                            if (mid != track_ids[ti] && std::hypot(c.x - mp.x(), c.y - mp.y()) <= static_anchor_claim_r_) { claimed = true; break; }
                        if (claimed) { ++static_anchor_rejects_; noteReject(ti, di, "static_anchor"); continue; }
                    }
                }
                // second observation of a track without a velocity estimate (track_two_point_init): only the physical
                // per-scan displacement bound, scaled by the scans elapsed since the first observation
                const bool no_vel = two_point_init_ && tr.hits == 1;
                if (no_vel) {
                    const double elapsed = tr.last_obs_stamp > 0.0 ? stamp - tr.last_obs_stamp : dt;
                    const double bound = max_natural_motion_dist_ * std::max(1.0, elapsed / std::max(dt, 1e-3));
                    if (!in_shape && std::hypot(c.x - tr.last_obs.x, c.y - tr.last_obs.y) > bound + jitter) { noteReject(ti, di, "speed"); continue; }
                }
                const double reqSpeed = std::max(0.0, predDist - jitter) / std::max(dt, 1e-3);
                if (!in_shape && !no_vel && reqSpeed >= gate_speed) { noteReject(ti, di, "speed"); continue; }
                const double sizeDiff = relSizeDiff(tr.size, d.bbox.size, min_size_diff_floor_);
                if (!in_shape && sizeDiff >= gate_size) { noteReject(ti, di, "size"); continue; }
                // HEIGHT: compare the candidate's TOP (box max z) with the track's smoothed top. Footprint size
                // alone can't tell a person from a table/cart of similar footprint, which is how a track slid onto
                // nearby clutter when its object turned or lost its camera points. The TOP, not the height: the
                // bottom is cut by floor removal and by the LiDAR cone up close (a person's box starts ~0.7 m
                // above the floor at 1 m), while the top still separates a person (>= ~1.2 m even up close) from
                // furniture. Soft score term, plus a hard reject only for a gross mismatch, and only once the
                // track has a settled top (track_height_min_samples matched ticks).
                const double det_top = c.z + 0.5 * d.bbox.size.z;
                const bool height_known = tr.top_samples >= height_min_samples_;
                // posture change (track_height_drop_same_place_radius): a LOWER top on the track's own spot is the same body
                // crouching/sitting/bending, not clutter beside it — no height penalty or reject there
                const bool posture = height_same_place_r_ > 0.0 && det_top < tr.top_z &&
                                     std::hypot(c.x - tr.last_obs.x, c.y - tr.last_obs.y) <= height_same_place_r_;
                if (posture && height_known && std::abs(det_top - tr.top_z) > max_top_diff_) ++posture_waived_;
                const double topDiff = (height_known && !posture) ? std::abs(det_top - tr.top_z) : 0.0;
                if (!in_shape && topDiff > max_top_diff_) { noteReject(ti, di, "height"); continue; }
                // Classified-track baseline size gate (no v1 equivalent): the check above compares the
                // candidate against tr.size, the LATEST matched size — which can drift gradually tick-by-tick,
                // never individually exceeding gate_size, while compounding into a large cumulative change.
                // Confirmed on a live bag: a track classified "person" at a plausible size kept matching a
                // nearby STATIC object every following tick (no fresh 2D YOLO re-confirmation on any of them —
                // det_class.empty() below), each tick's own relative change small enough to pass this gate, yet
                // the box grew ~2x over 9 ticks before decaySemanticEvidence's own (now-faster) growth check
                // finally cleared it — by then the wrong object had already wrongly worn the "person" label for
                // ~1s. tr.yolo_x_width/tr.yolo_y_width (the track's own high-water mark — see
                // decaySemanticEvidence's own comment) is a STABLE reference that does not drift tick-to-tick,
                // so gating the CANDIDATE against that instead — only when nothing this tick freshly
                // re-confirms it is really still the classified object (det_class.empty()) — stops the drift at
                // the very first offending tick, not the ninth. The track simply coasts (missed) rather than
                // matching a since-the-person-left stationary stand-in; max_missed_classified_'s own extra
                // patience still gives the real object plenty of room to be legitimately reacquired later.
                // GROWTH only (v1 parity — see decaySemanticEvidence()'s own comment on why the symmetric
                // shrink check that used to live here and there was removed): rejecting a candidate for being
                // too SMALL blocked re-matching the SAME real person during ordinary occlusion/shadow-cone
                // shrinkage, which is exactly the "fast, unexplained decay" failure this file was chasing.
                if (isDynamicClass(tr.best_class) && det_class.empty() && tr.yolo_x_width > 0.0 && tr.yolo_y_width > 0.0) {
                    const double bx = (d.bbox.size.x - tr.yolo_x_width) / std::max(tr.yolo_x_width, 0.01);
                    const double by = (d.bbox.size.y - tr.yolo_y_width) / std::max(tr.yolo_y_width, 0.01);
                    if (!in_shape && (bx > yolo_base_mismatch_thresh_ || by > yolo_base_mismatch_thresh_)) {
                        noteReject(ti, di, "yolo_base_growth");
                        continue;
                    }
                }

                const Footprint curFp = footprintOf(c, d.bbox.center.orientation, d.bbox.size);
                const double predIou = iou2D(predFp, curFp);
                const double prevDist = std::hypot(c.x - tr.last_obs.x, c.y - tr.last_obs.y);
                const double prevIou = iou2D(prevFp, curFp);

                // Velocity-direction gate + soft penalty (v1: computeVelocityDirectionError /
                // passesVelocityDirectionGate — see this constructor's own comment on the three tiers).
                const double velErr = velocityDirectionError(tr, Eigen::Vector3d(c.x, c.y, c.z), stamp, dt);
                const bool yolo_exempt = !det_class.empty() || !tr.best_class.empty();
                double veldir_gate = tr.confirmed ? max_veldir_error_confirmed_ : max_veldir_error_unconfirmed_;
                if (!inside_fov_pred || yolo_exempt) veldir_gate = std::max(veldir_gate, max_veldir_error_relaxed_);
                if (large_pair) veldir_gate = std::max(veldir_gate, large_object_max_veldir_error_);
                // Hard gate only for a candidate that is NOT already where the KF predicts the object to be: within
                // track_veldir_gate_min_innovation of the prediction the implied velocity is dominated by centroid
                // jitter (the same standing person alternates between a partial LiDAR-only box and the full fused
                // box, whose centres differ by ~0.2-0.3 m = 2-3 m/s over one LiDAR tick), not by real motion, and
                // rejecting it there spawned a duplicate track next to the real one. The soft velErr penalty in
                // the score below still applies.
                if (!in_shape && !no_vel && velErr > veldir_gate && predDist > std::max(veldir_gate_min_innovation_, jitter)) {
                    noteReject(ti, di, "veldir");
                    continue;
                }

                // Natural-motion gate (v1: isNaturalMotion — see its own comment) — only for a track with no
                // identity evidence of its own yet: not confirmed, not classified either side.
                if (!in_shape && !tr.confirmed && !yolo_exempt &&
                    !isNaturalMotion(tr, Eigen::Vector3d(c.x, c.y, c.z), predicted_pos[ti], inside_fov_curr, large_pair, no_vel, jitter)) {
                    noteReject(ti, di, "natural_motion");
                    continue;
                }

                // ID-swap guard (v1's own match_yolo_class_consistency_weight/yolo_track_assoc_bonus), two parts:
                //  1) When BOTH sides carry semantic evidence this tick and it DISAGREES, this is almost certainly
                //     two different physical objects near each other — hard reject, not a soft penalty. Agreement
                //     gets a bonus so the correct pairing wins the global assignment over a rival at similar
                //     distance.
                //  2) The far more common case: exactly ONE side of the pairing carries semantic evidence this
                //     tick. Two different directions, same underlying risk:
                //       a) this tick's TRUE match for an ALREADY-classified track is itself unclassified (YOLO
                //          only refines a fraction of ticks) — a nearby generic object's Kalman PREDICTION can
                //          drift toward the classified track under noise/acceleration even when its own last
                //          RAW observation did not.
                //       b) the mirror, easy to miss: a freshly classified DETECTION (person just became visible
                //          to YOLO) gets absorbed into a nearby, long-lived UNCLASSIFIED track (e.g. a chair's
                //          track) instead of spawning/rejoining the person's own track, simply because that
                //          track's prediction happened to be closest — this is how a generic object "inherits"
                //          a semantic label that was never really its own.
                //     Case (1) is neutral on both — neither pairing has a conflicting class to reject. So here an
                //     extra continuity weight is applied against the TRACK's own last_obs whenever exactly one
                //     side has class evidence, on top of the (smaller) w_prev_pos_/w_prev_iou_ every pair already
                //     gets. Soft/graded, not a hard cutoff, so genuinely fast motion still degrades gracefully —
                //     it just forces a cross-class pairing to be considerably closer to where THIS track really
                //     was than to the raw prediction to win. FOV-gated (v1's own matchYoloClassConsistencyWeight_
                //     behavior): only applied when the TRACK's predicted position is inside a camera's FOV —
                //     outside it, YOLO cannot confirm anything anyway, so absence of fresh evidence there isn't
                //     suspicious and this penalty simply does not apply.
                double class_score = 0.0;
                if (!det_class.empty() && !tr.best_class.empty()) {
                    if (det_class != tr.best_class) { noteReject(ti, di, "class"); continue; }  // hard reject: conflicting semantic evidence
                    class_score = class_match_bonus_;
                } else if (det_class.empty() != tr.best_class.empty() && inside_fov_pred) {
                    class_score = -class_continuity_weight_ * (prevDist / gate_dist);
                }

                // in_shape: distance 0 to the occupied shape; size/top/direction terms capped at their gates
                double score = in_shape
                    ? -w_size_ * std::min(sizeDiff, gate_size) + w_iou_ * predIou + w_prev_iou_ * prevIou + class_score -
                          match_veldir_weight_ * std::min(velErr, veldir_gate) - w_height_ * std::min(topDiff, max_top_diff_)
                    : -w_pos_ * (predDist / gate_dist) - w_size_ * sizeDiff + w_iou_ * predIou -
                          w_prev_pos_ * (prevDist / gate_dist) + w_prev_iou_ * prevIou + class_score -
                          match_veldir_weight_ * velErr - w_height_ * topDiff;
                // Generic stability bonus for any already-confirmed track (v1: confirmedTrackAssocBonus_) —
                // independent of class/FOV, on top of (not instead of) the outside-FOV-specific bonus below.
                if (tr.confirmed) score += confirmed_track_bonus_;
                // Stability bonus for the same LiDAR-only-outside-FOV case the relaxed gates above target —
                // v1's own outsideFovConfirmedAssocBonus_/outsideFovTentativeAssocBonus_: without it, a
                // confirmed track's ordinary centroid jitter out there can lose to a nearby false competitor
                // at a similar (now much wider) gate.
                if (lidar_only_outside_fov) score += tr.confirmed ? outside_fov_confirmed_bonus_ : outside_fov_tentative_bonus_;
                if (debug_lifecycle_ && isDynamicClass(tr.best_class))
                    RCLCPP_INFO(get_logger(), "[lifecycle] cand #%d<-det(%.2f,%.2f) size %.2fx%.2f cls='%s' score=%.3f | "
                                "pred=%.2f prev=%.2f size=%.2f iou=%.2f prevIou=%.2f class=%.3f velErr=%.2f topDiff=%.2f conf=%d",
                                tr.id, c.x, c.y, d.bbox.size.x, d.bbox.size.y, det_class.c_str(), score, predDist, prevDist,
                                sizeDiff, predIou, prevIou, class_score, velErr, topDiff, tr.confirmed);
                if (score < min_match_score_) { noteReject(ti, di, "score"); continue; }
                if (leavesOccupied(ti, d)) { ++stay_refused_; noteReject(ti, di, "place_occupied"); continue; }
                if (stoodWhileElsewhere(tr, c)) { ++stood_refused_; noteReject(ti, di, "stood_there"); continue; }
                candidates.push_back({di, ti, score});
            }
        }
        // Camera-only fragment guard (track_camera_fragment_dist). Seen on a person leaving the camera FOV
        // sideways: the fusion split her into a LiDAR-only box on her and a camera-only box 0.4 m away on the
        // background, which carried this tick's YOLO class. The class bonus (and the class-continuity penalty on
        // the unclassified LiDAR box) made the track take the fragment, slide onto the furniture behind it and
        // lose the person, who was reborn as a new track. A person in LiDAR range is always hit by the LiDAR, so
        // when the same track also has a LiDAR-backed candidate right next to the camera-only one, the
        // camera-only one is not the object.
        if (camera_fragment_dist_ > 0.0) {
            auto hasLidar = [&](size_t di) { const std::string m = detectionMask(msg->detections[di]); return !m.empty() && m[0] == 'L'; };
            std::vector<char> drop(candidates.size(), 0);
            for (size_t a = 0; a < candidates.size(); ++a) {
                if (hasLidar(candidates[a].det)) continue;
                const auto& ca = msg->detections[candidates[a].det].bbox.center.position;
                for (const auto& b : candidates) {
                    if (b.track != candidates[a].track || !hasLidar(b.det)) continue;
                    const auto& cb = msg->detections[b.det].bbox.center.position;
                    if (std::hypot(ca.x - cb.x, ca.y - cb.y) < camera_fragment_dist_) { drop[a] = 1; break; }
                }
                if (drop[a]) noteReject(candidates[a].track, candidates[a].det, "camera_fragment");
            }
            size_t k = 0;
            for (size_t a = 0; a < candidates.size(); ++a) if (!drop[a]) candidates[k++] = candidates[a];
            candidates.resize(k);
        }
        // Class ownership guard (track_class_ownership). The assignment maximises the number of pairs first,
        // so a classified track can be pushed onto a poor leftover when an unclassified rival has only one
        // candidate: the detection carrying the class. Seen with a person walking past a static object: the
        // object's track, dragged towards her by merged person+object boxes, took her "person" box (score
        // -0.47) while her own track, which scored that box +0.35, got a fragment (-0.72) and died. A detection
        // carrying class X is therefore kept from every unclassified track that scores it lower than the best
        // X-classified track does. A new person's own unclassified track keeps her box: it scores it higher.
        if (class_ownership_) {
            std::map<size_t, double> best_owner;  // det -> best score among tracks of the det's class
            for (const auto& c : candidates) {
                const std::string dc = detectionClass(msg->detections[c.det]);
                if (dc.empty() || tracks_.at(track_ids[c.track]).best_class != dc) continue;
                auto it = best_owner.find(c.det);
                if (it == best_owner.end() || c.score > it->second) best_owner[c.det] = c.score;
            }
            size_t k = 0;
            for (const auto& c : candidates) {
                const auto it = best_owner.find(c.det);
                if (it != best_owner.end() && tracks_.at(track_ids[c.track]).best_class.empty() && c.score < it->second) {
                    noteReject(c.track, c.det, "class_owner");
                    continue;
                }
                candidates[k++] = c;
            }
            candidates.resize(k);
        }
        // The same guard for a box without a class (track_followed_ownership). Out of the images no box ever carries one, so a person
        // followed there was not protected: a track without a class, often unseen for a while, took the box of a person whose own track lay
        // on it, only because the assignment first maximises the number of pairs. Owner = a track that may move (class or motion-earned PD),
        // matched in the previous scan. Rivals that may not move themselves and score the box lower do not get it.
        if (followed_ownership_) {
            std::map<size_t, double> owner;
            for (const auto& c : candidates) {
                const Track& t = tracks_.at(track_ids[c.track]);
                if (stamp - t.last_obs_stamp > 1.5 * dt || !potentiallyDynamic(t)) continue;   // (missed_in_a_row does not count occluded scans)
                auto it = owner.find(c.det);
                if (it == owner.end() || c.score > it->second) owner[c.det] = c.score;
            }
            size_t k = 0;
            for (const auto& c : candidates) {
                const auto it = owner.find(c.det);
                if (it != owner.end() && c.score < it->second && !potentiallyDynamic(tracks_.at(track_ids[c.track]))) {
                    ++followed_refused_;
                    noteReject(c.track, c.det, "followed_owner");
                    continue;
                }
                candidates[k++] = c;
            }
            candidates.resize(k);
        }
        std::sort(candidates.begin(), candidates.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

        // Global assignment (v1's own assignMatchesGlobally/tryAugmentDetectionMatch) — see
        // track_assignment_method's own comment in the constructor for the two methods below.
        std::vector<int> track_to_det(nt, -1), det_to_track(nd, -1);
        if (assignment_method_ == "hungarian" && assignment_components_) {
            // Per connected component of the candidate graph (see track_assignment_components).
            std::vector<size_t> uf(nt + nd);
            std::iota(uf.begin(), uf.end(), 0);
            std::function<size_t(size_t)> root = [&](size_t x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
            for (const auto& c : candidates) uf[root(c.track)] = root(nt + c.det);
            std::map<size_t, std::pair<std::vector<size_t>, std::vector<size_t>>> comp;   // root -> (tracks, dets)
            std::vector<char> in_cand(nt + nd, 0);
            for (const auto& c : candidates) { in_cand[c.track] = 1; in_cand[nt + c.det] = 1; }
            for (size_t ti = 0; ti < nt; ++ti) if (in_cand[ti]) comp[root(ti)].first.push_back(ti);
            for (size_t di = 0; di < nd; ++di) if (in_cand[nt + di]) comp[root(nt + di)].second.push_back(di);
            std::vector<int> local(nt + nd, -1);
            for (const auto& kv : comp) {
                for (size_t k = 0; k < kv.second.first.size(); ++k) local[kv.second.first[k]] = static_cast<int>(k);
                for (size_t k = 0; k < kv.second.second.size(); ++k) local[nt + kv.second.second[k]] = static_cast<int>(k);
            }
            const double FORBIDDEN = 1e6;
            std::map<size_t, std::vector<std::vector<double>>> costs;
            for (const auto& kv : comp) {
                const size_t n = std::max(kv.second.first.size(), kv.second.second.size());
                std::vector<std::vector<double>> cost(n, std::vector<double>(n, 0.0));
                for (size_t r = 0; r < kv.second.first.size(); ++r)
                    for (size_t q = 0; q < kv.second.second.size(); ++q) cost[r][q] = FORBIDDEN;
                costs[kv.first] = std::move(cost);
            }
            for (const auto& c : candidates)
                costs[root(c.track)][static_cast<size_t>(local[c.track])][static_cast<size_t>(local[nt + c.det])] = -c.score;
            for (const auto& kv : comp) {
                const auto& cost = costs[kv.first];
                const std::vector<int> row_to_col = hungarianMinCost(cost);
                for (size_t r = 0; r < kv.second.first.size(); ++r) {
                    const int q = row_to_col[r];
                    if (q < 0 || static_cast<size_t>(q) >= kv.second.second.size()) continue;
                    if (cost[r][static_cast<size_t>(q)] >= FORBIDDEN) continue;
                    const size_t ti = kv.second.first[r], di = kv.second.second[static_cast<size_t>(q)];
                    track_to_det[ti] = static_cast<int>(di);
                    det_to_track[di] = static_cast<int>(ti);
                }
            }
        } else if (assignment_method_ == "hungarian") {
            // Default: TRUE max-weight bipartite matching over the same candidates (hungarianMinCost,
            // see its own comment). Build an (n x n) cost matrix, n = max(nt, nd): a real candidate pair
            // gets -score (Hungarian minimizes); every OTHER real-track/real-detection pair gets FORBIDDEN
            // (it never passed the gates above, so it must never be used); padding rows/columns (the
            // rectangular slack when nt != nd) get cost 0, so the solver can always leave a real
            // track/detection unmatched for free instead of ever being forced onto a FORBIDDEN pair.
            const size_t n = std::max(nt, nd);
            const double FORBIDDEN = 1e6;
            std::vector<std::vector<double>> cost(n, std::vector<double>(n, 0.0));
            for (size_t ti = 0; ti < nt; ++ti)
                for (size_t di = 0; di < nd; ++di) cost[ti][di] = FORBIDDEN;
            for (const auto& c : candidates) cost[c.track][c.det] = -c.score;
            const std::vector<int> row_to_col = hungarianMinCost(cost);
            for (size_t ti = 0; ti < nt; ++ti) {
                const int di = row_to_col[ti];
                if (di < 0 || static_cast<size_t>(di) >= nd) continue;  // unmatched, or matched to padding
                if (cost[ti][static_cast<size_t>(di)] >= FORBIDDEN) continue;  // forced onto a non-candidate pair
                track_to_det[ti] = di;
                det_to_track[static_cast<size_t>(di)] = static_cast<int>(ti);
            }
        } else {
            // Ablation (greedy_kuhn): Kuhn's augmenting-path matching over the best-first candidate list.
            std::vector<std::vector<size_t>> candidates_by_det(nd);
            for (const auto& c : candidates) candidates_by_det[c.det].push_back(c.track);
            std::vector<int> visited(nt, -1);
            // Detections are given their turn to claim/steal a track in order of their OWN best candidate's
            // score, strongest first — not raw array index order (no v1 equivalent to compare against, a
            // general weighted-bipartite-matching concern independent of it). tryAugment's "steal" semantics
            // make this an augmenting-path heuristic for maximum-CARDINALITY matching, not a true
            // maximum-weight one (see track_assignment_method's "hungarian" option above for that) — the
            // actual assignment it converges to depends on which detection gets to claim first. With raw
            // index order, a detection with only a mediocre, borderline-score match could claim a track
            // before a DIFFERENT detection with a far stronger, more confident match for that SAME track
            // ever gets a turn — the strong match then has to settle for stealing (if tryAugment's recursion
            // finds a free alternative for the mediocre one) or its own second-best. Processing
            // strongest-match-first means the most confident pairing anywhere is locked in before any
            // weaker, more ambiguous one gets to contest it.
            std::vector<double> det_best_score(nd, -std::numeric_limits<double>::infinity());
            for (const auto& c : candidates) det_best_score[c.det] = std::max(det_best_score[c.det], c.score);
            std::vector<size_t> det_order(nd);
            std::iota(det_order.begin(), det_order.end(), 0);
            std::stable_sort(det_order.begin(), det_order.end(),
                [&](size_t a, size_t b) { return det_best_score[a] > det_best_score[b]; });
            int token = 0;
            for (size_t di : det_order) {
                ++token;
                tryAugment(di, candidates_by_det, track_to_det, det_to_track, visited, token);
            }
        }

        if (reacquire_radius_ >= 0.0) {   // see track_reacquire_radius's own comment
            struct RC { double d; size_t ti, di; };
            std::vector<RC> rc;
            for (size_t ti = 0; ti < nt; ++ti) {
                if (track_to_det[ti] >= 0) continue;
                const Track& o = tracks_.at(track_ids[ti]);
                if (!o.confirmed || o.retired || !(isDynamicClass(o.best_class) || o.pub_dynamic)) continue;
                if (insideAnyCameraFov(predicted_pos[ti])) continue;
                const double dt = std::max(0.0, stamp - o.last_obs_stamp);
                const double r = std::min(reacquire_max_radius_, reacquire_radius_ + reacquire_speed_ * dt);
                for (size_t di = 0; di < nd; ++di) {
                    if (det_to_track[di] >= 0) continue;
                    const auto& d = msg->detections[di];
                    const auto& c = d.bbox.center.position;
                    const double dist = std::min(std::hypot(predicted_pos[ti].x() - c.x, predicted_pos[ti].y() - c.y),
                                                 std::hypot(o.last_obs.x - c.x, o.last_obs.y - c.y));
                    if (dist > r) continue;
                    if (relSizeDiff(o.size, d.bbox.size, min_size_diff_floor_) >= outside_fov_max_size_diff_) continue;
                    if (leavesOccupied(ti, d)) { ++stay_refused_; continue; }
                    if (stoodWhileElsewhere(tracks_.at(track_ids[ti]), d.bbox.center.position)) { ++stood_refused_; continue; }
                    rc.push_back({dist, ti, di});
                }
            }
            std::sort(rc.begin(), rc.end(), [](const RC& x, const RC& y) { return x.d < y.d; });
            size_t n = 0;
            for (const auto& c : rc) {
                if (track_to_det[c.ti] >= 0 || det_to_track[c.di] >= 0) continue;
                track_to_det[c.ti] = static_cast<int>(c.di);
                det_to_track[c.di] = static_cast<int>(c.ti);
                ++n;
                if (debug_lifecycle_)
                    RCLCPP_INFO(get_logger(), "[lifecycle] reacquire #%d cls='%s' d=%.2f t=%.3f", tracks_.at(track_ids[c.ti]).id,
                                tracks_.at(track_ids[c.ti]).best_class.c_str(), c.d, stamp);
            }
            reacquired_total_ += n;
            if (n) RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 10000, "reacquire: %zu out-of-FOV re-acquisitions so far", reacquired_total_);
        }

        if (return_not_stood_) {
            std::vector<Eigen::Vector2d> now;
            for (const auto& d : msg->detections) now.emplace_back(d.bbox.center.position.x, d.bbox.center.position.y);
            if (!boxes_past_.empty() && boxes_past_.back().first >= stamp) boxes_past_.clear();   // time went back: a new recording
            boxes_past_.emplace_back(stamp, std::move(now));
            while (boxes_past_.front().first < stamp - 8.0) boxes_past_.pop_front();
        }

        std::vector<char> absorbed(nd, 0);
        if (absorb_pieces_) {
            const size_t n = absorbPieces(msg, points_by_det, track_ids, track_to_det, det_to_track, absorbed);
            absorbed_total_ += n;
            if (debug_lifecycle_ && n) RCLCPP_INFO(get_logger(), "[lifecycle] absorbed %zu orphan piece(s) t=%.3f (total %zu)", n, stamp, absorbed_total_);
        }

        // LiDAR-only semantic fallback — GLOBAL resolution (see pixelCandidates()'s own comment on why: a YOLO
        // box can only ever be ONE physical object, so every fallback-eligible detection THIS tick — whether it
        // will end up matched to an existing track or start a new one — competes for the same pool of raw 2D
        // YOLO boxes, and each box is awarded to its single HIGHEST-IoU candidate only. Keyed by detection index
        // into msg->detections (not by track), since matched/new-track status isn't decided yet here.
        std::map<size_t, std::string> fallback_class;
        if (lidar_fallback_) {  // track_lidar_fallback
            struct Claim { size_t di; double iou; std::string cls; };
            std::map<std::pair<int, size_t>, Claim> best_per_box;  // (cam_idx, 2D det idx) -> current best claim

            // A 2D YOLO box already correctly claimed THIS TICK by a DEPTH-classified detection (dbscan_detector_node's
            // own box/mask refinement, detectionClass(d) non-empty) is not up for grabs here — a YOLO box can only
            // ever be ONE physical object, and the depth-based match is the stronger one (real depth corroboration,
            // vs. this fallback's pure monocular projection). Without this exclusion, a STATIC object reachable
            // only via this fallback (e.g. just beyond the depth camera's own coverage/FOV, but still within raw
            // 2D YOLO's wider monocular view) could steal that SAME already-correctly-claimed box for itself,
            // voting its class onto its own unrelated track — confirmed on a live bag: a cabinet just outside the
            // depth camera's coverage kept getting tagged "person" via this path even though the real person
            // right in front of it, within the camera's depth coverage, was ALREADY correctly matched through the
            // normal depth-leaf route. Found by the SAME projection this fallback itself uses, so a depth-classified
            // detection's own box is excluded by whichever 2D YOLO box IT projects into best, not by position alone.
            tickMark(2);
            std::set<std::pair<int, size_t>> claimed_by_depth;
            for (size_t di = 0; di < nd; ++di) {
                const auto& d = msg->detections[di];
                if (detectionClass(d).empty()) continue;
                double best_iou = -1.0;
                std::pair<int, size_t> best_key{-1, 0};
                for (const auto& c : pixelCandidates(d.bbox.center.position, d.bbox.center.orientation, d.bbox.size, stamp))
                    if (c.iou > best_iou) { best_iou = c.iou; best_key = {c.cam_idx, c.det2d_idx}; }
                if (best_iou >= 0.0) claimed_by_depth.insert(best_key);
            }
            // Best IoU each 2D box reaches against any camera-covered (NOT fallback-eligible) detection this tick,
            // classified or not. A YOLO box is one physical object: if a camera-covered detection's projection
            // explains it better than a LiDAR-only one does, the box is that object's, not the LiDAR-only
            // candidate's. Without this, a person whose depth refinement happened not to classify them this tick
            // left their own box "unclaimed", and a nearby low LiDAR-only object (out of depth coverage) whose
            // projection merely overlapped the person's large close-range box took the "person" class.
            std::map<std::pair<int, size_t>, double> covered_best_iou;
            for (size_t di = 0; di < nd; ++di) {
                const auto& d = msg->detections[di];
                if (detectionClass(d).empty() && detectionMask(d) == "L") continue;  // fallback-eligible itself
                for (const auto& c : pixelCandidates(d.bbox.center.position, d.bbox.center.orientation, d.bbox.size, stamp)) {
                    auto& b = covered_best_iou[{c.cam_idx, c.det2d_idx}];
                    b = std::max(b, c.iou);
                }
            }

            for (size_t di = 0; di < nd; ++di) {
                const auto& d = msg->detections[di];
                if (!detectionClass(d).empty() || detectionMask(d) != "L") continue;  // not fallback-eligible
                // Same reliable image region the semantic decay uses (track_decay_fov_border_frac): at the border
                // YOLO sees only part of things, so a monocular match there can neither confirm nor (see
                // decaySemanticEvidence) be un-confirmed — a class given there would never decay.
                const Eigen::Vector3d dpos(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z);
                const Eigen::Vector3d dvel = nearestTrackVelocity(dpos);
                if (!insideAnyCameraFov(dpos, decay_fov_border_frac_, false, &dvel))
                    continue;
                for (const auto& c : pixelCandidates(d.bbox.center.position, d.bbox.center.orientation, d.bbox.size, stamp)) {
                    const auto key = std::make_pair(c.cam_idx, c.det2d_idx);
                    if (claimed_by_depth.count(key)) {
                        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                            "LiDAR-only fallback: blocked a steal attempt on %s det2d %zu (iou=%.2f, class='%s') — "
                            "that box is already claimed by a depth-classified detection this tick",
                            camera_names_[static_cast<size_t>(c.cam_idx)].c_str(), c.det2d_idx, c.iou, c.cls.c_str());
                        continue;
                    }
                    if (const auto cv = covered_best_iou.find(key); cv != covered_best_iou.end() && cv->second >= c.iou)
                        continue;  // a camera-covered detection explains this box at least as well
                    // physical size: same per-class minimum height as dbscan_detector_node's refinement
                    if (const auto mh = class_min_height_.find(c.cls); mh != class_min_height_.end() && d.bbox.size.z < mh->second)
                        continue;
                    const auto it = best_per_box.find(key);
                    if (it == best_per_box.end() || c.iou > it->second.iou)
                        best_per_box[key] = {di, c.iou, c.cls};
                }
            }
            for (const auto& [key, claim] : best_per_box) {
                fallback_class[claim.di] = claim.cls;
                if (debug_lifecycle_) {
                    const auto& c = msg->detections[claim.di].bbox.center.position;
                    const auto cv = covered_best_iou.find(key);
                    RCLCPP_INFO(get_logger(), "[lifecycle] fallback '%s' -> det at (%.2f,%.2f,%.2f) size %.2fx%.2fx%.2f iou=%.2f "
                                "covered_best=%.2f", claim.cls.c_str(), c.x, c.y, c.z,
                                msg->detections[claim.di].bbox.size.x, msg->detections[claim.di].bbox.size.y,
                                msg->detections[claim.di].bbox.size.z, claim.iou,
                                cv != covered_best_iou.end() ? cv->second : -1.0);
                }
            }
        }

        std::vector<char> det_used(nd, 0);
        std::set<int> matched_ids;  // tracks matched THIS tick — v1's own output gate: a track propagated only by
                                    // prediction (no match this tick) is never published, matched or not
        tickMark(3);
        for (size_t ti = 0; ti < nt; ++ti) {
            Track& tr = tracks_.at(track_ids[ti]);
            const int di = track_to_det[ti];
            if (di < 0) {
                // Occlusion-aware miss: a track worth protecting (classified, or with ANY dynamic tick in its
                // own recent history — see Track::dynamic_hist) that is plausibly occluded right now by some
                // other, currently-matched track doesn't burn through its missed-ticks budget for a miss that
                // has a known physical explanation — see isOcclusionExplained()'s own comment. Scoped to
                // "worth protecting" tracks only: a random static/noise track sitting near another track's
                // ray should still age out normally, not get indefinite patience.
                const bool worth_protecting = isDynamicClass(tr.best_class) ||
                    std::any_of(tr.dynamic_hist.begin(), tr.dynamic_hist.end(), [](bool b) { return b; });
                const bool occluded = worth_protecting &&
                    !ablate_occlusion_explained_ && isOcclusionExplained(predicted_pos[ti], tr.id, track_ids, track_to_det, msg);
                if (occluded) {
                    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                        "track #%d ('%s'): miss not counted against its budget — occluded by a closer, "
                        "currently-matched track along the same LiDAR ray", tr.id, tr.best_class.c_str());
                } else {
                    ++tr.missed_in_a_row;
                }
                tr.matched_prev = tr.matched_last_tick; tr.matched_last_tick = false;
                ++tr.unmatched_streak;
                if (coast_needs_motion_ && tr.confirmed && !tr.pub_dynamic && !tr.net_motion && tr.state_before.size() == tr.kf.x_.size()) {
                    tr.kf.x_ = tr.state_before;
                    ++coast_held_;
                }
                continue;
            }
            det_used[static_cast<size_t>(di)] = 1;
            tr.matched_prev = tr.matched_last_tick; tr.matched_last_tick = true;
            tr.unmatched_streak = 0;
            tr.missed_in_a_row = 0;
            ++tr.hits;
            const auto& d = msg->detections[static_cast<size_t>(di)];
            // Motion-gated confirmation (v1: shouldConfirmTrack — see the constructor's own comment on this
            // being a deliberate behavior change). A classified track (this tick's detection, the track's own
            // persistent best_class, or the LiDAR-only pixel fallback) confirms immediately once it clears the
            // hit count, same as before. A non-classified track additionally needs ACTUAL motion: observed
            // speed against the track's own PREVIOUS raw observation (still unmodified here, overwritten
            // below) above the stationary bar — a track that's simply been reliably re-detected while dead
            // still does not confirm. (v1 also re-checks the velocity-direction gate here; redundant in this
            // file's architecture, since that gate already ran as a hard candidate-generation reject above —
            // a matched detection has necessarily already passed it.) Sticky: once confirmed, stays confirmed
            // until dropped.
            if (!tr.confirmed && tr.hits >= std::min(min_hits_, (min_hits_semantic_ >= 0 && isDynamicClass(detectionClass(d)))
                                                          ? min_hits_semantic_ : min_hits_)) {
                const auto fb_it = fallback_class.find(static_cast<size_t>(di));
                const bool classified_now = isDynamicClass(tr.best_class) || isDynamicClass(detectionClass(d)) ||
                                            (fb_it != fallback_class.end() && isDynamicClass(fb_it->second));
                if (classified_now) {
                    tr.confirmed = true;
                } else {
                    const double obsSpeed = std::hypot(d.bbox.center.position.x - tr.last_obs.x,
                                                       d.bbox.center.position.y - tr.last_obs.y) / std::max(dt, 1e-3);
                    const double minSpeed = min_confirm_obs_speed_ >= 0.0 ? min_confirm_obs_speed_ : stationary_speed_thresh_;
                    if (track_publish_stationary_ || obsSpeed >= minSpeed) tr.confirmed = true;
                }
            }
            if (two_point_init_ && tr.hits == 2) {   // second observation: velocity from the two points (track_two_point_init)
                const double elapsed = std::max(tr.last_obs_stamp > 0.0 ? stamp - tr.last_obs_stamp : dt, 1e-3);
                const Eigen::Vector3d z(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z);
                const Eigen::Vector3d v((z.x() - tr.last_obs.x) / elapsed, (z.y() - tr.last_obs.y) / elapsed, 0.0);
                tr.kf.initWithVelocity(z, v, r_pos_, 2.0 * r_pos_ / (elapsed * elapsed), p_init_);
            } else {
                tr.kf.update(Eigen::Vector3d(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z), r_pos_);
            }
            tr.size = d.bbox.size;
            noteExtent(tr, stamp);
            noteVehicle(tr, d, stamp);
            {
                const double top = d.bbox.center.position.z + 0.5 * d.bbox.size.z;
                tr.top_z = tr.top_samples == 0 ? top : (1.0 - height_ema_alpha_) * tr.top_z + height_ema_alpha_ * top;
                ++tr.top_samples;
            }
            tr.orientation = d.bbox.center.orientation;
            // Captured BEFORE the overwrite below, for the first-classification diagnostic right after voteClass().
            const geometry_msgs::msg::Point prev_obs = tr.last_obs;
            const bool was_unclassified = tr.best_class.empty();
            updateShape(tr, d.bbox, stamp);
            if (doubt_low_return_) {
                const double h = d.bbox.size.z;
                if (tr.doubt_height <= 0.0 && stamp - tr.last_obs_stamp > kAbsentSec && isDynamicClass(tr.best_class) && !tr.height_hist.empty()) {
                    std::vector<double> v;
                    for (const auto& q : tr.height_hist) v.push_back(q[1]);
                    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                    if (h < 0.5 * v[v.size() / 2]) { tr.doubt_height = v[v.size() / 2]; ++low_returns_; }
                }
                if (tr.doubt_height > 0.0 && h >= 0.5 * tr.doubt_height) tr.doubt_height = -1.0;
                if (tr.doubt_height <= 0.0) {
                    tr.height_hist.push_back({stamp, h});
                    while (tr.height_hist.front()[0] < stamp - 1.0) tr.height_hist.pop_front();
                }
            }
            tr.last_obs = d.bbox.center.position;
            tr.last_obs_stamp = stamp;
            if (tr.inherit_stamp > 0.0 && stamp - tr.inherit_stamp >= inherit_probation_) {   // track_inherit_motion_probation
                const double el = stamp - tr.inherit_stamp;
                const double moved = std::hypot(tr.last_obs.x - tr.birth_x, tr.last_obs.y - tr.birth_y);
                if (moved < inherit_probation_ratio_ * tr.inherit_speed * el) {
                    tr.dynamic_ticks = 0;
                    tr.dynamic_hist.clear();
                    tr.speed_hist.clear();
                    tr.cons_hist.clear();
                    tr.left_birth = false;
                    tr.net_motion = false;
                    tr.kf.x_.segment<3>(3).setZero();
                    tr.pub_dynamic = false;
                    ++inherit_revoked_;
                    if (debug_lifecycle_)
                        RCLCPP_INFO(get_logger(), "[lifecycle] #%d inherited motion revoked: moved %.2f m in %.2f s (inherited %.2f m/s)",
                                    tr.id, moved, el, tr.inherit_speed);
                }
                tr.inherit_stamp = -1.0;
            }
            // LiDAR-only semantic fallback — already resolved GLOBALLY above (one YOLO box -> one detection, not
            // one per track), just look this detection's own result up.
            const bool had_depth_class = !detectionClass(d).empty();
            std::string eff_class = detectionClass(d);
            if (eff_class.empty()) {
                if (const auto it = fallback_class.find(static_cast<size_t>(di)); it != fallback_class.end()) {
                    eff_class = it->second;
                    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                        "track #%d: LiDAR-only fallback matched '%s' via raw 2D YOLO projection (no depth coverage)",
                        track_ids[ti], eff_class.c_str());
                }
            }
            // Did THIS class come from dbscan_detector_node's own direct depth-leaf yolo_refine (had_depth_class,
            // i.e. detectionClass(d) was already non-empty on arrival) or from tracker_node's own LiDAR-only
            // pixel-projection fallback (!had_depth_class but eff_class non-empty)? See the first-classification
            // log's own use of this — the two paths fail differently: the depth-leaf path can pick the WRONG
            // already-separate fused object outright (its own best-IoU-candidate logic, no merge needed at all),
            // while the fallback is monocular/depth-blind (pixelCandidates()'s own comment) and can award the
            // same 2D YOLO box to a competing LiDAR-only detection when the real object isn't itself going
            // through the fallback (e.g. it has its own depth classification already, in which case the
            // already-claimed-box exclusion applies — or, if the real object is ALSO fallback-only, the two
            // compete purely on IoU with no depth to disambiguate them, and the wrong one can still win).
            const char* class_source = had_depth_class ? "depth-leaf-direct" : (!eff_class.empty() ? "lidar-fallback" : "none");
            // Only the depth-leaf-direct path carries a real YOLO 2D track id through from
            // dbscan_detector_node's yolo_refine (see detectionYoloTrackId()'s own comment) — the LiDAR-only
            // fallback path (pixelCandidates()) never built one, so it's treated as "no id" here, same as a
            // plain LiDAR-only match with no YOLO evidence at all.
            const int det_track_id = had_depth_class ? detectionYoloTrackId(d) : -1;
            // Raw-observation displacement since last tick — only used for the first-classification diagnostic
            // below now (voteClass() itself tracks NET displacement across its own debounce window internally,
            // from the raw position passed in here).
            const double jump = std::hypot(tr.last_obs.x - prev_obs.x, tr.last_obs.y - prev_obs.y);
            if (isDynamicClass(eff_class)) tr.doubt_height = -1.0;   // YOLO sees it again
            voteClass(tr, eff_class, tr.last_obs, had_depth_class);
            // First-classification diagnostic (see voteClass()'s own comment on the debounce this feeds into):
            // logs the exact moment a track accepts its very first class, with enough context to tell an ID
            // SWAP (the track's own position just jumped onto a different physical object — "jump" large,
            // relative to a track that had been barely moving) apart from plain CLASS CONTAMINATION bleeding in
            // from upstream (same position as always — "jump" small — a long-sitting static object just got
            // mislabeled by dbscan_detector_node's own fusion/refinement, the track's own identity/position was
            // never actually hijacked). INFO + throttled, not WARN: a track getting classified is routine
            // operation, not a warning condition — this is a debugging aid (kept at INFO rather than DEBUG so
            // it's still visible without rebuilding with debug logging enabled), throttled the same way every
            // other frequent diagnostic in this file is, so continuous operation with heavy track churn can't
            // flood the log.
            if (was_unclassified && !tr.best_class.empty()) {
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                    "track #%d: first classification '%s' via %s (mask=%s) (hits=%d, stationary_ticks=%d, "
                    "confirmed=%d) — position jump from previous observation = %.2fm, absolute pos=[%.2f,%.2f,%.2f], "
                    "size=[%.2f,%.2f,%.2f] (large+established => likely ID swap; small+established => likely "
                    "class contamination from a nearby merge; an anomalously LARGE size vs. the track's own "
                    "usual one is a merged/not-yet-split fused box, not the track's real object; compare "
                    "absolute pos ACROSS repeated events on the SAME track id to tell real walking from "
                    "jitter-around-a-fixed-spot)",
                    track_ids[ti], tr.best_class.c_str(), class_source, detectionMask(d).c_str(), tr.hits,
                    tr.stationary_ticks, tr.confirmed ? 1 : 0, jump,
                    tr.last_obs.x, tr.last_obs.y, tr.last_obs.z, tr.size.x, tr.size.y, tr.size.z);
            }
            if (class_rec_min_share_ > 0.0) countLook(tr, stamp);
            if (!eff_class.empty() && !tr.best_class.empty()) ++tr.class_seen;
            {
                // an active still-object anchor counts as this tick's class evidence (see track_class_anchor_ttl)
                const std::string anchored = classAnchor(tr, eff_class, had_depth_class, stamp);
                tr.cls_ev = had_depth_class ? "leaf" : !eff_class.empty() ? "projection" : !anchored.empty() ? "anchor" : "none";
                if (debug_lifecycle_ && !tr.best_class.empty())
                    RCLCPP_INFO(get_logger(), "[lifecycle] evidence #%d t=%.3f src=%s", track_ids[ti], stamp, tr.cls_ev);
                decaySemanticEvidence(track_ids[ti], tr, eff_class.empty() ? anchored : eff_class, d.bbox.size,
                                      det_track_id, detectionMask(d) != "L");
            }
            matched_ids.insert(track_ids[ti]);

            // Static-track aging (see this class's own constructor comment): counts consecutive ticks this track
            // was below the (lower) STATIONARY bar AND had no semantic evidence of a potentially-dynamic class;
            // reset the moment either stops being true, so only SUSTAINED stillness accumulates toward death, not
            // one slow tick after a burst. Uses stationary_speed_thresh_ (0.10), not the dynamic label's own,
            // higher bar (0.35) — a track creeping at 0.2 m/s is neither "dynamic" nor "truly stopped".
            const double speed = planarSpeed(tr.kf.vel());
            const bool exempt = potentiallyDynamic(tr) || track_publish_stationary_;
            tr.stationary_ticks = (!exempt && speed < stationary_speed_thresh_) ? tr.stationary_ticks + 1 : 0;

            // KF-velocity confidence (v1 PATH 3a, see the constructor's own comment): rolling mean/std of this
            // track's own recent horizontal speed samples — mean above the dynamic bar AND stable relative to
            // that mean counts as corroborating evidence of motion (see the PATH1/PATH3 split below).
            tr.speed_hist.push_back(speed);
            while (static_cast<int>(tr.speed_hist.size()) > dynamic_kf_confidence_window_) tr.speed_hist.pop_front();
            double speed_mean = 0.0;
            for (double v : tr.speed_hist) speed_mean += v;
            speed_mean /= static_cast<double>(std::max<size_t>(tr.speed_hist.size(), 1));
            double speed_var = 0.0;
            for (double v : tr.speed_hist) speed_var += (v - speed_mean) * (v - speed_mean);
            speed_var /= static_cast<double>(std::max<size_t>(tr.speed_hist.size(), 1));
            const bool kf_vel_confident = speed_mean >= dynamic_speed_thresh_ &&
                                          std::sqrt(speed_var) <= dynamic_kf_std_ratio_ * speed_mean;

            // Point-cloud motion voting (v1 PATH 3b, see pointCloudVoteRatio()'s own comment) — corroborating
            // evidence from this track's own points, independent of the KF. prev_points is updated for next
            // tick's use regardless of whether voting happened this tick (empty if the clusters cloud was
            // unavailable/stale, which simply makes next tick's vote abstain too).
            const auto pit = points_by_det.find(static_cast<size_t>(di));
            const bool pts_reduced = reduced.count(static_cast<size_t>(di)) > 0;   // more points than the vote accepts: abstain, as with all of them
            const double voteRatio = pit != points_by_det.end() && !pts_reduced && !tr.prev_points_reduced
                ? pointCloudVoteRatio(pit->second, tr.prev_points, tr.kf.vel(), dt) : -1.0;
            const bool point_vote_evidence = voteRatio >= point_vote_thresh_;  // a negative (abstain) ratio never clears this
            tr.prev_points = pit != points_by_det.end() ? pit->second : std::vector<Eigen::Vector3f>{};
            tr.prev_points_reduced = pts_reduced;
            if (dbg_csv_ || point_shift_min_frac_ > 0.0) pointSurfaceShift(tr, pit != points_by_det.end() ? &pit->second : nullptr, stamp);
            if (dbg_csv_ || point_shift_long_natural_ || dynamic_natural_ || return_not_stood_ || disocc_natural_lift_) naturalMotion(tr, d.bbox.center.position.x, d.bbox.center.position.y, speed, stamp);
            tr.natural_streak = tr.natural == 1 ? tr.natural_streak + 1 : 0;
            const bool point_shift_evidence = point_shift_min_frac_ > 0.0 && tr.dbg_pm_frac >= point_shift_min_frac_;
            const bool point_shift_vetoed = point_shift_veto_ && point_shift_min_frac_ > 0.0 && tr.dbg_pm_frac >= 0.0 &&
                                            tr.dbg_pm_frac < point_shift_min_frac_ &&
                                            !(tr.pm_long_moved && (!point_shift_long_natural_ || tr.natural == 1));

            // Disocclusion-artifact check (not from v1, see isDisocclusionArtifact()'s own comment) — if this
            // tick's position reads as "the wall behind where some OTHER track recently was, now visible",
            // don't let it count as motion evidence even if the raw numbers above say otherwise. Logged below,
            // once it's known whether this actually blocks anything (see blocked_by_disocclusion's own comment).
            const bool disocclusion = isDisocclusionArtifact(
                Eigen::Vector3d(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z),
                tr.id, track_ids);

            // Dynamic-label debounce (v1 PATHs 1/3, see the constructor's own comment): a CLASSIFIED track
            // (this tick or ever) needs only the plain speed check, like v1's PATH 1 (YOLO-certified tracks
            // classify on KF speed alone). An UNCLASSIFIED track needs the same speed check PLUS corroboration
            // from EITHER KF-confidence or point-cloud voting, like v1's PATH 3 (speed alone isn't enough
            // without a non-YOLO track's own history to lean on) — the sticky-dynamic shortcut below is PATH
            // 2's equivalent bypass for an already-established track.
            const bool speed_ok = speed >= dynamic_speed_thresh_;
            const bool classified_now = isDynamicClass(tr.best_class) || isDynamicClass(eff_class);
            // a large classified object (vehicle) is seen only in part and its cluster centre slides as the robot
            // views it from another side: from track_classified_corroboration_min_size up it needs the same
            // corroboration as an unclassified track
            const bool large = classified_corroboration_all_ || (classified_corroboration_min_size_ > 0.0 &&
                               std::max(tr.size.x, tr.size.y) >= classified_corroboration_min_size_);
            if (motion_min_net_fp_ > 0.0 && !tr.left_birth) {
                const double need = std::max(motion_min_net_floor_,
                                             motion_min_net_fp_ * std::max(d.bbox.size.x, d.bbox.size.y));
                tr.left_birth = std::hypot(d.bbox.center.position.x - tr.birth_x, d.bbox.center.position.y - tr.birth_y) >= need;
            }
            bool left_ok = motion_min_net_fp_ <= 0.0 || tr.left_birth;
            if (motion_cons_window_ > 0.0) {
                tr.cons_hist.push_back({stamp, d.bbox.center.position.x, d.bbox.center.position.y});
                while (tr.cons_hist.size() > 1 && tr.cons_hist.front()[0] < stamp - motion_cons_window_) tr.cons_hist.pop_front();
                const double el = tr.cons_hist.back()[0] - tr.cons_hist.front()[0];
                const double net = std::hypot(tr.cons_hist.back()[1] - tr.cons_hist.front()[1],
                                              tr.cons_hist.back()[2] - tr.cons_hist.front()[2]);
                const bool cons = el >= 0.5 * motion_cons_window_ && net >= motion_cons_ratio_ * speed * el;
                left_ok = left_ok && (cons || (point_shift_lifts_cons_ && point_shift_evidence));
            }
            tr.net_motion = left_ok;
            tr.dbg_left_ok = motion_min_net_fp_ <= 0.0 || tr.left_birth;
            tr.dbg_cons_ok = left_ok || !tr.dbg_left_ok;
            const bool motion_evidence = left_ok &&
                ((classified_now && !large) ? speed_ok
                 : (speed_ok && !(dynamic_natural_ && !classified_now && tr.natural == 0) && !(point_shift_vetoed && !(point_shift_veto_unclassified_only_ && classified_now)) &&
                    (kf_vel_confident || (point_shift_min_frac_ > 0.0 && !point_shift_veto_ ? point_shift_evidence : point_vote_evidence))));
            // Disocclusion only gates the UNCLASSIFIED (PATH3) case — see this check's own first attempt at
            // scoping (only an actively-moving OTHER track counts at all) and the comment above on why PATH1/
            // PATH3 exist as separate bars in the first place: a CLASSIFIED track already has strong, direct
            // YOLO identity evidence that this geometric heuristic cannot improve on and should not override —
            // the whole point of the disocclusion check is to second-guess AMBIGUOUS motion on a featureless,
            // unclassified LiDAR blob, not a track YOLO has already confirmed as "person". Confirmed empirically
            // necessary even after the first scoping fix: a genuinely walking, correctly "person"-classified
            // track could still get its dynamic_ticks streak wiped, tick after tick, by coincidental angular/
            // range alignment against some OTHER simultaneously-dynamic track's own recent trail in a room with
            // several moving/noisy tracks at once — permanently stuck at "potentially_dynamic" (green) despite
            // plainly moving (205 resets observed on classified tracks in one 99s run even after the first fix).
            // Crowded-scene refinement: classified_now alone misses a track that WAS dynamic/potentially-
            // dynamic before this tick but lost its class during a long occlusion (decaySemanticEvidence's own
            // FOV-based trigger — no fresh YOLO confirmation for track_max_non_yolo_in_fov_frames ticks while
            // occluded) and hasn't been re-classified yet at the exact tick it reappears. Exactly the
            // D-passes-in-front-of-D/PD case: the reappearing D/PD object is textbook-indistinguishable from a
            // revealed wall by the geometric test alone (same ray, farther range, occluder was moving) unless
            // this track's OWN recent history says it was genuinely moving before — tr.dynamic_hist (pushed
            // AFTER this decision, so it still reads as "before this tick" here) is exactly that record.
            const bool had_dynamic_history = std::any_of(tr.dynamic_hist.begin(), tr.dynamic_hist.end(),
                                                          [](bool b) { return b; });
            // An object the LiDAR saw on the previous tick was not hidden, so it cannot be background that has just
            // become visible (track_disocclusion_require_unseen): in a crowd, the fixed cone otherwise blocks a
            // person far behind every time a nearer walker crosses its line of sight.
            // ...as long as this observation is where its own KF predicted it (track_disocclusion_seen_max_innovation):
            // revealed background grabbed by an already-visible track (a static wall/fragment track) shows up as a
            // jump away from the prediction, a person walking far behind does not.
            const double disocc_innov = std::hypot(d.bbox.center.position.x - predicted_pos[ti].x(),
                                                   d.bbox.center.position.y - predicted_pos[ti].y());
            const bool seen_before = disocclusion_require_unseen_ && tr.matched_prev &&
                                     (disocclusion_seen_max_innov_ < 0.0 || disocc_innov <= disocclusion_seen_max_innov_);
            // sustained straight travel (track_disocclusion_travel_window): see the parameter's own comment
            bool travelled = false;
            if (disocclusion_travel_window_ > 0.0) {
                tr.travel_hist.emplace_back(stamp, Eigen::Vector2d(d.bbox.center.position.x, d.bbox.center.position.y));
                while (tr.travel_hist.size() > 1 && tr.travel_hist.front().first < stamp - disocclusion_travel_window_)
                    tr.travel_hist.pop_front();
                if (tr.travel_hist.back().first - tr.travel_hist.front().first >= 0.8 * disocclusion_travel_window_) {
                    double path = 0.0;
                    for (size_t k = 1; k < tr.travel_hist.size(); ++k)
                        path += (tr.travel_hist[k].second - tr.travel_hist[k - 1].second).norm();
                    const double net = (tr.travel_hist.back().second - tr.travel_hist.front().second).norm();
                    travelled = net >= disocclusion_travel_min_dist_ && net >= disocclusion_travel_min_straightness_ * path;
                }
            }
            // large-mover travel (track_size_gate_travel_window): see the parameter's own comment; used in publish()
            if (size_travel_window_ > 0.0) {
                tr.ego_hist.push_back({stamp, d.bbox.center.position.x, d.bbox.center.position.y,
                                       lidar_origin_.x(), lidar_origin_.y()});
                while (tr.ego_hist.size() > 1 && tr.ego_hist.front()[0] < stamp - size_travel_window_) tr.ego_hist.pop_front();
                tr.large_travel = false;
                const bool body = size_travel_body_lengths_ > 0.0;
                if (lidar_tf_ok_ && tr.ego_hist.size() >= 2 &&
                    (body || tr.ego_hist.back()[0] - tr.ego_hist.front()[0] >= 0.8 * size_travel_window_)) {
                    const auto& a = tr.ego_hist.front(); const auto& b = tr.ego_hist.back();
                    double path = 0.0;
                    for (size_t k = 1; k < tr.ego_hist.size(); ++k)
                        path += std::hypot(tr.ego_hist[k][1] - tr.ego_hist[k - 1][1], tr.ego_hist[k][2] - tr.ego_hist[k - 1][2]);
                    const double net = std::hypot(b[1] - a[1], b[2] - a[2]);
                    const double rel = std::hypot((b[1] - a[1]) - (b[3] - a[3]), (b[2] - a[2]) - (b[4] - a[4]));
                    const double fp = std::max(d.bbox.size.x, d.bbox.size.y);
                    const double need = std::min(size_travel_straight_[2], size_travel_straight_[0] + size_travel_straight_[1] * fp);
                    const double min_rel = body ? size_travel_body_lengths_ * fp : size_travel_min_dist_;
                    tr.large_travel = rel >= min_rel && path > 0.0 && net >= need * path;
                }
            }
            // motion proven by the path (track_travel_proof_window): see the parameter's own comment
            if (travel_proof_window_ > 0.0) {
                tr.proof_hist.push_back({stamp, d.bbox.center.position.x, d.bbox.center.position.y,
                                         lidar_origin_.x(), lidar_origin_.y()});
                while (tr.proof_hist.size() > 1 && tr.proof_hist.front()[0] < stamp - travel_proof_window_) tr.proof_hist.pop_front();
                tr.travel_proof = false;
                const size_t n = tr.proof_hist.size();
                // diagnostics (track_travel_proof_inherit_min_dist on): which test stops the proof of large objects
                const bool diag = travel_proof_inherit_min_dist_ > 0.0 && tr.proof_ext >= 3.0;
                if (diag) ++proof_diag_[0];
                if (diag && !(n >= static_cast<size_t>(std::max(3, travel_proof_min_obs_)) &&
                              tr.proof_hist.back()[0] - tr.proof_hist.front()[0] >= travel_proof_min_coverage_ * travel_proof_window_))
                    ++proof_diag_[1];
                if (n >= static_cast<size_t>(std::max(3, travel_proof_min_obs_)) &&
                    tr.proof_hist.back()[0] - tr.proof_hist.front()[0] >= travel_proof_min_coverage_ * travel_proof_window_) {
                    const auto& a = tr.proof_hist.front(); const auto& b = tr.proof_hist.back();
                    // per-tick speed of the observed centre: a real mover advances on (nearly) every tick, a track
                    // hopping along a row of static objects or a sliding partial view advances in jumps
                    std::vector<double> step;
                    double path = 0.0;
                    for (size_t k = 1; k < n; ++k) {
                        const double dt_k = std::max(1e-3, tr.proof_hist[k][0] - tr.proof_hist[k - 1][0]);
                        const double ds = std::hypot(tr.proof_hist[k][1] - tr.proof_hist[k - 1][1], tr.proof_hist[k][2] - tr.proof_hist[k - 1][2]);
                        path += ds;
                        step.push_back(ds / dt_k);
                    }
                    std::vector<double> sorted = step;
                    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
                    const double med = sorted[sorted.size() / 2];
                    size_t regular = 0;
                    for (double v : step) if (v >= travel_proof_step_ratio_ * med && v <= med / travel_proof_step_ratio_) ++regular;
                    const double net = std::hypot(b[1] - a[1], b[2] - a[2]);
                    const double rel = lidar_tf_ok_ ? std::hypot((b[1] - a[1]) - (b[3] - a[3]), (b[2] - a[2]) - (b[4] - a[4])) : net;
                    const double ext = std::max({trackExtent(tr), tr.proof_ext, d.bbox.size.x, d.bbox.size.y});
                    const double need = std::max(travel_proof_min_dist_, travel_proof_body_lengths_ * ext);
                    tr.travel_proof = net >= need && rel >= need && path > 0.0 && net >= travel_proof_straightness_ * path &&
                                      regular >= travel_proof_regular_frac_ * static_cast<double>(step.size());
                    if (diag) {
                        if (net < need || rel < need) ++proof_diag_[2];
                        else if (!(path > 0.0 && net >= travel_proof_straightness_ * path)) ++proof_diag_[3];
                        else if (regular < travel_proof_regular_frac_ * static_cast<double>(step.size())) ++proof_diag_[4];
                    }
                }
            }
            // track_travel_proof_point_veto: see the parameter's own comment
            if (travel_proof_point_veto_ && point_shift_vetoed) tr.travel_proof = false;
            if (travel_proof_occlusion_veto_ && !d.results.empty() && d.results[0].pose.pose.position.x >= 1.5) tr.travel_proof = false;
            const bool proven = tr.travel_proof && speed_ok;
            if (travel_proof_inherit_min_dist_ > 0.0 && tr.proof_ext >= 3.0) {
                if (travel_proof_occlusion_veto_ && !d.results.empty() && d.results[0].pose.pose.position.x >= 1.5) ++proof_diag_[5];
                if (tr.travel_proof && !speed_ok) ++proof_diag_[6];
                if (proven) ++proof_diag_[7];
            }
            // walker-shaped at walking speed (track_disocclusion_person_exempt): see the parameter's own comment
            const double fp = std::max(d.bbox.size.x, d.bbox.size.y);
            const bool person_like = disocclusion_person_exempt_ &&
                speed >= disocclusion_person_speed_.first && speed <= disocclusion_person_speed_.second &&
                d.bbox.size.z >= disocclusion_person_height_.first && d.bbox.size.z <= disocclusion_person_height_.second &&
                fp >= disocclusion_person_footprint_.first && fp <= disocclusion_person_footprint_.second;
            const bool held_by_disocclusion = disocclusion && !classified_now && !had_dynamic_history && !seen_before && !travelled && !person_like &&
                !(disocc_natural_lift_ && tr.natural_streak >= disocclusion_pos_hist_window_) &&
                                                 !(point_shift_lifts_disocc_ && point_shift_evidence) && !proven;
            // the place was seen empty before (track_free_before_share): see the parameter's own comment
            tr.dbg_free = -1.0;
            bool came_from_elsewhere = false;
            if (free_share_ > 0.0) {
                if (motion_evidence && !classified_now && !proven &&
                    (held_by_disocclusion || (dynamic_constrain_size_ && !personSized(tr) && !tr.large_travel)))
                    tr.dbg_free = freeBefore(tr, speed, msg->header);
                tr.free_ticks = tr.dbg_free >= free_share_ ? tr.free_ticks + 1 : 0;
                came_from_elsewhere = tr.free_ticks >= confirmTicks(tr);
                free_lifted_ += held_by_disocclusion && came_from_elsewhere;
            }
            const bool blocked_by_disocclusion = held_by_disocclusion && !came_from_elsewhere;
            if (log_motion_block_ && disocclusion && !classified_now && !had_dynamic_history && !seen_before && travelled)
                RCLCPP_WARN(get_logger(), "disocc_travel: track #%d pos=[%.2f,%.2f] size=[%.2f,%.2f,%.2f] hits=%d speed=%.2f",
                    tr.id, d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size.x, d.bbox.size.y, d.bbox.size.z,
                    tr.hits, speed);
            if (log_motion_block_ && disocclusion && !classified_now && !had_dynamic_history && seen_before) {
                const auto oit = tracks_.find(dbg_occ_id_);
                RCLCPP_WARN(get_logger(), "disocc_exempt: track #%d pos=[%.2f,%.2f] size=[%.2f,%.2f,%.2f] hits=%d innov=%.2f speed=%.2f "
                    "occ=#%d occ_pos=[%.2f,%.2f] occ_size=[%.2f,%.2f] lidar=[%.2f,%.2f]", tr.id, d.bbox.center.position.x,
                    d.bbox.center.position.y, d.bbox.size.x, d.bbox.size.y, d.bbox.size.z, tr.hits, disocc_innov, speed,
                    dbg_occ_id_, dbg_occ_p_.x(), dbg_occ_p_.y(), oit != tracks_.end() ? oit->second.size.x : 0.0,
                    oit != tracks_.end() ? oit->second.size.y : 0.0, lidar_origin_.x(), lidar_origin_.y());
            }
            if (blocked_by_disocclusion && log_motion_block_) {
                const auto oit = tracks_.find(dbg_occ_id_);
                RCLCPP_WARN(get_logger(), "disocc_hit: track #%d (hits=%d) cand=[%.2f,%.2f] by #%d (hits=%d dyn_ticks=%d best_class='%s' size=[%.2f,%.2f]) at P=[%.2f,%.2f] lidar=[%.2f,%.2f]",
                    tr.id, tr.hits, dbg_occ_cand_.x(), dbg_occ_cand_.y(), dbg_occ_id_,
                    oit != tracks_.end() ? oit->second.hits : -1, oit != tracks_.end() ? oit->second.dynamic_ticks : -1,
                    oit != tracks_.end() ? oit->second.best_class.c_str() : "?",
                    oit != tracks_.end() ? oit->second.size.x : 0.0, oit != tracks_.end() ? oit->second.size.y : 0.0,
                    dbg_occ_p_.x(), dbg_occ_p_.y(), lidar_origin_.x(), lidar_origin_.y());
            }
            if (blocked_by_disocclusion)
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                    "track #%d: suppressed as a probable disocclusion artifact (background revealed behind another track)",
                    tr.id);
            tr.dynamic_ticks = ((motion_evidence || proven) && !blocked_by_disocclusion) ? tr.dynamic_ticks + 1 : 0;
            if (came_from_elsewhere) tr.dynamic_ticks = std::max(tr.dynamic_ticks, tr.free_ticks);   // the ticks waited while held back count
            tr.dbg_speed_ok = speed_ok; tr.dbg_kf_conf = kf_vel_confident; tr.dbg_vote = point_vote_evidence;
            tr.dbg_disocc = blocked_by_disocclusion; tr.dbg_vote_ratio = voteRatio; tr.dbg_motion_ev = motion_evidence;

            // Position history for isDisocclusionArtifact()'s own use by OTHER tracks next tick.
            tr.pos_hist.push_back(Eigen::Vector3d(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z));
            while (static_cast<int>(tr.pos_hist.size()) > disocclusion_pos_hist_window_) tr.pos_hist.pop_front();

            // Historical continuity / "sticky dynamic" (v1 PATH 2, see the constructor's own comment) — tracked
            // AFTER this tick's debounce decision, so next tick's sticky check already sees today's result.
            tr.dynamic_hist.push_back(tr.dynamic_ticks >= dynamic_confirm_ticks_);
            while (static_cast<int>(tr.dynamic_hist.size()) > dynamic_sticky_window_) tr.dynamic_hist.pop_front();
        }

        tickMark(4);
        for (size_t di = 0; di < nd; ++di) {
            if (det_used[di] || absorbed[di]) continue;
            const auto& d = msg->detections[di];
            // Duplicate-track suppression (v1: isCloseToExistingTrack — see the constructor's own comment):
            // this "unmatched" detection may really be a second, fragmented candidate for an object that
            // already has a track (only one such candidate can win the global one-to-one assignment above) —
            // don't spawn a redundant track for it.
            if (isDuplicateOfExistingTrack(d, track_ids, predicted_pos)) continue;
            Track tr;
            tr.id = next_id_++;
            tr.birth_x = d.bbox.center.position.x; tr.birth_y = d.bbox.center.position.y;
            {   // potential heir of a nearby classified track that passed this detection over (see handOverClass())
                const auto& c = d.bbox.center.position;
                double best = class_handover_dist_;
                for (size_t ti = 0; ti < nt; ++ti) {
                    const Track& o = tracks_.at(track_ids[ti]);
                    if (!isDynamicClass(o.best_class) || track_to_det[ti] < 0) continue;
                    const double dist = std::hypot(predicted_pos[ti].x() - c.x, predicted_pos[ti].y() - c.y);
                    if (dist < best) { best = dist; tr.heir_of = o.id; tr.heir_class = o.best_class; tr.heir_stamp = stamp; }
                }
            }
            if (debug_lifecycle_) {
                const auto& c = d.bbox.center.position;
                std::string near;
                for (size_t ti = 0; ti < nt; ++ti) {
                    const double dist = std::hypot(predicted_pos[ti].x() - c.x, predicted_pos[ti].y() - c.y);
                    if (dist > 4.0) continue;   // vehicles: a fragment centroid can jump 2-3 m
                    const Track& o = tracks_.at(track_ids[ti]);
                    const auto r = reject_reason.find({ti, di});
                    const bool matched_other = track_to_det[ti] >= 0;
                    near += " | #" + std::to_string(o.id) + " hits=" + std::to_string(o.hits) + " conf=" + std::to_string(o.confirmed ? 1 : 0) +
                            " spd=" + std::to_string(planarSpeed(o.kf.vel())).substr(0, 4) + " d=" + std::to_string(dist).substr(0, 4) +
                            " cls='" + o.best_class + "' size=" + std::to_string(o.size.x).substr(0, 4) + "x" +
                            std::to_string(o.size.y).substr(0, 4) + " base=" + std::to_string(o.yolo_x_width).substr(0, 4) +
                            "x" + std::to_string(o.yolo_y_width).substr(0, 4) + " why=" +
                            (r != reject_reason.end() ? r->second : (matched_other ? "matched_other" : "candidate_unassigned"));
                }
                RCLCPP_INFO(get_logger(), "[lifecycle] spawn #%d t=%.3f det_class='%s' size=%.2fx%.2f at (%.2f,%.2f)%s", tr.id, stamp,
                            detectionClass(d).c_str(), d.bbox.size.x, d.bbox.size.y, c.x, c.y, near.c_str());
            }
            tr.kf.init(Eigen::Vector3d(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z), p_init_);
            tr.size = d.bbox.size;
            noteExtent(tr, stamp);
            noteVehicle(tr, d, stamp);
            {
                const double top = d.bbox.center.position.z + 0.5 * d.bbox.size.z;
                tr.top_z = tr.top_samples == 0 ? top : (1.0 - height_ema_alpha_) * tr.top_z + height_ema_alpha_ * top;
                ++tr.top_samples;
            }
            tr.orientation = d.bbox.center.orientation;
            tr.last_obs = d.bbox.center.position;
            tr.last_obs_stamp = stamp;
            tr.hits = 1;
            updateShape(tr, d.bbox, stamp);
            // Same LiDAR-only fallback as the matched branch above (already resolved GLOBALLY) — a brand-new
            // track beyond the depth camera's range should be able to pick up its YOLO class immediately too,
            // not just on a later matched tick.
            std::string eff_class = detectionClass(d);
            if (eff_class.empty()) {
                if (const auto it = fallback_class.find(di); it != fallback_class.end()) eff_class = it->second;
            }
            // hits == 1 is always well below first_class_established_hits_, so voteClass()'s motion gate never
            // engages for a just-spawned track regardless.
            voteClass(tr, eff_class, tr.last_obs, !detectionClass(d).empty());
            classAnchor(tr, eff_class, !detectionClass(d).empty(), stamp);
            if (inherit_motion_dist_ >= 0.0) {   // see track_inherit_motion_dist's own comment
                const auto& c = d.bbox.center.position;
                double best = inherit_motion_dist_;
                Track* donor = nullptr; const Track* gdonor = nullptr;
                for (size_t ti = 0; ti < nt; ++ti) {
                    Track& o = tracks_.at(track_ids[ti]);
                    if (track_to_det[ti] >= 0 || !o.confirmed || !o.pub_dynamic || o.retired) continue;
                    if (inherit_size_check_ && relSizeDiff(o.size, d.bbox.size, min_size_diff_floor_) >= max_size_diff_) continue;
                    const double dist = std::hypot(predicted_pos[ti].x() - c.x, predicted_pos[ti].y() - c.y);
                    if (dist < best) { best = dist; donor = &o; }
                }
                for (const auto& g : graves_) {
                    const double age = stamp - g.stamp;
                    if (age > inherit_motion_age_ || age < 0.0) continue;
                    if (inherit_size_check_ && relSizeDiff(g.tr.size, d.bbox.size, min_size_diff_floor_) >= max_size_diff_) continue;
                    const Eigen::Vector3d pp = g.tr.kf.pos() + g.tr.kf.vel() * age;
                    const double dist = std::hypot(pp.x() - c.x, pp.y() - c.y);
                    if (dist < best) { best = dist; donor = nullptr; gdonor = &g.tr; }
                }
                const Track* src = donor ? donor : gdonor;
                if (src) {
                    tr.confirmed = true;
                    tr.dynamic_ticks = src->dynamic_ticks;
                    tr.dynamic_hist = src->dynamic_hist;
                    tr.speed_hist = src->speed_hist;
                    tr.left_birth = src->left_birth;
                    tr.net_motion = src->net_motion;
                    tr.cons_hist = src->cons_hist;
                    tr.kf.x_.segment<3>(3) = src->kf.vel();
                    tr.kf.x_.segment<3>(6).setZero();
                    tr.hits = std::max(tr.hits, src->hits);
                    tr.pub_dynamic = true;
                    if (inherit_class_ && tr.best_class.empty() && isDynamicClass(src->best_class)) {
                        tr.best_class = src->best_class;
                        tr.cls_from = "inherited";
                        tr.class_votes = src->class_votes;
                        tr.class_seen = std::max(tr.class_seen, src->class_seen);
                        tr.height_hist = src->height_hist;
                        tr.doubt_height = src->doubt_height;
                        ++inherit_class_count_;
                    }
                    if (inherit_probation_ > 0.0) { tr.inherit_stamp = stamp; tr.inherit_speed = planarSpeed(src->kf.vel()); }
                    ++inherit_count_;
                    if (debug_lifecycle_)
                        RCLCPP_INFO(get_logger(), "[lifecycle] #%d inherits the motion state of %s #%d (%.2f m)", tr.id,
                                    donor ? "unmatched" : "dead", src->id, best);
                    if (donor) { donor->retired = true; donor->missed_in_a_row = 1 << 20; }
                }
            }
            if (travel_proof_window_ > 0.0 && travel_proof_inherit_min_dist_ > 0.0) {   // see the parameter's own comment
                const auto& c = d.bbox.center.position;
                double best = std::numeric_limits<double>::max();
                const std::deque<std::array<double, 5>>* hist = nullptr;
                double hext = 0.0; int src_id = -1;
                Eigen::Vector3d hvel = Eigen::Vector3d::Zero();
                for (size_t ti = 0; ti < nt; ++ti) {
                    const Track& o = tracks_.at(track_ids[ti]);
                    if (o.proof_hist.size() < 2 || stamp - o.proof_hist.back()[0] > travel_proof_inherit_age_) continue;
                    const double oext = std::max(trackExtent(o), o.proof_ext);
                    const double dist = std::hypot(predicted_pos[ti].x() - c.x, predicted_pos[ti].y() - c.y);
                    if (dist <= std::max(travel_proof_inherit_min_dist_, 0.5 * oext) && dist < best) {
                        best = dist; hist = &o.proof_hist; hext = oext; src_id = o.id; hvel = o.kf.vel();
                    }
                }
                for (const auto& g : proof_graves_) {
                    const double age = stamp - g.stamp;
                    if (age < 0.0 || age > travel_proof_inherit_age_) continue;
                    const Eigen::Vector3d pp = g.pos + g.vel * age;
                    const double dist = std::hypot(pp.x() - c.x, pp.y() - c.y);
                    if (dist <= std::max(travel_proof_inherit_min_dist_, 0.5 * g.ext) && dist < best) {
                        best = dist; hist = &g.hist; hext = g.ext; src_id = -2; hvel = g.vel;
                    }
                }
                if (hist) {
                    tr.proof_hist = *hist;
                    tr.proof_ext = hext;
                    if (travel_proof_inherit_velocity_) { tr.kf.x_.segment<3>(3) = hvel; tr.kf.x_.segment<3>(6).setZero(); }
                    if (debug_lifecycle_)
                        RCLCPP_INFO(get_logger(), "[lifecycle] #%d inherits the path history of %s (%.2f m, %zu entries)", tr.id,
                                    src_id >= 0 ? ("#" + std::to_string(src_id)).c_str() : "a dead track", best, hist->size());
                    ++proof_inherits_;
                }
            }
            if (exit_class_heir_dist_ >= 0.0 && tr.best_class.empty() && detectionClass(d).empty() &&
                !insideAnyCameraFov(Eigen::Vector3d(d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.center.position.z))) {
                const auto& c = d.bbox.center.position;   // see track_exit_class_heir_dist's own comment
                double best = exit_class_heir_dist_;
                Track* donor = nullptr; const ClassGrave* gdonor = nullptr;
                for (size_t ti = 0; ti < nt; ++ti) {
                    Track& o = tracks_.at(track_ids[ti]);
                    if (track_to_det[ti] >= 0 || !o.confirmed || o.retired || !isDynamicClass(o.best_class)) continue;
                    const double age = stamp - o.last_obs_stamp;
                    if (age < 0.0 || age > exit_class_heir_age_) continue;
                    if (relSizeDiff(o.size, d.bbox.size, min_size_diff_floor_) >= outside_fov_max_size_diff_) continue;
                    const double dist = std::hypot(o.last_obs.x - c.x, o.last_obs.y - c.y);
                    if (dist < best) { best = dist; donor = &o; gdonor = nullptr; }
                }
                for (const auto& g : class_graves_) {
                    const double age = stamp - g.last_obs_stamp;
                    if (age < 0.0 || age > exit_class_heir_age_) continue;
                    if (relSizeDiff(g.size, d.bbox.size, min_size_diff_floor_) >= outside_fov_max_size_diff_) continue;
                    const double dist = std::hypot(g.last_obs.x() - c.x, g.last_obs.y() - c.y);
                    if (dist < best) { best = dist; donor = nullptr; gdonor = &g; }
                }
                if (donor || gdonor) {
                    const std::string cls = donor ? donor->best_class : gdonor->cls;
                    const int src_id = donor ? donor->id : gdonor->id;
                    tr.best_class = cls;
                    tr.cls_from = "exit_heir";
                    tr.class_votes[cls] = 1;
                    tr.class_seen = std::max(tr.class_seen, donor ? donor->class_seen : gdonor->class_seen);
                    ++exit_class_heirs_;
                    RCLCPP_INFO(get_logger(), "exit class heir: #%d inherits class '%s' from %s #%d (%.2f m)", tr.id,
                                    cls.c_str(), donor ? "unmatched" : "dead", src_id, best);
                    if (donor) { donor->retired = true; donor->missed_in_a_row = 1 << 20; }
                    else class_graves_.erase(class_graves_.begin() + (gdonor - &class_graves_.front()));
                }
            }
            tracks_.emplace(tr.id, std::move(tr));
        }

        retireVehicleDuplicates();
        for (auto it = tracks_.begin(); it != tracks_.end();) {
            // Classified (whitelisted) tracks get more coasting patience — see max_missed_classified_'s own
            // comment (v1 parity: maxMissedFramesYolo_ vs maxMissedFrames_).
            const int effective_max_missed = (isDynamicClass(it->second.best_class) && !ablate_persistence_) ? max_missed_classified_ : max_missed_;
            const bool dead = it->second.missed_in_a_row > effective_max_missed ||
                              it->second.stationary_ticks > track_stationary_max_ticks_;
            if (dead && travel_proof_window_ > 0.0 && travel_proof_inherit_min_dist_ > 0.0 && it->second.proof_hist.size() >= 2)
                proof_graves_.push_back(ProofGrave{it->second.proof_hist.back()[0], it->second.proof_hist, it->second.kf.pos(),
                                                   it->second.kf.vel(), std::max(trackExtent(it->second), it->second.proof_ext)});
            if (dead && inherit_motion_dist_ >= 0.0 && it->second.pub_dynamic && !it->second.retired)
                graves_.push_back(Grave{stamp, it->second});
            if (dead && debug_lifecycle_)
                RCLCPP_INFO(get_logger(), "[lifecycle] delete #%d cls='%s' hits=%d missed=%d/%d stationary=%d/%d", it->first,
                            it->second.best_class.c_str(), it->second.hits, it->second.missed_in_a_row, effective_max_missed,
                            it->second.stationary_ticks, track_stationary_max_ticks_);
            if (dead && exit_class_heir_dist_ >= 0.0 && isDynamicClass(it->second.best_class) && !it->second.retired &&
                it->second.confirmed) {
                const auto& lo = it->second.last_obs;
                class_graves_.push_back(ClassGrave{it->second.last_obs_stamp, Eigen::Vector3d(lo.x, lo.y, lo.z), it->second.size,
                                                   it->second.best_class, it->first, it->second.class_seen});
            }
            if (dead && isDynamicClass(it->second.best_class)) {
                const int dead_id = it->first;
                const std::string dead_class = it->second.best_class;
                it = tracks_.erase(it);
                handOverClass(dead_id, dead_class);
                continue;
            }
            it = dead ? tracks_.erase(it) : std::next(it);
        }
        while (!graves_.empty() && (stamp - graves_.front().stamp > inherit_motion_age_ || stamp < graves_.front().stamp))
            graves_.pop_front();
        while (!proof_graves_.empty() && (stamp - proof_graves_.front().stamp > travel_proof_inherit_age_ || stamp < proof_graves_.front().stamp))
            proof_graves_.pop_front();
        while (!class_graves_.empty() && (stamp - class_graves_.front().last_obs_stamp > exit_class_heir_age_ ||
                                          stamp < class_graves_.front().last_obs_stamp))
            class_graves_.pop_front();

        if (motion_group_ticks_ > 0) updateMotionGroups(matched_ids);
        tickMark(5);
        publish(msg->header, matched_ids);
        tickMark(6);
        tickReport(tracks_.size());
    }

    // OUTPUT BOX COMPLETION for person tracks (published box only — association keeps using the observed box).
    // The LiDAR/depth points only cover what the sensors see: up close the VLP-16's +-15 deg cone cuts a person's
    // legs AND head (box bottom ~0.7 m and top ~1.3 m above the floor at 1 m, behind the robot), and only the
    // surface facing the sensor is seen, so the box centre sits ~7-12 cm short of the person's real centre along
    // the sensor ray (measured against motion capture on the lab bags). For a "person" track the published box is
    // therefore stood on the floor (floor_frame's height, the robot's own footprint), given at least
    // track_person_min_height, and its centre pushed track_person_ray_offset further along the LiDAR ray.
    void completePersonBox(const Track& tr, Eigen::Vector3d& center, vision_msgs::msg::BoundingBox3D::_size_type& size) const {
        if (!person_box_completion_ || tr.best_class != "person") return;
        if (lidar_tf_ok_ && person_ray_offset_ > 0.0) {
            Eigen::Vector2d ray(center.x() - lidar_origin_.x(), center.y() - lidar_origin_.y());
            if (ray.norm() > 1e-3) {
                ray.normalize();
                center.x() += person_ray_offset_ * ray.x();
                center.y() += person_ray_offset_ * ray.y();
            }
        }
        if (floor_ok_) {
            const double top = std::max(center.z() + 0.5 * size.z, floor_z_ + person_min_height_);
            center.z() = 0.5 * (floor_z_ + top);
            size.z = top - floor_z_;
        }
    }

    // see track_motion_group_ticks' own comment
    void updateMotionGroups(const std::set<int>& matched_ids) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int> ids;
        for (auto& [id, tr] : tracks_) {
            tr.group_rep = -1; tr.group_proven = false;
            if (tr.confirmed && matched_ids.count(id) && planarSpeed(tr.kf.vel()) >= dynamic_speed_thresh_) ids.push_back(id);
        }
        std::map<std::pair<int, int>, PairState> next;
        std::map<int, int> root;
        for (int id : ids) root[id] = id;
        std::function<int(int)> find = [&](int x) { return root[x] == x ? x : root[x] = find(root[x]); };
        for (size_t a = 0; a < ids.size(); ++a) {
            const Track& A = tracks_.at(ids[a]);
            const double ea = trackExtent(A);
            for (size_t b = a + 1; b < ids.size(); ++b) {
                const Track& B = tracks_.at(ids[b]);
                // two tracks YOLO calls persons are two people walking together, never pieces of one object
                if (motion_group_person_veto_ && A.best_class == "person" && B.best_class == "person") continue;
                const Eigen::Vector3d pa = A.kf.pos(), pb = B.kf.pos();
                const double dist = std::hypot(pa.x() - pb.x(), pa.y() - pb.y());
                if (dist > 0.5 * (ea + trackExtent(B)) + motion_group_gap_) continue;
                const Eigen::Vector3d va = A.kf.vel(), vb = B.kf.vel();
                const double dv = std::hypot(va.x() - vb.x(), va.y() - vb.y());
                if (dv > std::max(motion_group_vel_tol_, 0.3 * std::max(planarSpeed(va), planarSpeed(vb)))) continue;
                const auto key = std::make_pair(ids[a], ids[b]);
                const auto it = group_pairs_.find(key);
                PairState st = it == group_pairs_.end() ? PairState{0, dist} : it->second;
                if (std::abs(dist - st.d_ref) > motion_group_rigid_tol_) st = PairState{0, dist};
                ++st.ticks;
                next[key] = st;
                if (st.ticks >= motion_group_ticks_) root[find(ids[a])] = find(ids[b]);
            }
        }
        group_pairs_.swap(next);
        std::map<int, std::vector<int>> groups;
        for (int id : ids) groups[find(id)].push_back(id);
        for (auto& [r, mem] : groups) {
            if (mem.size() < 2) continue;
            int rep = mem[0];
            bool proven = false;
            for (int id : mem) {
                const Track& t = tracks_.at(id);
                if (trackExtent(t) > trackExtent(tracks_.at(rep))) rep = id;
                proven = proven || t.travel_proof;
            }
            // union of the members' boxes in the representative's yaw frame
            Track& R = tracks_.at(rep);
            const double yaw = yawOf(R.orientation), c = std::cos(yaw), s = std::sin(yaw);
            const Eigen::Vector3d o = R.kf.pos();
            double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
            for (int id : mem) {
                const Track& t = tracks_.at(id);
                const double ty = yawOf(t.orientation), tc = std::cos(ty), ts = std::sin(ty);
                const Eigen::Vector3d p = t.kf.pos();
                for (int sx : {-1, 1}) for (int sy : {-1, 1}) {
                    const double wx = p.x() + tc * sx * 0.5 * t.size.x - ts * sy * 0.5 * t.size.y - o.x();
                    const double wy = p.y() + ts * sx * 0.5 * t.size.x + tc * sy * 0.5 * t.size.y - o.y();
                    const double lx = c * wx + s * wy, ly = -s * wx + c * wy;
                    lo[0] = std::min(lo[0], lx); hi[0] = std::max(hi[0], lx);
                    lo[1] = std::min(lo[1], ly); hi[1] = std::max(hi[1], ly);
                }
                lo[2] = std::min(lo[2], p.z() - 0.5 * t.size.z); hi[2] = std::max(hi[2], p.z() + 0.5 * t.size.z);
            }
            const double mx = 0.5 * (lo[0] + hi[0]), my = 0.5 * (lo[1] + hi[1]);
            R.group_center = Eigen::Vector3d(o.x() + c * mx - s * my, o.y() + s * mx + c * my, 0.5 * (lo[2] + hi[2]));
            R.group_size.x = hi[0] - lo[0]; R.group_size.y = hi[1] - lo[1]; R.group_size.z = hi[2] - lo[2];
            for (int id : mem) { Track& t = tracks_.at(id); t.group_rep = rep; t.group_proven = proven; }
            ++group_count_; group_members_ += static_cast<int>(mem.size());
        }
        group_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void publish(const std_msgs::msg::Header& header, const std::set<int>& matched_ids) {
        vision_msgs::msg::Detection3DArray arr;
        arr.header = header;
        arr.header.frame_id = global_frame_;
        visualization_msgs::msg::MarkerArray markers;
        jo_msgs::msg::ObstacleArray obstacles;
        obstacles.header = arr.header;
        std::set<int> now_ids;

        // track_publish_coasting_pd_ticks: footprints of the tracks matched this tick — a coasting still track whose place
        // is now taken by one of them is the same object re-acquired by another track, not a second object
        std::vector<std::pair<Eigen::Vector2d, double>> matched_fp;   // (centre, half of the longer side)
        if (publish_coasting_pd_ticks_ > 0 || (publish_coasting_ticks_ > 0 && publish_coasting_established_))
            for (const auto& [mid, mt] : tracks_)
                if (matched_ids.count(mid))
                    matched_fp.push_back({Eigen::Vector2d(mt.last_obs.x, mt.last_obs.y), 0.5 * std::max(mt.size.x, mt.size.y)});
        for (auto& [id, tr] : tracks_) {
            if (!tr.confirmed) { dbgCsv(header, id, tr, matched_ids.count(id) > 0, -1, -1, true, "unconfirmed"); continue; }  // internal propagation only until confirmed — never published, matching v1
            // coasting publication (track_publish_coasting_ticks): a track published dynamic on its last tick stays
            // published for a few unmatched ticks, at its KF prediction
            const bool coasting = !matched_ids.count(id);
            // track_publish_coasting_pd_ticks: a still track of a movable class (PD on its last tick) stays published too
            bool coast_pd = coasting && publish_coasting_pd_ticks_ > 0 && !tr.pub_dynamic && !tr.retired &&
                            potentiallyDynamic(tr) && tr.unmatched_streak <= publish_coasting_pd_ticks_;
            if (coast_pd) {
                const Eigen::Vector2d me(tr.last_obs.x, tr.last_obs.y);
                const double r = 0.5 * std::max(tr.size.x, tr.size.y);
                for (const auto& [c, mr] : matched_fp)
                    if ((c - me).norm() < r + mr) { coast_pd = false; break; }   // footprints overlap: place taken
            }
            bool coast_d = coasting && publish_coasting_ticks_ > 0 && tr.pub_dynamic && !tr.retired &&
                           tr.unmatched_streak <= publish_coasting_ticks_;
            if (coast_d && publish_coasting_established_) {
                // only a track whose motion is established (a dynamic class, or dynamic on enough ticks of the sticky
                // window) coasts: a fragment or ghost dynamic for a tick or two must not persist; and not where a
                // matched track now sits (the object was re-acquired under a new id: the coast would be a duplicate)
                int dyn_count = 0;
                for (bool b : tr.dynamic_hist) if (b) ++dyn_count;
                coast_d = isDynamicClass(tr.best_class) || dyn_count >= dynamic_sticky_frames_;
                const Eigen::Vector3d pp = tr.kf.pos();
                const double r = 0.5 * std::max(tr.size.x, tr.size.y);
                for (const auto& [c, mr] : matched_fp)
                    if (coast_d && (c - Eigen::Vector2d(pp.x(), pp.y())).norm() < r + mr) coast_d = false;
            }
            if (coasting && !coast_pd && !coast_d) {
                dbgCsv(header, id, tr, false, -1, -1, true, "missed");
                continue;
            }  // predicted-only this tick (missed) — never published either way, matching v1
            const Eigen::Vector3d v = tr.kf.vel();
            const double speed = planarSpeed(v);        // vz excluded — see planarSpeed's own comment
            // A track with no semantic evidence of a dynamic class, INSIDE a camera's FOV, must keep up its motion
            // evidence for longer before it is labelled dynamic: there the camera would already have recognized
            // a real person, so short "moving" bursts on unrecognized objects (a fragment next to a person,
            // background revealed behind one, a static object's box jittering) are by far the most common false
            // dynamic. Outside every FOV nothing can classify anything, so the longer wait would only delay real
            // movers (e.g. a person walking behind the robot): a shorter, separate debounce applies there.
            const int confirm_ticks = confirmTicks(tr);
            const bool person_sized = personSized(tr);
            const int confirm_eff = (person_size_confirm_ticks_ >= 0 && !isDynamicClass(tr.best_class) && person_sized)
                                    ? std::min(confirm_ticks, person_size_confirm_ticks_) : confirm_ticks;
            const bool debounced_dynamic = tr.dynamic_ticks >= confirm_eff;
            // Sticky-dynamic shortcut (v1 PATH 2, see the constructor's own comment): once enough of the
            // track's recent history was dynamic, don't require the FULL fresh debounce streak again after one
            // noisy dip — a single tick's instantaneous speed still has to clear the bar, though.
            int sticky_count = 0;
            for (bool b : tr.dynamic_hist) if (b) ++sticky_count;
            const bool sticky_dynamic = static_cast<int>(tr.dynamic_hist.size()) >= dynamic_sticky_window_ &&
                                        sticky_count >= dynamic_sticky_frames_ && speed >= dynamic_speed_thresh_;
            if (tr.group_rep >= 0 && tr.group_rep != id) {   // track_motion_group_ticks: published by its group's representative
                dbgCsv(header, id, tr, true, -1, -1, true, "grouped");
                continue;
            }
            const bool proven = (tr.travel_proof || tr.group_proven) && speed >= dynamic_speed_thresh_;   // track_travel_proof_window
            bool dynamic = debounced_dynamic || sticky_dynamic || proven;
            bool dbg_size_ok = true;
            // Size-sanity gate (v1: constrainSize_ — see the constructor's own comment on why this is scoped to
            // UNCLASSIFIED tracks only): an implausibly-sized moving blob never gets the DYNAMIC label, though
            // it still publishes as "static" rather than being suppressed outright by this check alone.
            if (dynamic && dynamic_constrain_size_ && !isDynamicClass(tr.best_class)) {
                const bool sizeOk = std::abs(tr.size.x - dynamic_target_size_.x()) < dynamic_size_tolerance_.x() &&
                                    std::abs(tr.size.y - dynamic_target_size_.y()) < dynamic_size_tolerance_.y() &&
                                    std::abs(tr.size.z - dynamic_target_size_.z()) < dynamic_size_tolerance_.z();
                const bool came = free_share_ > 0.0 && tr.free_ticks >= confirm_ticks;   // track_free_before_share
                free_lifted_size_ += !sizeOk && !tr.large_travel && !proven && came;
                if (!sizeOk && !tr.large_travel && !proven && !came) dynamic = false;
                dbg_size_ok = sizeOk || tr.large_travel;
            }
            if (coasting) {
                if (!dynamic && !coast_pd) { dbgCsv(header, id, tr, false, confirm_ticks, sticky_count, dbg_size_ok, "missed"); continue; }
                if (!dynamic) ++pd_coast_pubs_;
            } else {
                tr.pub_dynamic = dynamic;
            }
            if (log_motion_block_ && !coasting && !dynamic && tr.best_class.empty() && speed >= dynamic_speed_thresh_) {
                bool size_ok = true;
                if (dynamic_constrain_size_)
                    size_ok = std::abs(tr.size.x - dynamic_target_size_.x()) < dynamic_size_tolerance_.x() &&
                              std::abs(tr.size.y - dynamic_target_size_.y()) < dynamic_size_tolerance_.y() &&
                              std::abs(tr.size.z - dynamic_target_size_.z()) < dynamic_size_tolerance_.z();
                const Eigen::Vector3d p = tr.kf.pos();
                RCLCPP_WARN(get_logger(), "motion_block: track #%d pos=[%.2f,%.2f] speed=%.2f fov=%d dyn_ticks=%d/%d "
                    "speed_ok=%d kf_conf=%d vote=%d(%.2f) disocc=%d size_ok=%d size=[%.2f,%.2f,%.2f] hits=%d",
                    tr.id, p.x(), p.y(), speed, insideAnyCameraFov(p) ? 1 : 0, tr.dynamic_ticks, confirm_ticks,
                    tr.dbg_speed_ok, tr.dbg_kf_conf, tr.dbg_vote, tr.dbg_vote_ratio, tr.dbg_disocc, size_ok,
                    tr.size.x, tr.size.y, tr.size.z, tr.hits);
            }
            // motion-earned PD (see track_motion_pd_min_dynamic_ticks): counts only the unclassified history, unless
            // track_motion_pd_through_class
            if (!tr.best_class.empty() && !motion_pd_through_class_) {
                tr.motion_dynamic_ticks = 0;
                tr.motion_pd = false;
            } else if (!coasting && dynamic && motion_pd_min_dynamic_ticks_ > 0 &&
                       ++tr.motion_dynamic_ticks >= motion_pd_min_dynamic_ticks_) {
                tr.motion_pd = true;
            }
            const bool exempt = potentiallyDynamic(tr) || track_publish_stationary_;
            // Suppress only truly-stationary (below the LOWER bar), unclassified tracks — a track above that bar
            // but below the dynamic-label bar (e.g. 0.2 m/s) still publishes, it just isn't "dynamic".
            if (!exempt && speed < stationary_speed_thresh_) {
                dbgCsv(header, id, tr, true, confirm_ticks, sticky_count, dbg_size_ok, "suppressed");
                continue;
            }
            now_ids.insert(id);

            // Three-way status (v1 parity, framework_architecture.md's own "Marker color convention"/
            // STATUS_DYNAMIC|POTENTIALLY_DYNAMIC|STATIC): "dynamic" means moving now; "potentially_dynamic"
            // means YOLO recognized a WHITELISTED dynamic-class object (isDynamicClass(tr.best_class), see
            // semantic_dynamic_classes_'s own comment) that just isn't moving fast enough right now (a standing
            // person, a parked car) — this is the SAME semantic-evidence exemption STATIC TRACKS MUST DIE above
            // already uses to keep such a track alive/published, now finally surfaced as its own label instead
            // of collapsing into "static"; "static" is everything else, INCLUDING a track classified as a
            // non-whitelisted class (e.g. "chair") — that class still shows in the text label, it just doesn't
            // grant the potentially_dynamic exemption, same as v1.
            const bool potentially_dynamic = !dynamic && potentiallyDynamic(tr);
            const char* status = dynamic ? "dynamic" : (potentially_dynamic ? "potentially_dynamic" : "static");
            dbgCsv(header, id, tr, !coasting, confirm_ticks, sticky_count, dbg_size_ok, coasting ? "coasting_pub" : status);
            if (debug_pd_) ++why_count_[whyStatus(tr, coasting ? "coasting_pub" : status)];

            vision_msgs::msg::Detection3D d;
            d.header = arr.header;
            d.id = "track_" + std::to_string(id);
            Eigen::Vector3d box_center = tr.kf.pos();
            if (coast_pd && !dynamic)   // a still object missed this tick stays where it was last seen (its KF velocity is noise)
                box_center = Eigen::Vector3d(tr.last_obs.x, tr.last_obs.y, tr.last_obs.z);
            auto box_size = tr.size;
            if (tr.group_rep == id) { box_center = tr.group_center; box_size = tr.group_size; }
            else completePersonBox(tr, box_center, box_size);
            d.bbox.center.position.x = box_center.x();
            d.bbox.center.position.y = box_center.y();
            d.bbox.center.position.z = box_center.z();
            d.bbox.center.orientation = tr.orientation;
            d.bbox.size = box_size;
            vision_msgs::msg::ObjectHypothesisWithPose h;
            h.hypothesis.class_id = status;
            h.hypothesis.score = speed;
            h.pose.pose.position.x = v.x();
            h.pose.pose.position.y = v.y();
            h.pose.pose.position.z = v.z();
            d.results.push_back(h);
            if (!tr.best_class.empty()) {
                vision_msgs::msg::ObjectHypothesisWithPose sem;
                sem.hypothesis.class_id = tr.best_class;
                sem.hypothesis.score = static_cast<double>(tr.class_votes.at(tr.best_class)) / std::max(tr.hits, 1);  // fraction of matched ticks that voted for this class
                d.results.push_back(sem);
            }
            arr.detections.push_back(d);

            // jo_msgs/ObstacleArray — see the file header's own comment. Only dynamic/potentially_dynamic
            // tracks are pushed, matching v1's publishDynamicObstacleArray() skipping static tracks outright;
            // a "static" track here (including one carrying a non-whitelisted class) is simply never added, so
            // glim_ros2's own bbox_callback (is_rejection_obstacle()) never even has to filter it back out.
            if (dynamic || potentially_dynamic) {
                jo_msgs::msg::Obstacle obs;
                obs.header = arr.header;
                obs.track_id = static_cast<uint32_t>(id);
                obs.track_age = static_cast<uint32_t>(tr.hits);
                obs.status = dynamic ? jo_msgs::msg::Obstacle::STATUS_DYNAMIC : jo_msgs::msg::Obstacle::STATUS_POTENTIALLY_DYNAMIC;
                obs.pose.position = d.bbox.center.position;
                obs.pose.orientation = tr.orientation;
                obs.size.x = box_size.x; obs.size.y = box_size.y; obs.size.z = box_size.z;
                obs.twist.linear.x = v.x(); obs.twist.linear.y = v.y(); obs.twist.linear.z = v.z();
                const Eigen::Vector3d a = tr.kf.acc();
                obs.accel.linear.x = a.x(); obs.accel.linear.y = a.y(); obs.accel.linear.z = a.z();
                obstacles.obstacles.push_back(obs);
            }

            appendTrackMarkers(markers, id, tr, box_center, box_size, dynamic, potentially_dynamic, speed, v, header);
        }
        for (int old : last_published_ids_)
            if (!now_ids.count(old)) {
                for (const char* ns : {"tracks", "tracks_vel", "tracks_label"}) {
                    visualization_msgs::msg::Marker del;
                    del.header = header;
                    del.header.frame_id = global_frame_;
                    del.ns = ns;
                    del.id = old;
                    del.action = visualization_msgs::msg::Marker::DELETE;
                    markers.markers.push_back(del);
                }
            }
        last_published_ids_ = now_ids;

        pub_tracks_->publish(arr);
        std::map<int, std::string> cls;   // published id -> class of its track
        for (const auto& o : obstacles.obstacles) cls[static_cast<int>(o.track_id)] = tracks_.at(static_cast<int>(o.track_id)).best_class;
        if (vehicle_box_ && lidar_tf_ok_) completeVehicleBoxes(header, obstacles, markers, cls);
        if (occupied_share_ > 0.0 && lidar_tf_ok_) dropOccupied(header, obstacles, markers, cls);
        if (vehicle_min_length_ > 0.0) dropShortVehicles(rclcpp::Time(header.stamp).seconds(), obstacles, markers, cls);
        if (bike_max_height_ > 0.0) dropTallBikes(obstacles, markers, cls);
        if (publish_at_stamp_ && lidar_tf_ok_) carryToStamp(stampSec(header.stamp), obstacles, markers);
        pub_markers_->publish(markers);
        pub_obstacles_->publish(obstacles);
    }

    // track_bike_max_height
    // track_publish_at_stamp (see the parameter)
    void carryToStamp(double t, jo_msgs::msg::ObstacleArray& msg, visualization_msgs::msg::MarkerArray& markers) {
        sensor_msgs::msg::LaserScan m;
        rclcpp::MessageInfo info;
        while (sub_point_time_->take(m, info)) point_time_hist_.push(stampSec(m.header.stamp), sins::ScanTimeTable::fromMsg(m));   // arrived in the meantime
        const auto* tab = point_time_hist_.at(t, 0.0);
        if (!tab || tab->empty() || t - point_time_hist_.stampAt(t, 0.0) > 0.35) ++carry_no_table_;
        else
            for (auto& o : msg.obstacles) {
                if (o.status != jo_msgs::msg::Obstacle::STATUS_DYNAMIC) continue;
                const double dt = -tab->at(o.pose.position.x - lidar_origin_.x(), o.pose.position.y - lidar_origin_.y());
                const double dx = o.twist.linear.x * dt, dy = o.twist.linear.y * dt;
                o.pose.position.x += dx; o.pose.position.y += dy;
                for (auto& k : markers.markers) {
                    if (k.id != static_cast<int>(o.track_id) || k.ns.rfind("tracks", 0) != 0 || k.action != visualization_msgs::msg::Marker::ADD) continue;
                    if (k.points.empty()) { k.pose.position.x += dx; k.pose.position.y += dy; }
                    for (auto& p : k.points) { p.x += dx; p.y += dy; }
                }
                ++carried_; carried_ms_ += 1e3 * dt; carried_m_ += std::hypot(dx, dy);
            }
        if (++carry_ticks_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "published at the stamp: %ld boxes carried on by %.0f ms, %.1f cm on average; %ld of %ld ticks without a table of instants",
                        carried_, carried_ ? carried_ms_ / carried_ : 0.0, carried_ ? 100.0 * carried_m_ / carried_ : 0.0, carry_no_table_, carry_ticks_);
    }

    void dropTallBikes(jo_msgs::msg::ObstacleArray& msg, visualization_msgs::msg::MarkerArray& markers, const std::map<int, std::string>& cls) {
        std::vector<jo_msgs::msg::Obstacle> kept;
        for (auto& o : msg.obstacles) {
            const int id = static_cast<int>(o.track_id);
            const auto c = cls.find(id);
            const bool bike = c != cls.end() && (c->second == "bicycle" || c->second == "motorcycle" || c->second == "motorbike");
            if (!bike || o.status == jo_msgs::msg::Obstacle::STATUS_DYNAMIC || o.size.z <= bike_max_height_) { kept.push_back(std::move(o)); continue; }
            for (auto& m : markers.markers)
                if (m.id == id && m.ns.rfind("tracks", 0) == 0) { m.action = visualization_msgs::msg::Marker::DELETE; m.points.clear(); }
            if (++bike_tall_ % 50 == 1) RCLCPP_INFO(get_logger(), "bike max height: %ld boxes not published, last #%d '%s' %.2f m high", bike_tall_, id, c->second.c_str(), o.size.z);
        }
        msg.obstacles = std::move(kept);
    }

    int confirmTicks(const Track& tr) const {
        return isDynamicClass(tr.best_class) ? dynamic_confirm_ticks_
             : insideAnyCameraFov(tr.kf.pos()) ? dynamic_confirm_ticks_unclassified_ : dynamic_confirm_ticks_unclassified_out_fov_;
    }
    bool personSized(const Track& tr) const {
        return std::abs(tr.size.x - dynamic_target_size_.x()) < dynamic_size_tolerance_.x() &&
               std::abs(tr.size.y - dynamic_target_size_.y()) < dynamic_size_tolerance_.y() &&
               std::abs(tr.size.z - dynamic_target_size_.z()) < dynamic_size_tolerance_.z();
    }

    // track_free_before_share: the last scans as images of distances (/sins/lidar/range_image), oldest first, each with its global -> sensor pose
    struct RangeScan { double t; sensor_msgs::msg::Image::ConstSharedPtr img; bool posed; Eigen::Isometry3d to_sensor; };
    void keepRangeImage(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
        if (msg->width != static_cast<uint32_t>(sins::range_image::kCols) || msg->height != static_cast<uint32_t>(sins::range_image::kRows) ||
            msg->data.size() != static_cast<size_t>(msg->width) * msg->height * 2) return;
        const double t = stampSec(msg->header.stamp);
        if (!ranges_.empty() && t < ranges_.back().t - 1.0) ranges_.clear();   // clock jumped back (bag loop)
        ranges_.push_back({t, msg, false, Eigen::Isometry3d::Identity()});
        while (t - ranges_.front().t > 3.3) ranges_.pop_front();
    }

    // share of the box's points (at most ~200) that the scan taken when the box was one length back saw past; -1 = cannot tell
    double freeBefore(const Track& tr, double speed, const std_msgs::msg::Header& header) {
        const auto t0 = std::chrono::steady_clock::now();
        const double share = freeShare(tr, speed, header);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        free_ms_ += ms; free_ms_max_ = std::max(free_ms_max_, ms);
        free_unknown_ += share < 0.0;
        if (++free_asked_ % 500 == 0)
            RCLCPP_INFO(get_logger(), "free before: %ld boxes asked, %ld without answer, %ld ticks lifted from the disocclusion check, %ld from the size gate; mean %.3f max %.3f ms",
                        free_asked_, free_unknown_, free_lifted_, free_lifted_size_, free_ms_ / free_asked_, free_ms_max_);
        return share;
    }
    bool poseRange(RangeScan& r) {
        if (r.posed) return true;
        try {
            const auto tf = tf_buffer_.lookupTransform(r.img->header.frame_id, global_frame_, rclcpp::Time(r.img->header.stamp)).transform;
            r.to_sensor = Eigen::Translation3d(tf.translation.x, tf.translation.y, tf.translation.z) *
                          Eigen::Quaterniond(tf.rotation.w, tf.rotation.x, tf.rotation.y, tf.rotation.z);
            return r.posed = true;
        } catch (const tf2::TransformException&) { return false; }
    }
    // track_free_before_scans: see the parameter's own comment
    double freeInScans(const Track& tr, double t, const sensor_msgs::msg::PointCloud2& now) {
        jo_msgs::msg::Obstacle o;
        const Eigen::Vector3d p = tr.kf.pos();
        o.pose.position.x = p.x(); o.pose.position.y = p.y(); o.pose.position.z = p.z();
        o.pose.orientation = tr.orientation; o.size = tr.size;
        const auto u = pointsInBox(now, o, 0.05, 0.0);
        if (u.size() < 5) return -1.0;
        const size_t step = std::max<size_t>(1, u.size() / 200);
        double share = -1.0;
        for (const double back : {1.0, 2.0, 3.0}) {
            RangeScan* r = nullptr;
            double best = 0.2;   // [s]
            for (auto& q : ranges_) if (std::abs(t - q.t - back) <= best) { best = std::abs(t - q.t - back); r = &q; }
            if (!r || !poseRange(*r)) continue;
            const auto* img = reinterpret_cast<const uint16_t*>(r->img->data.data());
            size_t n = 0, empty = 0, taken = 0;
            for (size_t i = 0; i < u.size(); i += step) {
                const int v = sins::range_image::compare(img, r->to_sensor * u[i]);
                ++n; empty += v > 0; taken += v == 0;
            }
            const size_t told = empty + taken;
            if (told >= 4 && told >= 0.3 * n) share = std::max(share, static_cast<double>(empty) / told);
        }
        return share;
    }
    double freeShare(const Track& tr, double speed, const std_msgs::msg::Header& header) {
        const double t = stampSec(header.stamp);
        {   // arrived in the meantime (no waiting)
            rclcpp::MessageInfo info;
            sensor_msgs::msg::PointCloud2 m;
            while (sub_above_->take(m, info)) keepAboveGround(std::make_shared<sensor_msgs::msg::PointCloud2>(std::move(m)));
            sensor_msgs::msg::Image im;
            while (sub_range_->take(im, info)) keepRangeImage(std::make_shared<sensor_msgs::msg::Image>(std::move(im)));
        }
        sensor_msgs::msg::PointCloud2::ConstSharedPtr now;
        for (const auto& c : above_) if (std::abs(t - stampSec(c->header.stamp)) < 1e-4) now = c;
        if (free_scans_) return now ? freeInScans(tr, t, *now) : -1.0;
        const double lag = std::clamp(std::max(tr.size.x, tr.size.y) / std::max(speed, 1e-3), 0.5, 3.0);
        RangeScan* before = nullptr;
        double best = 0.15;   // [s]
        for (auto& r : ranges_) if (std::abs(t - r.t - lag) <= best) { best = std::abs(t - r.t - lag); before = &r; }
        if (!now || !before) return -1.0;
        if (!poseRange(*before)) return -1.0;
        jo_msgs::msg::Obstacle o;
        const Eigen::Vector3d p = tr.kf.pos();
        o.pose.position.x = p.x(); o.pose.position.y = p.y(); o.pose.position.z = p.z();
        o.pose.orientation = tr.orientation; o.size = tr.size;
        const auto u = pointsInBox(*now, o, 0.05, 0.0);
        if (u.size() < 5) return -1.0;
        const auto* img = reinterpret_cast<const uint16_t*>(before->img->data.data());
        size_t n = 0, past = 0;
        for (size_t i = 0; i < u.size(); i += std::max<size_t>(1, u.size() / 200)) { ++n; past += sins::range_image::sawPast(img, before->to_sensor * u[i]); }
        return static_cast<double>(past) / static_cast<double>(n);
    }

    // track_occupied_share: the last scans above the ground (/sins/lidar/above_ground), oldest first
    void keepAboveGround(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) {
        const double t = stampSec(msg->header.stamp);
        if (!above_.empty() && t < stampSec(above_.back()->header.stamp) - 1.0) above_.clear();   // clock jumped back (bag loop)
        above_.push_back(msg);
        while (t - stampSec(above_.front()->header.stamp) > 1.5) above_.pop_front();
    }

    // points of the cloud inside a yaw box grown by `margin` (x, y) and `margin_z`
    static std::vector<Eigen::Vector3d> pointsInBox(const sensor_msgs::msg::PointCloud2& cloud, const jo_msgs::msg::Obstacle& o, double margin, double margin_z) {
        const auto& q = o.pose.orientation;
        const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)), c = std::cos(yaw), s = std::sin(yaw);
        std::vector<Eigen::Vector3d> in;
        sensor_msgs::PointCloud2ConstIterator<float> ix(cloud, "x"), iy(cloud, "y"), iz(cloud, "z");
        for (; ix != ix.end(); ++ix, ++iy, ++iz) {
            const double dx = *ix - o.pose.position.x, dy = *iy - o.pose.position.y;
            if (std::abs(c * dx + s * dy) <= o.size.x / 2 + margin && std::abs(-s * dx + c * dy) <= o.size.y / 2 + margin &&
                std::abs(*iz - o.pose.position.z) <= o.size.z / 2 + margin_z) in.emplace_back(*ix, *iy, *iz);
        }
        return in;
    }

    // share of the box's points (at most ~200) that had a point within max(0.15 m, 2% of the range) in the scan 1 s earlier; -1 = cannot tell
    double occupiedBefore(const jo_msgs::msg::Obstacle& o, const sensor_msgs::msg::PointCloud2& now, const sensor_msgs::msg::PointCloud2& before) const {
        const double r = std::max(0.15, 0.02 * std::hypot(o.pose.position.x - lidar_origin_.x(), o.pose.position.y - lidar_origin_.y()));
        const auto u = pointsInBox(now, o, 0.05, 0.0);
        if (u.size() < 5) return -1.0;
        const auto old = pointsInBox(before, o, 0.05 + r, r);
        size_t n = 0, hit = 0;
        for (size_t i = 0; i < u.size(); i += std::max<size_t>(1, u.size() / 200)) {
            ++n;
            hit += std::any_of(old.begin(), old.end(), [&](const auto& p) { return (p - u[i]).squaredNorm() < r * r; });
        }
        return static_cast<double>(hit) / static_cast<double>(n);
    }

    void dropOccupied(const std_msgs::msg::Header& header, jo_msgs::msg::ObstacleArray& msg, visualization_msgs::msg::MarkerArray& markers, const std::map<int, std::string>& cls) {
        const auto t0 = std::chrono::steady_clock::now();
        sensor_msgs::msg::PointCloud2 m;
        rclcpp::MessageInfo info;
        while (sub_above_->take(m, info)) keepAboveGround(std::make_shared<sensor_msgs::msg::PointCloud2>(std::move(m)));   // arrived in the meantime (no waiting)
        const double t = stampSec(header.stamp);
        sensor_msgs::msg::PointCloud2::ConstSharedPtr now, before;
        double best = 0.06;   // [s] a scan is taken for "1 s earlier" only this close to it
        for (const auto& c : above_) {
            const double age = t - stampSec(c->header.stamp);
            if (std::abs(age) < 1e-4) now = c;
            if (std::abs(age - 1.0) <= best) { best = std::abs(age - 1.0); before = c; }
        }
        occupied_no_cloud_ += !now || !before;
        std::vector<jo_msgs::msg::Obstacle> kept;
        for (auto& o : msg.obstacles) {
            const bool ask = now && before && o.status == jo_msgs::msg::Obstacle::STATUS_DYNAMIC &&
                             std::hypot(o.twist.linear.x, o.twist.linear.y) > std::max(o.size.x, o.size.y);
            if (!ask || occupiedBefore(o, *now, *before) < occupied_share_) { kept.push_back(std::move(o)); continue; }
            ++occupied_dropped_;
            const int id = static_cast<int>(o.track_id);
            const auto c = cls.find(id);
            const bool classified = c != cls.end() && !c->second.empty();
            for (auto& k : markers.markers) {
                if (k.id != id || k.ns.rfind("tracks", 0) != 0) continue;
                if (!classified) { k.action = visualization_msgs::msg::Marker::DELETE; k.points.clear(); }
                else if (k.ns != "tracks_vel") { k.color.r = 0.15f; k.color.g = 0.85f; k.color.b = 0.15f; }   // green, as appendTrackMarkers
            }
            if (!classified) continue;
            o.status = jo_msgs::msg::Obstacle::STATUS_POTENTIALLY_DYNAMIC;
            kept.push_back(std::move(o));
        }
        msg.obstacles = std::move(kept);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        occupied_ms_ += ms; occupied_ms_max_ = std::max(occupied_ms_max_, ms);
        if (++occupied_ticks_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "occupied before: %ld labels dropped in %ld ticks, %ld ticks without the two scans; mean %.3f max %.3f ms",
                        occupied_dropped_, occupied_ticks_, occupied_no_cloud_, occupied_ms_ / occupied_ticks_, occupied_ms_max_);
    }

    // track_vehicle_min_length: longest side of the published box so far, per published id, forgotten 10 s after its last scan
    void dropShortVehicles(double t, jo_msgs::msg::ObstacleArray& msg, visualization_msgs::msg::MarkerArray& markers, const std::map<int, std::string>& cls) {
        for (auto it = longest_.begin(); it != longest_.end();) it = t - it->second.second > 10.0 ? longest_.erase(it) : std::next(it);
        const auto drop = [&](const jo_msgs::msg::Obstacle& o) {
            const int id = static_cast<int>(o.track_id);
            auto& [len, last] = longest_[id];
            len = std::max({len, o.size.x, o.size.y});
            last = t;
            const auto c = cls.find(id);
            if (o.status == jo_msgs::msg::Obstacle::STATUS_DYNAMIC || len >= vehicle_min_length_ || c == cls.end() || !vehicle_boxes_.classes.count(c->second)) return false;
            for (auto& m : markers.markers)
                if (m.id == id && m.ns.rfind("tracks", 0) == 0) { m.action = visualization_msgs::msg::Marker::DELETE; m.points.clear(); }
            if (++vehicle_short_ % 50 == 1) RCLCPP_INFO(get_logger(), "vehicle min length: %ld boxes not published, last #%d '%s' never longer than %.2f m", vehicle_short_, id, c->second.c_str(), len);
            return true;
        };
        std::vector<jo_msgs::msg::Obstacle> kept;
        for (auto& o : msg.obstacles) if (!drop(o)) kept.push_back(std::move(o));
        msg.obstacles = std::move(kept);
    }

    // track_vehicle_box: boxes, ids and joined pieces of the published vehicles (sins/vehicle_box.hpp); z and height unchanged
    void completeVehicleBoxes(const std_msgs::msg::Header& header, jo_msgs::msg::ObstacleArray& msg, visualization_msgs::msg::MarkerArray& markers,
                              std::map<int, std::string>& cls) {
        std::vector<sins::VehicleBoxCompleter::Obstacle> v;
        for (const auto& o : msg.obstacles) {
            const auto& q = o.pose.orientation;
            sins::VehicleBoxCompleter::Obstacle a;
            a.id = static_cast<int>(o.track_id);
            a.box = {o.pose.position.x, o.pose.position.y, o.size.x, o.size.y, std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))};
            a.vx = o.twist.linear.x; a.vy = o.twist.linear.y; a.age = o.track_age;
            a.dynamic = o.status == jo_msgs::msg::Obstacle::STATUS_DYNAMIC;
            a.cls = tracks_.at(a.id).best_class;
            a.z = o.pose.position.z; a.h = o.size.z;
            v.push_back(std::move(a));
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (vehicle_box_fit_ && std::any_of(v.begin(), v.end(), [&](const auto& a) { return vehicle_boxes_.classes.count(a.cls) > 0; })) {
            // the points of this very scan only (dbscan_detector_node publishes them just before the boxes)
            // the executor may have picked the boxes first: take a cloud that arrived in the meantime (no waiting)
            sensor_msgs::msg::PointCloud2 m;
            rclcpp::MessageInfo info;
            while (sub_thin_->take(m, info)) latest_thin_ = std::make_shared<sensor_msgs::msg::PointCloud2>(std::move(m));
            if (latest_thin_ && std::abs(rclcpp::Time(header.stamp).seconds() - stampSec(latest_thin_->header.stamp)) < 1e-4) {
                std::vector<std::array<float, 3>> pts;
                pts.reserve(latest_thin_->width * latest_thin_->height);
                sensor_msgs::PointCloud2ConstIterator<float> ix(*latest_thin_, "x"), iy(*latest_thin_, "y"), iz(*latest_thin_, "z");
                for (; ix != ix.end(); ++ix, ++iy, ++iz) pts.push_back({*ix, *iy, *iz});
                for (auto& a : v) { vehicle_boxes_.refit(pts, lidar_origin_.x(), lidar_origin_.y(), vehicle_box_reach_, a); vehicle_refitted_ += a.refitted; }
            } else ++vehicle_no_points_;
        }
        vehicle_boxes_.process(rclcpp::Time(header.stamp).seconds(), lidar_origin_.x(), lidar_origin_.y(), v);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        vehicle_ms_ += ms; vehicle_ms_max_ = std::max(vehicle_ms_max_, ms);
        std::vector<jo_msgs::msg::Obstacle> kept;
        for (size_t i = 0; i < v.size(); ++i) {
            const auto& a = v[i];
            auto o = msg.obstacles[i];
            const auto marker = std::find_if(markers.markers.begin(), markers.markers.end(), [&](const auto& m) { return m.ns == "tracks" && m.id == a.id; });
            if (!a.keep) {
                ++vehicle_joined_;
                if (marker != markers.markers.end()) { marker->action = visualization_msgs::msg::Marker::DELETE; marker->points.clear(); }
                continue;
            }
            o.track_id = static_cast<uint32_t>(a.out_id);
            if (a.changed) {
                ++vehicle_completed_;
                o.pose.position.x = a.box.x; o.pose.position.y = a.box.y;
                o.pose.orientation.x = o.pose.orientation.y = 0.0;
                o.pose.orientation.z = std::sin(a.box.yaw / 2); o.pose.orientation.w = std::cos(a.box.yaw / 2);
                o.size.x = a.box.l; o.size.y = a.box.w;
                if (marker != markers.markers.end()) {
                    static const int edges[12][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}, {4, 5}, {5, 7}, {7, 6}, {6, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
                    marker->points.clear();
                    const double c = std::cos(a.box.yaw), s = std::sin(a.box.yaw);
                    for (const auto& e : edges)
                        for (int k : {e[0], e[1]}) {
                            const double lx = ((k & 1) ? 0.5 : -0.5) * a.box.l, ly = ((k & 2) ? 0.5 : -0.5) * a.box.w;
                            geometry_msgs::msg::Point p;
                            p.x = a.box.x + c * lx - s * ly; p.y = a.box.y + s * lx + c * ly;
                            p.z = o.pose.position.z + ((k & 4) ? 0.5 : -0.5) * o.size.z;
                            marker->points.push_back(p);
                        }
                }
            }
            kept.push_back(std::move(o));
        }
        msg.obstacles = std::move(kept);
        cls.clear();
        for (const auto& a : v) if (a.keep) cls[a.out_id] = a.cls;
        if (++vehicle_ticks_ % 100 == 0)
            RCLCPP_INFO(get_logger(), "vehicle box: %ld completed, %ld joined in %ld ticks; %ld refitted, %ld scans without points; mean %.3f max %.3f ms",
                        vehicle_completed_, vehicle_joined_, vehicle_ticks_, vehicle_refitted_, vehicle_no_points_, vehicle_ms_ / vehicle_ticks_, vehicle_ms_max_);
    }

    void appendTrackMarkers(visualization_msgs::msg::MarkerArray& out, int id, const Track& tr,
                            const Eigen::Vector3d& c, const vision_msgs::msg::BoundingBox3D::_size_type& bsize, bool dynamic,
                            bool potentially_dynamic, double speed, const Eigen::Vector3d& vel,
                            const std_msgs::msg::Header& header) const {
        // Box/label color encodes the three-way dynamic/potentially_dynamic/static status (v1 parity — see
        // framework_architecture.md's own "Marker color convention"): dynamic -> blue, potentially_dynamic
        // (YOLO-recognized dynamic-class object currently stationary) -> green, static -> neutral grey.
        float r, g, b_col;
        if (dynamic)                   { r = 0.1f; g = 0.3f; b_col = 1.0f; }   // blue
        else if (potentially_dynamic)  { r = 0.15f; g = 0.85f; b_col = 0.15f; } // green
        else                            { r = 0.8f; g = 0.8f; b_col = 0.8f; }   // neutral grey
        const Eigen::Quaterniond q(tr.orientation.w, tr.orientation.x, tr.orientation.y, tr.orientation.z);
        const Eigen::Matrix3d R = q.normalized().toRotationMatrix();

        static const int edges[12][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}, {4, 5}, {5, 7},
                                         {7, 6}, {6, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        visualization_msgs::msg::Marker box;
        box.header = header;
        box.header.frame_id = global_frame_;
        box.ns = "tracks";
        box.id = id;
        box.type = visualization_msgs::msg::Marker::LINE_LIST;
        box.action = visualization_msgs::msg::Marker::ADD;
        box.pose.orientation.w = 1.0;
        box.scale.x = 0.05;
        box.color.r = r; box.color.g = g; box.color.b = b_col; box.color.a = 1.f;
        box.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
        for (const auto& e : edges)
            for (int v : {e[0], e[1]}) {
                const Eigen::Vector3d local(((v & 1) ? 0.5 : -0.5) * bsize.x, ((v & 2) ? 0.5 : -0.5) * bsize.y,
                                            ((v & 4) ? 0.5 : -0.5) * bsize.z);
                const Eigen::Vector3d p = c + R * local;
                geometry_msgs::msg::Point pt;
                pt.x = p.x(); pt.y = p.y(); pt.z = p.z();
                box.points.push_back(pt);
            }
        out.markers.push_back(box);

        if (dynamic) {
            visualization_msgs::msg::Marker arrow;
            arrow.header = header;
            arrow.header.frame_id = global_frame_;
            arrow.ns = "tracks_vel";
            arrow.id = id;
            arrow.type = visualization_msgs::msg::Marker::ARROW;
            arrow.action = visualization_msgs::msg::Marker::ADD;
            arrow.scale.x = 0.05; arrow.scale.y = 0.1; arrow.scale.z = 0.0;
            arrow.color.r = 1.f; arrow.color.g = 0.f; arrow.color.b = 0.f; arrow.color.a = 0.9f;
            arrow.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
            geometry_msgs::msg::Point p0, p1;
            p0.x = c.x(); p0.y = c.y(); p0.z = c.z() + bsize.z * 0.5 + 0.1;
            p1.x = c.x() + vel.x(); p1.y = c.y() + vel.y(); p1.z = p0.z + vel.z();
            arrow.points.push_back(p0);
            arrow.points.push_back(p1);
            out.markers.push_back(arrow);
        }

        visualization_msgs::msg::Marker label;
        label.header = header;
        label.header.frame_id = global_frame_;
        label.ns = "tracks_label";
        label.id = id;
        label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        label.action = visualization_msgs::msg::Marker::ADD;
        label.pose.position.x = c.x(); label.pose.position.y = c.y(); label.pose.position.z = c.z() + bsize.z * 0.5 + 0.25;
        label.scale.z = 0.25;
        label.color.r = r; label.color.g = g; label.color.b = b_col; label.color.a = 1.f;
        label.lifetime = rclcpp::Duration::from_seconds(marker_lifetime_sec_);
        const char* tag = dynamic ? "DYN" : (potentially_dynamic ? "POT" : "STA");
        char buf[96];
        if (tr.best_class.empty()) std::snprintf(buf, sizeof(buf), "#%d [%s] %.1fm/s", id, tag, speed);
        else std::snprintf(buf, sizeof(buf), "#%d [%s] %s %.1fm/s", id, tag, tr.best_class.c_str(), speed);
        label.text = debug_pd_ ? std::string(buf) + "\n" + whyStatus(tr, dynamic ? "dynamic" : potentially_dynamic ? "potentially_dynamic" : "static") : std::string(buf);
        out.markers.push_back(label);
    }

    std::string global_frame_;
    bool publish_at_stamp_{false};
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr sub_point_time_;
    sins::StampHistory<sins::ScanTimeTable> point_time_hist_;
    long carried_{0}, carry_no_table_{0}, carry_ticks_{0};
    double carried_ms_{0.0}, carried_m_{0.0};
    bool vehicle_box_{false}, vehicle_box_fit_{false}, vehicle_box_reach_{false};
    long vehicle_refitted_{0}, vehicle_no_points_{0};
    double vehicle_ms_{0}, vehicle_ms_max_{0};
    sins::VehicleBoxCompleter vehicle_boxes_;
    double vehicle_min_length_{0.0}, bike_max_height_{0.0};
    long bike_tall_{0};
    double occupied_share_{0.0}, occupied_ms_{0.0}, occupied_ms_max_{0.0};
    long occupied_dropped_{0}, occupied_ticks_{0}, occupied_no_cloud_{0};
    std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> above_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_above_;
    bool free_scans_ = false;   // track_free_before_scans
    double free_share_{0.0}, free_ms_{0.0}, free_ms_max_{0.0};
    long free_asked_{0}, free_unknown_{0}, free_lifted_{0}, free_lifted_size_{0};
    std::deque<RangeScan> ranges_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_range_;
    long vehicle_short_{0};
    std::map<int, std::pair<double, double>> longest_;   // published id -> longest side so far [m], last scan [s]
    long vehicle_completed_{0}, vehicle_joined_{0}, vehicle_ticks_{0};
    bool debug_lifecycle_{false};
    std::string assignment_method_{"hungarian"};
    bool assignment_components_ = false;
    double veldir_gate_min_innovation_{0.30};
    double max_match_dist_{2.0}, max_match_speed_{8.0}, max_size_diff_{0.8}, min_size_diff_floor_{0.15};
    double w_pos_{1.0}, w_size_{0.35}, w_iou_{0.15}, w_prev_pos_{0.25}, w_prev_iou_{0.10}, min_match_score_{-2.5};
    int min_hits_{4}, max_missed_{5}, min_hits_semantic_{-1};
    int max_missed_classified_{15};
    double dynamic_speed_thresh_{0.35};
    double stationary_speed_thresh_{0.10};
    int dynamic_confirm_ticks_{3};
    int dynamic_confirm_ticks_unclassified_{8};
    int dynamic_confirm_ticks_unclassified_out_fov_{5};
    int person_size_confirm_ticks_{-1};
    double height_same_place_r_{-1.0};
    double static_anchor_r_{-1.0};
    double static_anchor_claim_r_{1.0};
    bool ablate_occlusion_explained_{false}, ablate_persistence_{false};
    double extent_assoc_margin_{-1.0};
    size_t extent_matches_ = 0;
    size_t static_anchor_rejects_ = 0;
    size_t posture_waived_ = 0;   // height rejects waived as a posture change (logged with the association stats)
    int motion_pd_min_dynamic_ticks_{20};
    bool motion_pd_through_class_{false};   // track_motion_pd_through_class
    int first_class_static_confirm_ticks_{5};
    double decay_fov_border_frac_{0.10};
    int max_non_yolo_fov_border_frames_{15};
    double class_handover_dist_{0.5}, class_handover_window_{3.0};
    double w_height_{0.5}, max_top_diff_{1.0}, height_ema_alpha_{0.3};
    int height_min_samples_{5};
    bool person_box_completion_{true};
    std::string floor_frame_{"base_footprint"};
    double person_min_height_{1.7}, person_ray_offset_{0.07};
    double floor_z_{0.0};
    bool yolo2d_image_offset_ = false;    // yolo2d_image_offset
    bool pose_at_stamp_ = false;          // track_pose_at_scan_stamp
    long pose_asked_ = 0, pose_missing_ = 0;
    bool floor_ok_{false};
    int first_class_confirm_ticks_{2};
    bool first_class_weak_keeps_streak_{false};
    int first_class_established_hits_{10};
    int first_class_established_confirm_ticks_{2};
    double first_class_min_jump_{0.08};
    double class_match_bonus_{0.25};
    double class_continuity_weight_{0.5};
    double camera_fragment_dist_{0.6};
    bool class_ownership_{true};
    bool followed_ownership_{false};
    bool debug_pd_{false};                       // track_debug_pd
    std::map<std::string, size_t> why_count_;
    size_t followed_refused_{0};
    double match_veldir_weight_{0.12};
    double max_veldir_error_unconfirmed_{1.20}, max_veldir_error_confirmed_{2.50}, max_veldir_error_relaxed_{3.00};
    double outside_fov_max_match_dist_{3.5}, outside_fov_max_match_speed_{4.0}, outside_fov_max_size_diff_{1.2};
    double outside_fov_confirmed_bonus_{0.75}, outside_fov_tentative_bonus_{0.35};
    double min_natural_motion_dist_{0.08}, max_natural_motion_dist_{1.50};
    double max_natural_innovation_{0.60}, max_natural_innovation_outside_fov_{1.00};
    double large_object_footprint_{-1.0}, large_object_max_match_speed_{20.0}, large_object_max_veldir_error_{15.0};
    double large_object_max_natural_innovation_{2.0};
    double confirmed_track_bonus_{0.20};
    double duplicate_track_dist_thresh_{0.5}, duplicate_track_iou_thresh_{0.3}, duplicate_track_size_thresh_{0.5};
    double min_confirm_obs_speed_{-1.0};
    int dynamic_sticky_frames_{20}, dynamic_sticky_window_{30};
    int dynamic_kf_confidence_window_{5};
    double dynamic_kf_std_ratio_{0.50};
    bool dynamic_constrain_size_{true};
    bool log_motion_block_{false};
    std::FILE* dbg_csv_{nullptr};
    void dbgCsv(const std_msgs::msg::Header& h, int id, const Track& tr, bool matched, int confirm_ticks, int sticky,
                bool size_ok, const char* status) const {
        if (!dbg_csv_) return;
        const Eigen::Vector3d p = tr.kf.pos();
        std::fprintf(dbg_csv_, "%.3f,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d,%.2f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%.2f,%.2f,%.2f,"
                               "%.2f,%d,%d,%d,%d,%.3f,%.2f,%.2f,%d,%.2f,%d,%d,%d,%s,%s,%d,%s,%.1f,%d,%d,%d,%s,%s\n",
            h.stamp.sec + h.stamp.nanosec * 1e-9, id, p.x(), p.y(), tr.last_obs.x, tr.last_obs.y, tr.confirmed ? 1 : 0,
            matched ? 1 : 0, tr.hits, tr.missed_in_a_row, planarSpeed(tr.kf.vel()), tr.dynamic_ticks, confirm_ticks,
            tr.dbg_speed_ok, tr.dbg_kf_conf, tr.dbg_vote, tr.dbg_disocc, size_ok ? 1 : 0, sticky,
            insideAnyCameraFov(p) ? 1 : 0, tr.best_class.empty() ? "-" : tr.best_class.c_str(), status,
            tr.size.x, tr.size.y, tr.size.z,
            tr.dbg_vote_ratio, tr.dbg_left_ok ? 1 : 0, tr.dbg_cons_ok ? 1 : 0, tr.large_travel ? 1 : 0,
            tr.dbg_motion_ev ? 1 : 0, tr.dbg_pm_dist, tr.dbg_pm_dt, tr.dbg_pm_frac, tr.dbg_pm_n, tr.dbg_free, tr.free_ticks, tr.pm_long_moved ? 1 : 0, tr.natural,
            tr.cls_from, matched ? tr.cls_ev : "-", tr.class_seen, tr.cls_lost,
            tr.cls_lost_stamp < 0.0 ? -1.0 : h.stamp.sec + h.stamp.nanosec * 1e-9 - tr.cls_lost_stamp,
            tr.pending_class.empty() ? 0 : tr.pending_class_ticks, tr.motion_dynamic_ticks, tr.motion_pd ? 1 : 0, tr.motion_pd_lost, whyStatus(tr, status));
    }
    // What the label of this scan rests on, one word. D: dynamic. PD: class_<where it came from> or motion. Not PD: the evidence that is missing.
    const char* whyStatus(const Track& tr, const char* status) const {
        const std::string st = status;
        if (st == "dynamic") return tr.best_class.empty() ? "D_motion_only" : "D_with_class";
        if (st == "potentially_dynamic" || (st == "coasting_pub" && potentiallyDynamic(tr))) {
            if (!isDynamicClass(tr.best_class) || tr.doubt_height > 0.0) return "PD_motion";
            const std::string f = tr.cls_from;
            return f == "leaf" ? "PD_class_leaf" : f == "projection" ? "PD_class_projection" : f == "anchor" ? "PD_class_anchor" : f == "handover" ? "PD_class_handover" : "PD_class_passed";
        }
        if (st != "static" && st != "suppressed") return status;
        if (!tr.best_class.empty()) return isDynamicClass(tr.best_class) ? "S_class_doubted" : "S_class_not_movable";
        if (tr.cls_lost_stamp >= 0.0) return tr.cls_lost;                       // had a class and lost it: why
        if (std::string(tr.motion_pd_lost) != "-") return "S_motion_pd_revoked";
        if (!tr.pending_class.empty()) return "S_class_pending";
        return tr.motion_dynamic_ticks > 0 ? "S_never_class_short_motion" : "S_never_class_never_moved";
    }
    Eigen::Vector3d dynamic_target_size_{0.5, 0.5, 1.7}, dynamic_size_tolerance_{0.8, 0.8, 1.0};
    std::string fused_clusters_topic_;
    double point_vote_thresh_{0.7};
    int point_vote_max_points_{500};
    double point_vote_max_age_{0.5};
    mutable long clusters_stamp_match_{0}, clusters_stamp_mismatch_{0};
    double point_shift_min_frac_{-1.0};
    double point_shift_long_sec_{0.0};   // track_point_shift_long_sec
    double natural_window_{2.0};
    bool point_shift_long_natural_{false}, dynamic_natural_{false};
    bool point_shift_lifts_cons_{false}, point_shift_lifts_disocc_{false}, decay_fresh_only_{false}, point_shift_veto_{false};
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_clusters_, sub_thin_;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr latest_thin_;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr latest_clusters_;
    bool points_by_box_{false};                                                        // track_points_by_box
    double points_wait_sec_{0.005}, by_box_wait_max_ms_{0.0};
    long by_box_found_{0}, by_box_missing_{0};
    size_t by_box_max_bytes_{0};
    std::map<int64_t, sensor_msgs::msg::PointCloud2::ConstSharedPtr> by_box_;           // stamp -> cloud, not yet used
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_by_box_;
    std::string lidar_frame_;
    int disocclusion_pos_hist_window_{10};
    bool disocc_natural_lift_{false};
    double disocclusion_min_cos_angle_{0.97}, disocclusion_min_range_margin_{0.3};
    double disocclusion_lateral_margin_{-1.0};
    bool disocclusion_require_unseen_{false};
    double disocclusion_seen_max_innov_{-1.0};
    int publish_coasting_ticks_{0};
    bool publish_coasting_established_{false};
    int publish_coasting_pd_ticks_{0};
    bool shape_assoc_{false};
    double shape_assoc_margin_{0.3}, shape_assoc_max_length_{12.0}, shape_settle_window_{1.0}, shape_settle_growth_{0.3};
    size_t shape_in_matches_ = 0, shape_hull_resets_ = 0, pd_coast_pubs_ = 0;

    // footprint corners (x, y) of a detection box, yaw from its orientation
    static std::array<Eigen::Vector2d, 4> footprintCorners(const vision_msgs::msg::BoundingBox3D& b) {
        const auto& q = b.center.orientation;
        const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        const double c = std::cos(yaw), s = std::sin(yaw), hx = 0.5 * b.size.x, hy = 0.5 * b.size.y;
        std::array<Eigen::Vector2d, 4> out;
        const double sx[4] = {1, 1, -1, -1}, sy[4] = {1, -1, -1, 1};
        for (int k = 0; k < 4; ++k)
            out[static_cast<size_t>(k)] = Eigen::Vector2d(b.center.position.x + c * sx[k] * hx - s * sy[k] * hy,
                                                          b.center.position.y + s * sx[k] * hx + c * sy[k] * hy);
        return out;
    }
    // convex hull (Andrew's monotone chain), counter-clockwise
    static std::vector<Eigen::Vector2d> convexHull(std::vector<Eigen::Vector2d> p) {
        if (p.size() < 3) return p;
        std::sort(p.begin(), p.end(), [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) { return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y()); });
        auto cross = [](const Eigen::Vector2d& o, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
            return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x()); };
        std::vector<Eigen::Vector2d> h(2 * p.size());
        size_t k = 0;
        for (size_t i = 0; i < p.size(); ++i) { while (k >= 2 && cross(h[k - 2], h[k - 1], p[i]) <= 0) --k; h[k++] = p[i]; }
        for (size_t i = p.size() - 1, t = k + 1; i > 0; --i) { while (k >= t && cross(h[k - 2], h[k - 1], p[i - 1]) <= 0) --k; h[k++] = p[i - 1]; }
        h.resize(k - 1);
        return h;
    }
    // distance from q to a convex polygon (0 inside)
    static double hullDistance(const std::vector<Eigen::Vector2d>& h, const Eigen::Vector2d& q) {
        if (h.size() < 3) return std::numeric_limits<double>::max();
        bool inside = true;
        double best = std::numeric_limits<double>::max();
        for (size_t i = 0; i < h.size(); ++i) {
            const Eigen::Vector2d& a = h[i];
            const Eigen::Vector2d& b = h[(i + 1) % h.size()];
            const Eigen::Vector2d e = b - a, w = q - a;
            if (e.x() * w.y() - e.y() * w.x() < 0) inside = false;
            const double t = std::clamp(w.dot(e) / std::max(e.squaredNorm(), 1e-12), 0.0, 1.0);
            best = std::min(best, (w - t * e).norm());
        }
        return inside ? 0.0 : best;
    }
    static double hullDiameter(const std::vector<Eigen::Vector2d>& h) {
        double d = 0.0;
        for (size_t i = 0; i < h.size(); ++i) for (size_t j = i + 1; j < h.size(); ++j) d = std::max(d, (h[i] - h[j]).norm());
        return d;
    }
    // track_shape_assoc: grow the still track's occupied shape with this detection, or reset it
    void updateShape(Track& tr, const vision_msgs::msg::BoundingBox3D& b, double stamp) {
        if (!shape_assoc_) return;
        const bool still = !tr.pub_dynamic;   // the debounced motion decision: the KF speed of a still object seen in pieces is not ~0 (19/11: >= 0.25 m/s on 60-70% of the ticks near parked vehicles)
        const auto cs = footprintCorners(b);
        if (!still) { tr.shape_hull.clear(); tr.shape_diam_hist.clear(); return; }
        std::vector<Eigen::Vector2d> pts = tr.shape_hull;
        pts.insert(pts.end(), cs.begin(), cs.end());
        auto h = convexHull(pts);
        if (hullDiameter(h) > shape_assoc_max_length_) {
            h = convexHull(std::vector<Eigen::Vector2d>(cs.begin(), cs.end())); tr.shape_diam_hist.clear(); ++shape_hull_resets_; }
        tr.shape_hull = std::move(h);
        tr.shape_diam_hist.push_back({stamp, hullDiameter(tr.shape_hull)});
        while (tr.shape_diam_hist.size() > 2 && stamp - tr.shape_diam_hist[1].first >= shape_settle_window_) tr.shape_diam_hist.pop_front();
    }
    // the occupied ground has stopped growing: over the last shape_settle_window seconds the hull grew less than
    // shape_settle_growth. A walking person's hull grows every tick (never settled); a parked car seen part by part grows
    // while new parts appear, then settles at its own size.
    bool shapeSettled(const Track& tr) const {
        if (tr.shape_diam_hist.size() < 2) return false;
        const auto& a = tr.shape_diam_hist.front();
        const auto& b = tr.shape_diam_hist.back();
        return b.first - a.first >= shape_settle_window_ && b.second - a.second < shape_settle_growth_;
    }
    bool inShape(const Track& tr, const vision_msgs::msg::BoundingBox3D& b) const {
        if (!shape_assoc_ || tr.shape_hull.size() < 3 || tr.pub_dynamic || !shapeSettled(tr)) return false;
        if (hullDistance(tr.shape_hull, Eigen::Vector2d(b.center.position.x, b.center.position.y)) > shape_assoc_margin_) return false;
        int n = 0;
        for (const auto& c : footprintCorners(b)) if (hullDistance(tr.shape_hull, c) <= shape_assoc_margin_) ++n;
        return n >= 3;
    }
    double size_travel_window_{-1.0}, size_travel_min_dist_{2.0};
    double travel_proof_window_{-1.0}, travel_proof_body_lengths_{1.0}, travel_proof_min_dist_{1.0}, travel_proof_straightness_{0.8}, travel_proof_step_ratio_{0.33}, travel_proof_regular_frac_{0.7};
    bool travel_proof_occlusion_veto_{false}, travel_proof_point_veto_{false};
    double travel_proof_min_coverage_{0.8};
    double travel_proof_inherit_min_dist_{-1.0}, travel_proof_inherit_age_{1.0};
    bool travel_proof_inherit_velocity_{false};
    int motion_group_ticks_{-1};
    bool motion_group_person_veto_{true};
    double motion_group_gap_{0.5}, motion_group_vel_tol_{0.4}, motion_group_rigid_tol_{0.3};
    struct PairState { int ticks; double d_ref; };
    std::map<std::pair<int, int>, PairState> group_pairs_;
    int group_count_{0}, group_members_{0};
    double group_ms_{0.0};
    std::deque<ProofGrave> proof_graves_;
    int proof_inherits_{0};
    std::array<int, 8> proof_diag_{};
    int travel_proof_min_obs_{5};
    std::array<double, 3> size_travel_straight_{0.7, 0.05, 0.95};
    double size_travel_body_lengths_{-1.0};
    bool two_point_init_{false};
    double motion_min_net_fp_{-1.0}, motion_min_net_floor_{0.3};
    double jitter_fp_scale_{-1.0};
    double jitter_extent_memory_{-1.0};
    // footprint long side used by the jitter allowance: the latest, or the largest within track_jitter_extent_memory
    double trackExtent(const Track& tr) const {
        double e = std::max(tr.size.x, tr.size.y);
        if (jitter_extent_memory_ > 0.0)
            for (const auto& h : tr.extent_hist)
                if (last_stamp_ - h.first <= jitter_extent_memory_) e = std::max(e, h.second);
        return e;
    }
    void noteExtent(Track& tr, double stamp) const {
        if (jitter_extent_memory_ <= 0.0) return;
        tr.extent_hist.emplace_back(stamp, std::max(tr.size.x, tr.size.y));
        while (!tr.extent_hist.empty() && (stamp - tr.extent_hist.front().first > jitter_extent_memory_ ||
                                           tr.extent_hist.front().first > stamp + 1.0))
            tr.extent_hist.pop_front();
    }
    double fragment_merge_margin_{-1.0};
    bool absorb_pieces_{false};
    double absorb_lateral_margin_{0.3};
    size_t absorbed_total_ = 0;
    bool veh_mem_{false};
    std::set<std::string> veh_mem_classes_;
    std::map<std::string, double> veh_mem_cap_;
    int veh_mem_views_{20}, veh_mem_dup_ticks_{3};
    double veh_mem_quantile_{0.8}, veh_mem_max_len_{14.0}, veh_mem_margin_{0.3};
    size_t veh_mem_merged_ = 0, veh_mem_retired_ = 0, veh_mem_claimed_ = 0;
    // track_vehicle_memory: record a mask-backed vehicle view of the matched detection
    void noteVehicle(Track& tr, const vision_msgs::msg::Detection3D& d, double stamp) const {
        const std::string cls = detectionClass(d);
        if (!veh_mem_ || !veh_mem_classes_.count(cls)) return;
        const auto& b = d.bbox;
        const auto ci = veh_mem_cap_.find(cls);
        const double cap = ci != veh_mem_cap_.end() ? ci->second : veh_mem_max_len_;
        if (std::max(b.size.x, b.size.y) > cap) return;   // over-merged view
        const bool xl = b.size.x >= b.size.y;
        const double yaw = yawOf(b.center.orientation) + (xl ? 0.0 : M_PI_2);
        tr.veh_hist.push_back({stamp, std::max(b.size.x, b.size.y), std::min(b.size.x, b.size.y), yaw, cap});
        while (static_cast<int>(tr.veh_hist.size()) > std::max(veh_mem_views_, 1)) tr.veh_hist.pop_front();
    }
    // remembered footprint: half long side, half short side, unit long axis; false when fewer than 2 views
    bool vehicleFootprint(const Track& tr, double& hl, double& hw, double& ux, double& uy) const {
        if (!veh_mem_ || tr.veh_hist.size() < 2) return false;
        std::vector<double> L, W;
        size_t best = 0;
        for (size_t i = 0; i < tr.veh_hist.size(); ++i) {
            L.push_back(tr.veh_hist[i][1]); W.push_back(tr.veh_hist[i][2]);
            if (tr.veh_hist[i][1] > tr.veh_hist[best][1]) best = i;
        }
        auto q = [this](std::vector<double>& x) {
            const size_t k = std::min(x.size() - 1, static_cast<size_t>(std::floor(veh_mem_quantile_ * (x.size() - 1) + 0.5)));
            std::nth_element(x.begin(), x.begin() + k, x.end()); return x[k]; };
        hl = 0.5 * std::min({q(L), veh_mem_max_len_, tr.veh_hist.back()[4]});
        hw = 0.5 * std::min(q(W), 2.0 * hl);
        const Eigen::Vector3d v = tr.kf.vel();
        if (planarSpeed(v) >= dynamic_speed_thresh_) { const double n = std::hypot(v.x(), v.y()); ux = v.x() / n; uy = v.y() / n; }
        else { ux = std::cos(tr.veh_hist[best][3]); uy = std::sin(tr.veh_hist[best][3]); }
        return true;
    }
    static bool insideFootprint(double px, double py, double cx, double cy, double hl, double hw, double ux, double uy, double m) {
        const double dx = px - cx, dy = py - cy;
        return std::abs(dx * ux + dy * uy) <= hl + m && std::abs(-dx * uy + dy * ux) <= hw + m;
    }
    double reacquire_radius_ = -1.0, reacquire_speed_ = 1.5, reacquire_max_radius_ = 2.5;
    int64_t tick_report_every_ = 50;
    size_t reacquired_total_ = 0;
    double motion_cons_window_{-1.0}, motion_cons_ratio_{0.5};
    double inherit_motion_dist_{-1.0}, inherit_motion_age_{1.0};
    bool inherit_size_check_{false};
    double inherit_probation_{-1.0}, inherit_probation_ratio_{0.5};
    size_t inherit_count_{0}, inherit_revoked_{0};
    std::deque<Grave> graves_;
    double exit_class_heir_dist_{-1.0}, exit_class_heir_age_{2.0};
    std::deque<ClassGrave> class_graves_;
    int exit_class_heirs_{0};
    bool disocclusion_person_exempt_{false};
    std::pair<double, double> disocclusion_person_speed_{0.8, 2.2}, disocclusion_person_height_{1.0, 1.9},
                              disocclusion_person_footprint_{0.3, 0.9};
    double disocclusion_travel_window_{-1.0}, disocclusion_travel_min_dist_{1.5}, disocclusion_travel_min_straightness_{0.8};
    // diagnostic (track_log_motion_block): last disocclusion hit
    mutable int dbg_occ_id_{-1};
    mutable Eigen::Vector3d dbg_occ_p_{0, 0, 0}, dbg_occ_cand_{0, 0, 0};
    bool lidar_tf_ok_{false};
    Eigen::Vector3d lidar_origin_{0.0, 0.0, 0.0};
    bool track_publish_stationary_{false};
    int track_stationary_max_ticks_{50};
    double q_pos_{0.05}, q_vel_{0.5}, q_acc_{1.0}, r_pos_{0.04}, p_init_{1.0};
    double marker_lifetime_sec_{0.0};

    std::vector<std::string> camera_names_;
    std::string camera_info_topic_template_, camera_frame_template_, yolo2d_topic_template_;
    bool camera_info_frame_fallback_{true};
    double yolo2d_max_age_{0.5}, yolo2d_min_iou_{0.2};
    double projection_person_max_height_{0.0};
    mutable size_t projection_too_tall_{0};
    bool yolo2d_time_compensation_{false};
    std::vector<double> comp_shift_;   // diagnostic: |back-prediction| of compensated candidates [m]
    int max_non_yolo_in_fov_frames_{5};
    int max_yolo_base_mismatch_frames_{5};
    double yolo_base_mismatch_thresh_{0.50};
    double yolo_base_shrink_thresh_{0.60};
    std::set<std::string> semantic_dynamic_classes_;
    std::vector<CamFov> cams_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr sub_;
    rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr pub_tracks_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_markers_;
    std::string obstacles_topic_;
    rclcpp::Publisher<jo_msgs::msg::ObstacleArray>::SharedPtr pub_obstacles_;

    std::map<int, Track> tracks_;
    std::set<int> last_published_ids_;
    int next_id_{1};
    double last_stamp_{-1.0};
    struct ClassAnchor { double x, y; std::string cls; int votes; double last; int carrier = -1; };
    std::vector<ClassAnchor> class_anchors_;
    std::map<std::string, double> class_min_height_;
    double classified_corroboration_min_size_{0.0};
    bool classified_corroboration_all_{false};
    bool lidar_fallback_{true};
    double class_anchor_ttl_{0.0}, class_anchor_radius_{0.6};
    bool point_shift_veto_unclassified_only_{false};
    bool class_anchor_carrier_{false};
    size_t anchor_carrier_left_{0}, anchor_carrier_blocked_{0};
    int class_anchor_min_votes_{2};
    double class_rec_min_share_{0.0};
    int class_carry_min_seen_{0};
    size_t class_carry_cleared_{0};
    bool coast_needs_motion_{false}, coast_no_acc_{false}, kf_cv_{false};
    size_t coast_held_{0};
    bool inherit_class_{false};
    size_t inherit_class_count_{0};
    bool return_not_stood_{false}, doubt_low_return_{false};
    static constexpr double kAbsentSec = 0.25;
    std::deque<std::pair<double, std::vector<Eigen::Vector2d>>> boxes_past_;   // centres of all boxes, last 8 s
    size_t stood_refused_{0}, low_returns_{0};
    bool stay_if_occupied_{false};
    size_t stay_refused_{0};
    int class_rec_min_looks_{10};
    size_t class_rec_refused_{0}, class_rec_cleared_{0};

    // see track_class_recognition_min_share
    static std::string objectKind(const std::string& c) {
        if (c == "bicycle" || c == "motorbike" || c == "motorcycle") return "bike";
        if (c == "car" || c == "truck" || c == "bus") return "vehicle";
        return c;
    }
    bool poorlyRecognised(const Track& tr, const std::string& cls) const {
        if (class_rec_min_share_ <= 0.0 || tr.looks < class_rec_min_looks_) return false;
        const auto h = tr.look_hits.find(objectKind(cls));
        return (h == tr.look_hits.end() ? 0 : h->second) < class_rec_min_share_ * tr.looks;
    }
    // One look = a tick with at least one NEW YOLO image that has the centre of the track's box inside and the box at least 12 px
    // wide; hit = a 2D box of that kind with IoU >= 0.3 with the projected box, cut at the image border. The box is
    // seen from the camera pose of the image and moved back to its instant with the track's velocity.
    void countLook(Track& tr, double now) {
        if (tr.size.x <= 1e-3 || tr.size.y <= 1e-3 || tr.size.z <= 1e-3) return;
        const Eigen::Matrix3d R = Eigen::Quaterniond(tr.orientation.w, tr.orientation.x, tr.orientation.y, tr.orientation.z)
                                      .normalized().toRotationMatrix();
        bool looked = false;
        std::set<std::string> got;
        for (const auto& cam : cams_) {
            if (!cam.has_info || !cam.tf_ok || !cam.latest_2d || !cam.fresh_2d) continue;
            const double age = now - stampSec(cam.latest_2d->header.stamp);
            if (std::abs(age) > yolo2d_max_age_) continue;
            Eigen::Vector3d c(tr.last_obs.x, tr.last_obs.y, tr.last_obs.z);
            if (yolo2d_time_compensation_ && planarSpeed(tr.kf.vel()) >= dynamic_speed_thresh_) {   // below it the velocity is noise
                c.x() -= tr.kf.vel().x() * age;
                c.y() -= tr.kf.vel().y() * age;
            }
            const Eigen::Isometry3d& T = yolo2d_time_compensation_ ? cam.T_cam_global_2d : cam.T_cam_global;
            double x0 = 1e18, x1 = -1e18, y0 = 1e18, y1 = -1e18, uc = -1.0, vc = -1.0;
            bool behind = false;
            for (int k = 0; k < 9 && !behind; ++k) {   // 8 corners, then the centre
                const Eigen::Vector3d h = k == 8 ? Eigen::Vector3d(0, 0, 0)
                    : Eigen::Vector3d((k & 1 ? .5 : -.5) * tr.size.x, (k & 2 ? .5 : -.5) * tr.size.y, (k & 4 ? .5 : -.5) * tr.size.z);
                const Eigen::Vector3d p = T * (c + R * h);
                if (p.z() < 0.3) { behind = true; break; }
                const double u = cam.fx * p.x() / p.z() + cam.cx, v = cam.fy * p.y() / p.z() + cam.cy;
                if (k == 8) { uc = u; vc = v; }
                else { x0 = std::min(x0, u); x1 = std::max(x1, u); y0 = std::min(y0, v); y1 = std::max(y1, v); }
            }
            if (behind || uc < 0.0 || uc >= cam.width || vc < 0.0 || vc >= cam.height) continue;
            x0 = std::max(x0, 0.0); y0 = std::max(y0, 0.0);
            x1 = std::min(x1, static_cast<double>(cam.width)); y1 = std::min(y1, static_cast<double>(cam.height));
            if (x1 - x0 < 12.0) continue;
            looked = true;
            for (const auto& d : cam.latest_2d->detections) {
                if (d.results.empty()) continue;
                const double bx0 = d.bbox.center.position.x - d.bbox.size_x * 0.5, bx1 = bx0 + d.bbox.size_x;
                const double by0 = d.bbox.center.position.y - d.bbox.size_y * 0.5, by1 = by0 + d.bbox.size_y;
                const double in = std::max(0.0, std::min(x1, bx1) - std::max(x0, bx0)) * std::max(0.0, std::min(y1, by1) - std::max(y0, by0));
                const double un = (x1 - x0) * (y1 - y0) + d.bbox.size_x * d.bbox.size_y - in;
                if (un > 1e-6 && in / un >= 0.3) got.insert(objectKind(d.results[0].hypothesis.class_id));
            }
        }
        if (!looked) return;
        ++tr.looks;
        for (const auto& k : got) ++tr.look_hits[k];
    }

    // See track_class_anchor_ttl. Returns the class an active anchor at this spot supports ("" if none).
    std::string classAnchor(Track& tr, const std::string& cls, bool strong, double now) {
        if (class_anchor_ttl_ <= 0.0) return std::string();
        const bool still = planarSpeed(tr.kf.vel()) < dynamic_speed_thresh_;
        if (!still) return std::string();
        ClassAnchor* best = nullptr;
        double best_d = class_anchor_radius_;
        for (auto& an : class_anchors_) {
            const double d = std::hypot(an.x - tr.last_obs.x, an.y - tr.last_obs.y);
            if (d < best_d && (cls.empty() || !strong || an.cls == cls)) { best_d = d; best = &an; }
        }
        if (strong && isDynamicClass(cls)) {
            if (best && best->cls == cls) {
                ++best->votes;
                best->last = now;
                best->x = 0.8 * best->x + 0.2 * tr.last_obs.x;
                best->y = 0.8 * best->y + 0.2 * tr.last_obs.y;
                best->carrier = tr.id;
            } else {
                class_anchors_.push_back({tr.last_obs.x, tr.last_obs.y, cls, 1, now, tr.id});
                return std::string();
            }
        }
        // track_class_anchor_carrier: no second carrier while the first is alive (it is within the radius, or the
        // anchor would have been erased this tick)
        if (best && class_anchor_carrier_ && best->carrier >= 0 && best->carrier != tr.id && tracks_.count(best->carrier)) {
            ++anchor_carrier_blocked_;
            return std::string();
        }
        if (!best || best->votes < class_anchor_min_votes_ || now - best->last > class_anchor_ttl_) return std::string();
        if (poorlyRecognised(tr, best->cls)) {   // see track_class_recognition_min_share
            ++class_rec_refused_;
            if (cls.empty() && best->carrier == tr.id) class_anchors_.erase(class_anchors_.begin() + (best - class_anchors_.data()));
            return std::string();
        }
        // the remembered class obeys the same physical minimum height as the camera and LiDAR-only paths
        // (track_class_min_height_*): a 0.5 m object beside a parked van must not inherit "truck" from the spot
        if (const auto mh = class_min_height_.find(best->cls); mh != class_min_height_.end() && tr.size.z < mh->second)
            return std::string();
        if (tr.best_class.empty()) {
            tr.class_seen = std::max(tr.class_seen, best->votes);
            tr.best_class = best->cls;
            tr.cls_from = "anchor";
            tr.class_votes[best->cls] = std::max(tr.class_votes[best->cls], 1);
            tr.confirmed = true;
            tr.pending_class.clear();
            tr.pending_class_ticks = 0;
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "track #%d: class '%s' from the still-object anchor at [%.2f,%.2f] (%d votes, last %.1f s ago)",
                tr.id, best->cls.c_str(), best->x, best->y, best->votes, now - best->last);
        }
        return best->cls == tr.best_class ? best->cls : std::string();
    }

};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrackerNode>());
    rclcpp::shutdown();
    return 0;
}
