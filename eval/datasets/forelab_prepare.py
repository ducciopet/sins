#!/usr/bin/env python3
"""ForeLab (indoor lab, 5 people with mocap helmets, robot Jo): odometry and ground truth from the Qualisys
recordings, for SINS and every baseline (the robot odometry of these sequences is the robot's mocap pose,
the same for all methods).

Per sequence (robot bag = ROS2 mcap with /velodyne_points, front/back D435, Xsens /imu/data, NO odometry):
 1. clock offset delta = mocap clock - robot clock: cross-correlation of the robot's yaw rate from the mocap (Jo) with
    the Xsens gyro z (robot clock), on the sequence where the robot moves; the still sequence reuses it (same two PCs,
    18 min apart). GT-free and method-free: only the robot's own motion.
 2. T_base_JO: yaw of the Jo rigid body relative to the robot's forward axis, from the moving sequence (direction of
    travel of a tracked robot = its x axis, forward or reverse); translation unobservable -> 0.
    --lever DX DY DYAW: base_link = Jo body (+) (DX, DY) m in the base frame and +DYAW rad, estimated from LiDAR
    scan-to-scan registration on the moving sequence (the rotation in place makes the
    lever arm observable). Default 0 0 0 = the phase-1 odometry.
 3. odom_<seq>/: ROS2 bag with /odometry/filtered (frame odom -> base_link) and /tf at 40 Hz on the robot clock, odom =
    mocap frame (SE(2): floor plane, z = 0).
 4. <seq>_gt.csv: one row per person per 0.1 s (robot clock), harness.tracks COLUMNS: head position in odom,
    state dynamic / potentially_dynamic (harness.gt_mocap rule: horizontal speed over a 1 s window > 0.3 m/s),
    class person, in_fov = the helmet projects into the FRONT colour camera (tf_static + camera_info of the bag).
usage: forelab_prepare.py <robot bag dir> <mocap db3 dir> <out dir> <seq name> [--delta D]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

TS = get_typestore(Stores.ROS2_HUMBLE)
DYN, HALF = 0.3, 0.5
BASE_H = 0.373   # base_link above the floor (tf_static base_link -> base_footprint z = -0.373); mocap z is from the floor


def yaw_q(w, x, y, z):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load_mocap(d):
    out = {}
    with AnyReader([Path(d)], default_typestore=TS) as r:
        for c, _, raw in r.messages(r.connections):
            m = r.deserialize(raw, c.msgtype); p, q = m.pose.position, m.pose.orientation
            out.setdefault(c.topic.split('/')[1], []).append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                                                              p.x, p.y, p.z, yaw_q(q.w, q.x, q.y, q.z)))
    res = {}
    for k, v in out.items():
        a = np.array(v); ok = np.isfinite(a[:, 1]) & ~((a[:, 1] == 0) & (a[:, 2] == 0) & (a[:, 3] == 0))
        res[k] = a[ok]
    return res


def load_robot(bag):
    imu, scans, caminfo, tfs = [], [], None, []
    with AnyReader([Path(bag)], default_typestore=TS) as r:
        want = {'/imu/data', '/velodyne_points', '/front_camera/camera/color/camera_info', '/tf_static'}
        cs = [c for c in r.connections if c.topic in want]
        for c, t, raw in r.messages(cs):
            if c.topic == '/velodyne_points':   # header stamps only (no deserialisation of the cloud)
                scans.append(t / 1e9); continue
            m = r.deserialize(raw, c.msgtype)
            if c.topic == '/imu/data':
                imu.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.angular_velocity.z))
            elif c.topic == '/tf_static':
                for tr in m.transforms:
                    q, p = tr.transform.rotation, tr.transform.translation
                    tfs.append((tr.header.frame_id, tr.child_frame_id, [p.x, p.y, p.z], [q.w, q.x, q.y, q.z]))
            elif caminfo is None:
                caminfo = dict(K=np.array(m.k).reshape(3, 3).tolist(), w=m.width, h=m.height, frame=m.header.frame_id)
    return np.array(imu), np.array(scans), caminfo, tfs


def estimate_delta(jo, imu, grid=np.arange(-3.0, 3.0001, 0.005), rate=50.0):
    """mocap clock - robot clock, maximising the correlation of the mocap yaw rate with the gyro z."""
    t = np.arange(max(jo[0, 0], imu[0, 0]) + 3, min(jo[-1, 0], imu[-1, 0]) - 3, 1 / rate)
    yaw = np.unwrap(jo[:, 4]); wz_m = np.gradient(np.interp(t, jo[:, 0], yaw), 1 / rate)
    k = int(0.1 * rate); wz_m = np.convolve(wz_m, np.ones(k) / k, 'same')
    best = (-2, 0, 1)
    for d in grid:
        g = np.interp(t - d, imu[:, 0], imu[:, 1]); g = np.convolve(g, np.ones(k) / k, 'same')
        for sgn in (1, -1):
            cc = np.corrcoef(wz_m, sgn * g)[0, 1]
            if cc > best[0]: best = (cc, d, sgn)
    return dict(delta=float(best[1]), corr=float(best[0]), gyro_sign=int(best[2]))


def heading_offset(jo):
    """yaw of the Jo body w.r.t. the direction of travel (forward or reverse), on moving samples."""
    t = jo[:, 0]; tt = np.arange(t[0], t[-1], 0.2)
    x, y = np.interp(tt, t, jo[:, 1]), np.interp(tt, t, jo[:, 2]); yaw = np.interp(tt, t, np.unwrap(jo[:, 4]))
    vx, vy = np.gradient(x, 0.2), np.gradient(y, 0.2); sp = np.hypot(vx, vy); m = sp > 0.15
    d = np.angle(np.exp(1j * (np.arctan2(vy, vx)[m] - yaw[m])))
    d2 = np.angle(np.exp(2j * d)) / 2           # forward and reverse travel fold together (mod pi)
    off = float(np.angle(np.mean(np.exp(2j * d2))) / 2)
    fwd = np.mean(np.abs(np.angle(np.exp(1j * (d - off)))) < np.pi / 2)
    if fwd < 0.5: off = float(np.angle(np.exp(1j * (off + np.pi))))   # the robot drives forward most of the time
    return dict(yaw_base_from_jo=off, moving_samples=int(m.sum()), forward_share=float(max(fwd, 1 - fwd)))


def write_odom(out, jo, delta, yaw_off, t0, t1, rate=40.0, lever=(0.0, 0.0, 0.0)):
    from rosbags.typesys.stores.ros2_humble import (builtin_interfaces__msg__Time as Time, std_msgs__msg__Header as H,
        geometry_msgs__msg__Point as Pt, geometry_msgs__msg__Quaternion as Q, geometry_msgs__msg__Pose as Pose,
        geometry_msgs__msg__PoseWithCovariance as PWC, geometry_msgs__msg__Twist as Tw, geometry_msgs__msg__Vector3 as V3,
        geometry_msgs__msg__TwistWithCovariance as TWC, nav_msgs__msg__Odometry as Odom,
        geometry_msgs__msg__Transform as Tf, geometry_msgs__msg__TransformStamped as TfS, tf2_msgs__msg__TFMessage as TfM)
    t = np.arange(t0, t1, 1 / rate); tm = t + delta
    x, y = np.interp(tm, jo[:, 0], jo[:, 1]), np.interp(tm, jo[:, 0], jo[:, 2])
    yaw = np.interp(tm, jo[:, 0], np.unwrap(jo[:, 4])) + yaw_off
    x, y = x + np.cos(yaw) * lever[0] - np.sin(yaw) * lever[1], y + np.sin(yaw) * lever[0] + np.cos(yaw) * lever[1]
    yaw = yaw + lever[2]
    vx_w, vy_w, wz = np.gradient(x, 1 / rate), np.gradient(y, 1 / rate), np.gradient(yaw, 1 / rate)
    import shutil, tempfile
    final = Path(out)
    if final.exists(): raise SystemExit(f'{final} exists')
    tmp = Path(tempfile.mkdtemp()); out = tmp / final.name   # sqlite cannot lock on a CIFS share: write locally, then copy
    with Writer(out, version=8) as w:
        co = w.add_connection('/odometry/filtered', Odom.__msgtype__, typestore=TS)
        ct = w.add_connection('/tf', TfM.__msgtype__, typestore=TS)
        for i, ti in enumerate(t):
            st = Time(sec=int(ti), nanosec=int(round((ti - int(ti)) * 1e9)) % 1000000000)
            c, s = np.cos(yaw[i]), np.sin(yaw[i]); q = Q(x=0.0, y=0.0, z=float(np.sin(yaw[i] / 2)), w=float(np.cos(yaw[i] / 2)))
            vb = (c * vx_w[i] + s * vy_w[i], -s * vx_w[i] + c * vy_w[i])
            od = Odom(header=H(stamp=st, frame_id='odom'), child_frame_id='base_link',
                      pose=PWC(pose=Pose(position=Pt(x=float(x[i]), y=float(y[i]), z=0.0), orientation=q), covariance=np.zeros(36)),
                      twist=TWC(twist=Tw(linear=V3(x=float(vb[0]), y=float(vb[1]), z=0.0), angular=V3(x=0.0, y=0.0, z=float(wz[i]))),
                                covariance=np.zeros(36)))
            ns = int(round(ti * 1e9))
            w.write(co, ns, TS.serialize_cdr(od, Odom.__msgtype__))
            tf = TfM(transforms=[TfS(header=H(stamp=st, frame_id='odom'), child_frame_id='base_link',
                                     transform=Tf(translation=V3(x=float(x[i]), y=float(y[i]), z=0.0), rotation=q))])
            w.write(ct, ns, TS.serialize_cdr(tf, TfM.__msgtype__))
    shutil.copytree(out, final); shutil.rmtree(tmp)
    return len(t)


def chain(tfs, parent, child):
    """4x4 transform parent <- child from the tf_static list (child walks up to parent)."""
    from scipy.spatial.transform import Rotation as R
    up = {c: (p, tr, q) for p, c, tr, q in tfs}
    T = np.eye(4); f = child
    while f != parent:
        if f not in up: raise KeyError(f'{child} not under {parent} (stuck at {f})')
        p, tr, q = up[f]; A = np.eye(4); A[:3, :3] = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); A[:3, 3] = tr
        T = A @ T; f = p
    return T


def write_gt(path, mocap, delta, odom_fn, T_base_cam, cam, t0, t1):
    rows = []; grid = np.arange(t0, t1, 0.1)
    Tcb = np.linalg.inv(T_base_cam); K = np.array(cam['K'])
    for tid, (name, a) in enumerate(sorted((k, v) for k, v in mocap.items() if k.startswith('Casco'))):
        tr = a[:, 0] - delta                                            # robot clock
        for t in grid:
            j = np.searchsorted(tr, t)
            if j <= 0 or j >= len(tr) or tr[j] - tr[j - 1] > 0.3: continue   # tracking dropout: no row
            x, y, z = (np.interp(t, tr, a[:, c]) for c in (1, 2, 3))
            ta, tb = t - HALF, t + HALF
            if ta < tr[0] or tb > tr[-1]: continue
            ia, ib = np.searchsorted(tr, [ta, tb])
            if np.max(np.diff(tr[max(ia - 1, 0):min(ib + 1, len(tr))])) > 0.3: state = ''   # speed undefined across a dropout
            else:
                v = np.hypot(np.interp(tb, tr, a[:, 1]) - np.interp(ta, tr, a[:, 1]), np.interp(tb, tr, a[:, 2]) - np.interp(ta, tr, a[:, 2])) / (2 * HALF)
                state = 'dynamic' if v > DYN else 'potentially_dynamic'
            bx, by, byaw = odom_fn(t)                                     # robot base in odom at t
            c, s = np.cos(byaw), np.sin(byaw); dx, dy = x - bx, y - by
            pb = np.array([c * dx + s * dy, -s * dx + c * dy, z / 2 - BASE_H, 1.0]); pc = Tcb @ pb   # body centre, base_link z
            u, vv = (K @ pc[:3])[:2] / pc[2] if pc[2] > 0.5 else (-1, -1)
            fov = bool(pc[2] > 0.5 and 0 <= u < cam['w'] and 0 <= vv < cam['h'])
            rows.append(dict(t_ns=int(round(t * 1e9)), track_id=tid, x=x, y=y, z=z / 2, l=0.5, w=0.5, h=z, yaw=0.0,
                             state=state, score=1.0, **{'class': 'Pedestrian'}, occluded='None', npts=-1,
                             range=float(np.hypot(dx, dy)), in_fov=fov, name=name))
    df = pd.DataFrame(rows)
    cols = ['t_ns', 'track_id', 'x', 'y', 'z', 'l', 'w', 'h', 'yaw', 'state', 'score', 'class', 'occluded', 'npts', 'range', 'in_fov']
    df[cols].to_csv(path, index=False, float_format='%.4f')     # the CODa GT format (coda_to_bag.py), read by coda_eval.py
    df[['track_id', 'name']].drop_duplicates().to_csv(str(path).replace('_gt.csv', '_gt_names.csv'), index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('mocap'); ap.add_argument('out'); ap.add_argument('seq')
    ap.add_argument('--delta', type=float, default=None); ap.add_argument('--yaw-off', type=float, default=None)
    ap.add_argument('--lever', type=float, nargs=3, default=[0.0, 0.0, 0.0])
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mocap = load_mocap(a.mocap); jo = mocap['Jo']
    cache = out / f'{a.seq}_robot_cache.npz'        # reading the 31 GB bag over the network takes ~1 h: cache what we need
    if cache.exists():
        z = np.load(cache, allow_pickle=True); imu, scans, cam, tfs = z['imu'], z['scans'], z['cam'].item(), list(z['tfs'])
    else:
        imu, scans, cam, tfs = load_robot(a.bag)
        np.savez(cache, imu=imu, scans=scans, cam=np.array(cam, dtype=object), tfs=np.array(tfs, dtype=object))
    info = dict(seq=a.seq, robot_scans=len(scans), robot_t=[float(scans[0]), float(scans[-1])],
                mocap_t=[float(jo[0, 0]), float(jo[-1, 0])], camera=cam)
    info['sync'] = estimate_delta(jo, imu) if a.delta is None else dict(delta=a.delta, given=True)
    d = info['sync']['delta']
    info['heading'] = heading_offset(jo) if a.yaw_off is None else dict(yaw_base_from_jo=a.yaw_off, given=True)
    yo = info['heading']['yaw_base_from_jo']
    t0, t1 = max(scans[0], jo[0, 0] - d) + 0.5, min(scans[-1], jo[-1, 0] - d) - 0.5
    info['overlap_s'] = float(t1 - t0); info['scans_in_overlap'] = int(((scans >= t0) & (scans <= t1)).sum())
    info['odom_msgs'] = 'existing' if (out / f'odom_{a.seq}').exists() else write_odom(out / f'odom_{a.seq}', jo, d, yo, t0 - 0.5, t1 + 0.5, lever=a.lever)
    yawu = np.unwrap(jo[:, 4])
    info['lever'] = a.lever
    def odom_fn(t):
        yw = np.interp(t + d, jo[:, 0], yawu) + yo; lx, ly, lth = a.lever
        return (np.interp(t + d, jo[:, 0], jo[:, 1]) + np.cos(yw) * lx - np.sin(yw) * ly,
                np.interp(t + d, jo[:, 0], jo[:, 2]) + np.sin(yw) * lx + np.cos(yw) * ly, yw + lth)
    T_base_cam = chain(tfs, 'base_link', cam['frame'])
    gt = write_gt(out / f'{a.seq}_gt.csv', mocap, d, odom_fn, T_base_cam, cam, t0, t1)
    info['gt_rows'] = len(gt); info['gt_in_fov'] = float(gt.in_fov.mean())
    info['gt_state'] = gt.state.value_counts().to_dict()
    json.dump(info, open(out / f'{a.seq}_prepare.json', 'w'), indent=1); print(json.dumps({k: v for k, v in info.items() if k != 'camera'}, indent=1))


if __name__ == '__main__':
    main()
