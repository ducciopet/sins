#!/usr/bin/env python3
"""ForeLab map experiment, offline point rejection with the registration held fixed. The points of the GLIM map built WITHOUT removal, kept per scan, in the mocap frame (map_eval.fit_world);
each method's published boxes decide which points of each scan are removed; same scans, same poses for every method.
RULE 'world' (one setting for every method):
  boxes in the world frame; only the boxes of the LAST message received when the scan arrives (causal), dropped when older than 0.5 s
  (5 scans); moved to the scan time by v dt where the message carries a velocity; oriented box + 0.3 m margin (a person's extent
  beyond the box plus one scan of motion at walking speed). SINS: D and PD (PD with track age > 5, as deployed) or D only.
RULE 'glim' = the deployed GLIM f3c3990 (dynamic_bounding_box_rejection.cpp / bounding_box.cpp): boxes frozen in the LiDAR frame on
  arrival, kept 20 scans, + 0.4 m, sqrt(2) ellipse, velocity stretch. 'glimnov': same with zero velocity.
METRICS: map_eval's (ghost voxels / points within 0.8 m of any position a person ever has, 0.2-1.8 m; static voxels / points > 1.5 m)
  and time-synchronous ones: person points = within 0.5 m (xy) of a person AT THE SCAN TIME, 0.2-1.8 m; near-path = the other points of
  the ghost region (static things beside the paths: removing them is over-removal).
usage: offline_rejection.py <moving|steady> -> eval/results/forelab/map/offline_rejection_<seq>.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from rosbags.highlevel import AnyReader
from scipy.spatial import cKDTree
J = Path(__file__).resolve().parents[4]; sys.path[:0] = [str(J / 'eval')]
import map_eval as M   # noqa: E402
from harness.ros_io import typestore, yaw_from_quat   # noqa: E402
MARGIN, MAX_AGE = 0.3, 0.5
q = f'forelab_{sys.argv[1]}'; FL = J / 'bags/forelab_loq'; P, stamp, og = [], [], []
with AnyReader([J / f'bags/final_scratch/map_forelab/{q}/map_none']) as r:
    for c, t, raw in r.messages([c for c in r.connections if c.topic in ('/glim_ros/aligned_points', '/glim_ros/odom')]):
        m = r.deserialize(raw, c.msgtype); s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if c.topic.endswith('odom'): og.append((s, M.T_of(m.pose.pose.position, m.pose.pose.orientation)))
        else: P.append(M.xyz_of(m)); stamp.append(s)
sh, Tbi = M.shared_odom(q, FL / 'prepared_calib' / f'odom_{q}'), M.base_to_imu(q, FL / q); Tib = np.linalg.inv(Tbi); W, spread = M.fit_world(og, sh, Tbi)
off = np.cumsum([0] + [len(p) for p in P]); pts = (np.concatenate(P) @ W[:3, :3].T + W[:3, 3]).astype(np.float32); del P; stamp = np.array(stamp)
zr = pts[:, 2][pts[:, 2] < 0]; h, e = np.histogram(zr, bins=np.arange(zr.min(), zr.max() + 0.05, 0.05)); floor = float(e[np.argmax(h)] + 0.025); z = pts[:, 2] - floor
ots = np.array([o[0] for o in sh]); OP = np.array([o[1] for o in sh]); base = lambda t: OP[min(int(np.searchsorted(ots, t)), len(ots) - 1)]
ARR = stamp + 0.1    # GLIM's frame stamp is the start of the sweep; the scan arrives at its end
SRC = {'sins': FL / 'runs' / f'S2_{q}', 'dynablox': J / f'bags/replay/obs_dynabloxF_{q}', 'lvdot': J / f'bags/replay/obs_lvdotF_{q}'}


def load(src):
    out = []
    with AnyReader([src], default_typestore=typestore()) as r:
        for c, t, raw in r.messages([c for c in r.connections if c.topic.endswith('tracked_dynamic_obstacles')]):
            m = r.deserialize(raw, c.msgtype)
            out.append((t * 1e-9, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, np.array([[o.track_id, o.pose.position.x, o.pose.position.y, o.pose.position.z, o.size.x, o.size.y, o.size.z,
                        yaw_from_quat(o.pose.orientation), o.twist.linear.x, o.twist.linear.y, int(o.status), o.track_age] for o in m.obstacles], float).reshape(-1, 12)))
    return out


def eligible(a, dpd): return (a[:, 10] == 1) | ((a[:, 10] == 2) & (a[:, 11] > 5) & dpd)   # status 1 = D, 2 = PD (baselines: all D)


def world(obs, dpd):
    keep = np.ones(len(pts), bool); i = 0; cur = (-1e9, np.zeros((0, 12)))
    for k in range(len(stamp)):
        while i < len(obs) and obs[i][0] <= ARR[k]: cur = (obs[i][1], obs[i][2][eligible(obs[i][2], dpd)]); i += 1
        if stamp[k] - cur[0] > MAX_AGE or not len(cur[1]): continue
        X = pts[off[k]:off[k + 1]].astype(float); rm = np.zeros(len(X), bool)
        for b in cur[1]:
            d = X - b[1:4] - np.r_[b[8:10] * (stamp[k] - cur[0]), 0]; co, s = np.cos(b[7]), np.sin(b[7])
            rm |= (abs(d[:, 0] * co + d[:, 1] * s) <= b[4] / 2 + MARGIN) & (abs(-d[:, 0] * s + d[:, 1] * co) <= b[5] / 2 + MARGIN) & (abs(d[:, 2]) <= b[6] / 2 + MARGIN)
        keep[off[k]:off[k + 1]] = ~rm
    return keep


def in_ellipse(X, b, nov):
    d = X - b[1:4]; co, s = np.cos(b[7]), np.sin(b[7]); hx, hy, hz = b[4:7] / 2 + 0.4; v = np.zeros(2) if nov else b[8:10]; sp = np.hypot(*v); es = min(sp, 5.0) if sp > 0.05 else 0.0
    ch, sn = v / sp if sp > 0.05 else (co, s); cs = 0.5 * es * (2.5 - 0.35); x, y = d[:, 0] - cs * ch, d[:, 1] - cs * sn
    hu = abs(ch * co + sn * s) * hx + abs(-ch * s + sn * co) * hy; hv = abs(-sn * co + ch * s) * hx + abs(sn * s + ch * co) * hy
    return (abs(d[:, 2]) <= hz) & (((x * ch + y * sn) / (np.sqrt(2) * hu + 0.5 * es * 2.85)) ** 2 + ((-x * sn + y * ch) / (np.sqrt(2) * hv + 0.5 * es)) ** 2 <= 1)


def glim(obs, dpd, nov=False):
    keep = np.ones(len(pts), bool); B = []; i = 0
    for k in range(len(stamp)):
        while i < len(obs) and obs[i][0] <= ARR[k]:
            tr, th, a = obs[i]; i += 1; el = eligible(a, dpd); bl = set(a[~el, 0]) - set(a[el, 0]); B = [x for x in B if x[0] not in bl]
            Ta = Tib @ np.linalg.inv(base(tr)) @ base(th) @ Tbi @ np.linalg.inv(base(th))    # world -> base as GLIM applies it (obstacles_to_glim_frame.py)
            B += [[b[0], b, Ta, 0] for b in a[el]]
        B = [x for x in B if x[3] < 20]
        if not B: continue
        X = pts[off[k]:off[k + 1]].astype(float); rm = np.zeros(len(X), bool); Ts = base(stamp[k])
        for x in B:
            x[3] += 1; T = np.linalg.inv(Ts @ x[2]); rm |= in_ellipse(X @ T[:3, :3].T + T[:3, 3], x[1], nov)
        keep[off[k]:off[k + 1]] = ~rm
    return keep


g = pd.read_csv(FL / 'prepared_calib' / f'{q}_gt.csv'); g = g[g.track_id >= 0]; d, _ = cKDTree(g[['x', 'y']].to_numpy()).query(pts[:, :2], workers=4); band = (z >= 0.2) & (z <= 1.8); GH = band & (d <= 0.8); FAR = (d > 1.5) & (z > 0.1)
ts = np.array(sorted(g.t_ns.unique())); at = {t: x[['x', 'y']].to_numpy() for t, x in g.groupby('t_ns')}; PER = np.zeros(len(pts), bool)
for k in range(len(stamp)):
    j = ts[np.argmin(abs(ts - stamp[k] * 1e9))]
    if abs(j * 1e-9 - stamp[k]) <= 0.1: PER[off[k]:off[k + 1]] = cKDTree(at[j]).query(pts[off[k]:off[k + 1], :2])[0] <= 0.5
PER &= band; NP = GH & ~PER; Z = np.c_[pts[:, :2], z]; vox = lambda m: set(map(tuple, np.unique(np.floor(Z[m] / 0.1).astype(np.int64), axis=0))); GV, SV = vox(GH), vox(FAR); pc = lambda a, b: 100 * float(a) / float(b)
out = dict(rule=dict(margin_m=MARGIN, max_age_s=MAX_AGE, replace='per message'), scans=len(stamp), floor=floor, spread_p95=spread, ghost_points=int(GH.sum()), person_points=int(PER.sum()), near_path_points=int(NP.sum()), static_points=int(FAR.sum()), methods={})
print(q, {k: v for k, v in out.items() if k not in ('methods', 'rule')}, flush=True)
for m, dpd, name in (('sins', True, 'SINS D+PD'), ('sins', False, 'SINS D'), ('dynablox', True, 'Dynablox'), ('lvdot', True, 'LV-DOT')):
    obs = load(SRC[m])
    for rule, f in (('world', lambda: world(obs, dpd)), ('glim', lambda: glim(obs, dpd))) + ((('glimnov', lambda: glim(obs, dpd, True)),) if m == 'sins' else ()):
        K = f(); x = dict(person_points_removed=pc((PER & ~K).sum(), PER.sum()), near_path_points_removed=pc((NP & ~K).sum(), NP.sum()), static_points_kept=pc((FAR & K).sum(), FAR.sum()), static_voxels_kept=pc(len(vox(FAR & K) & SV), len(SV)),
                          ghost_voxels_removed=100 - pc(len(vox(GH & K)), len(GV)), ghost_points_removed=pc((GH & ~K).sum(), GH.sum()), counts=dict(person_removed=int((PER & ~K).sum()), near_path_removed=int((NP & ~K).sum()), static_removed=int((FAR & ~K).sum()), ghost_voxels=len(vox(GH & K)), ghost_voxels_none=len(GV)))
        out['methods'].setdefault(name, {})[rule] = x; print(f'{name:10s} {rule:8s}', {k: round(v, 1) for k, v in x.items() if k != 'counts'}, flush=True)
json.dump(out, open(J / f'eval/results/forelab/map/offline_rejection_{q}.json', 'w'), indent=1)
