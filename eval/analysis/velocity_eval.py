#!/usr/bin/env python3
"""Velocity accuracy of tracked objects (analysis of recorded outputs).

SINS publishes a planar velocity per track (Kalman, odom frame) for the velocity-aware costmap. This scores it against
the ground-truth velocity, with the same matches for every method:

  GT velocity     centred difference of the GT centre over [t-0.5 s, t+0.5 s] (the same window that defines the GT
                  motion state, harness/gt_mocap.body_speed); undefined at track edges and across gaps > 0.3 s
                  (those rows are skipped). Lab: motion-capture helmet; CODa/KITTI/JRDB: annotated box centres.
  predicted       'own'     = the method's published velocity (vx, vy) where it gives one (SINS: Kalman velocity;
                              the baselines' exporters do not write one, so they have no 'own' rows)
                  'derived' = causal displacement of the track's centre over the last 0.5 s (the same smoothing the
                              baselines' debounced state conversion uses, coda_eval.convert_states); computed for
                              every method, SINS included, so the comparison is like-for-like
  matching        per GT frame, predictions of the nearest output stamp within 0.15 s, Hungarian on centre distance
                  <= --match-dist (1 m, as coda_eval.py), predictions labelled dynamic or potentially_dynamic only
  metrics         GT moving (speed >= --v-moving, 0.3 m/s as the GT state):
                    speed error |s_pred - s_gt| (median, p90, mean), signed bias, vector error |v_pred - v_gt|
                    (median, p90, RMSE), heading error (median, p90) where GT speed >= --v-heading (0.5 m/s),
                    all also per GT speed bin (0.3-1, 1-2, 2-5, >= 5 m/s)
                  GT still (< 0.3 m/s): predicted speed (median, p90), share above 0.3 m/s (spurious motion)
                  coverage: share of GT-moving rows matched, and of those with a defined predicted velocity
The predicted velocity is causal and the GT one centred, so the filter's lag is part of the error (declared).

usage
  lab (unified CSVs in the same frame, e.g. run_own_eval outputs in the mocap frame):
    velocity_eval.py --gt <seq>/gt/tracks.csv --pred <seq>/<method>/tracks.csv --out x.json
  CODa / KITTI / JRDB (GT CSV in odom; same ignore rules and range as coda_eval.py):
    velocity_eval.py --gt-csv <w>_gt.csv --odom <w>_odom --run <bag | CSV> [--method sins|csv] --out x.json
  pool:
    velocity_eval.py --pool a.json b.json ... --out pooled.json
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E))
from harness.tracks import objects, read_tracks  # noqa: E402

BINS = [(0.3, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, np.inf)]
STATES = ('dynamic', 'potentially_dynamic')


def centred_velocity(g, half=0.5, max_gap=0.3):
    """g: one GT track sorted by t_ns -> (vx, vy) arrays, NaN where the window leaves the data or spans a gap."""
    t = g['t_ns'].to_numpy() / 1e9
    x, y = g['x'].to_numpy(float), g['y'].to_numpy(float)
    tp, tm = t + half, t - half
    vx = (np.interp(tp, t, x) - np.interp(tm, t, x)) / (2 * half)
    vy = (np.interp(tp, t, y) - np.interp(tm, t, y)) / (2 * half)
    bad = (tm < t[0]) | (tp > t[-1])
    gaps = np.diff(t) > max_gap
    for a, b in zip(t[:-1][gaps], t[1:][gaps]):
        bad |= (tm < b) & (tp > a)
    vx[bad] = np.nan
    vy[bad] = np.nan
    return vx, vy


def derived_velocity(g, window=0.5, max_gap=0.3):
    """Causal: displacement from the track's position ~window s earlier (the oldest output within the window that is
    not across a gap), divided by the elapsed time; NaN for the first output or after a gap."""
    t = g['t_ns'].to_numpy() / 1e9
    x, y = g['x'].to_numpy(float), g['y'].to_numpy(float)
    vx = np.full(len(t), np.nan)
    vy = np.full(len(t), np.nan)
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > max_gap)])
    for k in range(1, len(t)):
        j = int(np.searchsorted(t, t[k] - window - 1e-6))
        while j < k and seg[j] != seg[k]:
            j += 1
        if j < k and t[k] - t[j] >= 0.15:
            vx[k] = (x[k] - x[j]) / (t[k] - t[j])
            vy[k] = (y[k] - y[j]) / (t[k] - t[j])
    return vx, vy


def with_velocities(gt, pred):
    gt = objects(gt).sort_values(['track_id', 't_ns']).copy()
    gt['gvx'], gt['gvy'] = np.nan, np.nan
    for _, g in gt.groupby('track_id'):
        vx, vy = centred_velocity(g)
        gt.loc[g.index, 'gvx'], gt.loc[g.index, 'gvy'] = vx, vy
    pred = objects(pred)
    pred = pred[pred['state'].isin(STATES)].sort_values(['track_id', 't_ns']).copy()
    pred['dvx'], pred['dvy'] = np.nan, np.nan
    for _, g in pred.groupby('track_id'):
        vx, vy = derived_velocity(g)
        pred.loc[g.index, 'dvx'], pred.loc[g.index, 'dvy'] = vx, vy
    pred['ovx'] = pd.to_numeric(pred['vx'], errors='coerce')
    pred['ovy'] = pd.to_numeric(pred['vy'], errors='coerce')
    return gt, pred


def gate_output(gt, pred, gate, tol=0.15e9):
    """coda_eval.py --ignore-order joint: per GT frame, the gate of joint_ignore on the output frame that match_pairs uses
    (nearest stamp within tol, D / PD rows only); velocities are computed before, on the whole track."""
    po = objects(pred); po = po[po['state'].isin(STATES)]; pt = np.sort(po['t_ns'].unique()); by = dict(tuple(po.groupby('t_ns'))); kp = []
    tup = lambda d: [(int(i), x, y, s) for i, x, y, s in zip(d.track_id, d.x, d.y, d.state)]
    for t, g in objects(gt).groupby('t_ns'):
        k = int(np.argmin(np.abs(pt - t)))
        if abs(int(pt[k]) - int(t)) <= tol:
            p = by[pt[k]]; kp.append(p[p.track_id.isin({z[0] for z in gate(pt[k] / 1e9, tup(g), tup(p))})])
    return pd.concat(kp).drop_duplicates(['t_ns', 'track_id'])


def match_pairs(gt, pred, match_dist=1.0, tol=0.15e9):
    pt = np.sort(pred['t_ns'].unique())
    by = dict(tuple(pred.groupby('t_ns')))
    rows = []
    for t, g in gt.groupby('t_ns'):
        g = g[np.isfinite(g['gvx'])]
        if not len(g):
            continue
        p = None
        if len(pt):
            k = int(np.argmin(np.abs(pt - t)))
            if abs(int(pt[k]) - int(t)) <= tol:
                p = by[pt[k]]
        if p is None or not len(p):
            for r in g.itertuples():
                rows.append(dict(gvx=r.gvx, gvy=r.gvy, matched=False))
            continue
        d = np.hypot(g['x'].to_numpy()[:, None] - p['x'].to_numpy()[None], g['y'].to_numpy()[:, None] - p['y'].to_numpy()[None])
        r_, c_ = linear_sum_assignment(np.where(d <= match_dist, d, 1e6))
        m = {i: j for i, j in zip(r_, c_) if d[i, j] <= match_dist}
        for i, r in enumerate(g.itertuples()):
            row = dict(gvx=r.gvx, gvy=r.gvy, matched=i in m)
            if i in m:
                q = p.iloc[m[i]]
                row.update(ovx=q['ovx'], ovy=q['ovy'], dvx=q['dvx'], dvy=q['dvy'])
            rows.append(row)
    return pd.DataFrame(rows)


def q(a, p):
    return round(float(np.percentile(a, p)), 3) if len(a) else None


def stats(df, kind, v_moving=0.3, v_heading=0.5):
    """kind 'own' or 'derived' -> dict of metrics over the pairs df (columns gvx, gvy, matched, <k>vx, <k>vy)."""
    k = 'o' if kind == 'own' else 'd'
    sg = np.hypot(df['gvx'], df['gvy']).to_numpy()
    mov = sg >= v_moving
    out = dict(gt_moving_rows=int(mov.sum()), gt_still_rows=int((~mov).sum()))
    if not len(df):
        return out
    mt = df['matched'].to_numpy(bool)
    pvx = pd.to_numeric(df.get(f'{k}vx'), errors='coerce').to_numpy(float) if f'{k}vx' in df else np.full(len(df), np.nan)
    pvy = pd.to_numeric(df.get(f'{k}vy'), errors='coerce').to_numpy(float) if f'{k}vy' in df else np.full(len(df), np.nan)
    ok = mt & np.isfinite(pvx) & np.isfinite(pvy)
    out['matched_moving'] = round(float(mt[mov].mean()), 3) if mov.any() else None
    out['with_velocity_moving'] = round(float(ok[mov].mean()), 3) if mov.any() else None
    sp = np.hypot(pvx, pvy)

    def block(sel):
        sel = sel & ok
        if not sel.any():
            return dict(n=0)
        es = np.abs(sp[sel] - sg[sel])
        ev = np.hypot(pvx[sel] - df['gvx'].to_numpy()[sel], pvy[sel] - df['gvy'].to_numpy()[sel])
        b = dict(n=int(sel.sum()), speed_err_median=q(es, 50), speed_err_p90=q(es, 90),
                 speed_err_mean=round(float(es.mean()), 3), speed_bias=round(float((sp[sel] - sg[sel]).mean()), 3),
                 vec_err_median=q(ev, 50), vec_err_p90=q(ev, 90), vec_rmse=round(float(np.sqrt((ev ** 2).mean())), 3))
        h = sel & (sg >= v_heading) & (sp > 1e-6)
        if h.any():
            dh = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(pvy[h], pvx[h]) -
                                                         np.arctan2(df['gvy'].to_numpy()[h], df['gvx'].to_numpy()[h]))))))
            b.update(heading_n=int(h.sum()), heading_err_median_deg=q(dh, 50), heading_err_p90_deg=q(dh, 90))
        return b

    out['moving'] = block(mov)
    out['bins'] = {f'{lo:g}-{hi:g}': block((sg >= lo) & (sg < hi)) for lo, hi in BINS}
    st = ~mov & ok
    out['still'] = dict(n=int(st.sum()), pred_speed_median=q(sp[st], 50), pred_speed_p90=q(sp[st], 90),
                        spurious_motion_share=round(float((sp[st] >= v_moving).mean()), 3) if st.any() else None)
    return out


def from_coda(a):
    import coda_eval as ce
    from harness.ros_io import load_obstacles, load_odometry
    odom = load_odometry(a.odom)
    ns = argparse.Namespace(camera_only=a.camera_only, dyn_speed=0.3, ignore_undefined=True, min_pts=1, min_range=1.2,
                            pd_everywhere=False, pd_prev_observable=False, range=a.range, state_buffer=0.0)
    gt, ign, frames, _ = ce.build_gt(a.gt_csv, odom, ns)
    # GT velocity from ALL annotated rows of each object (not only the scored ones), then keep the scored rows
    raw = pd.read_csv(a.gt_csv, keep_default_na=False)
    raw = raw[pd.to_numeric(raw['track_id'], errors='coerce') >= 0].copy()
    for c in ('x', 'y'):
        raw[c] = raw[c].astype(float)
    raw['t_ns'] = raw['t_ns'].astype('int64')
    raw['track_id'] = raw['track_id'].astype('int64')
    if a.method == 'sins':
        pred, _, _ = load_obstacles(a.run)
    else:
        pred = ce.load_csv_tracks(a.run)
    fargs = argparse.Namespace(range=a.range, min_range=1.2, max_height=2.5, camera_only=a.camera_only, cam_json=a.cam_json,
                               ignore_dist=1.0, ignore_box=False, extra_ignore=a.extra_ignore, extra_ignore_dist=0.3, extra_ignore_dt=0.5)
    gate = None
    if a.ignore_order == 'joint':
        fargs.match_dist = a.match_dist
        pred, gate, _ = ce.joint_ignore(pred, ign, frames, odom, ce.odom_ground_z(a.odom), fargs)
    else:
        pred, _, _ = ce.filter_pred(pred, ign, frames, odom, ce.odom_ground_z(a.odom), fargs)
    rv, pred = with_velocities(raw[['t_ns', 'track_id', 'x', 'y']], pred)
    if gate is not None:
        pred = gate_output(gt, pred, gate)
    keep = objects(gt)[['t_ns', 'track_id', 'x', 'y']]
    gt = keep.merge(rv[['t_ns', 'track_id', 'gvx', 'gvy']], on=['t_ns', 'track_id'], how='left')
    return gt, pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt', help='unified GT tracks CSV (lab, same frame as --pred)')
    ap.add_argument('--pred', help='unified predicted tracks CSV')
    ap.add_argument('--gt-csv', help='CODa-format GT CSV (odom frame)')
    ap.add_argument('--odom')
    ap.add_argument('--run', help='SINS bag or baseline CSV')
    ap.add_argument('--method', default='sins', choices=['sins', 'csv'])
    ap.add_argument('--range', type=float, default=20.0)
    ap.add_argument('--match-dist', type=float, default=1.0)
    # options of KITTI (camera view) and JRDB (panorama-only objects ignored), as coda_eval; defaults = off
    ap.add_argument('--camera-only', action='store_true')
    ap.add_argument('--cam-json')
    ap.add_argument('--extra-ignore')
    ap.add_argument('--ignore-order', default='before', choices=['before', 'joint'], help='as coda_eval.py (the paper uses joint)')
    ap.add_argument('--pool', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.pool:
        df = pd.concat([pd.read_json(io.StringIO(json.load(open(f))['pairs']), orient='split') for f in a.pool], ignore_index=True)
        res = dict(files=a.pool)
    else:
        if a.gt:
            gt, pred = with_velocities(read_tracks(a.gt), read_tracks(a.pred))
        else:
            gt, pred = from_coda(a)
        df = match_pairs(gt, pred, a.match_dist)
        res = dict(gt=a.gt or a.gt_csv, pred=a.pred or a.run)
    res['own'] = stats(df, 'own')
    res['derived'] = stats(df, 'derived')
    print(json.dumps({k: res[k] for k in ('own', 'derived')}, indent=1))
    if not a.pool:
        res['pairs'] = df.to_json(orient='split', index=False)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
