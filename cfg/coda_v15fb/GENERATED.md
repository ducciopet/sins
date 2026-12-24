coda_v4slx = scan leaf, fixed offsets measured with GT (stereo 0, front 0), estimator off; for every CODa sequence except 10
coda_v4slg = coda_v4slxr + yolo_refine_cut_gated (11/12)
coda_v8ps = coda_v4slg + pair_split_min_length 1.05 m (19/12; detector pair split, tracker = G0)
coda_v8ps2 = coda_v8ps + pair_split_moving_radius 0.8 m (19/12; cut only at a moving track)
coda_v10vb = coda_v8ps2 + track_vehicle_box (23/12; published vehicle boxes completed, output only)
coda_v11vl = coda_v10vb + track_vehicle_box_fit, _reach, _unite (23/12; output only)
coda_v12ml = coda_v11vl + track_vehicle_min_length 1.0 m (23/12; output only)
coda_v13oc = coda_v12ml + track_occupied_share 0.8 (24/12; output only; tracker listens to /sins/lidar/above_ground)
coda_v14bh = coda_v13oc + track_bike_max_height 1.5 m (24/12; output only)

coda_v15fb = coda_v14bh + track_free_before_share 0.5 (24/12)
