coda_v4slx = scan leaf, fixed offsets measured with GT (stereo 0, front 0), estimator off; for every CODa sequence except 10
coda_v4slg = coda_v4slxr + yolo_refine_cut_gated (11/12)
coda_v8ps = coda_v4slg + pair_split_min_length 1.05 m (19/12; detector pair split, tracker = G0)
coda_v8ps2 = coda_v8ps + pair_split_moving_radius 0.8 m (19/12; cut only at a moving track)
coda_v9thin = coda_v8ps2 + track_thin_class_max_length 0.7 / max_width 0.3 / min_aspect 2.0 (22/12; tracker output only)
