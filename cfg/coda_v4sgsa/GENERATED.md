coda_v4sgsa = coda_v4slg +     track_shape_assoc: true  # 14/12 re-test (C2a defaults: margin 0.3, max length 12, settle 1 s / 0.3 m) (14/12, vehicle one-box re-test on the on-time-leaf base)
coda_v4slx = scan leaf, fixed offsets measured with GT (stereo 0, front 0), estimator off; for every CODa sequence except 10
coda_v4slg = coda_v4slxr + yolo_refine_cut_gated (11/12)
