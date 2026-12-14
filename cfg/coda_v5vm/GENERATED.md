coda_v5vm = coda_v4slg + track_vehicle_memory (defaults: car/truck/bus, 20 views, q 0.8, margin 0.3, dup 3 ticks) (14/12)
coda_v4slx = scan leaf, fixed offsets measured with GT (stereo 0, front 0), estimator off; for every CODa sequence except 10
coda_v4slg = coda_v4slxr + yolo_refine_cut_gated (11/12)
