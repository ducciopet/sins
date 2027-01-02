coda_v4slx = scan leaf, fixed offsets measured with GT (stereo 0, front 0), estimator off; for every CODa sequence except 10
coda_v4slg = coda_v4slxr + yolo_refine_cut_gated (11/12)
coda_v8ps = coda_v4slg + pair_split_min_length 1.05 m (19/12; detector pair split, tracker = G0)
coda_v8ps2 = coda_v8ps + pair_split_moving_radius 0.8 m (19/12; cut only at a moving track)
coda_v10vb = coda_v8ps2 + track_vehicle_box (23/12; published vehicle boxes completed, output only)
coda_v11vl = coda_v10vb + track_vehicle_box_fit, _reach, _unite (23/12; output only)
coda_v12ml = coda_v11vl + track_vehicle_min_length 1.0 m (23/12; output only)
coda_v13oc = coda_v12ml + track_occupied_share 0.8 (24/12; output only; tracker listens to /sins/lidar/above_ground)
coda_v14bh = coda_v13oc + track_bike_max_height 1.5 m (24/12; output only)
coda_v17sp = coda_v14bh + sampling_by_position (static_structures), YOLO warmup + pending_frames 3, fusion_camera_wait, depth_pair_by_stamp, depth_cloud_reliable, depth_from_image, static_structures_min_age 0.08, state_at_stamp, marker_data_stamp, ground_grid_camera_min_age 0.08 (25/12; development base from 25/12: repeatable runs)
coda_v19pb = coda_v17sp + track_points_by_box (27/12; the motion vote gets its points by design)
coda_v21cl = coda_v19pb + lidar_point_time, camera_time_offset_auto, fusion_camera_to_lidar, track_publish_at_stamp (29/12; the LiDAR object stays where it was measured, camera objects are brought to its instant, only the published box goes to the stamp); for the windows with the scans at their true instant: no lidar_time_offset
coda_v22cr = coda_v21cl + track_class_recognition_min_share 0.1 (29/12; a class is held in the memory of its place, and out of the images, only if YOLO recognised the object in at least 1 of 10 looks, from 10 looks on)
coda_v26io = coda_v22cr + yolo_leaf_sync_image_offset, yolo2d_image_offset (30/12; after the online measurement of a camera's offset the detections and masks are taken at the same real instant as the depth of their shot)
1/1/2027: copy of coda_v26io with track_disocclusion_natural_lift true (tracker.yaml).
