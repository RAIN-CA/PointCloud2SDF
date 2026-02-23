/home/dion/isaacsim/workplace/isaacLab/isaaclab.sh -p /home/dion/isaacsim/workplace/E2ESDF/scripts/collect_multi_laser_scan_dataset.py --headless \
  --out_root /home/dion/ssd2/e2esdf --dataset_name dataset_80gb_B_obslabel \
  --num_scenes 200 --num_positions 40 --num_yaws 5 \
  --seed 0 \
  --radius 25.0 --tile_size 5.0 --free_tile_ratio 0.25 --obstacles_per_tile 4 --min_gap 0.4 \
  --ray_alignment yaw --max_distance 80.0 --sensor_height 1.2 \
  --bev_half_extent 12.0 --bev_res 0.2 --safe_sat 2.0 --robot_half 0.5 \
  --filter_ground --ground_use_sensor_z \
  --ground_pctl 2.0 --ground_margin 0.05 --ground_min_keep 2000