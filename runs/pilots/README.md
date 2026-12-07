# Pilot experiments (12 Nov 2026)

* `p1_yolov8n_50ep_test.json` - Exp A settings, but 50 epochs instead of 15
  (`runs/train/pilot_yolov8n_raw_50ep`). Test split, Ultralytics val (conf 0.001, IoU 0.7).
  Result: 70.92 mAP50 / 44.43 mAP50-95 vs 70.14 / 44.68 for the 15-epoch Exp A -> no gain from longer training.
* `p2_joint_loop_identity_val_history.json` - the custom training loop of the old Exp G
  (`src/detection/joint_train.py`: no warmup, no EMA, no gradient clipping), started from Exp A's weights,
  with the DCE replaced by an identity (no enhancement). Validation mAP per epoch (epoch 0 = before training).
  mAP50 drops from 69.0 to 56.8 after one epoch -> the loop itself, not the DCE, caused Exp G's low score.
  Script: `pilot_joint_loop.py --mode identity --epochs-run 5`.
