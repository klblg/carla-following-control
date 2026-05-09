# OVM-model 15-vehicle OVM vs Proposed evaluation

This folder contains a standalone OVM-model evaluation script for the project.
It imitates the uploaded OVM reference experiment structure:

- 15 vehicles on a straight single lane.
- Vehicle 2 is the upstream connected vehicle `q`.
- Vehicle 8 is the direct preceding vehicle `p`.
- Vehicle 9 is the controlled vehicle `h`.
- Baseline / No-Model: all 15 vehicles use OVM.
- Proposed / With-Model: vehicles 1-8 and 10-15 use OVM; only vehicle 9 uses the trained LSTM + dynamic-weight MLP + differentiable MPC after `change_time`.

The only difference between the two methods is whether vehicle 9 uses the model. Initial state, leader profile, OVM parameters, dynamics, time step, and metrics are kept the same.

## Placement

Put this folder under the project root:

```text
D:\Desktop\e2e\eval_ovm_model_experiment
```

Your project should already contain the trained controller checkpoint, for example:

```text
outputs\exp_e2e_dynamic_mpc_1s_lstm1_bs32\checkpoints\best.pt
```

The script also needs:

```text
outputs\processed_10s_rawdt\stats.json
```

because the online model input must use the same normalization as training.

## Run

```powershell
cd D:\Desktop\e2e
.\eval_ovm_model_experiment\run_ovm_model_fair.ps1
```

Or manually:

```powershell
python .\eval_ovm_model_experiment\scripts\eval_ovm_model_fair.py `
  --processed outputs\processed_10s_rawdt\following_samples.npz `
  --ckpt outputs\exp_e2e_dynamic_mpc_1s_lstm1_bs32\checkpoints\best.pt `
  --out outputs\eval_ovm_model_fair `
  --horizon 200 `
  --future-seconds 10 `
  --mpc-horizon 20 `
  --mpc-seconds 1 `
  --dt 0.05 `
  --total-time 106 `
  --change-time 15 `
  --initial-gap 5 `
  --scenarios constant,sine,brake,stop_go,abnormal `
  --device cuda
```

## Outputs

```text
outputs\eval_ovm_model_fair\
├─ summary_by_scenario.csv
├─ summary_overall.csv
├─ run_config.json
├─ csv\
│  ├─ constant_baseline_timeseries.csv
│  ├─ constant_proposed_timeseries.csv
│  └─ ...
└─ figures\
   ├─ constant\
   │  ├─ spatial_temporal_speed_colored.png
   │  ├─ velocity_overview_q_p_h.png
   │  ├─ controlled_vehicle_curves.png
   │  ├─ proposed_dynamic_weights_prediction.png
   │  ├─ speed_heatmap_baseline.png
   │  └─ speed_heatmap_proposed.png
   └─ summary_heatmaps\
      ├─ raw_metrics_baseline.png
      ├─ raw_metrics_proposed.png
      └─ improvement_proposed_vs_ovm_baseline.png
```

## Main metrics

The script reports OVM-model traffic smoothing and safety metrics:

- speed standard-deviation ratio `speed_std_ratio_h_over_p`
- speed RMSE between vehicle 9 and vehicle 8
- acceleration RMS of vehicle 9
- jerk RMS of vehicle 9
- minimum gap between vehicle 8 and 9
- gap violation rate
- minimum TTC
- TTC violation rate
- collision flag

Positive values in `improvement_proposed_vs_ovm_baseline.png` mean the proposed method improves over the OVM baseline.
