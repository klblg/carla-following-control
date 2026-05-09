# Run from project root, for example:
#   cd D:\Desktop\e2e
#   .\eval_ovm_model_experiment\run_ovm_model_fair.ps1

python .\eval_ovm_model_experiment\scripts\eval_ovm_model_fair.py `
  --processed outputs\processed_10s_rawdt\following_samples.npz `
  --ckpt outputs\exp_e2e_dynamic_mpc_1s_lstm1_bs32\checkpoints\best.pt `
  --out outputs\eval_ovm_model_fair `
  --horizon 200 `
  --future-seconds 10 `
  --mpc-horizon 20 `
  --mpc-seconds 1 `
  --hidden 96 `
  --lstm-layers 1 `
  --dt 0.05 `
  --total-time 106 `
  --change-time 15 `
  --initial-gap 5 `
  --scenarios constant,sine,brake,stop_go,abnormal `
  --device cuda
