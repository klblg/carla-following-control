# Adaptive Smooth Following — 10s Prediction Raw-0.05s Version

本版本默认采用：过去 5s 的上游车辆速度，预测未来 10s 的前车速度。
注意：原始 CARLA 数据每一步是 **0.05s**。因此未来 10s 必须使用 `horizon=200`，处理后应看到 `vp_ref.shape=(样本数, 201)`、`a_ref.shape=(样本数, 200)`。

推荐预处理命令：

```powershell
python scripts/prepare_data.py --data data.zip --out outputs\processed_10s_rawdt --past-seconds 5 --future-seconds 10 --horizon 200 --raw-dt 0.05 --sample-stride 5
python scripts/inspect_processed.py --processed outputs\processed_10s_rawdt\following_samples.npz
```

训练预测器：

```powershell
python scripts/train_predictor.py --processed outputs\processed_10s_rawdt\following_samples.npz --out outputs\exp_predictor_10s_rawdt --horizon 200 --epochs 60 --batch-size 32 --device cuda
```

训练外层控制器：

```powershell
python scripts/train.py --processed outputs\processed_10s_rawdt\following_samples.npz --out outputs\exp_e2e_dynamic_mpc_10s_rawdt --predictor-ckpt outputs\exp_predictor_10s_rawdt\checkpoints\best_predictor.pt --future-seconds 10 --horizon 200 --epochs 80 --batch-size 16 --device cuda
```

---

# 基于上游网联车预测与动态权重可微 MPC 的纵向跟驰控制代码

本版本按最新符号和训练逻辑整理：

```text
V_q^{past} -> \hat V_p -> v_pref -> MLP dynamic-weight Differentiable MPC -> a_h^*
```

核心要求已经统一：

1. 前车统一用 `p`，自车统一用 `h`，上游网联车统一用 `m`。
2. MPC 不再直接跟踪 `\hat v_{p,k}`，而是先由预测前车速度构造安全参考速度 `v_pref`。
3. 动态权重为 `[w_v, w_a, w_delta_a, w_f]`，不再使用旧的 `w_d` 和 `w_T`。
4. 外层控制训练只有加速度模仿损失；预测损失只在 `scripts/train_predictor.py` 单独训练预测模块时使用。
5. 默认 PyTorch MPC 通过 `torch.linalg.solve` 求解二次型，因此控制损失可以反向传播到动态权重网络，也可以继续反向传播到速度预测模块。

---

## 1. 车辆与数据字段映射

| 论文符号 | CSV 字段 | 含义 |
|---|---|---|
| `m` | `veh2` | 上游网联车 |
| `p` | `veh8` | 自车直接前车 / preceding vehicle |
| `h` | `veh9` | 自车 / host vehicle |
| `S_p-S_h` | `gap_front_ego` | 前车与自车间距 |
| `v_m` | `veh2_v` | 上游网联车速度 |
| `v_p` | `veh8_v` | 前车速度 |
| `v_h` | `veh9_v` | 自车速度 |
| `a_h` | `veh9_a_fd` | 自车实际/人工加速度标签 |

---

## 2. 工程结构

```text
adaptive_smooth_following/
├─ scripts/
│  ├─ prepare_data.py        # 从 data.zip 生成训练样本
│  ├─ train_predictor.py     # 单独训练速度预测器，使用预测损失
│  ├─ train.py               # 外层控制训练，只使用模仿损失
│  └─ evaluate.py            # 评估并画图
├─ src/
│  ├─ data.py                # 数据读取、去重、清洗、窗口构造
│  ├─ models.py              # LSTM 速度预测器 + MLP 动态权重模块 + MPC 总模型
│  ├─ torch_mpc.py           # 默认可微 MPC/QP 优化层，纯 PyTorch，可反向传播
│  ├─ optlayer_mpc.py        # 保留的 OptLayer/CasADi 风格代码，可做消融说明
│  ├─ losses.py              # 外层模仿损失；预测/安全只做监控
│  └─ metrics.py             # RMSE、MAE、delta-a、min gap 等指标
├─ tests/
│  ├─ smoke_forward.py       # 前向形状测试
│  └─ smoke_backward.py      # 反向传播测试
├─ requirements.txt
└─ requirements_optlayer.txt
```

---

## 3. MPC 数学形式

状态使用物理量：

```text
state = [S_p - S_h, v_h, v_p, v_p - v_h]
```

预测器输出：

```text
V_q^{past} -> \hat V_p = [\hat v_{p,0}, ..., \hat v_{p,N}]
```

MPC 内部先计算安全参考速度：

```text
v_pref = clip((d_0 + Δt * Σ_k \hat v_{p,k} - d_min) / (N Δt), v_min, v_max)
```

其中 `d_0 = S_p - S_h`。

控制目标函数为：

```text
J = Σ_{k=0}^{N-1} [
      w_v (v_{h,k} - v_pref)^2
    + w_a a_k^2
    + w_delta_a (a_k - a_{k-1})^2
  ] / N
  + w_f (v_{h,N} - v_pref)^2
```

MLP 动态权重模块输出：

```text
w = [w_v, w_a, w_delta_a, w_f]
```

车辆纵向 rollout：

```text
S_{h,k+1} = S_{h,k} + v_{h,k} Δt + 0.5 a_k Δt^2
v_{h,k+1} = v_{h,k} + a_k Δt
S_{p,k+1} = S_{p,k} + \hat v_{p,k} Δt
```

代码中用间距形式更新：

```text
d_{k+1} = d_k + Δt(\hat v_{p,k} - v_{h,k}) - 0.5 a_k Δt^2
```

---

## 4. 安装环境

```bash
conda create -n follow_mpc python=3.12 -y
conda activate follow_mpc
pip install -r requirements.txt
```

如果要跑 CasADi/OptLayer 版本，再安装：

```bash
pip install -r requirements_optlayer.txt
```

---

## 5. 数据预处理

Windows PowerShell：

```powershell
python scripts/prepare_data.py `
  --data D:\path\to\data.zip `
  --out outputs/processed `
  --sample-stride 5
```

Linux/macOS：

```bash
python scripts/prepare_data.py \
  --data /path/to/data.zip \
  --out outputs/processed \
  --sample-stride 5
```

快速调试：

```bash
python scripts/prepare_data.py --data /path/to/data.zip --out outputs/processed_debug --max-files 2 --sample-stride 50
```

输出：

```text
outputs/processed/following_samples.npz
outputs/processed/stats.json
outputs/processed/preprocess_summary.json
```

---

## 6. 单独训练速度预测模块

这一阶段才使用预测损失：

```text
L_pred = MSE(\hat V_p, V_p)
```

命令：

```bash
python scripts/train_predictor.py \
  --processed outputs/processed/following_samples.npz \
  --out outputs/exp_predictor \
  --epochs 60 \
  --batch-size 128 \
  --device cuda
```

CPU：

```bash
python scripts/train_predictor.py --processed outputs/processed/following_samples.npz --out outputs/exp_predictor --epochs 60 --batch-size 128 --device cpu
```

保存：

```text
outputs/exp_predictor/checkpoints/best_predictor.pt
```

---

## 7. 外层控制训练：只有模仿损失

外层控制训练不包含预测损失，损失函数只有：

```text
L_outer = MSE(a_h^*, a_h^{demo})
```

直接端到端训练：

```bash
python scripts/train.py \
  --processed outputs/processed/following_samples.npz \
  --out outputs/exp_e2e_dynamic_mpc \
  --epochs 80 \
  --batch-size 64 \
  --device cuda
```

使用已单独训练好的预测器初始化，然后继续让模仿损失反传到预测器：

```bash
python scripts/train.py \
  --processed outputs/processed/following_samples.npz \
  --out outputs/exp_e2e_from_pretrained_predictor \
  --predictor-ckpt outputs/exp_predictor/checkpoints/best_predictor.pt \
  --epochs 80 \
  --batch-size 64 \
  --device cuda
```

使用已单独训练好的预测器初始化，并冻结预测器，只训练MLP 动态权重模块：

```bash
python scripts/train.py \
  --processed outputs/processed/following_samples.npz \
  --out outputs/exp_frozen_predictor_dynamic_mpc \
  --predictor-ckpt outputs/exp_predictor/checkpoints/best_predictor.pt \
  --freeze-predictor \
  --epochs 80 \
  --batch-size 64 \
  --device cuda
```

训练日志里的 `speed_loss_monitor` 只是监控，不参与外层 `loss.backward()`。

---

## 8. 评估与画图

```bash
python scripts/evaluate.py \
  --processed outputs/processed/following_samples.npz \
  --ckpt outputs/exp_e2e_dynamic_mpc/checkpoints/best.pt \
  --out outputs/exp_e2e_dynamic_mpc/eval
```

输出：

```text
metrics.json
example_0_front_speed.png
example_0_acceleration.png
example_0_rollout.png
```

主要指标：

| 指标 | 含义 |
|---|---|
| `vp_rmse` | 网络预测 `\hat V_p` 与真实 `V_p` 的误差 |
| `acc_rmse` | MPC 输出加速度与人工/实际加速度的误差 |
| `delta_a_rms` | 加速度变化平滑性 |
| `min_gap` | rollout 中最小车距 |
| `mean_v_pref` | MPC 内部安全参考速度 |
| `safety_violation_mean` | `max(0, d_min-d)` 的平均值 |
| `mean_weights_wv_wa_wdeltaa_wf` | 动态权重平均值 |

---

## 9. 消融实验

固定权重 MPC：

```bash
python scripts/train.py \
  --processed outputs/processed/following_samples.npz \
  --out outputs/abl_fixed_weight \
  --fixed-weights 1,0.1,0.5,2 \
  --epochs 80 \
  --batch-size 64
```

使用真实前车未来速度作为 oracle 上界：

```bash
python scripts/train.py \
  --processed outputs/processed/following_samples.npz \
  --out outputs/abl_gt_vp \
  --use-gt-vp \
  --epochs 80 \
  --batch-size 64
```

推荐主表：

| 实验 | MPC 输入速度 | MPC 权重 | 外层损失 |
|---|---|---|---|
| Fixed-MPC | `\hat V_p` | 固定 `[w_v,w_a,w_delta_a,w_f]` | 加速度模仿 |
| Dynamic-MPC | `\hat V_p` | 动态权重 | 加速度模仿 |
| Pretrain+Dynamic-MPC | 预训练 `\hat V_p` | 动态权重 | 加速度模仿 |
| Frozen-Predictor-MPC | 冻结预训练 `\hat V_p` | 动态权重 | 加速度模仿 |
| Oracle-Dynamic-MPC | 真实 `V_p` | 动态权重 | 加速度模仿 |

---

## 10. 快速测试

```bash
python tests/smoke_forward.py
python tests/smoke_backward.py
```

`smoke_backward.py` 会检查外层模仿损失是否能反向传播到：

```text
encoder
front_speed_head
weight_head
```

---

## 11. 论文表述建议

```text
本文首先单独训练上游网联车历史速度到前车未来速度的预测模块，以获得具有基本交通扰动预测能力的速度预测器。随后，在外层控制训练阶段，预测模块、动态权重生成模块和可微 MPC 层被连接为完整计算图。外层损失只采用自车加速度模仿损失，不再加入速度预测损失。预测误差仅作为监控指标和单独预测模块训练目标。由于 MPC 层由可微二次规划实现，模仿损失可以通过 MPC 解反向传播至动态权重网络，并可继续传播至速度预测模块，从而实现预测—权重生成—控制的一体化优化。
```

## Logging and progress display

This version writes detailed logs while training so long 10-second horizon runs do not look frozen.

Predictor training writes:

```text
outputs/exp_predictor_10s_lstm/train_predictor.log
```

Controller training writes:

```text
outputs/exp_e2e_dynamic_mpc_10s_lstm/train.log
```

Useful options:

```powershell
--log-every 25      # print one batch-level log every 25 batches
--no-progress       # disable tqdm progress bars, useful in terminals that render progress bars poorly
```

Example:

```powershell
python scripts/train_predictor.py --processed outputs\processed_10s_rawdt\following_samples.npz --out outputs\exp_predictor_10s_lstm --horizon 200 --epochs 60 --batch-size 32 --device cuda --log-every 50
```

```powershell
python scripts/train.py --processed outputs\processed_10s_rawdt\following_samples.npz --out outputs\exp_e2e_dynamic_mpc_10s_lstm --predictor-ckpt outputs\exp_predictor_10s_lstm\checkpoints\best_predictor.pt --future-seconds 10 --horizon 200 --epochs 80 --batch-size 16 --device cuda --log-every 25
```
