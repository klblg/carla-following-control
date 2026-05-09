from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any
import json
from pathlib import Path


@dataclass
class DataConfig:
    # 原始 CARLA 采样步长：0.05 s
    raw_dt: float = 0.05
    # 过去 5 s 的上游网联车速度 V_m^{past}
    past_seconds: float = 5.0
    # 预测未来 10 s 的前车速度 \hat{V}_p
    future_seconds: float = 10.0
    # MPC 控制步数 N。原始数据每帧 0.05s；未来 10s 对应 200 步。
    horizon: int = 200
    # 从连续数据中抽样的间隔，单位为原始帧；5 表示每 0.25 s 取一个训练样本，不改变预测步长
    sample_stride: int = 5
    # 清洗阈值
    min_gap: float = 1.0
    max_abs_acc: float = 8.0

    @property
    def past_frames(self) -> int:
        return int(round(self.past_seconds / self.raw_dt))

    @property
    def future_stride(self) -> int:
        return max(1, int(round((self.future_seconds / self.horizon) / self.raw_dt)))

    @property
    def mpc_dt(self) -> float:
        return self.raw_dt * self.future_stride


@dataclass
class MPCConfig:
    horizon: int = 200
    dt: float = 0.05
    d_min: float = 5.0
    tau: float = 1.2  # reserved for experiments; current MPC uses d_min for safety monitoring
    a_min: float = -5.0
    a_max: float = 3.0
    v_min: float = 0.0
    v_max: float = 20.0
    pgd_iters: int = 16
    pgd_step: float = 0.035


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-5
    # 外层训练目标只使用自车加速度模仿损失。
    # speed/gap 相关量只在日志与评估中作为监控指标，不参与反向优化目标。
    grad_clip: float = 5.0
    device: str = "auto"


@dataclass
class ModelConfig:
    hidden: int = 96
    # Prediction module uses LSTM. Keep gru_layers only for backward compatibility
    # with older checkpoints/configs that were saved before the GRU->LSTM change.
    lstm_layers: int = 1
    gru_layers: int | None = None
    dropout: float = 0.05
    v_max: float = 20.0

    @property
    def rnn_layers(self) -> int:
        return self.lstm_layers if self.lstm_layers is not None else (self.gru_layers or 1)


def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dataclass_to_dict(x) -> Dict[str, Any]:
    return asdict(x)
