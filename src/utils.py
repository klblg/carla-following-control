from __future__ import annotations

import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logger(out_dir: str | Path, name: str = "train", filename: str | None = None) -> logging.Logger:
    """Create a console + file logger.

    The logger is safe to call multiple times: existing handlers are removed first,
    which avoids duplicated lines when scripts are relaunched in the same process.
    """
    out_dir = ensure_dir(out_dir)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if filename is None:
        filename = f"{name}.log"
    file_handler = logging.FileHandler(out_dir / filename, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.info("log file: %s", out_dir / filename)
    logger.info("start time: %s", datetime.now().isoformat(timespec="seconds"))
    return logger


def log_cuda_info(logger: logging.Logger, device: torch.device) -> None:
    logger.info("device=%s", device)
    if device.type == "cuda" and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        logger.info(
            "cuda device: %s | capability=%s.%s | total_memory=%.2f GB",
            props.name,
            props.major,
            props.minor,
            props.total_memory / (1024 ** 3),
        )
        logger.info("torch=%s | cuda_runtime=%s", torch.__version__, torch.version.cuda)
