"""Utility helpers: configuration, reproducibility, logging and checkpoints.

This module centralises cross-cutting concerns so the rest of the codebase
stays focused on modelling logic. Nothing here depends on a specific model
architecture.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

# Canonical NIH ChestX-ray14 label set (14 pathologies). "No Finding" is handled
# implicitly as the absence of all pathologies and is therefore not a column.
NIH_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
def load_config(config_path: str | os.PathLike) -> Dict[str, Any]:
    """Load a YAML configuration file into a nested dictionary."""
    with open(config_path, "r", encoding="utf-8") as handle:
        config: Dict[str, Any] = yaml.safe_load(handle)
    return config


def save_config(config: Dict[str, Any], path: str | os.PathLike) -> None:
    """Persist a configuration dictionary back to YAML."""
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, default_flow_style=False, sort_keys=False)


def flatten_config(config: Dict[str, Any], parent_key: str = "") -> Dict[str, Any]:
    """Flatten a nested config into ``{"a.b.c": value}`` form for logging."""
    items: Dict[str, Any] = {}
    for key, value in config.items():
        new_key = f"{parent_key}.{key}" if parent_key else key
        if isinstance(value, dict):
            items.update(flatten_config(value, new_key))
        else:
            items[new_key] = value
    return items


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, Torch and CUDA for reproducible runs.

    When ``deterministic`` is true, cuDNN is forced into deterministic mode and
    deterministic algorithm enforcement is enabled. This trades a small amount
    of speed for exact reproducibility.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Required for some deterministic CUDA kernels.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):
            # Older torch versions or unsupported ops: fall back gracefully.
            pass
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - signature fixed by DataLoader
    """Per-worker seeding hook for DataLoader determinism."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
def setup_logger(name: str, log_dir: str | os.PathLike, filename: str = "run.log") -> logging.Logger:
    """Create a logger that writes both to stdout and to a file."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(Path(log_dir) / filename, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


class CSVLogger:
    """Minimal append-only CSV metric logger.

    Header is written lazily on the first record so callers do not need to
    declare fields up front.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: Optional[List[str]] = None

    def log(self, row: Dict[str, Any]) -> None:
        """Append a row of metrics, writing the header if needed."""
        write_header = False
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            write_header = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in self._fieldnames})


# -----------------------------------------------------------------------------
# Checkpointing
# -----------------------------------------------------------------------------
def save_checkpoint(state: Dict[str, Any], path: str | os.PathLike) -> None:
    """Save a training checkpoint atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path: str | os.PathLike, map_location: Optional[str | torch.device] = None) -> Dict[str, Any]:
    """Load a checkpoint dictionary from disk."""
    return torch.load(path, map_location=map_location or "cpu", weights_only=False)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    """Serialize an object to a pretty-printed JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)


def load_json(path: str | os.PathLike) -> Any:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class EarlyStopping:
    """Early stopping on a monitored metric (assumed: higher is better).

    Attributes:
        patience: Number of epochs with no improvement before stopping.
        min_delta: Minimum change to qualify as an improvement.
    """

    patience: int = 6
    min_delta: float = 0.0
    best: float = field(default=-float("inf"))
    counter: int = 0
    should_stop: bool = False

    def step(self, metric: float) -> bool:
        """Update state with the latest metric; return True if improved."""
        if metric > self.best + self.min_delta:
            self.best = metric
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


class AverageMeter:
    """Tracks a running average of a scalar value."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def ensure_dirs(*dirs: str | os.PathLike) -> None:
    """Create each directory (and parents) if it does not exist."""
    for directory in dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)
