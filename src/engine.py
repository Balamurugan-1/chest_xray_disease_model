"""Training and evaluation loops.

The :class:`Trainer` encapsulates a single epoch of training and a full
validation pass. It implements mixed precision (AMP), gradient accumulation,
gradient clipping and step/epoch-granular LR scheduling — none of which depend
on the model architecture.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import AverageMeter


class Trainer:
    """Orchestrates training/validation for one model.

    Args:
        model: The network to train.
        optimizer: Optimizer instance.
        criterion: Loss module operating on logits.
        device: Target device.
        scheduler: Optional LR scheduler.
        scheduler_granularity: ``"step"`` or ``"epoch"``.
        amp: Enable automatic mixed precision.
        grad_accum_steps: Number of micro-batches per optimizer step.
        grad_clip_norm: Max gradient norm (None disables clipping).
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device,
        scheduler: Optional[LRScheduler] = None,
        scheduler_granularity: str = "epoch",
        amp: bool = True,
        grad_accum_steps: int = 1,
        grad_clip_norm: Optional[float] = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion.to(device)
        self.device = device
        self.scheduler = scheduler
        self.scheduler_granularity = scheduler_granularity
        self.amp = amp and device.type == "cuda"
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.grad_clip_norm = grad_clip_norm
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.lr_history: List[float] = []

    def _current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def train_one_epoch(self, loader: DataLoader, epoch: int) -> float:
        """Run a single training epoch and return the average loss."""
        self.model.train()
        loss_meter = AverageMeter()
        self.optimizer.zero_grad(set_to_none=True)

        progress = tqdm(loader, desc=f"Train epoch {epoch}", leave=False)
        for step, batch in enumerate(progress):
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)
                loss = loss / self.grad_accum_steps

            self.scaler.scale(loss).backward()

            is_step_boundary = (step + 1) % self.grad_accum_steps == 0
            is_last_batch = (step + 1) == len(loader)
            if is_step_boundary or is_last_batch:
                if self.grad_clip_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None and self.scheduler_granularity == "step":
                    self.scheduler.step()
                self.lr_history.append(self._current_lr())

            loss_meter.update(loss.item() * self.grad_accum_steps, n=images.size(0))
            progress.set_postfix(loss=f"{loss_meter.avg:.4f}", lr=f"{self._current_lr():.2e}")

        if self.scheduler is not None and self.scheduler_granularity == "epoch":
            self.scheduler.step()
        return loss_meter.avg

    @torch.no_grad()
    def evaluate(
        self, loader: DataLoader, desc: str = "Validate"
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Run evaluation, returning ``(avg_loss, probs, targets)``.

        ``probs`` and ``targets`` are ``NxC`` NumPy arrays.
        """
        self.model.eval()
        loss_meter = AverageMeter()
        all_probs: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        progress = tqdm(loader, desc=desc, leave=False)
        for batch in progress:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            probs = torch.sigmoid(logits.float())
            loss_meter.update(loss.item(), n=images.size(0))
            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            progress.set_postfix(loss=f"{loss_meter.avg:.4f}")

        probs = np.concatenate(all_probs, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        return loss_meter.avg, probs, targets

    def state_dict(self) -> Dict[str, object]:
        """Return resumable state (model/optimizer/scheduler/scaler)."""
        state: Dict[str, object] = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        if self.scheduler is not None:
            state["scheduler"] = self.scheduler.state_dict()
        return state

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore trainer state for resuming."""
        self.model.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        if self.scheduler is not None and "scheduler" in state:
            self.scheduler.load_state_dict(state["scheduler"])
