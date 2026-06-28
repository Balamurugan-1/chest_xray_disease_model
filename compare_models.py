"""Phase 2: train and benchmark multiple backbones under identical settings.

Every architecture listed via ``--models`` is trained on the same data, with
the same augmentations, optimizer, scheduler, loss and number of epochs. The
only thing that changes is ``model.name``. Results are aggregated into a
comparison table (CSV + Markdown) covering accuracy and efficiency.

Example:
    python compare_models.py --config configs/train.yaml \
        --models densenet121 efficientnetv2_s convnext_tiny --epochs 10
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

from src.dataset import build_dataloaders
from src.engine import Trainer
from src.losses import build_loss
from src.metrics import compute_auroc, compute_classification_metrics, optimize_thresholds
from src.models import available_models, create_model
from src.scheduler import build_scheduler
from src.utils import (
    NIH_LABELS,
    count_parameters,
    ensure_dirs,
    get_device,
    load_config,
    save_json,
    seed_everything,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare multiple architectures.")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument(
        "--models", type=str, nargs="+",
        default=["densenet121", "efficientnetv2_s", "convnext_tiny"],
        help=f"Subset of: {available_models()}",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for all models.")
    return parser.parse_args()


@torch.no_grad()
def measure_inference_time(model: torch.nn.Module, device: torch.device, image_size: int, runs: int = 50) -> float:
    """Return mean single-image forward latency in milliseconds."""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(10):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(runs):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - start) / runs * 1000.0


def train_and_evaluate(
    model_name: str,
    config: Dict[str, Any],
    data,
    device: torch.device,
    logger,
) -> Dict[str, Any]:
    """Train a single model and return its benchmark row."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    model = create_model(
        model_name,
        num_classes=len(NIH_LABELS),
        pretrained=config["model"]["pretrained"],
        dropout=config["model"]["dropout"],
    )
    n_params = count_parameters(model)
    criterion = build_loss(config["loss"], pos_weight=data.pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["optimizer"]["lr"],
        weight_decay=config["optimizer"]["weight_decay"],
    )
    epochs = config["training"]["epochs"]
    steps_per_epoch = max(1, len(data.train_loader) // config["training"]["grad_accum_steps"])
    scheduler, granularity = build_scheduler(optimizer, config["scheduler"], epochs, steps_per_epoch)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
        scheduler_granularity=granularity,
        amp=config["training"]["amp"],
        grad_accum_steps=config["training"]["grad_accum_steps"],
        grad_clip_norm=config["optimizer"].get("grad_clip_norm"),
    )

    train_start = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = trainer.train_one_epoch(data.train_loader, epoch)
        logger.info("[%s] epoch %d/%d | train_loss %.4f", model_name, epoch, epochs, train_loss)
    train_time = time.time() - train_start

    _, val_probs, val_targets = trainer.evaluate(data.val_loader, desc=f"{model_name} val")
    thresholds = optimize_thresholds(val_targets, val_probs)
    _, test_probs, test_targets = trainer.evaluate(data.test_loader, desc=f"{model_name} test")
    auroc = compute_auroc(test_targets, test_probs, NIH_LABELS)
    cls = compute_classification_metrics(test_targets, test_probs, thresholds, NIH_LABELS)

    gpu_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    inf_ms = measure_inference_time(trainer.model, device, config["data"]["image_size"])

    return {
        "Model": model_name,
        "Parameters (M)": round(n_params / 1e6, 2),
        "Training Time (s)": round(train_time, 1),
        "Inference Time (ms)": round(inf_ms, 2),
        "Macro AUROC": round(auroc["macro_auroc"], 4),
        "Micro AUROC": round(auroc["micro_auroc"], 4),
        "Average F1": round(cls["macro_f1"], 4),
        "GPU Memory (MB)": round(gpu_mem_mb, 1),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    seed = config["experiment"]["seed"]
    device = get_device()

    report_dir = Path(config["paths"]["report_dir"]) / "comparison"
    log_dir = Path(config["paths"]["log_dir"]) / "comparison"
    ensure_dirs(report_dir, log_dir)
    logger = setup_logger("compare", log_dir, filename="compare.log")
    logger.info("Comparing models: %s", args.models)

    rows: List[Dict[str, Any]] = []
    for model_name in args.models:
        seed_everything(seed, config["experiment"].get("deterministic", True))
        generator = torch.Generator().manual_seed(seed)
        data = build_dataloaders(copy.deepcopy(config), generator=generator)
        logger.info("=== Training %s ===", model_name)
        row = train_and_evaluate(model_name, config, data, device, logger)
        rows.append(row)
        logger.info("Result: %s", row)
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows).sort_values("Macro AUROC", ascending=False).reset_index(drop=True)
    csv_path = report_dir / "model_comparison.csv"
    md_path = report_dir / "model_comparison.md"
    df.to_csv(csv_path, index=False)
    md = "# Model Comparison\n\n" + df.to_markdown(index=False) + "\n"
    md_path.write_text(md, encoding="utf-8")
    save_json(rows, report_dir / "model_comparison.json")

    logger.info("Comparison complete.\n%s", df.to_string(index=False))
    logger.info("Saved: %s and %s", csv_path, md_path)


if __name__ == "__main__":
    main()
