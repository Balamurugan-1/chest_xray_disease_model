"""Training entry point for the NIH ChestX-ray14 baseline.

Runs the full pipeline: data loading, model/optimizer/scheduler/loss
construction, the epoch loop with AMP + gradient accumulation, early stopping,
checkpointing, threshold optimisation, final test-set evaluation and automatic
report generation.

Example:
    python train.py --config configs/train.yaml
    python train.py --config configs/train.yaml --resume checkpoints/<exp>/last.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from src.dataset import build_dataloaders, get_class_distribution
from src.engine import Trainer
from src.losses import build_loss
from src.metrics import (
    compute_auroc,
    compute_classification_metrics,
    optimize_thresholds,
    plot_confusion_matrices,
    plot_lr_schedule,
    plot_per_class_auroc,
    plot_pr_curves,
    plot_roc_curves,
    plot_training_curves,
    write_metrics_markdown,
)
from src.models import create_model
from src.reports import generate_gradcam_examples
from src.scheduler import build_scheduler
from src.utils import (
    CSVLogger,
    EarlyStopping,
    NIH_LABELS,
    count_parameters,
    ensure_dirs,
    flatten_config,
    get_device,
    load_checkpoint,
    load_config,
    save_checkpoint,
    save_config,
    save_json,
    seed_everything,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ChestX-ray14 classifier.")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from.")
    return parser.parse_args()


def build_optimizer(model: torch.nn.Module, opt_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Construct the optimizer from config (AdamW with weight decay)."""
    name = opt_cfg["name"].lower()
    if name != "adamw":
        raise ValueError(f"Unsupported optimizer '{name}'. Only 'adamw' is configured.")
    return torch.optim.AdamW(
        model.parameters(),
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg["weight_decay"],
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    exp_name = config["experiment"]["name"]
    seed = config["experiment"]["seed"]
    seed_everything(seed, deterministic=config["experiment"].get("deterministic", True))

    # Namespaced output directories.
    paths = config["paths"]
    ckpt_dir = Path(paths["checkpoint_dir"]) / exp_name
    log_dir = Path(paths["log_dir"]) / exp_name
    report_dir = Path(paths["report_dir"]) / exp_name
    output_dir = Path(paths["output_dir"]) / exp_name
    ensure_dirs(ckpt_dir, log_dir, report_dir, output_dir)

    logger = setup_logger("train", log_dir)
    logger.info("Experiment: %s | device: %s", exp_name, get_device())
    save_config(config, report_dir / "config.yaml")

    device = get_device()
    generator = torch.Generator().manual_seed(seed)

    # ---- Data -----------------------------------------------------------------
    data = build_dataloaders(config, generator=generator)
    logger.info(
        "Splits | train: %d  val: %d  test: %d",
        len(data.train_df), len(data.val_df), len(data.test_df),
    )
    save_json(get_class_distribution(data.train_df), report_dir / "train_class_distribution.json")

    # ---- Model / loss / optimizer / scheduler --------------------------------
    model = create_model(
        config["model"]["name"],
        num_classes=len(NIH_LABELS),
        pretrained=config["model"]["pretrained"],
        dropout=config["model"]["dropout"],
    )
    logger.info("Model: %s | trainable params: %d", config["model"]["name"], count_parameters(model))

    criterion = build_loss(config["loss"], pos_weight=data.pos_weight)
    optimizer = build_optimizer(model, config["optimizer"])
    steps_per_epoch = max(1, len(data.train_loader) // config["training"]["grad_accum_steps"])
    scheduler, granularity = build_scheduler(
        optimizer, config["scheduler"], config["training"]["epochs"], steps_per_epoch
    )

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

    # ---- Logging sinks --------------------------------------------------------
    writer = SummaryWriter(log_dir=str(log_dir / "tb"))
    writer.add_text("config", "```\n" + "\n".join(f"{k}: {v}" for k, v in flatten_config(config).items()) + "\n```")
    csv_logger = CSVLogger(log_dir / "metrics.csv")
    early_stopping = EarlyStopping(patience=config["training"]["early_stopping_patience"])
    monitor = config["training"]["monitor_metric"]

    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [], "macro_auroc": [], "micro_auroc": []
    }
    best_metric = -float("inf")
    best_epoch = 0
    start_epoch = 1

    # ---- Resume ---------------------------------------------------------------
    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location=device)
        trainer.load_state_dict(ckpt)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_metric = ckpt.get("best_metric", best_metric)
        best_epoch = ckpt.get("best_epoch", best_epoch)
        history = ckpt.get("history", history)
        logger.info("Resumed from %s at epoch %d", args.resume, start_epoch)

    # ---- Training loop --------------------------------------------------------
    epochs = config["training"]["epochs"]
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        train_loss = trainer.train_one_epoch(data.train_loader, epoch)
        val_loss, val_probs, val_targets = trainer.evaluate(data.val_loader, desc=f"Val epoch {epoch}")

        auroc = compute_auroc(val_targets, val_probs, NIH_LABELS)
        metric_value = {
            "macro_auroc": auroc["macro_auroc"],
            "micro_auroc": auroc["micro_auroc"],
        }.get(monitor, auroc["macro_auroc"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["macro_auroc"].append(auroc["macro_auroc"])
        history["micro_auroc"].append(auroc["micro_auroc"])

        elapsed = time.time() - epoch_start
        logger.info(
            "Epoch %d/%d | train_loss %.4f | val_loss %.4f | macro_auroc %.4f | "
            "micro_auroc %.4f | %.1fs",
            epoch, epochs, train_loss, val_loss,
            auroc["macro_auroc"], auroc["micro_auroc"], elapsed,
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("auroc/macro", auroc["macro_auroc"], epoch)
        writer.add_scalar("auroc/micro", auroc["micro_auroc"], epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        csv_logger.log({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "macro_auroc": auroc["macro_auroc"], "micro_auroc": auroc["micro_auroc"],
            "lr": optimizer.param_groups[0]["lr"], "seconds": elapsed,
        })

        improved = early_stopping.step(metric_value)
        checkpoint_state = {
            **trainer.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "history": history,
            "config": config,
        }
        save_checkpoint(checkpoint_state, ckpt_dir / "last.pt")

        if improved:
            best_metric = metric_value
            best_epoch = epoch
            checkpoint_state["best_metric"] = best_metric
            checkpoint_state["best_epoch"] = best_epoch
            save_checkpoint(checkpoint_state, ckpt_dir / "best.pt")
            logger.info("New best %s = %.4f (epoch %d)", monitor, best_metric, epoch)

        if early_stopping.should_stop:
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    writer.close()

    # ---- Load best model, optimise thresholds on val, evaluate on test --------
    best_ckpt = load_checkpoint(ckpt_dir / "best.pt", map_location=device)
    trainer.model.load_state_dict(best_ckpt["model"])
    logger.info("Loaded best model from epoch %d for final evaluation.", best_ckpt.get("best_epoch", best_epoch))

    _, val_probs, val_targets = trainer.evaluate(data.val_loader, desc="Threshold search")
    thresholds = optimize_thresholds(val_targets, val_probs)
    threshold_map = {name: float(thresholds[i]) for i, name in enumerate(NIH_LABELS)}
    save_json(threshold_map, output_dir / "thresholds.json")
    logger.info("Saved optimised thresholds to %s", output_dir / "thresholds.json")

    test_loss, test_probs, test_targets = trainer.evaluate(data.test_loader, desc="Test")
    test_auroc = compute_auroc(test_targets, test_probs, NIH_LABELS)
    test_cls = compute_classification_metrics(test_targets, test_probs, thresholds, NIH_LABELS)
    logger.info(
        "Test | loss %.4f | macro_auroc %.4f | micro_auroc %.4f | macro_f1 %.4f",
        test_loss, test_auroc["macro_auroc"], test_auroc["micro_auroc"], test_cls["macro_f1"],
    )

    # ---- Reports --------------------------------------------------------------
    plot_training_curves(history, report_dir / "training_curves.png")
    plot_lr_schedule(trainer.lr_history, report_dir / "lr_schedule.png")
    plot_per_class_auroc(test_auroc["per_class"], report_dir / "per_class_auroc.png")
    plot_roc_curves(test_targets, test_probs, NIH_LABELS, report_dir / "roc_curves.png")
    plot_pr_curves(test_targets, test_probs, NIH_LABELS, report_dir / "pr_curves.png")
    plot_confusion_matrices(test_targets, test_probs, thresholds, NIH_LABELS, report_dir / "confusion_matrices.png")
    write_metrics_markdown(test_auroc, test_cls, NIH_LABELS, report_dir / "test_metrics.md", title="Test-set metrics")

    summary = {
        "experiment": exp_name,
        "model": config["model"]["name"],
        "best_epoch": best_ckpt.get("best_epoch", best_epoch),
        "best_val_metric": {monitor: best_metric},
        "test": {
            "loss": test_loss,
            "macro_auroc": test_auroc["macro_auroc"],
            "micro_auroc": test_auroc["micro_auroc"],
            "macro_f1": test_cls["macro_f1"],
            "micro_f1": test_cls["micro_f1"],
        },
        "trainable_parameters": count_parameters(trainer.model),
        "hyperparameters": flatten_config(config),
    }
    save_json(summary, report_dir / "summary.json")

    # Grad-CAM examples on a handful of test images.
    try:
        generate_gradcam_examples(
            model=trainer.model,
            df=data.test_df,
            image_dir=config["data"]["image_dir"],
            image_size=config["data"]["image_size"],
            thresholds=thresholds,
            device=device,
            out_dir=report_dir / "gradcam",
            num_examples=8,
        )
        logger.info("Saved Grad-CAM examples to %s", report_dir / "gradcam")
    except Exception as exc:  # visualisation must never crash a finished run
        logger.warning("Grad-CAM generation skipped: %s", exc)

    logger.info("Done. Reports in %s", report_dir)


if __name__ == "__main__":
    main()
