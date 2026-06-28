"""Standalone evaluation of a trained checkpoint on the test split.

Recomputes the held-out metrics, regenerates diagnostic plots and (optionally)
re-derives optimal thresholds. Useful for re-evaluating a checkpoint without
re-running training.

Example:
    python validate.py --config configs/train.yaml \
        --checkpoint checkpoints/densenet121_baseline/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import torch

from src.dataset import build_dataloaders
from src.engine import Trainer
from src.losses import build_loss
from src.metrics import (
    compute_auroc,
    compute_classification_metrics,
    optimize_thresholds,
    plot_confusion_matrices,
    plot_per_class_auroc,
    plot_pr_curves,
    plot_roc_curves,
    write_metrics_markdown,
)
from src.models import create_model
from src.utils import (
    NIH_LABELS,
    ensure_dirs,
    get_device,
    load_checkpoint,
    load_config,
    load_json,
    save_json,
    seed_everything,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a trained checkpoint.")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument(
        "--thresholds", type=str, default=None,
        help="Optional thresholds JSON. If omitted, thresholds are re-optimised on val.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config["experiment"]["seed"], config["experiment"].get("deterministic", True))
    device = get_device()

    exp_name = config["experiment"]["name"]
    report_dir = Path(config["paths"]["report_dir"]) / exp_name / f"validate_{args.split}"
    log_dir = Path(config["paths"]["log_dir"]) / exp_name
    ensure_dirs(report_dir, log_dir)
    logger = setup_logger("validate", log_dir, filename="validate.log")

    data = build_dataloaders(config)
    model = create_model(
        config["model"]["name"],
        num_classes=len(NIH_LABELS),
        pretrained=False,
        dropout=config["model"]["dropout"],
    )
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    logger.info("Loaded checkpoint %s", args.checkpoint)

    criterion = build_loss(config["loss"], pos_weight=data.pos_weight)
    trainer = Trainer(model, torch.optim.AdamW(model.parameters(), lr=1e-4), criterion, device, amp=config["training"]["amp"])

    if args.thresholds is not None:
        thr_map = load_json(args.thresholds)
        thresholds = np.array([thr_map[name] for name in NIH_LABELS], dtype=np.float32)
        logger.info("Loaded thresholds from %s", args.thresholds)
    else:
        _, val_probs, val_targets = trainer.evaluate(data.val_loader, desc="Threshold search")
        thresholds = optimize_thresholds(val_targets, val_probs)
        save_json({n: float(thresholds[i]) for i, n in enumerate(NIH_LABELS)}, report_dir / "thresholds.json")
        logger.info("Re-optimised thresholds on validation split.")

    loader = data.test_loader if args.split == "test" else data.val_loader
    loss, probs, targets = trainer.evaluate(loader, desc=f"Eval {args.split}")
    auroc = compute_auroc(targets, probs, NIH_LABELS)
    cls = compute_classification_metrics(targets, probs, thresholds, NIH_LABELS)

    logger.info(
        "%s | loss %.4f | macro_auroc %.4f | micro_auroc %.4f | macro_f1 %.4f | micro_f1 %.4f",
        args.split, loss, auroc["macro_auroc"], auroc["micro_auroc"], cls["macro_f1"], cls["micro_f1"],
    )

    plot_per_class_auroc(auroc["per_class"], report_dir / "per_class_auroc.png")
    plot_roc_curves(targets, probs, NIH_LABELS, report_dir / "roc_curves.png")
    plot_pr_curves(targets, probs, NIH_LABELS, report_dir / "pr_curves.png")
    plot_confusion_matrices(targets, probs, thresholds, NIH_LABELS, report_dir / "confusion_matrices.png")
    write_metrics_markdown(auroc, cls, NIH_LABELS, report_dir / "metrics.md", title=f"{args.split.title()} metrics")
    save_json(
        {
            "split": args.split, "loss": loss,
            "macro_auroc": auroc["macro_auroc"], "micro_auroc": auroc["micro_auroc"],
            "macro_f1": cls["macro_f1"], "micro_f1": cls["micro_f1"],
        },
        report_dir / "summary.json",
    )
    logger.info("Reports written to %s", report_dir)


if __name__ == "__main__":
    main()
