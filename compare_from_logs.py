"""Compare already-trained experiments **from their logs** (no retraining).

Reads each experiment's ``reports/<exp>/summary.json`` and ``test_metrics.md``
plus ``logs/<exp>/metrics.csv`` to assemble an accuracy/efficiency comparison.
Inference latency and peak GPU memory are not recorded during training, so they
are measured here with a short forward-pass benchmark on the loaded checkpoint
(inference only — no epochs are trained).

Outputs (under ``reports/comparison/``):
  * ``model_comparison.csv`` / ``.md`` / ``.json`` — the comparison table
  * ``cmp_summary_metrics.png``  — macro/micro AUROC and F1 bars
  * ``cmp_per_class_auroc.png``  — grouped per-class AUROC bars
  * ``cmp_val_auroc_curves.png`` — validation macro AUROC vs epoch
  * ``cmp_efficiency.png``       — params vs AUROC (bubble = latency)
  * ``cmp_cost_bars.png``        — training time and latency bars

Example:
    .venv/Scripts/python compare_from_logs.py \
        --experiments densenet121_baseline efficientnetv2_s_baseline
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import NIH_LABELS, load_config, load_json, save_json

_ROW_RE = re.compile(r"^\|\s*([A-Za-z_]+)\s*\|(.+)\|\s*$")


@dataclass
class Experiment:
    """All comparison data gathered for a single trained run."""

    name: str
    model: str
    params: int
    best_epoch: int
    test: Dict[str, float]
    per_class_auroc: Dict[str, float]
    per_class_f1: Dict[str, float]
    val_auroc_curve: List[float] = field(default_factory=list)
    epoch_seconds: List[float] = field(default_factory=list)
    latency_ms: float = float("nan")
    throughput_ips: float = float("nan")
    gpu_mem_mb: float = float("nan")

    @property
    def total_train_time(self) -> float:
        return float(sum(self.epoch_seconds))

    @property
    def epochs_run(self) -> int:
        return len(self.epoch_seconds)


def parse_per_class_metrics(md_path: Path) -> tuple[Dict[str, float], Dict[str, float]]:
    """Parse per-class AUROC and F1 from a ``test_metrics.md`` table."""
    auroc: Dict[str, float] = {}
    f1: Dict[str, float] = {}
    for line in md_path.read_text(encoding="utf-8").splitlines():
        match = _ROW_RE.match(line.strip())
        if not match:
            continue
        cls = match.group(1)
        if cls not in NIH_LABELS:
            continue
        cells = [c.strip() for c in match.group(2).split("|")]
        auroc[cls] = float("nan") if cells[0] == "n/a" else float(cells[0])
        f1[cls] = float(cells[3])
    return auroc, f1


def load_experiment(name: str, report_root: Path, log_root: Path) -> Experiment:
    """Collect all log-derived data for one experiment."""
    summary = load_json(report_root / name / "summary.json")
    auroc, f1 = parse_per_class_metrics(report_root / name / "test_metrics.md")

    val_curve: List[float] = []
    epoch_seconds: List[float] = []
    metrics_csv = log_root / name / "metrics.csv"
    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv)
        val_curve = df["macro_auroc"].tolist()
        if "seconds" in df.columns:
            epoch_seconds = df["seconds"].tolist()

    return Experiment(
        name=name,
        model=summary.get("model", name),
        params=int(summary.get("trainable_parameters", 0)),
        best_epoch=int(summary.get("best_epoch", 0)),
        test=summary.get("test", {}),
        per_class_auroc=auroc,
        per_class_f1=f1,
        val_auroc_curve=val_curve,
        epoch_seconds=epoch_seconds,
    )


def benchmark_inference(
    exp: Experiment,
    checkpoint_dir: Path,
    image_size: int,
    dropout: float,
    batch_size: int = 32,
    runs: int = 50,
) -> None:
    """Measure single-image latency, batch throughput and peak GPU memory.

    Loads the trained weights and runs forward passes only; no training occurs.
    Silently leaves NaN values if torch/checkpoint are unavailable.
    """
    try:
        import torch

        from src.models import create_model
    except Exception:
        return

    ckpt_path = checkpoint_dir / exp.name / "best.pt"
    if not ckpt_path.exists():
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(exp.model, num_classes=len(NIH_LABELS), pretrained=False, dropout=dropout)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    with torch.no_grad():
        single = torch.randn(1, 3, image_size, image_size, device=device)
        batch = torch.randn(batch_size, 3, image_size, image_size, device=device)
        for _ in range(10):
            model(single)
        if device.type == "cuda":
            torch.cuda.synchronize()

        import time

        start = time.time()
        for _ in range(runs):
            model(single)
        if device.type == "cuda":
            torch.cuda.synchronize()
        exp.latency_ms = (time.time() - start) / runs * 1000.0

        start = time.time()
        for _ in range(runs):
            model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_time = (time.time() - start) / runs
        exp.throughput_ips = batch_size / batch_time

    if device.type == "cuda":
        exp.gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def plot_summary_metrics(experiments: List[Experiment], out_path: Path) -> None:
    """Grouped bars for macro/micro AUROC and macro/micro F1."""
    metrics = ["macro_auroc", "micro_auroc", "macro_f1", "micro_f1"]
    labels = ["Macro AUROC", "Micro AUROC", "Macro F1", "Micro F1"]
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(experiments))

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, exp in enumerate(experiments):
        vals = [exp.test.get(m, float("nan")) for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=exp.model)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x + width * (len(experiments) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Test-set summary metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_class_auroc(experiments: List[Experiment], out_path: Path) -> None:
    """Grouped horizontal bars of per-class AUROC, ordered by the first model."""
    order = sorted(NIH_LABELS, key=lambda c: experiments[0].per_class_auroc.get(c, 0.0))
    y = np.arange(len(order))
    height = 0.8 / max(1, len(experiments))

    fig, ax = plt.subplots(figsize=(10, 9))
    for i, exp in enumerate(experiments):
        vals = [0.0 if np.isnan(exp.per_class_auroc.get(c, float("nan"))) else exp.per_class_auroc[c] for c in order]
        ax.barh(y + i * height, vals, height, label=exp.model)
    ax.set_yticks(y + height * (len(experiments) - 1) / 2)
    ax.set_yticklabels(order)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC")
    ax.set_title("Per-class AUROC comparison")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_val_curves(experiments: List[Experiment], out_path: Path) -> None:
    """Validation macro AUROC vs epoch with the best epoch marked."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for exp in experiments:
        if not exp.val_auroc_curve:
            continue
        epochs = range(1, len(exp.val_auroc_curve) + 1)
        line, = ax.plot(epochs, exp.val_auroc_curve, marker="o", ms=3, label=exp.model)
        if 1 <= exp.best_epoch <= len(exp.val_auroc_curve):
            ax.scatter([exp.best_epoch], [exp.val_auroc_curve[exp.best_epoch - 1]],
                       color=line.get_color(), s=90, zorder=5, edgecolor="black")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro AUROC")
    ax.set_title("Validation macro AUROC over training (● = best epoch)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_efficiency(experiments: List[Experiment], out_path: Path) -> None:
    """Scatter of params vs macro AUROC; bubble size encodes latency."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for exp in experiments:
        params_m = exp.params / 1e6
        auroc = exp.test.get("macro_auroc", float("nan"))
        size = 400 if np.isnan(exp.latency_ms) else max(80, exp.latency_ms * 30)
        ax.scatter(params_m, auroc, s=size, alpha=0.6, edgecolor="black")
        annot = exp.model if np.isnan(exp.latency_ms) else f"{exp.model}\n{exp.latency_ms:.1f} ms"
        ax.annotate(annot, (params_m, auroc), textcoords="offset points", xytext=(10, 5), fontsize=9)
    ax.set_xlabel("Trainable parameters (millions)")
    ax.set_ylabel("Test macro AUROC")
    ax.set_title("Accuracy vs model size (bubble = inference latency)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cost_bars(experiments: List[Experiment], out_path: Path) -> None:
    """Side-by-side bars: total training time and single-image latency."""
    names = [e.model for e in experiments]
    train_min = [e.total_train_time / 60.0 for e in experiments]
    latency = [e.latency_ms for e in experiments]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    b0 = axes[0].bar(names, train_min, color="C0")
    axes[0].set_ylabel("Total training time (min)")
    axes[0].set_title("Training time")
    for b, v in zip(b0, train_min):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    valid = [(n, l) for n, l in zip(names, latency) if not np.isnan(l)]
    if valid:
        vn, vl = zip(*valid)
        b1 = axes[1].bar(vn, vl, color="C1")
        for b, v in zip(b1, vl):
            axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("Latency (ms / image)")
    axes[1].set_title("Inference latency")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_table(experiments: List[Experiment]) -> pd.DataFrame:
    """Assemble the headline comparison table."""
    rows = []
    for e in experiments:
        rows.append({
            "Model": e.model,
            "Params (M)": round(e.params / 1e6, 2),
            "Best Epoch": e.best_epoch,
            "Epochs Run": e.epochs_run,
            "Train Time (min)": round(e.total_train_time / 60.0, 1),
            "Latency (ms)": "n/a" if np.isnan(e.latency_ms) else round(e.latency_ms, 2),
            "Throughput (img/s)": "n/a" if np.isnan(e.throughput_ips) else round(e.throughput_ips, 1),
            "GPU Mem (MB)": "n/a" if np.isnan(e.gpu_mem_mb) else round(e.gpu_mem_mb, 1),
            "Macro AUROC": round(e.test.get("macro_auroc", float("nan")), 4),
            "Micro AUROC": round(e.test.get("micro_auroc", float("nan")), 4),
            "Macro F1": round(e.test.get("macro_f1", float("nan")), 4),
            "Micro F1": round(e.test.get("micro_f1", float("nan")), 4),
        })
    return pd.DataFrame(rows).sort_values("Macro AUROC", ascending=False).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare trained experiments from their logs.")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument(
        "--experiments", type=str, nargs="+",
        default=["densenet121_baseline", "efficientnetv2_s_baseline"],
    )
    parser.add_argument("--no-latency", action="store_true", help="Skip the forward-pass benchmark.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    report_root = Path(config["paths"]["report_dir"])
    log_root = Path(config["paths"]["log_dir"])
    ckpt_root = Path(config["paths"]["checkpoint_dir"])
    out_dir = report_root / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments: List[Experiment] = []
    for name in args.experiments:
        exp = load_experiment(name, report_root, log_root)
        if not args.no_latency:
            benchmark_inference(
                exp, ckpt_root,
                image_size=config["data"]["image_size"],
                dropout=config["model"]["dropout"],
            )
        experiments.append(exp)
        print(f"Loaded {exp.name}: macro AUROC {exp.test.get('macro_auroc'):.4f}, "
              f"params {exp.params/1e6:.2f}M, latency {exp.latency_ms:.2f} ms")

    table = build_table(experiments)
    table.to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "model_comparison.md").write_text(
        "# Model Comparison (from logs)\n\n" + table.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    save_json([e.__dict__ for e in experiments], out_dir / "model_comparison.json")

    plot_summary_metrics(experiments, out_dir / "cmp_summary_metrics.png")
    plot_per_class_auroc(experiments, out_dir / "cmp_per_class_auroc.png")
    plot_val_curves(experiments, out_dir / "cmp_val_auroc_curves.png")
    plot_efficiency(experiments, out_dir / "cmp_efficiency.png")
    plot_cost_bars(experiments, out_dir / "cmp_cost_bars.png")

    print("\n" + table.to_string(index=False))
    print(f"\nWrote comparison table and 5 plots to {out_dir}")


if __name__ == "__main__":
    main()
