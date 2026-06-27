# Results & Model Comparison — NIH ChestX-ray14

This document reports how the trained models performed on the **NIH
ChestX-ray14** test set and compares the two backbones trained so far —
**DenseNet121** and **EfficientNetV2-S** — under identical data, augmentation,
loss, optimizer and schedule. All numbers are read from the actual training
logs (`logs/`, `reports/`); latency, throughput and GPU memory were measured
with a forward-pass benchmark on the trained checkpoints (inference only).

Reproduce this report at any time with:

```bash
python compare_from_logs.py --experiments densenet121_baseline efficientnetv2_s_baseline
```

---

## Experimental setup

| Setting | Value |
|---|---|
| Dataset | NIH ChestX-ray14, 224×224, official `train_val_list` / `test_list` split |
| Task | 14-way multi-label classification (+ "No Finding" = all-negative) |
| Loss | Weighted `BCEWithLogitsLoss` with auto-computed per-class `pos_weight` |
| Optimizer | AdamW (lr 1e-4, wd 1e-5, grad-clip 5.0) |
| Scheduler | Cosine annealing + 2-epoch warmup |
| Precision | Mixed precision (AMP), batch 32 × 2 grad-accum (eff. 64) |
| Selection | Best epoch by **validation macro AUROC**, early stopping (patience 6) |
| Thresholds | Per-class F1-optimal thresholds searched on the validation set |
| Hardware | RTX 4050 Laptop (6 GB VRAM) |

---

## Headline comparison

| Model | Params (M) | Best Epoch | Epochs Run | Train Time (min) | Latency (ms) | Throughput (img/s) | GPU Mem (MB) | Macro AUROC | Micro AUROC | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DenseNet121** | **6.97** | 7 | 13 | **93.3** | **32.00** | 379.2 | **441.7** | **0.8026** | 0.8289 | **0.3275** | **0.3786** |
| EfficientNetV2-S | 20.20 | 11 | 17 | 147.0 | 32.91 | 408.6 | 546.2 | 0.7836 | **0.8300** | 0.3185 | 0.3678 |

**DenseNet121 is the stronger baseline on every count that matters here.** It
achieves a higher macro AUROC (**+0.019**), higher macro/micro F1, while using
**~3× fewer parameters**, **~37% less training time**, less GPU memory and
comparable latency. EfficientNetV2-S only edges ahead on micro AUROC by a
negligible 0.0011, and shows clear over-fitting (its validation loss climbs
steeply after epoch ~6 while DenseNet stays flatter). This mirrors the
well-known *CheXNet* finding that DenseNet121 is an exceptionally strong and
efficient backbone for chest radiographs.

![Summary metrics](reports/comparison/cmp_summary_metrics.png)

---

## Per-class AUROC

DenseNet121 matches or beats EfficientNetV2-S on **all 14 pathologies**.

![Per-class AUROC](reports/comparison/cmp_per_class_auroc.png)

| Class | DenseNet121 AUROC | EfficientNetV2-S AUROC |
|---|---:|---:|
| Emphysema | **0.894** | 0.888 |
| Hernia | **0.888** | 0.875 |
| Cardiomegaly | **0.885** | 0.861 |
| Pneumothorax | **0.861** | 0.838 |
| Edema | **0.839** | 0.817 |
| Effusion | **0.818** | 0.811 |
| Mass | **0.816** | 0.790 |
| Fibrosis | **0.806** | 0.786 |
| Pleural_Thickening | **0.771** | 0.744 |
| Atelectasis | **0.761** | 0.755 |
| Nodule | **0.754** | 0.728 |
| Consolidation | **0.734** | 0.722 |
| Pneumonia | **0.714** | 0.664 |
| Infiltration | **0.698** | 0.691 |
| **Mean (macro)** | **0.803** | 0.784 |

**Strongest classes** (well-defined, localized pathologies): Emphysema, Hernia,
Cardiomegaly, Pneumothorax — all **> 0.86 AUROC**.
**Hardest classes** (diffuse / ambiguous, and label-noisy): Infiltration,
Pneumonia, Consolidation, Nodule — consistent with every published
ChestX-ray14 baseline.

---

## Training dynamics

Validation macro AUROC over training (● marks the selected best epoch). DenseNet
peaks at epoch 7 (0.838 val) and is held back by early stopping before it
over-fits; EfficientNetV2-S peaks later (epoch 11, 0.817 val) and degrades
faster afterward.

![Validation AUROC curves](reports/comparison/cmp_val_auroc_curves.png)

---

## Efficiency

Accuracy vs model size (bubble = inference latency) and the raw cost bars.
DenseNet121 sits in the top-left "sweet spot": highest accuracy at the smallest
size and lowest training cost.

![Accuracy vs size](reports/comparison/cmp_efficiency.png)

![Training time and latency](reports/comparison/cmp_cost_bars.png)

---

## How the chosen model (DenseNet121) performed on the dataset

- **Overall:** mean (macro) AUROC of **0.803** across the 14 pathologies and a
  micro AUROC of **0.829** on the held-out test split — squarely in the range
  of CheXNet-era DenseNet121 baselines (~0.80–0.84) for 224×224 inputs.
- **Discrimination is strong; raw F1 is modest** (macro F1 0.33). This is
  expected and *not* a defect: ChestX-ray14 is severely imbalanced and
  multi-label, so F1 at any fixed operating point is dominated by precision on
  rare classes. AUROC (threshold-independent) is the field-standard headline
  metric, and per-class F1 is reported only after **F1-optimal threshold
  search** on validation (see `reports/densenet121_baseline/test_metrics.md`).
- **Clinically intuitive ranking:** the model is most confident on focal,
  high-contrast findings (Emphysema, Pneumothorax, Cardiomegaly) and least
  confident on diffuse or weakly-labeled findings (Infiltration, Pneumonia),
  which matches radiologist-difficulty and known dataset label noise.
- **Explainability:** Grad-CAM heatmaps confirm the network attends to
  plausible anatomical regions for its top predictions (examples under
  `reports/<exp>/gradcam/`).

### Takeaway

> For NIH ChestX-ray14 at 224×224 on a 6 GB GPU, **DenseNet121 is the
> recommended baseline**: it delivers the best accuracy *and* the lowest
> compute/memory cost of the two backbones tested. EfficientNetV2-S, despite
> 3× the parameters, does not justify its cost here and over-fits sooner.

---

## Reproducing / extending

- **Re-run this comparison from logs:** `python compare_from_logs.py`
- **Add another backbone** (one YAML line, then train):
  set `model.name: convnext_tiny` in `configs/train.yaml`, run `python train.py`,
  then re-run `compare_from_logs.py --experiments ... convnext_tiny_baseline`.
- **Full train-from-scratch comparison** (trains each model): `python compare_models.py`.

All artifacts for this report live in [`reports/comparison/`](reports/comparison/)
(`model_comparison.csv`, `.md`, `.json` and the five PNG figures above).
