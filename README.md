# Chest X-ray Multi-Label Disease Classification (NIH ChestX-ray14)

A clean, modular and reproducible PyTorch project for **multi-label thoracic
disease classification** on the [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC)
dataset (14 pathologies, ~112k images).

The project is built in two phases:

- **Phase 1 — Baseline:** a strong, well-optimised **DenseNet121** baseline with
  weighted loss, mixed-precision training, threshold optimisation, Grad-CAM
  explainability and automatic reporting.
- **Phase 2 — Architecture comparison:** the training pipeline is fully
  architecture-agnostic, so switching backbones (EfficientNetV2-S, ConvNeXt
  Tiny, ResNet50, Swin Tiny) requires changing **one line of YAML**.

It is tuned for modest hardware (RTX 4050 Laptop, **6 GB VRAM**, 16 GB RAM) via
AMP, gradient accumulation and an efficient data pipeline.

---

## Results at a glance

Two backbones have been trained end-to-end on the official NIH split (224×224).
The **DenseNet121 baseline reaches a mean (macro) AUROC of 0.803** and
outperforms EfficientNetV2-S on **all 14 pathologies** while using ~3× fewer
parameters and ~37% less training time.

| Model | Params | Macro AUROC | Micro AUROC | Macro F1 | Train time | Latency | GPU mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DenseNet121** | **6.97M** | **0.803** | 0.829 | **0.328** | **93 min** | 32.0 ms | **442 MB** |
| EfficientNetV2-S | 20.20M | 0.784 | 0.830 | 0.319 | 147 min | 32.9 ms | 546 MB |

📊 **Full analysis, plots and per-class breakdown:
[RESULTS.md](RESULTS.md).**

![Per-class AUROC](reports/comparison/cmp_per_class_auroc.png)

---

## Highlights

| Area | Features |
|------|----------|
| **Models** | DenseNet121, EfficientNetV2-S, ConvNeXt-Tiny, ResNet50, Swin-Tiny via a single `create_model()` factory |
| **Losses** | Weighted `BCEWithLogits`, Focal Loss, Asymmetric Loss (config-selectable) |
| **Imbalance** | Auto-computed per-class `pos_weight`, optional `WeightedRandomSampler` |
| **Schedulers** | Cosine, Cosine + Warmup (default), OneCycleLR |
| **Efficiency** | Mixed precision (AMP), gradient accumulation, gradient clipping, pinned memory, persistent workers |
| **Training** | Early stopping, best/last checkpointing, full resume, deterministic seeding |
| **Metrics** | Macro/Micro/Per-class AUROC, precision, recall, F1, confusion matrices, ROC & PR curves |
| **Thresholds** | Per-class F1-optimal threshold search on the validation set |
| **Explainability** | Grad-CAM heatmaps for any backbone |
| **Logging** | TensorBoard, CSV logs, progress bars, JSON summaries |

---

## Directory structure

```
.
├── configs/
│   └── train.yaml            # single source of truth for all hyperparameters
├── src/
│   ├── dataset.py            # dataset, splitting, sampler, dataloader builder
│   ├── transforms.py         # albumentations train/val pipelines
│   ├── models.py             # model factory + Grad-CAM
│   ├── engine.py             # Trainer: AMP, accumulation, train/eval loops
│   ├── losses.py             # weighted BCE / focal / asymmetric
│   ├── metrics.py            # metrics, threshold search, plots
│   ├── scheduler.py          # cosine / cosine+warmup / onecycle
│   ├── reports.py            # Grad-CAM example generation
│   └── utils.py              # seeding, config, logging, checkpoints
├── train.py                  # Phase 1 training driver
├── validate.py               # standalone evaluation of a checkpoint
├── inference.py              # single-image prediction + Grad-CAM
├── compare_models.py         # Phase 2: train several backbones from scratch
├── compare_from_logs.py      # Phase 2: compare already-trained runs from logs
├── checkpoints/  logs/  outputs/  reports/
├── requirements.txt
├── README.md                 # this file
└── RESULTS.md                # trained-model results & comparison report
```

---

## Installation

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

# Install a CUDA-enabled torch build matching your system first, e.g.:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Dataset preparation

1. Download the NIH ChestX-ray14 dataset (the **224×224 resized** image set is
   recommended for 6 GB VRAM).
2. The default `configs/train.yaml` expects the layout already used in this
   repository:

   ```
   .
   ├── images-224/              # all .png images (flat directory)
   └── Data_Entry_2017.csv      # official label CSV
   ```

   Point `data.image_dir` / `data.csv_path` elsewhere if your paths differ.
   With `data.filter_missing: true` (default) the loader automatically drops
   CSV rows whose image is absent, so a **partial image subset** (e.g. the
   ~87k resized images) works without any extra preprocessing.

3. (Optional) To use the **official train/val/test split**, download
   `train_val_list.txt` and `test_list.txt` and set their paths under
   `data.train_val_list` / `data.test_list` in the config. Otherwise a
   **patient-wise random split** is generated automatically (no patient appears
   in more than one split).

The CSV loader transparently accepts either the original
`Data_Entry_2017.csv` (with the `Finding Labels` column) **or** a pre-built
one-hot CSV with one binary column per pathology.

---

## Usage

### Train (Phase 1 baseline)

```bash
python train.py --config configs/train.yaml
```

Outputs (namespaced by `experiment.name`):

- `checkpoints/<exp>/best.pt`, `last.pt`
- `outputs/<exp>/thresholds.json` — F1-optimal per-class thresholds
- `reports/<exp>/` — training curves, ROC/PR curves, per-class AUROC,
  confusion matrices, `test_metrics.md`, `summary.json`, Grad-CAM examples
- `logs/<exp>/` — TensorBoard logs (`logs/<exp>/tb`), `metrics.csv`, `run.log`

Monitor live:

```bash
tensorboard --logdir logs
```

### Resume training

```bash
python train.py --config configs/train.yaml --resume checkpoints/densenet121_baseline/last.pt
```

### Validate a checkpoint

```bash
python validate.py --config configs/train.yaml \
    --checkpoint checkpoints/densenet121_baseline/best.pt \
    --thresholds outputs/densenet121_baseline/thresholds.json \
    --split test
```

### Inference on a single image

```bash
python inference.py \
    --config configs/train.yaml \
    --checkpoint checkpoints/densenet121_baseline/best.pt \
    --thresholds outputs/densenet121_baseline/thresholds.json \
    --image images-224/00000001_000.png
```

Prints per-class probabilities and thresholded predictions, and saves a
Grad-CAM overlay to `outputs/inference/`.

### Compare architectures (Phase 2)

**Compare runs you have already trained** (reads `logs/` + `reports/`, measures
latency/throughput/GPU memory via a forward pass — no retraining):

```bash
python compare_from_logs.py \
    --experiments densenet121_baseline efficientnetv2_s_baseline
```

**Train several backbones from scratch under identical settings** and benchmark
them in one go:

```bash
python compare_models.py --config configs/train.yaml \
    --models densenet121 efficientnetv2_s convnext_tiny --epochs 10
```

Both produce `reports/comparison/model_comparison.{csv,md,json}` plus comparison
plots (per-class AUROC, summary metrics, validation curves, accuracy-vs-size and
cost bars). See [RESULTS.md](RESULTS.md) for the rendered output.

---

## Switching the backbone

Change a single field in `configs/train.yaml`:

```yaml
model:
  name: efficientnetv2_s   # densenet121 | efficientnetv2_s | convnext_tiny | resnet50 | swin_tiny
```

No other code changes are required. To register a new architecture, add one
builder function to `_BACKBONES` in [src/models.py](src/models.py).

---

## Configuration

Every hyperparameter lives in [configs/train.yaml](configs/train.yaml):
`batch_size`, `epochs`, `learning_rate`, `weight_decay`, `optimizer`,
`scheduler`, `loss`, `dropout`, `model_name`, `image_size`, `num_workers`,
`seed`, sampler strategy, gradient accumulation, AMP, early-stopping patience
and more.

### Memory tips for 6 GB VRAM

- Keep `training.amp: true` (halves activation memory).
- Effective batch size = `batch_size × grad_accum_steps`; raise
  `grad_accum_steps` instead of `batch_size` if you hit OOM.
- Heavier backbones (ConvNeXt/Swin) may need `batch_size: 16`,
  `grad_accum_steps: 4`.

---

## Reproducibility

`seed_everything()` seeds Python, NumPy, Torch and CUDA, enables deterministic
cuDNN algorithms and seeds DataLoader workers. Set
`experiment.deterministic: false` to trade exact reproducibility for speed.

---

## Results

The **DenseNet121 baseline achieves a mean (macro) AUROC of 0.803** (micro
0.829) on the held-out NIH test split — in line with CheXNet-era DenseNet121
baselines at 224×224. Strongest classes are Emphysema (0.894), Hernia (0.888),
Cardiomegaly (0.885) and Pneumothorax (0.861); the hardest are Infiltration
(0.698) and Pneumonia (0.714), consistent with every published ChestX-ray14
baseline and with radiologist difficulty / label noise.

Per-class numbers, training curves, ROC/PR curves, confusion matrices and
Grad-CAM examples are written to `reports/<exp>/`, and the head-to-head model
comparison (tables + plots) is in **[RESULTS.md](RESULTS.md)**.

---

## Future work

- Higher input resolution (320–512) with progressive resizing.
- Self-supervised / domain-specific pretraining (e.g. on MIMIC-CXR).
- Test-time augmentation and model ensembling.
- Calibration of predicted probabilities.
- Exporting to ONNX / TorchScript for deployment.

---

## Acknowledgements

- NIH Clinical Center for the ChestX-ray14 dataset.
- Wang et al., *ChestX-ray8* (CVPR 2017); Rajpurkar et al., *CheXNet* (2017).
- Lin et al., *Focal Loss* (2017); Ben-Baruch et al., *Asymmetric Loss* (2020);
  Selvaraju et al., *Grad-CAM* (2017).
