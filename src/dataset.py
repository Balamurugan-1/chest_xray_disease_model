"""Dataset, splitting and sampling utilities for NIH ChestX-ray14.

Supports two CSV layouts transparently:

1. The original ``Data_Entry_2017.csv`` with columns ``Image Index`` and
   ``Finding Labels`` (pipe-separated strings).
2. A pre-built one-hot CSV with an ``Image Index`` column plus one binary
   column per pathology.

Splitting is patient-wise (no patient leaks across splits) when the patient id
can be parsed from the image name, otherwise it falls back to a random split.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .transforms import build_train_transforms, build_val_transforms
from .utils import NIH_LABELS, seed_worker

# Reading with OpenCV is faster than PIL for large image counts; disable its
# internal threading so it plays well with DataLoader workers.
cv2.setNumThreads(0)


def _parse_patient_id(image_name: str) -> str:
    """Extract the patient id from an NIH image filename.

    NIH names follow ``<patient>_<followup>.png`` (e.g. ``00000001_000.png``).
    Falls back to the full name if the convention is not met.
    """
    stem = Path(image_name).stem
    return stem.split("_")[0] if "_" in stem else stem


def load_label_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load labels into a normalised one-hot DataFrame.

    Returns a DataFrame indexed by row with an ``Image Index`` column, one
    binary column per entry in :data:`NIH_LABELS`, and a ``patient_id`` column.
    """
    df = pd.read_csv(csv_path)
    if "Image Index" not in df.columns:
        raise ValueError("CSV must contain an 'Image Index' column.")

    if "Finding Labels" in df.columns:
        # Original NIH format: explode the pipe-separated label strings.
        one_hot = np.zeros((len(df), len(NIH_LABELS)), dtype=np.float32)
        label_to_idx = {label: i for i, label in enumerate(NIH_LABELS)}
        for row_idx, labels in enumerate(df["Finding Labels"].astype(str)):
            for label in labels.split("|"):
                label = label.strip()
                if label in label_to_idx:
                    one_hot[row_idx, label_to_idx[label]] = 1.0
        label_df = pd.DataFrame(one_hot, columns=NIH_LABELS)
        out = pd.concat([df[["Image Index"]].reset_index(drop=True), label_df], axis=1)
    else:
        missing = [c for c in NIH_LABELS if c not in df.columns]
        if missing:
            raise ValueError(
                "CSV is not in NIH format and is missing one-hot columns: "
                f"{missing}"
            )
        out = df[["Image Index", *NIH_LABELS]].copy()
        out[NIH_LABELS] = out[NIH_LABELS].astype(np.float32)

    out["patient_id"] = out["Image Index"].map(_parse_patient_id)
    return out


def split_dataframe(
    df: pd.DataFrame,
    val_split: float,
    test_split: float,
    seed: int,
    train_val_names: Optional[List[str]] = None,
    test_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test DataFrames.

    If official split name lists are provided they take precedence; the
    train/val list is further divided patient-wise into train and val using
    ``val_split``. Otherwise a patient-wise random split is performed.
    """
    if test_names is not None and train_val_names is not None:
        test_set = set(test_names)
        train_val_set = set(train_val_names)
        test_df = df[df["Image Index"].isin(test_set)].reset_index(drop=True)
        train_val_df = df[df["Image Index"].isin(train_val_set)].reset_index(drop=True)
        # Carve a validation slice out of the train/val pool, patient-wise.
        rel_val = val_split / (1.0 - test_split) if (1.0 - test_split) > 0 else val_split
        train_df, val_df = _patientwise_split(train_val_df, rel_val, seed)
        return train_df, val_df, test_df

    # Random patient-wise split.
    patients = df["patient_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n_total = len(patients)
    n_test = int(round(n_total * test_split))
    n_val = int(round(n_total * val_split))
    test_patients = set(patients[:n_test])
    val_patients = set(patients[n_test : n_test + n_val])

    test_df = df[df["patient_id"].isin(test_patients)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_patients)].reset_index(drop=True)
    train_df = df[
        ~df["patient_id"].isin(test_patients | val_patients)
    ].reset_index(drop=True)
    return train_df, val_df, test_df


def _patientwise_split(
    df: pd.DataFrame, val_fraction: float, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into (train, val) without splitting patients."""
    patients = df["patient_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n_val = int(round(len(patients) * val_fraction))
    val_patients = set(patients[:n_val])
    val_df = df[df["patient_id"].isin(val_patients)].reset_index(drop=True)
    train_df = df[~df["patient_id"].isin(val_patients)].reset_index(drop=True)
    return train_df, val_df


def compute_pos_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute per-class positive weights for BCEWithLogitsLoss.

    ``pos_weight = (#negatives / #positives)`` per class, clamped to avoid
    extreme values for very rare classes.
    """
    labels = df[NIH_LABELS].to_numpy(dtype=np.float32)
    positives = labels.sum(axis=0)
    negatives = len(labels) - positives
    # Avoid division by zero for classes absent from the split.
    pos_weight = np.where(positives > 0, negatives / np.maximum(positives, 1.0), 1.0)
    pos_weight = np.clip(pos_weight, a_min=1.0, a_max=50.0)
    return torch.tensor(pos_weight, dtype=torch.float32)


def compute_sample_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute per-sample weights for a WeightedRandomSampler.

    Each sample is weighted by the inverse frequency of its rarest present
    class, so images carrying rare pathologies are sampled more often.
    Negative (no-finding) samples receive the mean class weight.
    """
    labels = df[NIH_LABELS].to_numpy(dtype=np.float32)
    class_freq = labels.sum(axis=0)
    class_weight = np.where(class_freq > 0, 1.0 / class_freq, 0.0)
    sample_weights = np.zeros(len(labels), dtype=np.float64)
    mean_weight = class_weight[class_weight > 0].mean() if (class_weight > 0).any() else 1.0
    for i in range(len(labels)):
        present = labels[i] > 0
        if present.any():
            sample_weights[i] = class_weight[present].max()
        else:
            sample_weights[i] = mean_weight
    return torch.tensor(sample_weights, dtype=torch.double)


def build_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler from a label DataFrame."""
    weights = compute_sample_weights(df)
    return WeightedRandomSampler(
        weights=weights, num_samples=len(weights), replacement=True
    )


class ChestXrayDataset(Dataset):
    """Multi-label NIH ChestX-ray14 dataset.

    Args:
        df: Normalised label DataFrame (see :func:`load_label_dataframe`).
        image_dir: Directory containing the image files.
        transform: Albumentations transform applied to each image.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str | Path,
        transform: A.Compose,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.labels = self.df[NIH_LABELS].to_numpy(dtype=np.float32)
        self.image_names = self.df["Image Index"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def _read_image(self, name: str) -> np.ndarray:
        """Read an image as a 3-channel RGB uint8 array."""
        path = self.image_dir / name
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image = self._read_image(self.image_names[index])
        image = self.transform(image=image)["image"]
        label = torch.from_numpy(self.labels[index])
        return {"image": image, "label": label, "index": torch.tensor(index)}


def get_class_distribution(df: pd.DataFrame) -> Dict[str, int]:
    """Return positive counts per class for reporting."""
    return {label: int(df[label].sum()) for label in NIH_LABELS}


def filter_existing_images(df: pd.DataFrame, image_dir: str | Path) -> pd.DataFrame:
    """Drop rows whose image file is not present in ``image_dir``.

    Lets the pipeline run on partial image sets (e.g. the resized 224px subset
    that does not contain all 112k originals) without raising at read time.
    """
    available = set(p.name for p in Path(image_dir).iterdir() if p.is_file())
    mask = df["Image Index"].isin(available)
    return df[mask].reset_index(drop=True)


def _read_name_list(path: Optional[str | Path]) -> Optional[List[str]]:
    """Read a newline-delimited list of image names, or None if path is None."""
    if path is None:
        return None
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


@dataclass
class DataBundle:
    """Container for everything the training pipeline needs from the data layer."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    pos_weight: torch.Tensor


def build_dataloaders(config: Dict[str, Any], generator: Optional[torch.Generator] = None) -> DataBundle:
    """Build train/val/test dataloaders and class statistics from a config.

    Centralises data construction so that ``train.py``, ``validate.py`` and
    ``compare_models.py`` share identical splits, transforms and sampling.
    """
    data_cfg = config["data"]
    train_cfg = config["training"]

    df = load_label_dataframe(data_cfg["csv_path"])
    if data_cfg.get("filter_missing", False):
        df = filter_existing_images(df, data_cfg["image_dir"])
    if len(df) == 0:
        raise RuntimeError(
            f"No usable images found. Check data.image_dir ('{data_cfg['image_dir']}') "
            f"and data.csv_path ('{data_cfg['csv_path']}')."
        )
    train_df, val_df, test_df = split_dataframe(
        df,
        val_split=data_cfg["val_split"],
        test_split=data_cfg["test_split"],
        seed=config["experiment"]["seed"],
        train_val_names=_read_name_list(data_cfg.get("train_val_list")),
        test_names=_read_name_list(data_cfg.get("test_list")),
    )

    image_size = data_cfg["image_size"]
    train_tf = build_train_transforms(image_size)
    val_tf = build_val_transforms(image_size)

    train_ds = ChestXrayDataset(train_df, data_cfg["image_dir"], train_tf)
    val_ds = ChestXrayDataset(val_df, data_cfg["image_dir"], val_tf)
    test_ds = ChestXrayDataset(test_df, data_cfg["image_dir"], val_tf)

    use_sampler = data_cfg.get("sampler", "none").lower() == "weighted"
    sampler = build_sampler(train_df) if use_sampler else None

    num_workers = train_cfg["num_workers"]
    common = {
        "num_workers": num_workers,
        "pin_memory": train_cfg.get("pin_memory", True),
        "persistent_workers": train_cfg.get("persistent_workers", True) and num_workers > 0,
        "worker_init_fn": seed_worker,
    }

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg["batch_size"], shuffle=False, **common
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_cfg["batch_size"], shuffle=False, **common
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        pos_weight=compute_pos_weights(train_df),
    )
