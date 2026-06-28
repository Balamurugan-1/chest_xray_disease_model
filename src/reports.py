"""Report helpers that span the data and model layers.

Currently hosts Grad-CAM example generation, which needs access to both raw
images (data layer) and the model (explainability). Kept separate from
``models.py`` so the model factory has no dependency on the dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from .models import ChestXrayModel, GradCAM, save_gradcam_overlay
from .transforms import build_val_transforms, denormalize
from .utils import NIH_LABELS


def generate_gradcam_examples(
    model: ChestXrayModel,
    df: pd.DataFrame,
    image_dir: str | Path,
    image_size: int,
    thresholds: np.ndarray,
    device: torch.device,
    out_dir: str | Path,
    num_examples: int = 8,
) -> List[Path]:
    """Generate Grad-CAM overlays for a sample of images.

    For each sampled image the Grad-CAM targets the highest-probability class so
    the heatmap explains the model's most confident prediction.

    Args:
        model: Trained model.
        df: Label DataFrame to sample images from.
        image_dir: Directory containing the images.
        image_size: Spatial resolution to resize to.
        thresholds: Per-class decision thresholds (for annotation only).
        device: Compute device.
        out_dir: Directory to write overlays into.
        num_examples: Number of images to visualise.

    Returns:
        List of written file paths.
    """
    import cv2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transform = build_val_transforms(image_size)
    image_dir = Path(image_dir)

    sample = df.sample(n=min(num_examples, len(df)), random_state=0).reset_index(drop=True)
    written: List[Path] = []

    model.eval()
    cam = GradCAM(model)
    try:
        for i in range(len(sample)):
            name = sample.loc[i, "Image Index"]
            raw = cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR)
            if raw is None:
                continue
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            tensor = transform(image=raw)["image"].unsqueeze(0).to(device)

            with torch.no_grad():
                probs = torch.sigmoid(model(tensor).float())[0]
            class_idx = int(torch.argmax(probs).item())

            heatmap = cam.generate(tensor, class_idx)
            display_img = denormalize(tensor.squeeze(0).permute(1, 2, 0).cpu().numpy())

            label = NIH_LABELS[class_idx]
            prob = float(probs[class_idx].item())
            out_path = out_dir / f"{Path(name).stem}_{label}_{prob:.2f}.png"
            save_gradcam_overlay(display_img, heatmap, out_path)
            written.append(out_path)
    finally:
        cam.remove()

    return written
