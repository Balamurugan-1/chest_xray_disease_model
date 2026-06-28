"""Single-image inference with optimised thresholds and Grad-CAM.

Loads a trained checkpoint and saved thresholds, predicts pathology
probabilities for an image, applies the per-class thresholds to produce binary
predictions, and writes a Grad-CAM overlay for the top prediction.

Example:
    python inference.py \
        --config configs/train.yaml \
        --checkpoint checkpoints/densenet121_baseline/best.pt \
        --thresholds outputs/densenet121_baseline/thresholds.json \
        --image data/images/00000001_000.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from src.models import GradCAM, create_model, save_gradcam_overlay
from src.transforms import build_val_transforms, denormalize
from src.utils import NIH_LABELS, get_device, load_checkpoint, load_config, load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on a chest X-ray image.")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--thresholds", type=str, default=None, help="Thresholds JSON path.")
    parser.add_argument("--output", type=str, default="outputs/inference", help="Output directory.")
    parser.add_argument("--no-gradcam", action="store_true", help="Skip Grad-CAM generation.")
    return parser.parse_args()


def load_thresholds(path: Optional[str]) -> np.ndarray:
    """Load per-class thresholds, defaulting to 0.5 if no file is given."""
    if path is None:
        return np.full(len(NIH_LABELS), 0.5, dtype=np.float32)
    thr_map: Dict[str, float] = load_json(path)
    return np.array([thr_map.get(name, 0.5) for name in NIH_LABELS], dtype=np.float32)


def predict(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    thresholds: np.ndarray,
) -> List[Dict[str, object]]:
    """Return per-class probability + positive/negative decision."""
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor).float())[0].cpu().numpy()
    results = []
    for i, name in enumerate(NIH_LABELS):
        results.append({
            "disease": name,
            "probability": float(probs[i]),
            "threshold": float(thresholds[i]),
            "positive": bool(probs[i] >= thresholds[i]),
        })
    return sorted(results, key=lambda r: r["probability"], reverse=True)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = get_device()

    model = create_model(
        config["model"]["name"],
        num_classes=len(NIH_LABELS),
        pretrained=False,
        dropout=config["model"]["dropout"],
    )
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    thresholds = load_thresholds(args.thresholds)

    raw = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    transform = build_val_transforms(config["data"]["image_size"])
    tensor = transform(image=raw)["image"].unsqueeze(0).to(device)

    results = predict(model, tensor, thresholds)

    print(f"\nPredictions for {args.image}\n" + "-" * 52)
    print(f"{'Disease':<20}{'Probability':>12}{'Thr':>8}{'Pred':>8}")
    print("-" * 52)
    for r in results:
        flag = "POS" if r["positive"] else "-"
        print(f"{r['disease']:<20}{r['probability']:>12.4f}{r['threshold']:>8.2f}{flag:>8}")

    positives = [r["disease"] for r in results if r["positive"]]
    print("-" * 52)
    print("Predicted findings:", ", ".join(positives) if positives else "No Finding")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_gradcam:
        top_idx = NIH_LABELS.index(results[0]["disease"])
        cam = GradCAM(model)
        try:
            heatmap = cam.generate(tensor, top_idx)
        finally:
            cam.remove()
        display_img = denormalize(tensor.squeeze(0).permute(1, 2, 0).cpu().numpy())
        out_path = out_dir / f"{Path(args.image).stem}_gradcam_{results[0]['disease']}.png"
        save_gradcam_overlay(display_img, heatmap, out_path)
        print(f"\nGrad-CAM overlay saved to {out_path}")


if __name__ == "__main__":
    main()
