"""Model factory and Grad-CAM explainability.

The factory exposes a single architecture-agnostic constructor
:func:`create_model`. Adding a new backbone only requires registering it in
``_BACKBONES`` — the training pipeline never references a specific model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ChestXrayModel(nn.Module):
    """Generic backbone + multi-label classification head.

    The backbone's original classifier is replaced by a dropout + linear layer
    producing ``num_classes`` logits. Each backbone entry also records the name
    of the last convolutional module, used as the Grad-CAM target layer.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int,
        dropout: float,
        gradcam_layer: nn.Module,
        forward_features: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes),
        )
        self.gradcam_layer = gradcam_layer
        self._forward_features = forward_features

    def feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Return the spatial feature maps from the backbone (``BxCxHxW``)."""
        return self._forward_features(self.backbone, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_maps(x)
        pooled = self.pool(features).flatten(1)
        return self.classifier(pooled)


# -----------------------------------------------------------------------------
# Backbone builders: each returns (backbone_module, feature_dim,
# gradcam_layer, forward_features_fn).
# -----------------------------------------------------------------------------
def _build_densenet121(
    pretrained: bool,
) -> Tuple[nn.Module, int, nn.Module, Callable[[nn.Module, torch.Tensor], torch.Tensor]]:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.densenet121(weights=weights)
    features = net.features
    feature_dim = net.classifier.in_features
    gradcam_layer = features.norm5

    def forward_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
        out = backbone(x)
        return F.relu(out, inplace=True)

    return features, feature_dim, gradcam_layer, forward_features


def _build_efficientnetv2_s(
    pretrained: bool,
) -> Tuple[nn.Module, int, nn.Module, Callable[[nn.Module, torch.Tensor], torch.Tensor]]:
    weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.efficientnet_v2_s(weights=weights)
    features = net.features
    feature_dim = net.classifier[1].in_features
    gradcam_layer = features[-1]

    def forward_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return backbone(x)

    return features, feature_dim, gradcam_layer, forward_features


def _build_convnext_tiny(
    pretrained: bool,
) -> Tuple[nn.Module, int, nn.Module, Callable[[nn.Module, torch.Tensor], torch.Tensor]]:
    weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.convnext_tiny(weights=weights)
    features = net.features
    feature_dim = net.classifier[2].in_features
    gradcam_layer = features[-1]

    def forward_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return backbone(x)

    return features, feature_dim, gradcam_layer, forward_features


def _build_resnet50(
    pretrained: bool,
) -> Tuple[nn.Module, int, nn.Module, Callable[[nn.Module, torch.Tensor], torch.Tensor]]:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=weights)
    feature_dim = net.fc.in_features
    # Expose everything up to (but excluding) avgpool + fc as a feature module.
    features = nn.Sequential(
        net.conv1, net.bn1, net.relu, net.maxpool,
        net.layer1, net.layer2, net.layer3, net.layer4,
    )
    gradcam_layer = features[-1]

    def forward_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return backbone(x)

    return features, feature_dim, gradcam_layer, forward_features


def _build_swin_tiny(
    pretrained: bool,
) -> Tuple[nn.Module, int, nn.Module, Callable[[nn.Module, torch.Tensor], torch.Tensor]]:
    weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.swin_t(weights=weights)
    features = net.features  # outputs BxHxWxC
    feature_dim = net.head.in_features
    gradcam_layer = features[-1]

    def forward_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
        out = backbone(x)  # BxHxWxC for torchvision swin
        return out.permute(0, 3, 1, 2).contiguous()  # -> BxCxHxW

    return features, feature_dim, gradcam_layer, forward_features


_BACKBONES: Dict[str, Callable[[bool], Tuple[nn.Module, int, nn.Module, Callable]]] = {
    "densenet121": _build_densenet121,
    "efficientnetv2_s": _build_efficientnetv2_s,
    "convnext_tiny": _build_convnext_tiny,
    "resnet50": _build_resnet50,
    "swin_tiny": _build_swin_tiny,
}


def available_models() -> List[str]:
    """Return the list of supported backbone identifiers."""
    return sorted(_BACKBONES.keys())


def create_model(
    model_name: str,
    num_classes: int = 14,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> ChestXrayModel:
    """Instantiate a model by name.

    Args:
        model_name: One of :func:`available_models`.
        num_classes: Number of output logits (pathologies).
        pretrained: Whether to load ImageNet weights.
        dropout: Dropout probability before the classification head.

    Returns:
        A :class:`ChestXrayModel` ready for training/inference.
    """
    key = model_name.lower()
    if key not in _BACKBONES:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {available_models()}"
        )
    backbone, feature_dim, gradcam_layer, forward_features = _BACKBONES[key](pretrained)
    return ChestXrayModel(
        backbone=backbone,
        feature_dim=feature_dim,
        num_classes=num_classes,
        dropout=dropout,
        gradcam_layer=gradcam_layer,
        forward_features=forward_features,
    )


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) for a single target class.

    Registers forward/backward hooks on the model's ``gradcam_layer`` and
    produces a normalised ``HxW`` heatmap in [0, 1].
    """

    def __init__(self, model: ChestXrayModel) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            model.gradcam_layer.register_forward_hook(self._save_activation),
            model.gradcam_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output) -> None:  # noqa: ANN001
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:  # noqa: ANN001
        self.gradients = grad_output[0].detach()

    def generate(self, image: torch.Tensor, class_idx: int) -> np.ndarray:
        """Compute a Grad-CAM heatmap.

        Args:
            image: A single preprocessed image tensor of shape ``1xCxHxW``.
            class_idx: Index of the target class.

        Returns:
            ``HxW`` float array in [0, 1] at the input spatial resolution.
        """
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(image)
        score = logits[0, class_idx]
        score.backward()

        activations = self.activations
        gradients = self.gradients
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Handle channels-last layouts (e.g. torchvision Swin emits BxHxWxC).
        # Convolutional backbones emit BxCxHxW where the channel dim (1) far
        # exceeds the spatial dims; channels-last has the largest dim at -1.
        if activations.dim() == 4 and activations.shape[-1] > activations.shape[1]:
            activations = activations.permute(0, 3, 1, 2).contiguous()
            gradients = gradients.permute(0, 3, 1, 2).contiguous()

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam

    def remove(self) -> None:
        """Detach all hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.remove()


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a Grad-CAM heatmap over an RGB image.

    Args:
        image: ``HxWx3`` array in [0, 1].
        cam: ``HxW`` heatmap in [0, 1].
        alpha: Heatmap opacity.

    Returns:
        ``HxWx3`` uint8 RGB overlay.
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = (1 - alpha) * image + alpha * heatmap
    overlay = np.clip(overlay, 0.0, 1.0)
    return np.uint8(255 * overlay)


def save_gradcam_overlay(
    image: np.ndarray, cam: np.ndarray, out_path: str | Path, alpha: float = 0.45
) -> None:
    """Save a side-by-side original + Grad-CAM overlay PNG."""
    overlay = overlay_heatmap(image, cam, alpha)
    original = np.uint8(255 * np.clip(image, 0.0, 1.0))
    combined = np.concatenate([original, overlay], axis=1)
    cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
