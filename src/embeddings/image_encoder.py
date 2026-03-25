from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


@dataclass(frozen=True)
class EncoderConfig:
    model_name: str
    device: str = "cpu"


class ImageEncoder:
    def __init__(self, config: EncoderConfig) -> None:
        if config.model_name != "torchvision/efficientnet_b0":
            raise ValueError(f"Unsupported embedding model: {config.model_name}")

        weights = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=weights)
        model.classifier = torch.nn.Identity()
        model.eval()

        self.config = config
        self.model = model.to(config.device)
        self.transforms = weights.transforms()

    def encode_paths(self, image_paths: list[Path]) -> np.ndarray:
        batch_tensors: list[torch.Tensor] = []

        for path in image_paths:
            with Image.open(path) as image:
                batch_tensors.append(self.transforms(image.convert("RGB")))

        batch = torch.stack(batch_tensors).to(self.config.device)
        with torch.no_grad():
            embeddings = self.model(batch)
            embeddings = torch.nn.functional.normalize(embeddings, dim=1)

        return embeddings.detach().cpu().numpy().astype(np.float32)
