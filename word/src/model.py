"""
Model builder: Vision Transformer via timm.
"""

import torch
import timm

from config import MODEL_NAME, DROP_RATE


def build_model(num_classes: int, device: torch.device | None = None):
    """Instantiate a pretrained ViT-Tiny and move it to *device*.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    device : torch.device, optional
        Defaults to CUDA if available.

    Returns
    -------
    model : nn.Module
    device : torch.device
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=num_classes,
        drop_rate=DROP_RATE,
    )
    model = model.to(device)
    return model, device
