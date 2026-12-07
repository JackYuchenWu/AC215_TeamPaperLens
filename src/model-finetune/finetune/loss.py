"""SigLIP sigmoid loss with several positive images per text.

The original SigLIP loss assumes one positive per row (the diagonal). Our batches hold several
photos of the same dish and one text per dish, so the target matrix has one 1 per image row and
``images_per_class`` 1s per text column. Every image-text pair is an independent binary decision,
which is exactly what the app reads as P(match) = sigmoid(scale * cosine + bias).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sigmoid_loss(img: torch.Tensor, txt: torch.Tensor, labels: torch.Tensor, log_scale: torch.Tensor,
                 bias: torch.Tensor) -> torch.Tensor:
    """img [B, D], txt [C, D] (both L2-normalised), labels [B, C] in {0, 1}. Mean over images."""
    logits = img.float() @ txt.float().T * log_scale.exp() + bias
    signs = 2.0 * labels - 1.0
    return -F.logsigmoid(signs * logits).sum() / img.shape[0]
