"""CLIP-based ranking of candidate dish names against a dish photo."""

from __future__ import annotations

import logging
import os

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

PROMPT_TEMPLATES = {
    "plain": "{}",
    "food": "a photo of {}, a type of food.",
    "menu": "a photo of the dish {} served at a restaurant.",
}


class ClipMatcher:
    def __init__(self, model_name: str | None = None, device: str | None = None, batch_size: int = 16):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self.model_name = model_name or os.environ.get("PRIMARY_CLIP_MODEL", "openai/clip-vit-base-patch32")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        torch.set_num_threads(max(1, int(os.environ.get("TORCH_NUM_THREADS", os.cpu_count() or 4))))
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.embedding_dim = int(self.model.config.projection_dim)
        log.info("CLIP loaded: %s on %s (dim=%d)", self.model_name, self.device, self.embedding_dim)

    # --- embeddings ---------------------------------------------------------------------
    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        feats = []
        with self._torch.no_grad():
            for i in range(0, len(images), self.batch_size):
                batch = [im.convert("RGB") for im in images[i : i + self.batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                f = self.model.get_image_features(**inputs)
                feats.append(self._l2(f).cpu().numpy())
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, self.embedding_dim), dtype=np.float32)

    def embed_texts(self, texts: list[str], template: str = "food") -> np.ndarray:
        tmpl = PROMPT_TEMPLATES.get(template, template)
        prompts = [tmpl.format(t) for t in texts]
        feats = []
        with self._torch.no_grad():
            for i in range(0, len(prompts), 64):
                inputs = self.processor(
                    text=prompts[i : i + 64], return_tensors="pt", padding=True, truncation=True
                ).to(self.device)
                f = self.model.get_text_features(**inputs)
                feats.append(self._l2(f).cpu().numpy())
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, self.embedding_dim), dtype=np.float32)

    def _l2(self, t):
        return t / t.norm(dim=-1, keepdim=True)

    # --- ranking ------------------------------------------------------------------------
    @staticmethod
    def rank_from_embeddings(image_vec: np.ndarray, text_vecs: np.ndarray, names: list[str]) -> list[dict]:
        if len(names) == 0:
            return []
        logits = 100.0 * (text_vecs @ image_vec)
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        order = np.argsort(-probs)
        return [
            {"name": names[i], "score": float(probs[i]), "cosine": float(logits[i] / 100.0)} for i in order
        ]

    def rank(self, image: Image.Image, names: list[str], template: str = "food") -> list[dict]:
        """Rank candidate dish names for one photo. Scores are softmax probabilities."""
        if not names:
            return []
        img = self.embed_images([image])[0]
        txt = self.embed_texts(names, template)
        return self.rank_from_embeddings(img, txt, names)
