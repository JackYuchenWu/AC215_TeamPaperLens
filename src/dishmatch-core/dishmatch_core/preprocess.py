"""Image loading, normalisation and hashing shared by the backend and the pipeline."""

from __future__ import annotations

import base64
import hashlib
import io

from PIL import Image, ImageOps, UnidentifiedImageError


class BadImage(ValueError):
    pass


def load_image(data: bytes, what: str = "image") -> Image.Image:
    if not data:
        raise BadImage(f"{what}: empty file")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise BadImage(f"{what}: not a valid image ({exc})") from exc
    return ImageOps.exif_transpose(im).convert("RGB")


def resize_max_side(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    longest = max(w, h)
    if longest <= max_side:
        return im
    scale = max_side / longest
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def to_jpeg_bytes(im: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def to_data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
