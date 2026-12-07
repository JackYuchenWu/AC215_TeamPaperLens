"""Decode any input format, normalise, resize and fingerprint one image (runs in worker processes)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 80_000_000

_zip_cache: dict[str, zipfile.ZipFile] = {}


def read_bytes(root: Path, ref: str, zip_name: str) -> bytes:
    if ref.startswith("zip:"):
        z = _zip_cache.get(zip_name)
        if z is None:
            z = _zip_cache[zip_name] = zipfile.ZipFile(root / zip_name)
        return z.read(ref[4:])
    return (root / ref).read_bytes()


def decode(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    if getattr(im, "is_animated", False):
        im.seek(0)                              # GIF / animated WebP: first frame
    im.load()
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def resize_max_side(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    if max(w, h) <= max_side:
        return im
    s = max_side / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def process(data: bytes, max_side: int, quality: int, min_side: int) -> dict:
    """-> {"jpeg", "phash", "src_sha256", "size"} or {"error", "src_sha256"}."""
    src_sha = hashlib.sha256(data).hexdigest()
    try:
        im = decode(data)
    except Exception as exc:  # noqa: BLE001 - any decoder failure means "skip this file"
        return {"error": f"decode: {type(exc).__name__}: {exc}", "src_sha256": src_sha}
    if min(im.size) < min_side:
        return {"error": f"too small: {im.size}", "src_sha256": src_sha}
    im = resize_max_side(im, max_side)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return {"jpeg": buf.getvalue(), "phash": int(str(imagehash.phash(im)), 16), "src_sha256": src_sha,
            "size": list(im.size)}
