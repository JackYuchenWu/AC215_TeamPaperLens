"""OCR engines behind one small interface.

The proposal uses PaddleOCR. Tesseract is kept as a fallback so the pipeline still runs on
machines where the Paddle wheels are unavailable, and so the two can be compared.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class OcrLine:
    text: str
    confidence: float
    bbox: list[list[float]]  # 4 corner points [[x, y], ...] in pixels

    @property
    def top(self) -> float:
        return min(p[1] for p in self.bbox)

    @property
    def left(self) -> float:
        return min(p[0] for p in self.bbox)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(float(self.confidence), 4)
        d["bbox"] = [[round(float(x), 1), round(float(y), 1)] for x, y in self.bbox]
        return d


class OcrEngine(Protocol):
    name: str

    def read(self, image: Image.Image) -> list[OcrLine]: ...


def _sort_reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """Sort top-to-bottom, then left-to-right (bucket rows by a line-height tolerance)."""
    if not lines:
        return lines
    heights = [max(p[1] for p in l.bbox) - l.top for l in lines]
    tol = max(4.0, float(np.median(heights)) * 0.6)
    return sorted(lines, key=lambda l: (round(l.top / tol), l.left))


class PaddleOcrEngine:
    name = "paddleocr"

    def __init__(self, lang: str = "en"):
        from paddleocr import PaddleOCR  # heavy import, keep lazy

        try:  # PaddleOCR 3.x
            self._ocr = PaddleOCR(
                lang=lang,
                text_detection_model_name=os.environ.get("PADDLE_DET_MODEL", "PP-OCRv5_mobile_det"),
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                # oneDNN + PIR executor crashes on some CPU builds (ConvertPirAttribute2RuntimeAttribute);
                # plain CPU inference is reliable and fast enough for menus.
                enable_mkldnn=False,
            )
            self._v3 = True
        except TypeError:  # PaddleOCR 2.x
            self._ocr = PaddleOCR(lang=lang, use_angle_cls=False, show_log=False)
            self._v3 = False
        # Warm up so that an inference-time failure surfaces here and get_ocr_engine can fall back.
        self.read(Image.new("RGB", (64, 32), "white"))
        log.info("PaddleOCR initialised (v3 API=%s)", self._v3)

    def read(self, image: Image.Image) -> list[OcrLine]:
        arr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()  # Paddle expects BGR
        lines: list[OcrLine] = []
        if self._v3:
            for res in self._ocr.predict(arr):
                data = res if isinstance(res, dict) else res.json.get("res", res.json)
                texts = data.get("rec_texts", [])
                scores = data.get("rec_scores", [])
                polys = data.get("rec_polys", data.get("dt_polys", []))
                for text, score, poly in zip(texts, scores, polys):
                    lines.append(OcrLine(str(text), float(score), np.asarray(poly, dtype=float).tolist()))
        else:
            result = self._ocr.ocr(arr, cls=False) or []
            for page in result:
                for box, (text, score) in page or []:
                    lines.append(OcrLine(str(text), float(score), [list(map(float, p)) for p in box]))
        return _sort_reading_order(lines)


class TesseractOcrEngine:
    name = "tesseract"

    def __init__(self, lang: str = "eng"):
        import pytesseract

        self._pt = pytesseract
        self._lang = lang
        log.info("Tesseract %s initialised", pytesseract.get_tesseract_version())

    def read(self, image: Image.Image) -> list[OcrLine]:
        data = self._pt.image_to_data(
            image.convert("RGB"), lang=self._lang, output_type=self._pt.Output.DICT, config="--psm 6"
        )
        groups: dict[tuple, dict] = {}
        for i, word in enumerate(data["text"]):
            word = (word or "").strip()
            conf = float(data["conf"][i])
            if not word or conf < 0:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            g = groups.setdefault(key, {"words": [], "confs": [], "x0": 1e9, "y0": 1e9, "x1": 0, "y1": 0})
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            g["words"].append(word)
            g["confs"].append(conf)
            g["x0"], g["y0"] = min(g["x0"], x), min(g["y0"], y)
            g["x1"], g["y1"] = max(g["x1"], x + w), max(g["y1"], y + h)
        lines = []
        for g in groups.values():
            x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
            lines.append(
                OcrLine(
                    " ".join(g["words"]),
                    float(np.mean(g["confs"])) / 100.0,
                    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                )
            )
        return _sort_reading_order(lines)


def get_ocr_engine(name: str | None = None) -> OcrEngine:
    """Build the configured OCR engine; fall back to Tesseract if PaddleOCR cannot load."""
    name = (name or os.environ.get("OCR_ENGINE", "paddle")).lower()
    if name in {"paddle", "paddleocr"}:
        try:
            return PaddleOcrEngine()
        except Exception as exc:  # noqa: BLE001 - we want to degrade gracefully
            log.warning("PaddleOCR unavailable (%s); falling back to Tesseract", exc)
            return TesseractOcrEngine()
    if name == "tesseract":
        return TesseractOcrEngine()
    raise ValueError(f"Unknown OCR_ENGINE={name!r} (expected 'paddle' or 'tesseract')")
