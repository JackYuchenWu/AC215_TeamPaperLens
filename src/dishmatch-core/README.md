# dishmatch-core

Shared Python package used by every backend container so that the offline pipeline and the
online API run the *same* code.

| Module | Purpose |
|---|---|
| `versioning.py` | SHA-256 helpers, manifest read/write, config hashing |
| `paths.py` | Resolves `data/raw/<v>`, `data/processed/<v>`, `data/models/<v>` |
| `labels.py` | Food-101 label to human dish-name conversion |
| `ocr.py` | `OcrEngine` interface with PaddleOCR (default) and Tesseract (fallback) |
| `menu_parser.py` | Dish-name extraction from OCR lines: rule-based parser and a small LLM parser (Qwen2.5-0.5B-Instruct) |
| `clip_matcher.py` | CLIP image/text embedding and ranking of dish names against a photo |
| `synth_menu.py` | Renders synthetic restaurant menus (with ground truth) for testing OCR + extraction |
| `metrics.py` | Fuzzy name matching, recall, top-k accuracy, MRR |
| `chroma_utils.py` | ChromaDB client with retry + collection naming |

Install extras per need: `dishmatch-core[ocr,clip,llm,chroma]`.

Tests: `pytest tests/` (no model downloads required).
