# api-service

FastAPI backend that runs the proposal's online flow: menu photo -> OCR -> dish names ->
CLIP ranking against the dish photo. Port 8000; interactive docs at `/docs`.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | status + which components are loaded |
| GET | `/api/version` | | data/model versions, manifests, model card |
| POST | `/api/menu/parse` | `menu_image` | OCR lines (text, confidence, bbox) + extracted `dish_names` |
| POST | `/api/match` | `dish_image`, `menu_image`, `top_k` | `menu` (as above) + `ranking` [{rank, name, score, cosine}] + timings |
| POST | `/api/match/text` | `dish_image`, `dish_names` (comma-separated), `top_k` | `ranking` only (skips OCR; handy for the frontend while iterating) |
| POST | `/api/similar` | `dish_image`, `top_k` | nearest dataset dishes from the ChromaDB image index |

Example:

```bash
curl -s -F dish_image=@data/processed/v1/images224/img_0000.jpg \
        -F menu_image=@data/processed/v1/menus/menu_000.png \
        -F top_k=3 http://localhost:8000/api/match | python -m json.tool
```

At startup the service reads `data/models/<MODEL_VERSION>/model_card.json` (written by
`model-training`) to pick the CLIP checkpoint and prompt template, then loads CLIP, the OCR
engine (`OCR_ENGINE`) and the menu parser (`MENU_PARSER`). Model weights are cached in the
`model_cache` volume, so the first start downloads about 600 MB and later starts are fast.
If ChromaDB is unreachable the service still starts and only `/api/similar` returns 503.

Tests (fake components, no downloads): `make test`.
