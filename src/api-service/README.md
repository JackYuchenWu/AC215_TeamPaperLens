# api-service

FastAPI backend. It reads the menu with the reader model, then ranks the menu items against the dish
photo with the scorer.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/match` | Match a dish photo against menu photos |
| POST | `/api/menu/parse` | Read the items on menu photos |
| GET | `/api/version` | Versions and settings |
| GET | `/health` | Model status |
| GET | `/docs` | Interactive API documentation |

Test: `cd src/api-service && uv run pytest ../dishmatch-core/tests tests --cov`
