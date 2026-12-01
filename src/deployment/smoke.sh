#!/usr/bin/env bash
# End-to-end smoke test against a running backend (default http://localhost:8000).
# Uses the sample images in docs/samples/. Requires curl and python (or python3).
set -euo pipefail
cd "$(dirname "$0")/../.."
API="${1:-http://localhost:8000}"
# Use a Python that really runs: some machines have only python3, or a python shim that fails.
PY=""
for candidate in python python3; do
  if "$candidate" -c "" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
[ -n "$PY" ] || { echo "smoke.sh needs python or python3" >&2; exit 1; }
echo "== health"; curl -sS "$API/health"; echo
echo "== version"; curl -sS "$API/api/version" | "$PY" -c "import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ('mode','vlm_model','decision_model','prompt_version','thresholds')})"
echo "== match (dish + 1 menu, explain)"
curl -sS -w '\nHTTP %{http_code} in %{time_total}s\n' \
  -F dish_image=@docs/samples/dish_photo.jpg -F menu_images=@docs/samples/menu_photo.png \
  -F top_k=3 -F explain=true "$API/api/match" | "$PY" -c "
import json,sys
raw=sys.stdin.read().rstrip('\n'); body, _, tail = raw.rpartition('\n')
try:
    d=json.loads(body)
except json.JSONDecodeError:
    print(raw); sys.exit(1)
if 'error' in d: print('ERROR', d); sys.exit(1)
print('items read:', [len(m['items']) for m in d['menus']], 'lang:', d['menus'][0]['menu_language'], 'cuisine:', d['menus'][0]['cuisine_hint'])
for r in d['ranking']: print(f\"  {r['rank']}. {r['name_english']!r} ({r['name_original']!r}) p_match={r['p_match']:.2f} p_choice={r['p_choice']:.2f}\")
print('decision:', d['decision']); print('timings_ms:', d['timings_ms']); print('warnings:', d['warnings']); print(tail)
"
