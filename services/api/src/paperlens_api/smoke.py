"""End-to-end smoke test against a running API: the frontend's sequence from the contract.

    python -m paperlens_api.smoke --base-url http://localhost:8000
    docker compose exec api python -m paperlens_api.smoke

Waits for /health, runs a DOI search, a free-text search, loads more results, opens details and
tries one PDF download. Prints one line per step; exits 1 if any contract check fails.
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

DOI_QUERY = "10.48550/arxiv.2312.07559"  # PaperQA, in openalex_nlp_v1
TEXT_QUERY = "retrieval augmented generation for scientific literature"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--wait", type=float, default=120, help="seconds to wait for /health to be ready")
    p.add_argument("--skip-download", action="store_true", help="don't fetch a PDF from the internet")
    args = p.parse_args(argv)
    failures: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("  ok   " if ok else "  FAIL ") + msg)
        if not ok:
            failures.append(msg)

    with httpx.Client(base_url=args.base_url, timeout=60) as c:
        deadline = time.time() + args.wait
        while True:
            try:
                h = c.get("/health")
                if h.status_code == 200:
                    break
                state = h.json()["checks"]
            except httpx.HTTPError as exc:
                state = str(exc)
            if time.time() > deadline:
                print(f"API not ready after {args.wait:.0f}s: {state}")
                return 1
            time.sleep(2)
        hb = h.json()
        print(f"health: {hb['status']} dataset={hb['dataset_version']} papers={hb['num_papers']}")

        t = time.perf_counter()
        r = c.post("/api/v1/searches", json={"query": DOI_QUERY, "page_size": 5})
        body = r.json()
        print(f"search DOI {DOI_QUERY}: HTTP {r.status_code} in {1000 * (time.perf_counter() - t):.0f} ms "
              f"(server {body.get('meta', {}).get('elapsed_ms')} ms)")
        check(r.status_code == 201, "POST /api/v1/searches returns 201")
        check(body["query_info"]["kind"] == "doi" and body["query_info"]["seed_paper_id"] is not None,
              "DOI resolves to a seed paper")
        check(body["results"][0]["match_type"] == "exact", "first card is the exact match")
        for card in body["results"]:
            print(f"    {card['rank']:>3}. [{card['match_type']}] {card['title'][:80]}")

        r2 = c.get(f"/api/v1/searches/{body['search_id']}/results",
                   params={"cursor": body["pagination"]["next_cursor"]})
        check(r2.status_code == 200 and r2.json()["results"][0]["rank"] == 6, "load more continues at rank 6")

        r3 = c.post("/api/v1/searches", json={"query": TEXT_QUERY, "page_size": 5})
        b3 = r3.json()
        print(f"search text {TEXT_QUERY!r}: kind={b3['query_info']['kind']} method={b3['meta']['ranking_method']} "
              f"server {b3['meta']['elapsed_ms']} ms")
        for card in b3["results"]:
            sim = (card["metrics"] or {}).get("semantic_similarity")
            print(f"    {card['rank']:>3}. ({sim}) {card['title'][:80]}")
        check(r3.status_code == 201 and len(b3["results"]) == 5, "free-text search returns a full page")

        pid = body["query_info"]["seed_paper_id"]
        d = c.get(f"/api/v1/papers/{pid}")
        check(d.status_code == 200 and d.json()["paper"]["paper_id"] == pid, f"GET /api/v1/papers/{pid}")

        if not args.skip_download:
            card = next((x for x in body["results"] + b3["results"] if x["download"]["available"]), None)
            if card:
                dl = c.get(card["download"]["url"])
                ok = dl.status_code == 200 and dl.content[:4] == b"%PDF"
                print(f"download {card['paper_id']}: HTTP {dl.status_code}, {len(dl.content):,} bytes")
                check(ok or dl.status_code in (502, 504), "download returns a PDF or a documented upstream error")

        e = c.post("/api/v1/searches", json={"query": "ok", "page_size": 99})
        check(e.status_code == 422 and e.json()["error"]["code"] == "invalid_page_size", "errors use the shared shape")

    print("PASS" if not failures else f"FAILED: {len(failures)} check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
