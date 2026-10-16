# PaperLens app: MS1 mock-up → MS2 wireframe → working skeleton

## 1. MS1 mock-up (from the proposal)
![MS1 mock-up](design/ms1_mockup.jpg)

One search box for a title, DOI or abstract, then a list of related papers. Each result had a "Why this
paper?" list that included citation-graph reasons ("Shared references", "Cites similar work").

## 2. MS2 wireframe (refined)
![MS2 wireframe](design/ms2_wireframe.svg)

Source: [`design/ms2_wireframe.svg`](design/ms2_wireframe.svg). It shows two screens: the results list, and the
paper details sheet that opens over it.

## 3. What changed, and why

| Change | Why |
|---|---|
| "Why this paper?" now shows **text evidence only**: semantic similarity, shared key terms, the closest abstract sentence. Shared references and co-citation are gone. | MS1 feedback: citation signals mostly measure popularity (`experiments/bias_v1`: re-ranking by citations alone "improves" NDCG@10 by 37%). Explaining a result with them would justify fame rather than relevance. The full explanation is planned for MS3; MS2 shows a labelled placeholder. |
| **Rank first.** Scores are shown small, with their names (semantic similarity, keyword score), and never as percentages or confidence. | Scores only order results within one list. Hybrid search fuses ranks, so a raw score isn't comparable across searches. |
| **Two scores per card.** | The default ranking is hybrid (`retrieval_policy_v2`): BM25 and SPECTER2 lists fused by rank. Showing both lets users see why a paper ranked high. |
| A **details sheet** over the results, deep-linkable with `?paper=`, that keeps the list and its scroll position. | Opening a paper shouldn't lose the user's place in 100 results. |
| **Read paper / Download PDF** with an open-access badge, and a disabled "No PDF" state. | Users want the paper itself. PDFs come through the API's download proxy. |
| Citation counts appear only in the details sheet, labelled as **context**. | Useful information, but never a ranking signal. |
| Clear states: "Preparing" (API loading), "DOI not in corpus", "No relevant papers", and Load more / infinite scroll (20 per page, up to 100). | Defined in [`api_contract.md`](api_contract.md); every state the API can return has a UI. |
| **About and Evaluation pages.** | They explain the method and show the evaluation, including the post-feedback `content_v1` benchmark, read straight from the committed results at build time. |

## 4. Working skeleton (MS2): UI ↔ API ↔ retrieval

Both screenshots are from `docker compose up --build`, served by the `frontend` container (nginx, port 3000)
and calling the `api` container (port 8000).

| Search results (hybrid ranking, both scores) | Details sheet |
|---|---|
| ![results](screenshots/frontend_search_results.jpg) | ![details](screenshots/frontend_paper_details.jpg) |

| Evaluation page (`content_v1`) | API (OpenAPI docs) |
|---|---|
| ![evaluation](screenshots/frontend_evaluation_content_v1.jpg) | ![api](screenshots/api_swagger_docs.jpg) |

**Still placeholders:**
- "Why this paper?" explanations (MS3).
- Mock mode (`npm run dev:mock`) uses word-overlap ranking and placeholder citation counts.

Everything else in the screenshots is live.
