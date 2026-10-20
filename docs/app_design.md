# PaperLens app design

## MS1 mock-up
![MS1 mock-up](design/ms1_mockup.jpg)

A search box for a title, DOI or abstract and a list of related papers, each with a "Why this paper?" list
that included citation-graph reasons.

## MS2 wireframe
![MS2 wireframe](design/ms2_wireframe.svg)

Two screens: the results list and the paper details sheet that opens over it
([source](design/ms2_wireframe.svg)).

Changes since MS1:
- "Why this paper?" will use text evidence only (semantic similarity, shared terms, the closest abstract
  sentence). Citation signals mostly measure popularity: in `experiments/bias_v1`, re-ranking by citations
  alone raised NDCG@10 by 37%, so they would explain fame rather than relevance.
- Results show rank first, with the BM25 and SPECTER2 scores small and labelled, never as percentages. The
  default ranking is a rank fusion of the two, so raw scores aren't comparable across searches.
- The details sheet opens over the results (deep link with `?paper=`) and keeps the list and scroll position.
- Read paper / Download PDF with an open-access badge; disabled when no PDF is available.
- Citation counts appear only in the details sheet, as context, not as a ranking signal.
- Every API state has a UI: "Preparing", "DOI not in corpus", "No relevant papers", and paging (20 per page, up
  to 100). See [`api_contract.md`](api_contract.md).
- About and Evaluation pages, built from the committed experiment results.

## MS2 app skeleton (UI -> API -> retrieval)

Screenshots from `docker compose up --build`: the `frontend-app` container (nginx, port 3000) calling
`api-service` (port 8000).

| Search results | Details sheet |
|---|---|
| ![results](screenshots/frontend_search_results.jpg) | ![details](screenshots/frontend_paper_details.jpg) |

| Evaluation page | API docs |
|---|---|
| ![evaluation](screenshots/frontend_evaluation_content_v1.jpg) | ![api](screenshots/api_swagger_docs.jpg) |

Search, paging, details and PDF download work against the real API. Placeholders: the "Why this paper?"
explanations (MS3), and mock mode (`npm run dev:mock`), which uses word-overlap ranking and placeholder citation counts.
