# MCP Service

MCP server that would expose PaperLens to AI agents as tools: `search_related_papers(query)`,
`get_paper(paper_id)` and `explain_match(seed, result)`. It would call `api-service` at `http://api-service:8000`
and run on port 8080, as in the template.

**Status: not part of Milestone 2.** It is planned for after the "Why this paper?" explanations (MS3), so
agents get the same evidence as the web app. It isn't in `docker-compose.yml` until it has code.

Follow the standard service layout described in the [root README](../../README.md#service-layout).
