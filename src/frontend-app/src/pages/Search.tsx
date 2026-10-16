import { useInfiniteQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useMemo, useRef } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { ApiError, createSearch, getNextPage } from '../api/client';
import type { SearchResponse } from '../api/types';
import { Doc, Link as LinkIcon, Quote, Search as SearchIcon, Spinner, Tray, Warning } from '../components/Icons';
import { PaperCard, SkeletonCard } from '../components/PaperCard';
import { PaperSheet } from '../components/PaperSheet';
import { SearchBox } from '../components/SearchBox';
import { dataset } from '../data/project';
import { fmtInt } from '../lib/format';
import { useHealth } from '../lib/useHealth';

const PAGE_SIZE = 20;
type PageParam = { searchId: string; cursor: string } | null;

const KIND = {
  doi: { label: 'DOI', icon: LinkIcon },
  exact_title: { label: 'Exact title', icon: Doc },
  text: { label: 'Free text', icon: Quote },
} as const;

export function Search() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const q = params.get('q')?.trim() ?? '';
  const openPaper = params.get('paper');
  const { data: health } = useHealth();
  const ready = health?.state === 'ready';

  const queryKey = useMemo(() => ['search', q], [q]);
  const search = useInfiniteQuery<SearchResponse, Error, { pages: SearchResponse[] }, string[], PageParam>({
    queryKey,
    enabled: q.length > 0,
    initialPageParam: null,
    queryFn: ({ pageParam }) => (pageParam ? getNextPage(pageParam.searchId, pageParam.cursor) : createSearch(q, PAGE_SIZE)),
    getNextPageParam: (last) =>
      last.pagination.has_more && last.pagination.next_cursor ? { searchId: last.search_id, cursor: last.pagination.next_cursor } : undefined,
    staleTime: 25 * 60_000, // searches expire after 30 minutes
    gcTime: 30 * 60_000,
    retry: (n, e) => e instanceof ApiError && e.retryable && e.status !== 0 && n < 2,
  });

  // Expired or forgotten search (API restart): run the original query again.
  const restarting = useRef(false);
  useEffect(() => {
    const e = search.error;
    if (e instanceof ApiError && (e.status === 404 || e.status === 410) && !restarting.current) {
      restarting.current = true;
      queryClient.resetQueries({ queryKey }).finally(() => (restarting.current = false));
    }
  }, [search.error, queryClient, queryKey]);

  const pages = search.data?.pages ?? [];
  const first = pages[0];
  const last = pages[pages.length - 1];
  const cards = pages.flatMap((p) => p.results);

  // Infinite scroll: load the next batch when the sentinel nears the viewport.
  const sentinel = useRef<HTMLDivElement>(null);
  const { hasNextPage, isFetchingNextPage, fetchNextPage, isFetchNextPageError } = search;
  useEffect(() => {
    const el = sentinel.current;
    if (!el || !hasNextPage || isFetchNextPageError) return;
    const io = new IntersectionObserver(
      (entries) => entries[0].isIntersecting && !isFetchingNextPage && fetchNextPage(),
      { rootMargin: '600px 0px' },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage, isFetchNextPageError, cards.length]);

  const setPaper = useCallback(
    (id: string | null) => {
      const next = new URLSearchParams(params);
      if (id) next.set('paper', id);
      else next.delete('paper');
      setParams(next, { replace: !id });
    },
    [params, setParams],
  );
  const closeSheet = useCallback(() => setPaper(null), [setPaper]);

  const submit = (query: string) => {
    if (query === q) queryClient.resetQueries({ queryKey });
    navigate(`/search?q=${encodeURIComponent(query)}`);
  };

  useEffect(() => {
    document.title = q ? `${q.slice(0, 60)} · PaperLens` : 'Search · PaperLens';
    return () => {
      document.title = 'PaperLens';
    };
  }, [q]);

  const seed = first?.query_info.seed_paper_id ? cards.find((c) => c.paper_id === first.query_info.seed_paper_id) : null;
  const kind = first ? KIND[first.query_info.kind] : null;
  const initialError = search.isError && !first ? search.error : null;

  return (
    <>
      <div className="results-header">
        <div className="container">
          <SearchBox compact initial={q} onSubmit={submit} disabled={!ready} />
        </div>
      </div>

      <div className="container">
        {!q && (
          <div className="state">
            <div className="state-icon"><SearchIcon /></div>
            <h1 className="title-2">Search PaperLens</h1>
            <p>Enter a DOI, a paper title, or a paragraph describing your idea.</p>
          </div>
        )}

        {q && search.isPending && (
          <>
            <div className="query-info">
              <div className="skeleton" style={{ width: 220, height: 26 }} />
            </div>
            <ul className="card-list">
              {[0, 1, 2].map((i) => <SkeletonCard key={i} />)}
            </ul>
          </>
        )}

        {initialError && <ErrorState error={initialError} onRetry={() => search.refetch()} />}

        {first && (
          <>
            <div className="query-info">
              {first.results.length > 0 && (
                <div className="result-count">
                  {first.pagination.result_count} {first.pagination.result_count === 1 ? 'paper' : 'papers'}
                </div>
              )}
              {kind && (
                <span className="kind-badge">
                  <kind.icon />
                  Recognized as {kind.label}
                </span>
              )}
              {seed && (
                <span>
                  Showing papers related to <strong style={{ color: 'var(--text)' }}>{seed.title}</strong>
                </span>
              )}
              {!seed && first.query_info.exact_match_ids.length > 1 && (
                <span>{first.query_info.exact_match_ids.length} papers share this title. They're shown first, then papers related to your text.</span>
              )}
              {first.meta.query_truncated && <span>Your text was long, so only its first 512 tokens were used.</span>}
            </div>

            {first.empty_reason ? (
              <EmptyState reason={first.empty_reason} />
            ) : (
              <ul className="card-list">
                {cards.map((c) => (
                  <PaperCard key={`${c.paper_id}-${c.rank}`} card={c} onOpen={setPaper} />
                ))}
                {isFetchingNextPage && [0, 1].map((i) => <SkeletonCard key={`sk${i}`} />)}
              </ul>
            )}

            {!first.empty_reason && last && (
              <div className="list-end">
                <div ref={sentinel} />
                {isFetchNextPageError ? (
                  <>
                    <p style={{ margin: '0 0 12px' }}>{search.error?.message ?? 'Could not load more results.'}</p>
                    <button className="btn btn-secondary" onClick={() => fetchNextPage()}>Try again</button>
                  </>
                ) : hasNextPage ? (
                  <button className="btn btn-secondary" onClick={() => fetchNextPage()} disabled={isFetchingNextPage}>
                    {isFetchingNextPage ? <Spinner /> : null}
                    Load more
                  </button>
                ) : (
                  <span>
                    You've reached the end · {cards.length} of {last.pagination.result_count}
                    {last.pagination.limit_reached ? ` (PaperLens keeps the top ${last.pagination.result_limit})` : ''}
                  </span>
                )}
                <div className="meta-strip">
                  <span>Ranking <b>{first.meta.ranking_method?.toUpperCase() ?? '—'}</b></span>
                  <span>Policy <b>{first.meta.ranking_policy_version}</b></span>
                  <span>Dataset <b>{first.meta.dataset_version}</b></span>
                  {first.meta.index_versions.specter2 && <span>Index <b>{first.meta.index_versions.specter2}</b></span>}
                  {first.meta.index_versions.bm25 && <span>Index <b>{first.meta.index_versions.bm25}</b></span>}
                  <span>Server time <b>{first.meta.elapsed_ms.toFixed(0)} ms</b></span>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      <PaperSheet paperId={openPaper} onClose={closeSheet} />
    </>
  );
}

function EmptyState({ reason }: { reason: NonNullable<SearchResponse['empty_reason']> }) {
  const s = dataset.stats;
  const cfg = dataset.config;
  return (
    <div className="state">
      <div className="state-icon"><Tray /></div>
      {reason === 'doi_not_in_corpus' ? (
        <>
          <h2 className="title-2">This DOI isn't in the corpus</h2>
          <p>
            PaperLens covers the {fmtInt(s.final_papers)} most-cited English NLP papers from {cfg.year_from} to {cfg.year_to} in OpenAlex. Try searching by the paper's title or abstract instead, which finds related work even when the paper itself is missing.
          </p>
        </>
      ) : (
        <>
          <h2 className="title-2">No relevant papers found</h2>
          <p>Try a longer description of your idea, or paste a title and abstract.</p>
        </>
      )}
    </div>
  );
}

function ErrorState({ error, onRetry }: { error: Error; onRetry: () => void }) {
  const api = error instanceof ApiError ? error : null;
  const network = api?.status === 0;
  return (
    <div className="state">
      <div className="state-icon"><Warning /></div>
      <h2 className="title-2">{network ? 'PaperLens is offline' : api && api.status < 500 ? 'Check your search' : 'Something went wrong'}</h2>
      <p>{error.message}</p>
      {(network || api?.retryable) && (
        <button className="btn btn-primary btn-lg" onClick={onRetry}>Try again</button>
      )}
    </div>
  );
}
