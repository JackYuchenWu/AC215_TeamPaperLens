import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ApiError, getPaper } from '../api/client';
import { fmtInt, readUrl } from '../lib/format';
import { DownloadButton } from './DownloadButton';
import { External, Search, Warning } from './Icons';

const TYPE_LABEL: Record<string, string> = {
  'conference-paper': 'Conference paper',
  article: 'Journal article',
  preprint: 'Preprint',
};

/** Full metadata for one paper: GET /api/v1/papers/{paper_id}. */
export function PaperDetail({ paperId, onNavigate }: { paperId: string; onNavigate?: () => void }) {
  const navigate = useNavigate();
  const [allAuthors, setAllAuthors] = useState(false);
  const { data, error, isLoading } = useQuery({
    queryKey: ['paper', paperId],
    queryFn: () => getPaper(paperId),
    staleTime: 10 * 60_000,
    retry: (n, e) => e instanceof ApiError && e.retryable && n < 2,
  });

  if (isLoading) {
    return (
      <div aria-busy>
        <div className="skeleton" style={{ width: 120, height: 14, marginTop: 14 }} />
        <div className="skeleton" style={{ width: '90%', height: 30, marginTop: 16 }} />
        <div className="skeleton" style={{ width: '64%', height: 30, marginTop: 10 }} />
        <div className="skeleton" style={{ width: '50%', height: 16, marginTop: 20 }} />
        <div className="counts" style={{ marginTop: 34 }}>
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="skeleton" style={{ height: 76, borderRadius: 14 }} />
          ))}
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="state" style={{ padding: '40px 0 60px' }}>
        <div className="state-icon"><Warning /></div>
        <h2 className="title-3">Couldn't load this paper</h2>
        <p>{error instanceof Error ? error.message : 'Unknown error.'}</p>
      </div>
    );
  }

  const p = data.paper;
  const read = readUrl(p.links);
  const authors = allAuthors || p.authors.length <= 12 ? p.authors : p.authors.slice(0, 12);
  const c = p.citation_counts;

  const findRelated = () => {
    onNavigate?.();
    navigate(`/search?q=${encodeURIComponent(p.doi ?? p.title)}`);
  };

  return (
    <article>
      <p className="eyebrow accent" style={{ marginTop: 14, marginBottom: 0 }}>
        {[p.publication_type ? (TYPE_LABEL[p.publication_type] ?? p.publication_type) : null, p.year]
          .filter(Boolean)
          .join(' · ') || 'Paper'}
      </p>
      <h2 className="detail-title">{p.title}</h2>
      <p className="detail-authors">
        {authors.length ? authors.join(', ') : 'Unknown authors'}
        {authors.length < p.authors.length && (
          <button onClick={() => setAllAuthors(true)}>+{p.authors.length - authors.length} more</button>
        )}
      </p>

      <div className="detail-actions">
        {read && (
          <a className="btn btn-primary btn-lg" href={read} target="_blank" rel="noreferrer">
            <External />
            Read paper
          </a>
        )}
        <DownloadButton download={p.download} title={p.title} readHref={read} size="lg" />
        <button className="btn btn-secondary btn-lg" onClick={findRelated}>
          <Search />
          Find related papers
        </button>
      </div>

      <div className="counts">
        <div className="count">
          <div className="count-value">{fmtInt(c.global_citations)}</div>
          <div className="count-label">Citations (OpenAlex)</div>
        </div>
        <div className="count">
          <div className="count-value">{fmtInt(c.in_corpus_citations)}</div>
          <div className="count-label">Cited by papers in corpus</div>
        </div>
        <div className="count">
          <div className="count-value">{fmtInt(c.references)}</div>
          <div className="count-label">References</div>
        </div>
        <div className="count">
          <div className="count-value">{fmtInt(c.in_corpus_references)}</div>
          <div className="count-label">References in corpus</div>
        </div>
      </div>

      <section className="detail-section">
        <h3>Abstract</h3>
        {p.has_abstract && p.abstract ? (
          <p className="detail-abstract">{p.abstract}</p>
        ) : (
          <p className="detail-abstract muted">No abstract is stored for this paper. It is searched by title only.</p>
        )}
      </section>

      <section className="detail-section">
        <h3>Publication</h3>
        <dl className="facts">
          {p.venue && (<><dt>Venue</dt><dd>{p.venue}</dd></>)}
          {p.publication_date && (<><dt>Published</dt><dd>{new Date(p.publication_date + 'T00:00:00').toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })}</dd></>)}
          {p.doi && (<><dt>DOI</dt><dd><a href={`https://doi.org/${p.doi}`} target="_blank" rel="noreferrer" className="mono">{p.doi}</a></dd></>)}
          {p.primary_topic && (<><dt>Topic</dt><dd>{p.primary_topic}</dd></>)}
          <dt>Open access</dt>
          <dd>{p.is_open_access ? 'Yes' : 'No'}</dd>
          <dt>OpenAlex ID</dt>
          <dd><a href={`https://openalex.org/${p.paper_id}`} target="_blank" rel="noreferrer" className="mono">{p.paper_id}</a></dd>
          <dt>Dataset</dt>
          <dd className="mono">{data.meta.dataset_version}</dd>
        </dl>
      </section>
    </article>
  );
}
