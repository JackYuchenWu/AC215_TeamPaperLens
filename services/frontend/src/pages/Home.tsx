import { Link, useNavigate } from 'react-router-dom';
import { SearchBox } from '../components/SearchBox';
import { Reveal } from '../components/Reveal';
import { Graph, Layers, Sparkle } from '../components/Icons';
import { useHealth } from '../lib/useHealth';
import { API_BASE } from '../api/client';
import { dataset, latencyRows, samples } from '../data/project';
import { fmtInt } from '../lib/format';

const EXAMPLES = [
  ...samples.slice(0, 3).map((s) => ({ kind: 'Idea', q: s.query })),
  { kind: 'Title', q: 'PaperQA: Retrieval-Augmented Generative Agent for Scientific Research' },
  { kind: 'DOI', q: '10.48550/arxiv.2312.07559' },
];

export function Home() {
  const navigate = useNavigate();
  const { data: health } = useHealth();
  const ready = health?.state === 'ready';
  const go = (q: string) => navigate(`/search?q=${encodeURIComponent(q)}`);
  const stats = dataset.stats;
  const cpu = latencyRows.find((r) => r.label.includes('native Windows'));

  return (
    <>
      <section className="hero">
        <div className="container">
          <Reveal>
            <p className="eyebrow accent">Related-paper discovery for NLP</p>
            <h1 className="headline">
              Find the papers
              <br />
              <span className="gradient-text">keywords miss.</span>
            </h1>
            <p className="lede">
              Paste a DOI, a title, or a whole abstract. PaperLens searches {fmtInt(stats.final_papers)} NLP papers by meaning and returns the ones most worth reading next.
            </p>
          </Reveal>
          <Reveal delay={0.1}>
            <SearchBox onSubmit={go} disabled={!ready} autoFocus />
            {health?.state === 'preparing' && (
              <p className="search-hint">Loading the corpus, indexes and SPECTER2. Search turns on in a few seconds.</p>
            )}
            {health?.state === 'offline' && (
              <div className="offline-note">
                <strong>The PaperLens API isn't reachable</strong> at <code>{API_BASE}</code>. Start it with <code>docker compose up</code> from the repo root, or run <code>npm run dev:mock</code> to try the interface with demo data.
              </div>
            )}
            {ready && (
              <p className="search-hint">
                <kbd>Enter</kbd> to search · <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
              </p>
            )}
            <div className="chips">
              {EXAMPLES.map((e) => (
                <button key={e.q} className="chip" onClick={() => go(e.q)} disabled={!ready}>
                  <span className="chip-kind">{e.kind}</span>
                  {e.q.length > 48 ? `${e.q.slice(0, 46)}…` : e.q}
                </button>
              ))}
            </div>
          </Reveal>
        </div>
      </section>

      <section className="section alt">
        <div className="container wide">
          <Reveal className="center">
            <h2 className="title-1">One box. Three ways in.</h2>
            <p className="lede">PaperLens works out what you typed and picks the right search for it. No modes, no filters to learn.</p>
          </Reveal>
          <div className="tiles" style={{ marginTop: 56 }}>
            <Reveal className="tile">
              <div className="tile-icon"><Layers /></div>
              <h3 className="title-3">A DOI or exact title</h3>
              <p>Finds that paper, shows it first, then ranks the papers whose content sits closest to it.</p>
            </Reveal>
            <Reveal className="tile" delay={0.08}>
              <div className="tile-icon"><Sparkle /></div>
              <h3 className="title-3">An idea or an abstract</h3>
              <p>Hybrid search: SPECTER2 encodes the meaning of your text and BM25 matches its exact terms, and the two rankings are fused. Papers that use different words for the same idea still surface.</p>
            </Reveal>
            <Reveal className="tile" delay={0.16}>
              <div className="tile-icon"><Graph /></div>
              <h3 className="title-3">Content first, not fame first</h3>
              <p>Ranking uses only what papers say, never how often they are cited, so relevant lesser-known work isn't crowded out. Next milestone: a "Why this paper?" grounded in the text.</p>
            </Reveal>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container wide">
          <div className="stats">
            <Reveal className="stat">
              <div className="stat-value">{fmtInt(stats.final_papers)}</div>
              <div className="stat-label">NLP papers from OpenAlex, 2015–2026</div>
            </Reveal>
            <Reveal className="stat" delay={0.06}>
              <div className="stat-value">{fmtInt(stats.citation_edges_total)}</div>
              <div className="stat-label">citation edges, {fmtInt(stats.citation_edges_in_corpus)} inside the corpus</div>
            </Reveal>
            <Reveal className="stat" delay={0.12}>
              <div className="stat-value">{Math.round(stats.open_access_pct)}%</div>
              <div className="stat-label">marked open access</div>
            </Reveal>
            <Reveal className="stat" delay={0.18}>
              <div className="stat-value">
                {cpu ? Math.round(cpu.p50_ms) : '—'}
                <span style={{ fontSize: '0.45em', marginLeft: 4 }}>ms</span>
              </div>
              <div className="stat-label">median SPECTER2 search on a laptop CPU</div>
            </Reveal>
          </div>
          <Reveal className="center" delay={0.1}>
            <div style={{ display: 'flex', gap: 28, justifyContent: 'center', marginTop: 72, flexWrap: 'wrap' }}>
              <Link className="link-arrow" to="/about">How PaperLens works</Link>
              <Link className="link-arrow" to="/evaluation">See the evaluation</Link>
            </div>
          </Reveal>
        </div>
      </section>
    </>
  );
}
