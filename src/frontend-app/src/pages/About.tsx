import { Link } from 'react-router-dom';
import { YearChart } from '../components/Charts';
import { Reveal } from '../components/Reveal';
import { bm25Manifest, dataset, specterManifest } from '../data/project';
import { fmtInt } from '../lib/format';

export function About() {
  const s = dataset.stats;
  const c = dataset.config;
  const topics = Object.values(c.topic_names).join(' and ');
  const removed = s.raw_records - s.final_papers;

  return (
    <>
      <section className="hero" style={{ paddingBottom: 90 }}>
        <div className="container">
          <Reveal>
            <p className="eyebrow accent">About PaperLens</p>
            <h1 className="headline">
              Related work,
              <br />
              <span className="gradient-text">found and explained.</span>
            </h1>
            <p className="lede">
              Finding related papers takes more than the right keywords. PaperLens fuses lexical search with dense embeddings, so NLP researchers and graduate students can find papers that describe the same idea in different words, including relevant papers that popularity-driven search would bury.
            </p>
          </Reveal>
        </div>
      </section>

      <section className="section alt">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">The question</p>
            <h2 className="title-1" style={{ maxWidth: 860 }}>
              Do content-only hybrid retrieval methods carry over to related-paper discovery in NLP, and how much popularity bias does each retrieval signal add?
            </h2>
          </Reveal>
          <div className="note-list" style={{ marginTop: 64 }}>
            <Reveal className="note">
              <h3 className="title-3">Keywords miss synonyms</h3>
              <p>BM25 is fast and interpretable but depends on term overlap. Papers that phrase the same research question differently slip through.</p>
            </Reveal>
            <Reveal className="note" delay={0.08}>
              <h3 className="title-3">Embeddings capture meaning</h3>
              <p>SPECTER2 learns document representations from citations, so semantically similar papers sit close together even without shared words.</p>
            </Reveal>
            <Reveal className="note" delay={0.16}>
              <h3 className="title-3">Citations reward fame</h3>
              <p>Re-ranking by citation count alone raised NDCG@10 by 37% without better content. So citations are used to audit bias, not to rank, and the evaluation measures the long tail.</p>
            </Reveal>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container wide">
          <Reveal className="center">
            <p className="eyebrow">Architecture</p>
            <h2 className="title-1">Four containers. One command.</h2>
            <p className="lede">
              <span className="mono">docker compose up --build</span> pulls the data, builds both indexes, starts the API and serves this site. Each step is idempotent and versioned.
            </p>
          </Reveal>
          <div className="pipeline" style={{ marginTop: 56 }}>
            {[
              { n: '01 · data-pipeline', t: 'OpenAlex → corpus', d: 'Pull, filter, clean, deduplicate, extract citation edges, write a manifest.', tag: 'Done' },
              { n: '02 · indexer', t: 'Indexes', d: 'BM25 index and SPECTER2 embeddings in a FAISS vector index.', tag: 'Done' },
              { n: '03 · api', t: 'FastAPI', d: 'Detects DOI, title or text, runs hybrid search, paginates and proxies PDFs.', tag: 'Done · 49 tests' },
              { n: '04 · frontend', t: 'PaperLens UI', d: 'This site, served by nginx. Search, details, downloads and the evaluation story.', tag: 'Done' },
            ].map((step, i) => (
              <Reveal key={step.n} className="step" delay={i * 0.08}>
                <div className="step-num">{step.n}</div>
                <h3 className="title-3">{step.t}</h3>
                <p>{step.d}</p>
                <span className="step-tag">{step.tag}</span>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      <section className="section alt">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">The data · {dataset.dataset_version}</p>
            <h2 className="title-1">The most-cited corner of NLP.</h2>
            <p className="lede">
              {fmtInt(s.raw_records)} of the most-cited English papers on {topics} from {c.year_from} to {c.year_to}, pulled from OpenAlex for ${dataset.ingest.api_cost_usd_this_run.toFixed(2)} in {Math.round(dataset.ingest.download_seconds_this_run)} seconds.
            </p>
          </Reveal>
          <div className="stats" style={{ marginTop: 64 }}>
            <Reveal className="stat">
              <div className="stat-value">{fmtInt(s.final_papers)}</div>
              <div className="stat-label">papers after removing {fmtInt(removed)} duplicates and unusable records</div>
            </Reveal>
            <Reveal className="stat" delay={0.06}>
              <div className="stat-value">{fmtInt(s.citation_edges_total)}</div>
              <div className="stat-label">citation edges; {fmtInt(s.citation_edges_in_corpus)} stay inside the corpus</div>
            </Reveal>
            <Reveal className="stat" delay={0.12}>
              <div className="stat-value">{s.mean_references_per_paper.toFixed(1)}</div>
              <div className="stat-label">references per paper on average, {s.mean_in_corpus_references_per_paper.toFixed(1)} of them in the corpus</div>
            </Reveal>
            <Reveal className="stat" delay={0.18}>
              <div className="stat-value">{s.pct_missing_abstract.toFixed(1)}%</div>
              <div className="stat-label">have no abstract; they are kept and searched by title</div>
            </Reveal>
          </div>
          <Reveal className="chart-card" delay={0.1}>
            <div className="chart-head">
              <div>
                <h3 className="title-3">Papers per publication year</h3>
                <p className="small muted" style={{ margin: '4px 0 0' }}>Sorted by citations at pull time, so recent years are thinner.</p>
              </div>
            </div>
            <YearChart data={s.year_distribution} />
          </Reveal>
          <p className="small muted" style={{ marginTop: 16 }}>
            Cleaning: {fmtInt(s.dup_same_title)} title duplicates, {fmtInt(s.dup_same_doi)} DOI duplicates, {fmtInt(s.dropped_front_matter)} front-matter records and {fmtInt(s.dropped_no_title)} without a title removed. Types: {fmtInt(s.type_distribution['conference-paper'])} conference papers, {fmtInt(s.type_distribution.article)} articles, {fmtInt(s.type_distribution.preprint)} preprints.
          </p>
        </div>
      </section>

      <section className="section">
        <div className="container wide">
          <Reveal className="center">
            <p className="eyebrow">The models</p>
            <h2 className="title-1">Two baselines, pinned and versioned.</h2>
            <p className="lede">Both return the same result format, so the API can switch between them and the evaluation compares them on equal terms.</p>
          </Reveal>
          <div className="specs" style={{ marginTop: 56 }}>
            <Reveal className="spec">
              <h3 className="title-2">BM25</h3>
              <div className="version">{bm25Manifest.index_version}</div>
              <ul>
                <li><span>Library</span><span className="mono">{bm25Manifest.library}</span></li>
                <li><span>Variant</span><span>{bm25Manifest.params.method}, k1 {bm25Manifest.params.k1}, b {bm25Manifest.params.b}</span></li>
                <li><span>Text processing</span><span>{bm25Manifest.params.stemmer} stemming, stopwords</span></li>
                <li><span>Vocabulary</span><span>{fmtInt(bm25Manifest.vocab_size)} terms</span></li>
                <li><span>Build time</span><span>{bm25Manifest.build_seconds.toFixed(1)} s</span></li>
              </ul>
            </Reveal>
            <Reveal className="spec" delay={0.08}>
              <h3 className="title-2">SPECTER2</h3>
              <div className="version">{specterManifest.index_version}</div>
              <ul>
                <li><span>Base model</span><span className="mono">{specterManifest.base_model}@{specterManifest.hf_revisions['allenai/specter2_base'].slice(0, 8)}</span></li>
                <li><span>Adapters</span><span>proximity (papers), ad-hoc query (short text)</span></li>
                <li><span>Vectors</span><span>{specterManifest.embedding_dim}-dim, {specterManifest.normalization} normalized</span></li>
                <li><span>Index</span><span className="mono">{specterManifest.vector_index.type}</span></li>
                <li><span>Encoding</span><span>{Math.round(specterManifest.encode_seconds)} s on GPU · {Math.round(specterManifest.docs_per_second)} docs/s</span></li>
              </ul>
            </Reveal>
          </div>
        </div>
      </section>

      <section className="section alt">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">How a search is answered · retrieval_policy_v2</p>
            <h2 className="title-1">It reads your query first.</h2>
          </Reveal>
          <Reveal className="table-wrap" delay={0.08}>
            <table className="data" style={{ marginTop: 0 }}>
              <thead>
                <tr><th>You enter</th><th style={{ textAlign: 'left' }}>PaperLens returns</th></tr>
              </thead>
              <tbody>
                <tr><td>A DOI</td><td style={{ textAlign: 'left', whiteSpace: 'normal' }}>That paper first, then up to 99 related papers: its SPECTER2 neighbours and its BM25 matches, fused by rank.</td></tr>
                <tr><td>An exact title</td><td style={{ textAlign: 'left', whiteSpace: 'normal' }}>Same as a DOI. If several papers share the title, all of them, then text retrieval.</td></tr>
                <tr><td>Under 25 words</td><td style={{ textAlign: 'left', whiteSpace: 'normal' }}>SPECTER2 with the keyword (ad-hoc query) adapter, fused with BM25.</td></tr>
                <tr><td>A pasted abstract</td><td style={{ textAlign: 'left', whiteSpace: 'normal' }}>SPECTER2 with the paper adapter (up to 512 tokens), fused with BM25.</td></tr>
              </tbody>
            </table>
          </Reveal>
          <p className="small muted" style={{ marginTop: 16 }}>Fusion: weighted reciprocal rank fusion of each method's top 100, weights 0.6 SPECTER2 and 0.4 BM25, m = 60. Each search keeps the top 100 papers for 30 minutes. Scores only order results within one list, so the interface shows rank first.</p>
        </div>
      </section>

      <section className="section">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">What's next, and what to watch</p>
            <h2 className="title-1">Honest about the limits.</h2>
          </Reveal>
          <div className="note-list" style={{ marginTop: 56 }}>
            <Reveal className="note">
              <h3 className="title-3">Milestone 3</h3>
              <p>Switch the dense encoder to Qwen3-Embedding-0.6B, the best on both benchmarks, if its CPU latency allows. Grow the corpus to all NLP-topic works (v2). Add "Why this paper?" from shared key terms and the closest abstract sentence.</p>
            </Reveal>
            <Reveal className="note" delay={0.08}>
              <h3 className="title-3">Weak supervision</h3>
              <p>Cited papers stand in for relevance judgments, and those labels lean towards famous papers. Survey reference lists are the primary, expert-curated benchmark, and long-tail NDCG@10 keeps popularity from looking like quality.</p>
            </Reveal>
            <Reveal className="note" delay={0.16}>
              <h3 className="title-3">Coverage and fairness</h3>
              <p>The v1 corpus is the most-cited slice of two topics, which favours established work. The v2 profile drops that cutoff. Citation count is never a ranking signal, and PaperLens does not claim to find every related paper.</p>
            </Reveal>
          </div>
          <Reveal className="center" delay={0.1}>
            <div style={{ display: 'flex', gap: 28, justifyContent: 'center', marginTop: 72, flexWrap: 'wrap' }}>
              <Link className="link-arrow" to="/evaluation">See the evaluation</Link>
              <Link className="link-arrow" to="/">Try a search</Link>
            </div>
          </Reveal>
        </div>
      </section>
    </>
  );
}
