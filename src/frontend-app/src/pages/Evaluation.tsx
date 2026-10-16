import { motion } from 'framer-motion';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { MetricChart, type MetricRow } from '../components/Charts';
import { Reveal } from '../components/Reveal';
import {
  BENCHMARK_LABEL,
  complementarity,
  content,
  CONTENT_METHOD_LABEL,
  evalSet,
  latencyRows,
  METHOD_LABEL,
  METRIC_LABEL,
  METRICS,
  results,
  samples,
  summary,
  type Benchmark,
  type Method,
} from '../data/project';

const METHODS: Method[] = ['bm25', 'specter2'];
const COLOR: Record<Method, string> = { bm25: 'var(--series-bm25)', specter2: 'var(--series-specter2)' };

function Legend() {
  return (
    <div className="legend" aria-label="Legend">
      {METHODS.map((m) => (
        <span key={m}>
          <i style={{ background: COLOR[m] }} />
          {METHOD_LABEL[m]}
        </span>
      ))}
    </div>
  );
}

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

/** content_v1: the popularity-aware benchmark run after the MS1 feedback. Sorted by long-tail NDCG@10. */
function ContentBenchmark() {
  const [bench, setBench] = useState<Benchmark>('survey_v1');
  const b = content.benchmarks[bench];
  const methods = Object.keys(b.summary).sort((x, y) => b.summary[y]['tail_ndcg@10'] - b.summary[x]['tail_ndcg@10']);
  const best = b.summary[methods[0]]['tail_ndcg@10'];
  return (
    <section className="section">
      <div className="container wide">
        <Reveal>
          <p className="eyebrow">content_v1 · after the Milestone 1 feedback</p>
          <h2 className="title-1">Find the papers popularity would miss.</h2>
          <p className="lede">
            Citation labels reward famous papers: re-ranking by citation count alone looks like a win. So the primary metric is
            long-tail NDCG@10, which counts only relevant papers outside the {100 - content.settings.head_percentile}% most cited
            (≥ {content.settings.head_threshold} citations), read next to the share of famous papers in the top 10. Both benchmarks are time-aware.
          </p>
        </Reveal>
        <Reveal className="chart-card" delay={0.08}>
          <div className="chart-head">
            <div>
              <h3 className="title-3">{BENCHMARK_LABEL[bench]}</h3>
              <p className="small muted" style={{ margin: '4px 0 0' }}>
                {b.n_queries} queries · relevant papers: median {b.labels.median_citations} citations, {pct(b.labels.head_share)} famous
              </p>
            </div>
            <div className="segmented" role="tablist" aria-label="Benchmark">
              {(Object.keys(BENCHMARK_LABEL) as Benchmark[]).map((k) => (
                <button key={k} role="tab" aria-selected={bench === k} onClick={() => setBench(k)}>
                  {bench === k && <motion.span layoutId="seg-bench" className="seg-thumb" transition={{ type: 'spring', stiffness: 500, damping: 38 }} />}
                  {k === 'survey_v1' ? 'Surveys' : 'Citations'}
                </button>
              ))}
            </div>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="data">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Long-tail NDCG@10</th>
                  <th>Δ vs SPECTER2 [95% CI]</th>
                  <th>NDCG@10</th>
                  <th>Recall@100</th>
                  <th>Famous in top 10</th>
                </tr>
              </thead>
              <tbody>
                {methods.map((m) => {
                  const r = b.summary[m];
                  const d = b.paired_vs_specter2[m]?.['tail_ndcg@10'];
                  return (
                    <tr key={m}>
                      <td>{CONTENT_METHOD_LABEL[m] ?? m}</td>
                      <td className={r['tail_ndcg@10'] === best ? 'best' : undefined}>{r['tail_ndcg@10'].toFixed(3)}</td>
                      <td>
                        {d ? (
                          <>
                            {d.diff >= 0 ? '+' : ''}
                            {d.diff.toFixed(3)}
                            <span className="ci">{d.ci95[0].toFixed(3)} – {d.ci95[1].toFixed(3)}</span>
                          </>
                        ) : (
                          'reference'
                        )}
                      </td>
                      <td>{r['ndcg@10'].toFixed(3)}</td>
                      <td>{r['recall@100'].toFixed(3)}</td>
                      <td>{pct(r['head_share@10'])}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Reveal>
        <p className="small muted" style={{ marginTop: 16 }}>
          Survey benchmark: NLP surveys in the corpus are the queries and the papers they cite are the expert-curated answers. The popularity control
          wins plain NDCG@10 by filling the top 10 with famous papers, and comes last on the long tail. Qwen3-Embedding-0.6B is the best encoder;
          fusing BM25 helps SPECTER2 and bge-large but adds nothing measurable on top of Qwen3. Source: <span className="mono">experiments/content_v1</span>.
        </p>
      </div>
    </section>
  );
}

export function Evaluation() {
  const [view, setView] = useState<'chart' | 'table'>('chart');
  const [sampleIdx, setSampleIdx] = useState(0);
  const rows: MetricRow[] = METRICS.map((k) => ({
    label: METRIC_LABEL[k],
    values: METHODS.map((m) => ({ key: m, label: METHOD_LABEL[m], color: COLOR[m], mean: summary[m][k].mean, ci: summary[m][k].ci95 })),
  }));
  const r100 = { b: summary.bm25['recall@100'].mean, s: summary.specter2['recall@100'].mean };
  const lift = ((r100.s - r100.b) / r100.b) * 100;
  const sample = samples[sampleIdx];
  const k = 5;
  const bmTop = sample.bm25.slice(0, k);
  const spTop = sample.specter2.slice(0, k);
  const shared = new Set(bmTop.map((r) => r.paper_id).filter((id) => spTop.some((r) => r.paper_id === id)));

  return (
    <>
      <section className="hero" style={{ paddingBottom: 80 }}>
        <div className="container">
          <Reveal>
            <p className="eyebrow accent">Evaluation · {results.experiment}</p>
            <h1 className="headline">
              Meaning beats
              <br />
              <span className="gradient-text">matching. Slightly.</span>
            </h1>
            <p className="lede">
              {evalSet.n_queries} fixed queries. Each is a paper's title and abstract; the right answers are the papers it cites. SPECTER2 wins on every metric, and the gap widens deeper in the list.
            </p>
          </Reveal>
        </div>
      </section>

      <section className="section alt" style={{ paddingTop: 80 }}>
        <div className="container wide">
          <Reveal className="chart-card">
            <div className="chart-head">
              <div>
                <h2 className="title-3">Retrieval quality</h2>
                <p className="small muted" style={{ margin: '4px 0 0' }}>Mean over {evalSet.n_queries} queries; whiskers show the 95% confidence interval.</p>
              </div>
              <div style={{ display: 'flex', gap: 18, alignItems: 'center', flexWrap: 'wrap' }}>
                <Legend />
                <div className="segmented" role="tablist" aria-label="View">
                  {(['chart', 'table'] as const).map((v) => (
                    <button key={v} role="tab" aria-selected={view === v} onClick={() => setView(v)}>
                      {view === v && <motion.span layoutId="seg-view" className="seg-thumb" transition={{ type: 'spring', stiffness: 500, damping: 38 }} />}
                      {v === 'chart' ? 'Chart' : 'Table'}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            {view === 'chart' ? (
              <MetricChart rows={rows} />
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table className="data">
                  <thead>
                    <tr>
                      <th>Method</th>
                      {METRICS.map((m) => <th key={m}>{METRIC_LABEL[m]}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {METHODS.map((method) => (
                      <tr key={method}>
                        <td>{METHOD_LABEL[method]}</td>
                        {METRICS.map((m) => {
                          const v = summary[method][m];
                          const best = METHODS.every((o) => summary[o][m].mean <= v.mean);
                          return (
                            <td key={m} className={best ? 'best' : undefined}>
                              {v.mean.toFixed(3)}
                              <span className="ci">{v.ci95[0].toFixed(3)}–{v.ci95[1].toFixed(3)}</span>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Reveal>
          <p className="small muted" style={{ marginTop: 16 }}>
            Eval set <span className="mono">{evalSet.eval_set_version}</span>: {evalSet.n_queries} queries sampled (seed {evalSet.seed}) from {evalSet.n_eligible.toLocaleString('en-US')} papers with at least {evalSet.min_in_corpus_refs} in-corpus references. The query paper is excluded from its own results.
          </p>
        </div>
      </section>

      <ContentBenchmark />

      <section className="section">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">What we learned</p>
            <h2 className="title-1">Four findings from the MS2 baseline.</h2>
          </Reveal>
          <div className="findings" style={{ marginTop: 56 }}>
            <Reveal className="finding">
              <div className="big">+{lift.toFixed(0)}%</div>
              <p><strong>SPECTER2 is better on every metric.</strong> At the top of the list the gap is small and the intervals overlap. Deeper down it is clear: Recall@100 {r100.s.toFixed(3)} vs {r100.b.toFixed(3)}.</p>
            </Reveal>
            <Reveal className="finding" delay={0.06}>
              <div className="big">{Math.round(complementarity.mean_top10_overlap * 100)}%</div>
              <p><strong>The two methods find different papers.</strong> Their top-10 lists share only {Math.round(complementarity.mean_top10_overlap * 100)}% of results on average.</p>
            </Reveal>
            <Reveal className="finding" delay={0.12}>
              <div className="big">
                {complementarity['ndcg@10_per_query_specter2_wins']}
                <span className="muted" style={{ fontWeight: 500 }}> / </span>
                {complementarity['ndcg@10_per_query_bm25_wins']}
                <span className="muted" style={{ fontWeight: 500 }}> / </span>
                {complementarity['ndcg@10_per_query_ties']}
              </div>
              <p><strong>Neither method dominates per query.</strong> By NDCG@10, SPECTER2 wins {complementarity['ndcg@10_per_query_specter2_wins']} queries, BM25 wins {complementarity['ndcg@10_per_query_bm25_wins']}, and {complementarity['ndcg@10_per_query_ties']} tie.</p>
            </Reveal>
            <Reveal className="finding" delay={0.18}>
              <div className="big">{complementarity.recall_union_top50_each.toFixed(3)}</div>
              <p><strong>Simply merging lists is not enough.</strong> The union of each method's top 50 reaches recall {complementarity.recall_union_top50_each.toFixed(3)}, below SPECTER2 alone at 100 ({r100.s.toFixed(3)}). This motivated rank fusion, now the live default (hybrid), rather than merging lists.</p>
            </Reveal>
          </div>
        </div>
      </section>

      <section className="section alt">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">Side by side</p>
            <h2 className="title-1">Same query. Different answers.</h2>
            <p className="lede">The top {k} results from each method on real sample queries. Papers both methods found are marked.</p>
          </Reveal>
          <div className="chips" style={{ justifyContent: 'flex-start', marginTop: 36 }} role="tablist" aria-label="Sample query">
            {samples.map((s, i) => (
              <button
                key={s.query}
                role="tab"
                aria-selected={i === sampleIdx}
                className="chip"
                onClick={() => setSampleIdx(i)}
                style={i === sampleIdx ? { background: 'var(--text)', color: 'var(--bg)', borderColor: 'var(--text)' } : undefined}
              >
                {s.query}
              </button>
            ))}
          </div>
          <div className="compare" style={{ marginTop: 28 }}>
            {(
              [
                ['bm25', bmTop],
                ['specter2', spTop],
              ] as const
            ).map(([m, list]) => (
              <motion.div key={`${m}-${sampleIdx}`} className="compare-col" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}>
                <h3 className="title-3">
                  <i style={{ background: COLOR[m] }} />
                  {METHOD_LABEL[m]}
                </h3>
                <ol>
                  {list.map((r) => (
                    <li key={r.paper_id} className={shared.has(r.paper_id) ? 'shared' : undefined}>
                      <span className="r">{r.rank}</span>
                      <span className="t">{r.title}</span>
                      <span className="y">{r.year ?? ''}</span>
                    </li>
                  ))}
                </ol>
              </motion.div>
            ))}
          </div>
          <p className="small muted" style={{ marginTop: 16 }}>
            {shared.size} of {k} shared for this query. From <span className="mono">experiments/baseline_v1/sample_queries.json</span>.
          </p>
        </div>
      </section>

      <section className="section">
        <div className="container wide">
          <Reveal>
            <p className="eyebrow">Speed</p>
            <h2 className="title-1">Fast enough to feel instant.</h2>
            <p className="lede">Per query, k = 10, title + abstract as the query. Measured in-process, so HTTP is not included.</p>
          </Reveal>
          <Reveal className="table-wrap" delay={0.08}>
            <table className="data">
              <thead>
                <tr><th>Setup</th><th>p50</th><th>p95</th><th>Queries</th></tr>
              </thead>
              <tbody>
                {latencyRows.map((r) => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    <td>{r.p50_ms < 10 ? r.p50_ms.toFixed(1) : Math.round(r.p50_ms)} ms</td>
                    <td>{r.p95_ms < 10 ? r.p95_ms.toFixed(1) : Math.round(r.p95_ms)} ms</td>
                    <td>{r.n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Reveal>
          <div className="note-list" style={{ marginTop: 64 }}>
            <Reveal className="note">
              <h3 className="title-3">Reproducible</h3>
              <p>A cold Docker run re-pulled the data and rebuilt both indexes on CPU, then reproduced every metric to three decimals on the committed queries.</p>
            </Reveal>
            <Reveal className="note" delay={0.08}>
              <h3 className="title-3">Docker p95 is noisy</h3>
              <p>On a laptop the Docker tail varies a lot between runs. It will be re-measured on the course VM before it is quoted.</p>
            </Reveal>
            <Reveal className="note" delay={0.16}>
              <h3 className="title-3">The benchmark is fixed</h3>
              <p>The eval set is committed. Re-sampling queries on a fresh pull moved NDCG@10 with no change to the system, so the file defines the benchmark.</p>
            </Reveal>
          </div>
          <Reveal className="center" delay={0.1}>
            <div style={{ display: 'flex', gap: 28, justifyContent: 'center', marginTop: 72, flexWrap: 'wrap' }}>
              <Link className="link-arrow" to="/">Try a search</Link>
              <Link className="link-arrow" to="/about">How PaperLens works</Link>
            </div>
          </Reveal>
        </div>
      </section>
    </>
  );
}
