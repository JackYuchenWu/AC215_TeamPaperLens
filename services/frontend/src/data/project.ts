// Project facts, read at build time from the files the pipeline committed.
// Nothing here is typed in by hand except prose labels.
import dataset from '@repo/data/metadata/openalex_nlp_v1.json';
import bm25Manifest from '@repo/artifacts/bm25_v1/manifest.json';
import specterManifest from '@repo/artifacts/specter2_index_v1/manifest.json';
import results from '@repo/experiments/baseline_v1/results.json';
import latencyCpuDocker from '@repo/experiments/baseline_v1/latency_cpu_docker.json';
import latencyCpuWindows from '@repo/experiments/baseline_v1/latency_cpu_windows.json';
import latencyCudaWindows from '@repo/experiments/baseline_v1/latency_cuda_windows.json';
import sampleQueries from '@repo/experiments/baseline_v1/sample_queries.json';

export { dataset, bm25Manifest, specterManifest, results };

export type Method = 'bm25' | 'specter2';
export const METHOD_LABEL: Record<Method, string> = { bm25: 'BM25', specter2: 'SPECTER2' };

export const METRICS = ['recall@5', 'recall@10', 'recall@100', 'ndcg@10', 'map@100', 'mrr@10'] as const;
export type MetricKey = (typeof METRICS)[number];
export const METRIC_LABEL: Record<MetricKey, string> = {
  'recall@5': 'Recall@5',
  'recall@10': 'Recall@10',
  'recall@100': 'Recall@100',
  'ndcg@10': 'NDCG@10',
  'map@100': 'MAP@100',
  'mrr@10': 'MRR@10',
};

type Summary = Record<Method, Record<MetricKey, { mean: number; ci95: [number, number] }>>;
export const summary = results.quality.summary as unknown as Summary;
export const complementarity = results.quality.complementarity;
export const evalSet = results.quality.eval_set;

interface LatencyFile {
  device: string;
  runtime: string;
  [k: string]: unknown;
}
type Stat = { p50_ms: number; p95_ms: number; mean_ms: number; n: number };
const lat = (f: LatencyFile, key: string) => f[key] as Stat;

export const latencyRows = [
  { label: 'BM25, any runtime', file: latencyCpuWindows as LatencyFile, key: 'bm25/title_abstract_query' },
  { label: 'SPECTER2, GPU (RTX 5070)', file: latencyCudaWindows as LatencyFile, key: 'specter2/title_abstract_query' },
  { label: 'SPECTER2, CPU, native Windows', file: latencyCpuWindows as LatencyFile, key: 'specter2/title_abstract_query' },
  { label: 'SPECTER2, CPU, inside Docker', file: latencyCpuDocker as LatencyFile, key: 'specter2/title_abstract_query' },
].map((r) => ({ label: r.label, ...lat(r.file, r.key) }));

export interface SampleResult {
  rank: number;
  paper_id: string;
  title: string;
  year: number | null;
  score: number;
}
export const samples = sampleQueries as unknown as { query: string; bm25: SampleResult[]; specter2: SampleResult[] }[];
