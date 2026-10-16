import { useState, type ReactNode } from 'react';

interface Tip {
  x: number;
  y: number;
  content: ReactNode;
}

/** Papers per publication year: one series, so no legend; hover shows the count. */
export function YearChart({ data }: { data: Record<string, number> }) {
  const [tip, setTip] = useState<(Tip & { id: string }) | null>(null);
  const entries = Object.entries(data).sort(([a], [b]) => Number(a) - Number(b));
  const max = Math.max(...entries.map(([, v]) => v));
  const niceMax = Math.ceil(max / 500) * 500;
  const W = 760;
  const H = 260;
  const pad = { l: 44, r: 8, t: 12, b: 28 };
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const slot = iw / entries.length;
  const bw = Math.min(36, slot - 2);
  const ticks = Array.from({ length: niceMax / 500 + 1 }, (_, i) => i * 500).filter((t) => t % 1000 === 0 || niceMax <= 2000);

  return (
    <div className="chart" style={{ position: 'relative' }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Papers per publication year">
        {ticks.map((t) => {
          const y = pad.t + ih - (t / niceMax) * ih;
          return (
            <g key={t}>
              <line className={t === 0 ? 'axis-line' : 'grid-line'} x1={pad.l} x2={W - pad.r} y1={y} y2={y} />
              <text x={pad.l - 10} y={y + 4} textAnchor="end" fontSize="12">{t.toLocaleString('en-US')}</text>
            </g>
          );
        })}
        {entries.map(([year, v], i) => {
          const h = (v / niceMax) * ih;
          const x = pad.l + i * slot + (slot - bw) / 2;
          const y = pad.t + ih - h;
          const r = Math.min(4, h / 2);
          return (
            <g key={year}>
              <path
                d={`M${x},${pad.t + ih} V${y + r} Q${x},${y} ${x + r},${y} H${x + bw - r} Q${x + bw},${y} ${x + bw},${y + r} V${pad.t + ih} Z`}
                fill="var(--series-specter2)"
                opacity={tip && tip.id !== year ? 0.45 : 1}
                style={{ transition: 'opacity .2s' }}
              />
              <text x={x + bw / 2} y={H - 8} textAnchor="middle" fontSize="12">{`'${year.slice(2)}`}</text>
              <rect
                x={pad.l + i * slot}
                y={pad.t}
                width={slot}
                height={ih}
                fill="transparent"
                onMouseEnter={() =>
                  setTip({
                    id: year,
                    x: ((x + bw / 2) / W) * 100,
                    y: (y / H) * 100,
                    content: (
                      <>
                        <b>{year}</b> · {v.toLocaleString('en-US')} papers
                      </>
                    ),
                  })
                }
                onMouseLeave={() => setTip(null)}
              />
            </g>
          );
        })}
      </svg>
      {tip && (
        <div className="chart-tooltip" style={{ left: `${tip.x}%`, top: `${tip.y}%` }}>
          {tip.content}
        </div>
      )}
    </div>
  );
}

export interface MetricRow {
  label: string;
  values: { key: string; label: string; color: string; mean: number; ci: [number, number] }[];
}

/** Horizontal grouped bars on one shared 0–max axis, with 95% CI whiskers and direct labels. */
export function MetricChart({ rows, max = 0.4 }: { rows: MetricRow[]; max?: number }) {
  const [tip, setTip] = useState<(Tip & { id: string }) | null>(null);
  const W = 760;
  const bar = 14;
  const gap = 4;
  const group = rows[0]?.values.length ?? 2;
  const rowH = group * bar + (group - 1) * gap + 26;
  const pad = { l: 104, r: 56, t: 6, b: 26 };
  const H = pad.t + rows.length * rowH + pad.b;
  const iw = W - pad.l - pad.r;
  const sx = (v: number) => pad.l + (v / max) * iw;
  const ticks = [0, 0.1, 0.2, 0.3, 0.4].filter((t) => t <= max);

  return (
    <div className="chart" style={{ position: 'relative' }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Retrieval quality by metric, BM25 versus SPECTER2">
        {ticks.map((t) => (
          <g key={t}>
            <line className={t === 0 ? 'axis-line' : 'grid-line'} x1={sx(t)} x2={sx(t)} y1={pad.t} y2={H - pad.b} />
            <text x={sx(t)} y={H - 6} textAnchor="middle" fontSize="12">{t.toFixed(1)}</text>
          </g>
        ))}
        {rows.map((row, ri) => {
          const y0 = pad.t + ri * rowH + 13;
          return (
            <g key={row.label}>
              <text x={pad.l - 14} y={y0 + (group * bar + (group - 1) * gap) / 2 + 4} textAnchor="end" fontSize="13" fontWeight={500} style={{ fill: 'var(--text)' }}>
                {row.label}
              </text>
              {row.values.map((v, vi) => {
                const y = y0 + vi * (bar + gap);
                const w = Math.max(sx(v.mean) - pad.l, 1);
                const id = `${row.label}-${v.key}`;
                const dim = tip && tip.id !== id;
                return (
                  <g key={v.key} style={{ opacity: dim ? 0.4 : 1, transition: 'opacity .2s' }}>
                    <path
                      d={`M${pad.l},${y} H${pad.l + w - 4} Q${pad.l + w},${y} ${pad.l + w},${y + 4} V${y + bar - 4} Q${pad.l + w},${y + bar} ${pad.l + w - 4},${y + bar} H${pad.l} Z`}
                      fill={v.color}
                    />
                    <line className="whisker" x1={sx(v.ci[0])} x2={sx(v.ci[1])} y1={y + bar / 2} y2={y + bar / 2} strokeWidth={1.5} />
                    <line className="whisker" x1={sx(v.ci[0])} x2={sx(v.ci[0])} y1={y + 3} y2={y + bar - 3} strokeWidth={1.5} />
                    <line className="whisker" x1={sx(v.ci[1])} x2={sx(v.ci[1])} y1={y + 3} y2={y + bar - 3} strokeWidth={1.5} />
                    <text x={sx(v.ci[1]) + 8} y={y + bar / 2 + 4} fontSize="12" style={{ fontVariantNumeric: 'tabular-nums' }}>
                      {v.mean.toFixed(3)}
                    </text>
                    <rect
                      x={pad.l}
                      y={y - gap / 2}
                      width={iw}
                      height={bar + gap}
                      fill="transparent"
                      onMouseEnter={() =>
                        setTip({
                          id,
                          x: (sx(v.mean) / W) * 100,
                          y: (y / H) * 100,
                          content: (
                            <>
                              <b>{v.label}</b> · {row.label}
                              <br />
                              {v.mean.toFixed(4)} <span style={{ color: 'var(--text-3)' }}>95% CI {v.ci[0].toFixed(3)}–{v.ci[1].toFixed(3)}</span>
                            </>
                          ),
                        })
                      }
                      onMouseLeave={() => setTip(null)}
                    />
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
      {tip && (
        <div className="chart-tooltip" style={{ left: `${tip.x}%`, top: `${tip.y}%` }}>
          {tip.content}
        </div>
      )}
    </div>
  );
}
