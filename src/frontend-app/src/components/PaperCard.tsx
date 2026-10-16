import { AnimatePresence, motion } from 'framer-motion';
import { memo, useState } from 'react';
import type { PaperCard as Card } from '../api/types';
import { authorLine, metricLabels, readUrl } from '../lib/format';
import { DownloadButton } from './DownloadButton';
import { Chevron, External, Info } from './Icons';

function WhyThisPaper({ card }: { card: Card }) {
  const [open, setOpen] = useState(false);
  const id = `why-${card.paper_id}`;
  return (
    <div className="why">
      <button className="why-toggle" aria-expanded={open} aria-controls={id} onClick={() => setOpen((o) => !o)}>
        <Chevron />
        Why this paper?
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            id={id}
            className="why-panel"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.35, ease: [0.28, 0.11, 0.32, 1] }}
          >
            <div className="why-inner">
              <strong>Explanation coming in MS3</strong>
              {card.match_type === 'exact'
                ? 'This paper exactly matches your DOI or title.'
                : 'PaperLens will explain each recommendation with evidence from the text itself, never from how famous a paper is.'}
              {card.match_type !== 'exact' && (
                <div className="why-signals" aria-label="Planned evidence">
                  <span>Semantic similarity</span>
                  <span>Shared key terms</span>
                  <span>Closest abstract sentence</span>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export const PaperCard = memo(function PaperCard({ card, onOpen }: { card: Card; onOpen: (id: string) => void }) {
  const metrics = metricLabels(card);
  const read = readUrl(card.links);
  return (
    <motion.li
      className={`card${card.match_type === 'exact' ? ' exact' : ''}`}
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.28, 0.11, 0.32, 1] }}
    >
      <div className="rank" aria-label={`Rank ${card.rank}`}>
        <small>#</small>
        {card.rank}
      </div>
      <div className="card-body">
        {(card.match_type === 'exact' || card.is_open_access) && (
          <div className="card-badges">
            {card.match_type === 'exact' && <span className="badge exact">Exact match</span>}
            {card.is_open_access && <span className="badge oa">Open access</span>}
          </div>
        )}
        <h2 className="card-title">
          <button onClick={() => onOpen(card.paper_id)}>{card.title}</button>
        </h2>
        <div className="byline">
          {authorLine(card.authors, card.author_count)}
          {card.year !== null && (
            <>
              <span className="sep">·</span>
              {card.year}
            </>
          )}
          {card.venue && (
            <>
              <span className="sep">·</span>
              {card.venue}
            </>
          )}
        </div>
        {card.has_abstract && card.abstract_snippet ? (
          <p className="snippet">{card.abstract_snippet}</p>
        ) : (
          <p className="snippet empty">Abstract unavailable. This paper was matched on its title.</p>
        )}
        <div className="card-footer">
          <button className="btn btn-primary" onClick={() => onOpen(card.paper_id)}>
            <Info />
            Details
          </button>
          {read ? (
            <a className="btn btn-secondary" href={read} target="_blank" rel="noreferrer">
              <External />
              Read paper
            </a>
          ) : (
            <button className="btn btn-secondary" disabled>
              <External />
              Read paper
            </button>
          )}
          <DownloadButton download={card.download} title={card.title} readHref={read} />
          {metrics.length > 0 && (
            <span className="metric">
              {metrics.map((mt, i) => (
                <span key={mt.name} title={`${mt.name}, ${mt.ref}. Orders results within this list; not a confidence.`}>
                  {i > 0 && <span className="sep"> · </span>}
                  {mt.name} <b>{mt.value}</b>
                </span>
              ))}
            </span>
          )}
        </div>
        <WhyThisPaper card={card} />
      </div>
    </motion.li>
  );
});

export function SkeletonCard() {
  return (
    <li className="card skeleton-card" aria-hidden>
      <div className="rank">
        <div className="skeleton" style={{ width: 30, height: 26, marginLeft: 'auto' }} />
      </div>
      <div>
        <div className="skeleton" style={{ width: '78%', height: 22 }} />
        <div className="skeleton" style={{ width: '46%', height: 14, marginTop: 12 }} />
        <div className="skeleton" style={{ width: '100%', height: 12, marginTop: 18 }} />
        <div className="skeleton" style={{ width: '94%', height: 12, marginTop: 8 }} />
        <div className="skeleton" style={{ width: '60%', height: 12, marginTop: 8 }} />
        <div style={{ display: 'flex', gap: 8, marginTop: 20 }}>
          <div className="skeleton" style={{ width: 92, height: 34, borderRadius: 999 }} />
          <div className="skeleton" style={{ width: 118, height: 34, borderRadius: 999 }} />
        </div>
      </div>
    </li>
  );
}
