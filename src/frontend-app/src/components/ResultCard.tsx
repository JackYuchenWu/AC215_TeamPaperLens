import { CONFIDENCE_LABEL, clamp01, confidenceLevel, formatPrice } from '../format';
import type { MatchResponse, RankedItem } from '../types';
import RankingList from './RankingList';

interface Props {
  response: MatchResponse;
}

export const ABSTAIN_MESSAGE = "This dish doesn't seem to be on these menus";

function pickWinner(response: MatchResponse): RankedItem | null {
  const { decision, ranking } = response;
  if (decision.abstained || !decision.winner_id) return null;
  return ranking.find((r) => r.id === decision.winner_id) ?? ranking[0] ?? null;
}

export default function ResultCard({ response }: Props) {
  const { decision, ranking, menus } = response;
  const winner = pickWinner(response);

  if (!winner) {
    return (
      <section className="card result" aria-label="Result">
        <h2 className="result__abstain">{ABSTAIN_MESSAGE}</h2>
        {decision.reason && <p className="result__reason">{decision.reason}</p>}
        <RankingList title="Closest items" items={ranking.slice(0, 3)} />
      </section>
    );
  }

  const level = confidenceLevel(decision.confidence_level);
  const label = CONFIDENCE_LABEL[level];
  const score = clamp01(decision.confidence_score);
  const menu = menus.find((m) => m.menu_index === winner.menu_index);
  // the reader often gives the currency once for the whole menu and not for each item
  const price = formatPrice(winner.price, winner.currency ?? menu?.currency ?? null);
  const lang = menu?.menu_language;
  const others = ranking.filter((r) => r.id !== winner.id).slice(0, 2);

  return (
    <section className="card result" aria-label="Result">
      <p className="result__eyebrow">Best match</p>
      <h2 className="result__name">{winner.name_english}</h2>
      {winner.name_original && winner.name_original !== winner.name_english && (
        <p className="result__original" lang={lang || undefined}>
          {winner.name_original}
        </p>
      )}
      {(winner.section || price) && (
        <ul className="chips" aria-label="Details">
          {winner.section && <li className="chip">{winner.section}</li>}
          {price && <li className="chip">{price}</li>}
        </ul>
      )}
      <div className={`conf conf--${level}`}>
        <div
          className="conf__bar"
          role="meter"
          aria-label="Confidence"
          aria-valuemin={0}
          aria-valuemax={1}
          aria-valuenow={score}
          aria-valuetext={label}
        >
          <div className="conf__fill" style={{ width: `${Math.round(score * 100)}%` }} />
        </div>
        <span className="conf__label">{label}</span>
      </div>
      {decision.reason && <p className="result__reason">{decision.reason}</p>}
      <RankingList title="Also possible" items={others} />
    </section>
  );
}
