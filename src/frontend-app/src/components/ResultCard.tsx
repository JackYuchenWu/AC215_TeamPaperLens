import { formatPrice, pct } from '../format';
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
        <p className="result__abstain">{ABSTAIN_MESSAGE}</p>
        {decision.reason && <p className="result__reason">{decision.reason}</p>}
        <RankingList title="Closest items" items={ranking.slice(0, 3)} />
      </section>
    );
  }

  const percent = Math.round(Math.max(0, Math.min(1, winner.p_choice)) * 100);
  const price = formatPrice(winner.price, winner.currency);
  const lang = menus.find((m) => m.menu_index === winner.menu_index)?.menu_language;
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
      <div className="prob">
        <div
          className="prob__bar"
          role="meter"
          aria-label="Chance this is your dish"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
        >
          <div className="prob__fill" style={{ width: `${percent}%` }} />
        </div>
        <span className="prob__pct">{pct(winner.p_choice)}</span>
      </div>
      {(winner.section || price) && (
        <p className="result__meta">
          {winner.section && <span>{winner.section}</span>}
          {price && <span>{price}</span>}
        </p>
      )}
      {decision.reason && <p className="result__reason">{decision.reason}</p>}
      <RankingList title="Also possible" items={others} />
    </section>
  );
}
