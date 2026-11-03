import { pct } from '../format';
import type { RankedItem } from '../types';

interface Props {
  title: string;
  items: RankedItem[];
}

export default function RankingList({ title, items }: Props) {
  if (items.length === 0) return null;
  return (
    <div className="ranking">
      <h3 className="ranking__title">{title}</h3>
      <ul>
        {items.map((item) => (
          <li key={`${item.menu_index}-${item.id}`}>
            <span className="ranking__name">
              {item.name_english}
              {item.name_original && item.name_original !== item.name_english && (
                <small>{item.name_original}</small>
              )}
            </span>
            <span className="ranking__pct">{pct(item.p_choice)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
