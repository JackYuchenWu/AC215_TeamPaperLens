import type { RankedItem } from '../types';

interface Props {
  title: string;
  items: RankedItem[];
}

/** Names only. The model's numbers live in the menu sheet, not on the result card. */
export default function RankingList({ title, items }: Props) {
  if (items.length === 0) return null;
  return (
    <div className="ranking">
      <h3 className="ranking__title">{title}</h3>
      <ul>
        {items.map((item) => (
          <li key={`${item.menu_index}-${item.id}`}>
            <span className="ranking__name">{item.name_english}</span>
            {item.name_original && item.name_original !== item.name_english && (
              <span className="ranking__original">{item.name_original}</span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
