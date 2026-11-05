import { formatPrice, languageName, pct } from '../format';
import type { ConfidenceLevel, MenuDoc, MenuItem, RankedItem } from '../types';

interface Props {
  menus: MenuDoc[];
  ranking: RankedItem[];
  winnerId: string | null;
  winnerMenuIndex?: number | null;
  /** Colours the winner's left border; null when the model abstained. */
  level?: ConfidenceLevel | null;
}

interface Group {
  section: string | null;
  items: MenuItem[];
}

/** Keeps the menu's own order; starts a new group whenever the section changes. */
function groupBySection(items: MenuItem[]): Group[] {
  const groups: Group[] = [];
  for (const item of items) {
    const last = groups[groups.length - 1];
    if (last && last.section === item.section) last.items.push(item);
    else groups.push({ section: item.section, items: [item] });
  }
  return groups;
}

const key = (menuIndex: number, id: string) => `${menuIndex}:${id}`;

/**
 * Everything the reader model got out of the photos, with the model's percentage per item.
 * This is the only place percentages are shown.
 */
export default function MenuSheet({
  menus,
  ranking,
  winnerId,
  winnerMenuIndex = null,
  level = null,
}: Props) {
  if (menus.length === 0) return null;

  const share = new Map(ranking.map((r) => [key(r.menu_index, r.id), r.p_choice]));

  const isWinner = (menu: MenuDoc, item: MenuItem) =>
    winnerId !== null &&
    item.id === winnerId &&
    (winnerMenuIndex === null || winnerMenuIndex === menu.menu_index);

  return (
    <details className={level ? `card sheet conf--${level}` : 'card sheet'}>
      <summary>See what we read</summary>
      <div className="sheet__body">
        {menus.map((menu) => {
          const language = menu.menu_language ? languageName(menu.menu_language) : '';
          const cuisine =
            menu.cuisine_hint && menu.cuisine_hint.toLowerCase() !== language.toLowerCase()
              ? menu.cuisine_hint
              : '';
          return (
            <div className="menu" key={menu.menu_index}>
              <p className="menu__head">
                <strong>Menu {menu.menu_index + 1}</strong>
                {language && <> · {language}</>}
                {cuisine && <> · {cuisine}</>}
                {menu.items.length === 0 && <> · nothing readable</>}
              </p>
              {groupBySection(menu.items).map((group, gi) => (
                <div key={`${menu.menu_index}-${group.section ?? ''}-${gi}`}>
                  {group.section && <p className="menu__section">{group.section}</p>}
                  <ul>
                    {group.items.map((item) => {
                      const price = formatPrice(item.price ?? null, item.currency ?? menu.currency);
                      const p = share.get(key(menu.menu_index, item.id));
                      const winner = isWinner(menu, item);
                      const original =
                        item.name_original && item.name_original !== item.name_english
                          ? item.name_original
                          : '';
                      return (
                        <li
                          key={item.id}
                          className={winner ? 'menu__item is-winner' : 'menu__item'}
                          aria-current={winner ? 'true' : undefined}
                        >
                          <span className="menu__text">
                            <span className="menu__name">
                              {item.name_english || item.name_original}
                            </span>
                            {(original || price) && (
                              <span className="menu__sub">
                                {original && (
                                  <span lang={menu.menu_language || undefined}>{original}</span>
                                )}
                                {price && <span>{price}</span>}
                              </span>
                            )}
                          </span>
                          <span className="menu__pct">{p === undefined ? '–' : pct(p)}</span>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          );
        })}
      </div>
    </details>
  );
}
