import { formatPrice, languageName } from '../format';
import type { MenuDoc, MenuItem } from '../types';

interface Props {
  menus: MenuDoc[];
  winnerId: string | null;
  winnerMenuIndex?: number | null;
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

export default function MenuSheet({ menus, winnerId, winnerMenuIndex = null }: Props) {
  if (menus.length === 0) return null;

  const isWinner = (menu: MenuDoc, item: MenuItem) =>
    winnerId !== null &&
    item.id === winnerId &&
    (winnerMenuIndex === null || winnerMenuIndex === menu.menu_index);

  return (
    <details className="sheet">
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
                <strong>{menus.length > 1 ? `Menu ${menu.menu_index + 1}` : 'Menu'}</strong>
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
                      return (
                        <li
                          key={item.id}
                          className={isWinner(menu, item) ? 'is-winner' : undefined}
                          aria-current={isWinner(menu, item) ? 'true' : undefined}
                        >
                          <span>
                            <span className="menu__name" lang={menu.menu_language || undefined}>
                              {item.name_original || item.name_english}
                            </span>
                            {item.name_english && item.name_english !== item.name_original && (
                              <small>{item.name_english}</small>
                            )}
                          </span>
                          {price && <span className="menu__price">{price}</span>}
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
