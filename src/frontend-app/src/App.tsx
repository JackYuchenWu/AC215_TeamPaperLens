import { useEffect, useRef, useState } from 'react';
import { badgeFromHealth, fetchHealth, matchDish } from './api';
import DishPicker from './components/DishPicker';
import MenuPicker from './components/MenuPicker';
import MenuSheet from './components/MenuSheet';
import PrimaryButton, { workingStage } from './components/PrimaryButton';
import ResultCard from './components/ResultCard';
import StatusLine from './components/StatusLine';
import { confidenceLevel } from './format';
import type { Badge, MatchResponse, Status } from './types';

const MAX_MENUS = 5;
const ESTIMATE_MS = 6000;
const TICK_MS = 250;
const BADGE_TITLE: Record<Badge, string> = {
  live: 'All models reachable',
  warming: 'The models are starting up; this takes a few minutes after a quiet period',
  lite: 'Reduced mode',
};

export default function App() {
  const [dish, setDish] = useState<File | null>(null);
  const [menus, setMenus] = useState<File[]>([]);
  const [badge, setBadge] = useState<Badge | null>(null);
  const [working, setWorking] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [result, setResult] = useState<MatchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);

  // Mode badge from /health, polled: every 5 s while a stage is down (the models take a few
  // minutes after a boot), every 30 s once everything is live, so the badge flips on its own.
  useEffect(() => {
    const ctrl = new AbortController();
    let timer: number | undefined;
    const poll = async () => {
      let next: Badge = 'lite';
      try {
        next = badgeFromHealth(await fetchHealth(ctrl.signal));
      } catch {
        if (ctrl.signal.aborted) return;
      }
      if (ctrl.signal.aborted) return;
      setBadge(next);
      timer = window.setTimeout(() => void poll(), next === 'live' ? 30_000 : 5_000);
    };
    void poll();
    return () => {
      ctrl.abort();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, []);

  // Clock for the stage shown on the button while a request runs.
  useEffect(() => {
    if (!working) return;
    const start = Date.now();
    setElapsed(0);
    const id = window.setInterval(() => setElapsed(Date.now() - start), TICK_MS);
    return () => window.clearInterval(id);
  }, [working]);

  // Drop an in-flight request if the page goes away.
  useEffect(() => () => requestRef.current?.abort(), []);

  const changeDish = (file: File | null) => {
    setDish(file);
    setResult(null);
    setError(null);
  };
  const changeMenus = (files: File[]) => {
    setMenus(files);
    setResult(null);
    setError(null);
  };

  const filled = dish !== null && menus.length > 0;

  const submit = async () => {
    if (!dish || menus.length === 0 || working) return;
    const ctrl = new AbortController();
    requestRef.current = ctrl;
    setWorking(true);
    setError(null);
    setResult(null);
    try {
      const res = await matchDish(dish, menus, { topK: 5, explain: false, signal: ctrl.signal });
      if (ctrl.signal.aborted) return;
      setResult(res);
    } catch (err) {
      if (ctrl.signal.aborted) return;
      setError(err instanceof Error && err.message ? err.message : 'Something went wrong.');
    } finally {
      if (!ctrl.signal.aborted) setWorking(false);
    }
  };

  const stage = working ? workingStage(elapsed, menus.length, ESTIMATE_MS) : null;
  const status: Status = stage
    ? stage.status
    : error
      ? 'error'
      : result
        ? result.decision.abstained
          ? 'abstained'
          : 'result'
        : filled
          ? 'ready'
          : 'idle';

  const winnerId = result && !result.decision.abstained ? result.decision.winner_id : null;
  const winnerMenuIndex =
    winnerId && result ? (result.ranking.find((r) => r.id === winnerId)?.menu_index ?? null) : null;

  return (
    <div className="app">
      <header className="header">
        <h1 className="wordmark">Dish Match</h1>
        {badge && (
          <span className={`badge badge--${badge}`} title={BADGE_TITLE[badge]}>
            {badge}
          </span>
        )}
      </header>

      <main className="layout" data-status={status}>
        <div className="layout__inputs">
          <section className="card inputs" aria-label="Your photos">
            <DishPicker file={dish} onChange={changeDish} />
            <MenuPicker files={menus} onChange={changeMenus} max={MAX_MENUS} />
            <div className="actions">
              <PrimaryButton
                label={stage ? stage.label : 'Find my dish'}
                disabled={!filled}
                busy={working}
                onClick={submit}
              />
              <StatusLine message={error} tone="error" />
            </div>
          </section>
        </div>

        <div className="layout__results">
          {result ? (
            <>
              <ResultCard response={result} />
              {result.warnings.length > 0 && (
                <StatusLine message={result.warnings.join(' ')} tone="muted" />
              )}
              <MenuSheet
                menus={result.menus}
                ranking={result.ranking}
                winnerId={winnerId}
                winnerMenuIndex={winnerMenuIndex}
                level={winnerId ? confidenceLevel(result.decision.confidence_level) : null}
              />
            </>
          ) : (
            <section className="card card--empty">
              <p className="empty__title">Your match will appear here</p>
              <p className="empty__text">
                Add a photo of your dish and the menu, then tap Find my dish.
              </p>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
