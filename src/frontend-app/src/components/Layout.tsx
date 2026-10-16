import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { API_BASE, USE_MOCK } from '../api/client';
import { fmtInt } from '../lib/format';
import { useHealth } from '../lib/useHealth';
import { Logo } from './Icons';

function HealthPill() {
  const { data } = useHealth();
  const state = data?.state ?? 'preparing';
  const text =
    state === 'ready'
      ? `${fmtInt(data?.state === 'ready' ? (data.data.num_papers ?? 0) : 0)} papers`
      : state === 'offline'
        ? 'API offline'
        : 'Preparing';
  const title =
    state === 'ready'
      ? `Ready · ${data?.state === 'ready' ? data.data.dataset_version : ''}`
      : state === 'offline'
        ? `Can't reach ${API_BASE}`
        : 'Loading the corpus, indexes and SPECTER2';
  return (
    <span className="status-pill" data-state={state} title={title}>
      <span className="status-dot" />
      <span className="status-text">{text}</span>
    </span>
  );
}

export function Layout() {
  const [scrolled, setScrolled] = useState(false);
  const { pathname } = useLocation();

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 4);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    if (!pathname.startsWith('/search')) window.scrollTo({ top: 0 });
  }, [pathname]);

  return (
    <>
      {USE_MOCK && (
        <div className="mock-banner">
          Demo mode: results come from saved sample queries, not the live API. Run <span className="mono">npm run dev</span> with the backend for real search.
        </div>
      )}
      <header className={`nav${scrolled ? ' scrolled' : ''}`}>
        <div className="container wide nav-inner">
          <NavLink to="/" className="brand" aria-label="PaperLens home">
            <Logo />
            PaperLens
          </NavLink>
          <nav className="nav-links" aria-label="Main">
            <NavLink to="/" end>Search</NavLink>
            <NavLink to="/about">About</NavLink>
            <NavLink to="/evaluation">Evaluation</NavLink>
          </nav>
          <HealthPill />
        </div>
      </header>
      <main>
        <Outlet />
      </main>
      <footer className="footer">
        <div className="container wide">
          <div className="footer-inner">
            <span>PaperLens · AC215 Fall 2026 · Ryan Lu, Zongmian Wu, Sijia Zhao, James Yan, Jack Wu</span>
            <span>Data: OpenAlex (openalex_nlp_v1) · Models: BM25, SPECTER2</span>
          </div>
        </div>
      </footer>
    </>
  );
}
