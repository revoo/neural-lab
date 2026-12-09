import { useEffect, useState } from 'react';
import { MDXProvider } from '@mdx-js/react';
import { useRoute } from './router';
import { Sidebar } from './pages/Sidebar';
import { Home } from './pages/Home';
import { LessonPage } from './pages/LessonPage';
import { GlossaryPage } from './pages/GlossaryPage';
import { ReviewPage } from './pages/ReviewPage';
import { TimelinePage } from './pages/TimelinePage';
import { DependencyGraphPage } from './pages/DependencyGraphPage';
import { findLesson } from './curriculum';
import { mdxComponents } from './mdxComponents';
import { useMathMode } from './mathMode';
import { useSidebarCollapsed } from './sidebarState';
import { MatrixEffects, TopbarThemeControls } from './components/ThemeSwitch';

function SidebarToggleIcon({ open }: { open: boolean }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <rect x="1.5" y="2.5" width="13" height="11" rx="2" fill="none" stroke="currentColor" strokeWidth="1.4" />
      <line x1="5.75" y1="2.5" x2="5.75" y2="13.5" stroke="currentColor" strokeWidth="1.4" />
      {open && <rect x="2" y="3" width="3.5" height="10" rx="1" fill="currentColor" opacity="0.28" />}
    </svg>
  );
}

function MathModeToggle() {
  const { mathMode, toggleMathMode } = useMathMode();
  return (
    <button
      type="button"
      className={`icon-btn math-mode-btn${mathMode === 'words-first' ? ' on' : ''}`}
      onClick={toggleMathMode}
      aria-pressed={mathMode === 'words-first'}
      aria-label={mathMode === 'words-first' ? 'Equations: Words first (click to show symbols)' : 'Equations: Symbols visible (click for Words first)'}
      title={
        mathMode === 'words-first'
          ? 'Words-first mode active: symbolic equations are collapsed behind a 1-click peek. Click to show all symbols.'
          : 'Switch to Words-first mode: keep plain-English word equations visible and collapse symbolic TeX behind a 1-click peek.'
      }
    >
      <span className="math-mode-glyph" aria-hidden="true">{mathMode === 'words-first' ? 'Aa' : 'Σ'}</span>
      <span className="math-mode-label">{mathMode === 'words-first' ? 'Words first' : 'Symbols'}</span>
    </button>
  );
}

export function App() {
  const route = useRoute();
  const [navOpen, setNavOpen] = useState(false);
  const { collapsed, toggleCollapsed } = useSidebarCollapsed();

  useEffect(() => {
    setNavOpen(false);
    window.scrollTo(0, 0);
  }, [route.page, route.page === 'lesson' ? route.id : '']);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && navOpen) {
        setNavOpen(false);
        return;
      }
      if (e.key !== '[' || e.ctrlKey || e.metaKey || e.altKey) return;
      if (
        e.target instanceof HTMLElement &&
        (e.target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName))
      ) {
        return;
      }
      if (window.innerWidth > 900) {
        toggleCollapsed();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [navOpen, toggleCollapsed]);

  const lesson = route.page === 'lesson' ? findLesson(route.id) : undefined;
  const crumbs =
    route.page === 'lesson' && lesson
      ? `${lesson.module.number}. ${lesson.module.title}  ›  ${lesson.title}`
      : route.page === 'glossary'
        ? 'Glossary'
        : route.page === 'review'
          ? 'Review'
          : route.page === 'timeline'
            ? 'Timeline'
            : route.page === 'map'
              ? 'Concept map'
              : 'Neural Lab';

  useEffect(() => {
    document.title = lesson ? `${lesson.title} · Neural Lab` : 'Neural Lab';
  }, [lesson]);

  return (
    <MDXProvider components={mdxComponents}>
      <MatrixEffects />
      <div className={`app${collapsed ? ' sidebar-collapsed' : ''}`}>
        <Sidebar route={route} open={navOpen} />
        {navOpen && <div className="scrim" onClick={() => setNavOpen(false)} />}
        <div className="main">
          <header className="topbar">
            <button type="button" className="icon-btn menu-btn" onClick={() => setNavOpen(true)} aria-label="Open navigation">☰</button>
            <button
              type="button"
              className="icon-btn sidebar-toggle-btn"
              onClick={toggleCollapsed}
              aria-expanded={!collapsed}
              aria-controls="curriculum-sidebar"
              aria-label={collapsed ? 'Show sidebar' : 'Hide sidebar'}
              title={collapsed ? 'Show sidebar ([)' : 'Hide sidebar ([)'}
            >
              <SidebarToggleIcon open={!collapsed} />
            </button>
            <div className="crumbs">{crumbs}</div>
            <MathModeToggle />
            <a className="icon-btn" href="#/glossary">Glossary</a>
            <TopbarThemeControls />
          </header>
          {route.page === 'home' && <Home />}
          {route.page === 'lesson' && (lesson ? <LessonPage key={lesson.id} lesson={lesson} /> : <NotFound />)}
          {route.page === 'glossary' && <GlossaryPage term={route.term} />}
          {route.page === 'review' && <ReviewPage />}
          {route.page === 'timeline' && <TimelinePage focus={route.focus} />}
          {route.page === 'map' && <DependencyGraphPage focus={route.focus} />}
          {route.page === 'notfound' && <NotFound />}
        </div>
      </div>
    </MDXProvider>
  );
}

function NotFound() {
  return (
    <div className="page">
      <h1>Nothing here (yet)</h1>
      <p>
        That page doesn’t exist. <a href="#/">Back to the curriculum →</a>
      </p>
    </div>
  );
}
