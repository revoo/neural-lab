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
import { MatrixEffects, TopbarThemeControls } from './components/ThemeSwitch';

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

  useEffect(() => {
    setNavOpen(false);
    window.scrollTo(0, 0);
  }, [route.page, route.page === 'lesson' ? route.id : '']);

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
      <div className="app">
        <Sidebar route={route} open={navOpen} />
        {navOpen && <div className="scrim" onClick={() => setNavOpen(false)} />}
        <div className="main">
          <header className="topbar">
            <button className="icon-btn menu-btn" onClick={() => setNavOpen(true)} aria-label="Open navigation">☰</button>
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
