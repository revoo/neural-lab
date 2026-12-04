import { Component, lazy, memo, Suspense, useEffect, useMemo, useState, type ComponentType, type ReactNode } from 'react';
import { findLesson, neighbours, type LessonMeta, type ModuleMeta } from '../curriculum';
import { progressStore, useProgress } from '../progress';
import { lessonHref, mapHref, timelineHref } from '../router';
import { HISTORY } from '../history';
import { AREAS, lessonArea } from '../areas';
import { AreaChip } from '../components/AreaChip';
import { directPrereqs } from '../dependencies';

const cache = new Map<string, ComponentType>();
function lessonComponent(l: LessonMeta): ComponentType {
  if (!cache.has(l.id)) cache.set(l.id, lazy(l.load!));
  return cache.get(l.id)!;
}

const MemoLessonContent = memo(function MemoLessonContent({ Content }: { Content: ComponentType }) {
  return <Content />;
});

/** The timeline, focused on the first history card from this module's lessons (or unfocused if it has none). */
function eraHref(m: ModuleMeta): string {
  const ids = new Set(m.lessons.map((l) => l.id));
  const first = HISTORY.find((h) => ids.has(h.lessonId));
  return timelineHref(first?.id);
}

type HeadingItem = { id: string; text: string };

function sameHeadings(a: HeadingItem[], b: HeadingItem[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i].id !== b[i].id || a[i].text !== b[i].text) return false;
  }
  return true;
}

export function LessonPage({ lesson }: { lesson: LessonMeta & { module: ModuleMeta } }) {
  const progress = useProgress();
  const Content = useMemo(() => lessonComponent(lesson), [lesson]);
  const { prev, next } = neighbours(lesson.id);
  const done = !!progress.completed[lesson.id];
  const idx = lesson.module.lessons.findIndex((l) => l.id === lesson.id) + 1;

  const prereqs = useMemo(
    () =>
      directPrereqs(lesson.id)
        .map((id) => findLesson(id))
        .filter((l): l is LessonMeta & { module: ModuleMeta } => !!l),
    [lesson.id],
  );

  const [articleEl, setArticleEl] = useState<HTMLElement | null>(null);
  const [headings, setHeadings] = useState<HeadingItem[]>([]);

  useEffect(() => {
    setHeadings([]);
    if (!articleEl) return;

    const collect = () => {
      if (articleEl.childElementCount === 0) return false;
      const h2s = Array.from(articleEl.querySelectorAll('h2')).filter((h) => !h.closest('details, figure'));
      const seen = new Set<string>();
      const items = h2s
        .map((h, i) => {
          const clone = h.cloneNode(true) as HTMLElement;
          clone.querySelectorAll('.katex-mathml annotation, .katex-html').forEach((n) => n.remove());
          const text = (clone.textContent ?? '').replace(/\s+/g, ' ').trim();
          if (!text) return null;
          const base = text
            .toLowerCase()
            .replace(/[^a-z0-9]+/g, '-')
            .replace(/(^-|-$)/g, '');
          let id = h.id || `sec-${i + 1}-${base || 'section'}`;
          while (seen.has(id)) id = `${id}-${i}`;
          seen.add(id);
          if (!h.id) h.id = id;
          return { id, text };
        })
        .filter((item): item is HeadingItem => item !== null);
      setHeadings((prev) => (sameHeadings(prev, items) ? prev : items));
      return true;
    };

    if (collect()) return;
    const obs = new MutationObserver(() => {
      if (collect()) obs.disconnect();
    });
    obs.observe(articleEl, { childList: true, subtree: true });
    return () => obs.disconnect();
  }, [lesson.id, articleEl]);

  const jumpTo = (id: string) => {
    const target = document.getElementById(id);
    if (!target) return;
    const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    target.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
  };

  return (
    <div className="page">
      <header className="lesson-header">
        <div className="lesson-kicker">
          Module {lesson.module.number} · {lesson.module.title}
          {lesson.module.era && (
            <>
              {' · '}
              <a href={eraHref(lesson.module)} title="Where this module sits on the timeline of AI">
                {lesson.module.era}
              </a>
            </>
          )}
          {' · '}Lesson {idx}
        </div>
        <h1>{lesson.title}</h1>
        <p className="summary">{lesson.summary}</p>
        <div className="lesson-meta">
          <a href={mapHref(lesson.id)} className="chip-link" title={`${AREAS[lessonArea(lesson.id)].blurb} Click to see this lesson on the concept map.`}>
            <AreaChip area={lessonArea(lesson.id)} />
          </a>
          <span>≈ {lesson.minutes} min</span>
          {done && <span className="c-good">✓ Completed</span>}
        </div>
        {prereqs.length > 0 && (
          <div className="prereq-strip" aria-label="Prerequisites">
            <span className="prereq-label">Builds on:</span>
            {prereqs.map((pre) => {
              const preDone = !!progress.completed[pre.id];
              return (
                <a
                  key={pre.id}
                  href={lessonHref(pre.id)}
                  className={`prereq-pill${preDone ? ' done' : ''}`}
                  title={preDone ? `${pre.title} (completed)` : `Skim prerequisite: ${pre.title}`}
                >
                  {preDone && <span className="prereq-tick" aria-hidden>✓</span>}
                  <span>{pre.title}</span>
                </a>
              );
            })}
          </div>
        )}
      </header>
      {headings.length >= 5 && (
        <details className="toc-jump">
          <summary>
            <span>On this page · {headings.length} sections</span>
            <span className="toc-jump-chevron" aria-hidden>▸</span>
          </summary>
          <ul className="toc-jump-list">
            {headings.map((h) => (
              <li key={h.id}>
                <button type="button" className="toc-jump-btn" onClick={() => jumpTo(h.id)}>
                  {h.text}
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
      <ErrorBoundary>
        <Suspense fallback={<p className="muted">Loading lesson…</p>}>
          <article ref={setArticleEl} className="prose">
            <MemoLessonContent Content={Content} />
          </article>
        </Suspense>
      </ErrorBoundary>
      <footer className="lesson-footer">
        <div className="complete-box">
          <div>
            <strong>{done ? 'Lesson completed.' : 'Finished this lesson?'}</strong>
            <div className="muted" style={{ fontSize: 14 }}>
              {done ? 'Questions you answered will come back in Review when they’re due.' : 'Mark it complete to track your progress.'}
            </div>
          </div>
          <button className={`btn${done ? '' : ' primary'}`} onClick={() => progressStore.setCompleted(lesson.id, !done)}>
            {done ? 'Mark as not complete' : '✓ Mark complete'}
          </button>
        </div>
        <nav className="pager">
          {prev && (
            <a href={lessonHref(prev.id)}>
              <div className="dir">← Previous</div>
              {prev.title}
            </a>
          )}
          {next && (
            <a className="next" href={lessonHref(next.id)}>
              <div className="dir">Next →</div>
              {next.title}
            </a>
          )}
        </nav>
      </footer>
    </div>
  );
}

class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (this.state.error)
      return (
        <div className="callout misconception">
          <div className="callout-title">This lesson failed to load</div>
          <p className="mono" style={{ fontSize: 13 }}>{this.state.error.message}</p>
        </div>
      );
    return this.props.children;
  }
}
