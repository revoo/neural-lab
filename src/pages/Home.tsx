import { ALL_LESSONS, findLesson, MODULES } from '../curriculum';
import { useProgress } from '../progress';
import { lessonHref } from '../router';
import { lessonArea, MODULE_AREAS } from '../areas';
import { AreaChip } from '../components/AreaChip';

const CURIOSITY_CARDS: {
  question: string;
  teaser: string;
  lessonId: string;
  altId?: string;
  altLabel?: string;
}[] = [
  {
    question: 'How does random noise turn into English?',
    teaser: 'Watch a tiny transformer train character-by-character from babble to Shakespeare.',
    lessonId: 'tiny-gpt',
    altId: 'prologue',
    altLabel: 'or start from the prologue',
  },
  {
    question: 'Why can’t an AI count the ‘r’s in strawberry?',
    teaser: 'Play with a live Byte-Pair Encoding table to see how models read chunks instead of letters.',
    lessonId: 'tokenization',
  },
  {
    question: 'How does a network see — and how can 3 pixels fool it?',
    teaser: 'Peek inside trained convolution filters, then nudge a few pixels to flip its prediction.',
    lessonId: 'learning-to-see',
  },
  {
    question: 'Why do AI agents find loopholes in your reward?',
    teaser: 'Specifying what you want vs what you measure: break an agent on purpose to see it happen.',
    lessonId: 'reward-hacking',
  },
];

export function Home() {
  const p = useProgress();
  const done = ALL_LESSONS.filter((l) => p.completed[l.id]).length;
  const qs = Object.values(p.questions);
  const answered = qs.length;
  const accuracy = qs.reduce((s, q) => s + q.correct, 0) / Math.max(1, qs.reduce((s, q) => s + q.attempts, 0));
  const due = qs.filter((q) => q.due <= Date.now()).length;
  const nextLesson = ALL_LESSONS.find((l) => !p.completed[l.id]);
  return (
    <div className="page home-page">
      <section className="hero">
        <h1>Understand AI from the inside out.</h1>
        <p>
          Neural Lab teaches machine learning the way you’d want a brilliant colleague to explain it: start with the problem, build a mental model, then
          get your hands on the real mechanism. Every diagram here computes real numbers. Drag things. Break things. Predict what happens before you find out.
        </p>
        <p style={{ fontSize: 17 }}>
          Written for software engineers and lifelong learners. No maths beyond school algebra assumed — every equation is introduced as a description of something you’ve
          already played with.
        </p>
        {nextLesson && (
          <>
            <div className="btn-row">
              <a className="btn primary" href={lessonHref(nextLesson.id)} style={{ textDecoration: 'none' }}>
                {done === 0 ? 'Start with the prologue' : 'Continue'}: {nextLesson.title} →
              </a>
              {!p.completed['neuron'] && nextLesson.id !== 'neuron' && (
                <a className="btn" href={lessonHref('neuron')} style={{ textDecoration: 'none' }}>
                  Jump straight to neurons →
                </a>
              )}
            </div>
            {!p.completed['neuron'] && (
              <p className="hero-ramp muted">
                Prefer to build a neural network first? Start at Module {MODULES.find((m) => m.id === 'neuron')?.number ?? 2} and dip into the Maths Toolkit whenever a symbol looks unfamiliar.
              </p>
            )}
          </>
        )}
      </section>
      <div className="stats">
        <div className="stat"><div className="v">{done}<span className="faint" style={{ fontSize: 16 }}> / {ALL_LESSONS.length}</span></div><div className="l">lessons completed</div></div>
        <div className="stat"><div className="v">{answered}</div><div className="l">questions attempted</div></div>
        <div className="stat"><div className="v">{answered ? `${Math.round(accuracy * 100)}%` : '—'}</div><div className="l">answer accuracy</div></div>
        <div className="stat"><div className="v">{due}</div><div className="l"><a href="#/review">reviews due →</a></div></div>
      </div>
      <section className="home-section">
        <div className="home-section-head">
          <h2>Start from a question</h2>
          <p className="home-section-sub">
            Jump straight into a concrete puzzle — each lesson’s prerequisite strip shows anything useful to skim if a piece feels new.
          </p>
        </div>
        <div className="curiosity-grid">
          {CURIOSITY_CARDS.map((card) => {
            const target = findLesson(card.lessonId);
            return (
              <div key={card.lessonId} className="curiosity-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <AreaChip area={lessonArea(card.lessonId)} short />
                </div>
                <h3 className="curiosity-q">{card.question}</h3>
                <p className="curiosity-teaser">{card.teaser}</p>
                <div className="curiosity-links">
                  <a href={lessonHref(card.lessonId)}>
                    {target?.title ?? card.lessonId} →
                  </a>
                  {card.altId && (
                    <a className="curiosity-alt" href={lessonHref(card.altId)}>
                      {card.altLabel ?? findLesson(card.altId)?.title}
                    </a>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>
      <section className="home-section">
        <div className="home-section-head">
          <h2>The curriculum</h2>
          <p className="muted chip-key">
            <AreaChip area="foundational" /> marks the ideas the whole of AI is built on (checked against the <a href="#/map">concept map</a>: each one feeds at
            least three of the four big branches, language, vision, generation and reinforcement learning). The other chips say where a module or lesson belongs, such as <AreaChip area="vision" /> or{' '}
            <AreaChip area="llm" />.
          </p>
        </div>
        <div className="module-grid">
        {MODULES.map((m) => {
          const mdone = m.lessons.filter((l) => p.completed[l.id]).length;
          const planned = m.lessons.length === 0;
          return (
            <div key={m.id} className={`module-card${planned ? ' planned' : ''}`}>
              <div className="n">Module {m.number}{m.era && <> · <span style={{ textTransform: 'none' }}>{m.era}</span></>} {planned && <span className="pill" style={{ marginLeft: 6 }}>in development</span>}</div>
              <h3>{m.title}</h3>
              {!planned && (
                <div>
                  <AreaChip area={MODULE_AREAS[m.id]} />
                </div>
              )}
              <p>{m.blurb}</p>
              {!planned && (
                <>
                  <div className="progress-bar"><div style={{ width: `${(100 * mdone) / m.lessons.length}%` }} /></div>
                  <ul>
                    {m.lessons.map((l) => (
                      <li key={l.id}>
                        <a href={lessonHref(l.id)}>
                          <span className={`dot${p.completed[l.id] ? ' done' : ''}`} />
                          <span>{l.title}</span>
                          {lessonArea(l.id) !== MODULE_AREAS[m.id] && <AreaChip area={lessonArea(l.id)} short />}
                        </a>
                      </li>
                    ))}
                  </ul>
                </>
              )}
              {planned && m.planned && <p className="faint" style={{ fontSize: 13 }}>Planned: {m.planned.join(' · ')}</p>}
            </div>
          );
        })}
        </div>
      </section>
    </div>
  );
}
