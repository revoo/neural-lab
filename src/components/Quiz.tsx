import { useMemo, useState } from 'react';
import { createRng } from '../lib/rng';
import { progressStore } from '../progress';
import { RichText } from './RichText';
import {
  choiceFeedback,
  choiceOptionVisual,
  diagnoseNumericGuess,
  fmtNum,
  initialChoiceState,
  initialNumericState,
  pickChoiceOption,
  submitNumericGuess,
} from './quizLogic';
import type { ChoiceQuestion, NumericQuestion, OrderQuestion, Question } from './quizTypes';

export function Quiz({ questions, title = 'Check your understanding' }: { questions: Question[]; title?: string }) {
  return (
    <section className="quiz">
      <div className="quiz-head">
        <h3 style={{ fontFamily: 'var(--font-ui)' }}>{title}</h3>
      </div>
      {questions.map((q, i) => (
        <QuestionCard key={q.id} q={q} index={i + 1} total={questions.length} />
      ))}
    </section>
  );
}

export function QuestionCard({
  q,
  index,
  total,
  onAnswered,
}: {
  q: Question;
  index?: number;
  total?: number;
  onAnswered?: (correct: boolean) => void;
}) {
  const [recorded, setRecorded] = useState(false);
  const record = (correct: boolean) => {
    if (!recorded) {
      progressStore.recordAnswer(q.id, correct);
      setRecorded(true);
    }
    onAnswered?.(correct);
  };
  return (
    <div className="quiz-q">
      {index && <div className="quiz-num">Question {index}{total ? ` of ${total}` : ''}</div>}
      {q.kind === 'choice' && <Choice q={q} onAnswer={record} />}
      {q.kind === 'numeric' && <Numeric q={q} onAnswer={record} />}
      {q.kind === 'order' && <Order q={q} onAnswer={record} />}
    </div>
  );
}

function shuffled<T>(xs: T[], seed: number): T[] {
  const r = createRng(seed);
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = r.int(i + 1);
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function Choice({ q, onAnswer }: { q: ChoiceQuestion; onAnswer: (c: boolean) => void }) {
  const [seed] = useState(() => Math.floor(Math.random() * 1e9));
  const opts = useMemo(() => (q.shuffle === false ? q.options : shuffled(q.options, seed)), [q, seed]);
  const [state, setState] = useState(initialChoiceState);
  const fb = choiceFeedback(state, opts, q.explain);
  return (
    <>
      <div className="quiz-prompt"><RichText text={q.prompt} /></div>
      <div className="options">
        {opts.map((o, i) => {
          const { cls, marker, disabled } = choiceOptionVisual(state, i, !!o.correct);
          return (
            <button
              key={i}
              type="button"
              className={`option ${cls}`}
              disabled={disabled}
              onClick={() => {
                const { next, accepted } = pickChoiceOption(state, i, !!o.correct);
                if (!accepted) return;
                setState(next);
                onAnswer(!!o.correct);
              }}
            >
              <span className="marker">{marker}</span>
              <span><RichText text={o.text} /></span>
            </button>
          );
        })}
      </div>
      {fb && (
        <div className={`feedback ${fb.good ? 'good' : 'bad'}`}>
          <div className="feedback-title">{fb.title}</div>
          {fb.why ? <RichText block text={fb.why} /> : !fb.good ? <p>That option doesn’t fit — pick another.</p> : null}
          {fb.explain && <div style={{ marginTop: 8 }}><RichText block text={fb.explain} /></div>}
        </div>
      )}
    </>
  );
}

function Numeric({ q, onAnswer }: { q: NumericQuestion; onAnswer: (c: boolean) => void }) {
  const [seed, setSeed] = useState(() => Math.floor(Math.random() * 1e9));
  const inst = useMemo(() => q.make(createRng(seed)), [q, seed]);
  const [input, setInput] = useState('');
  const [state, setState] = useState(initialNumericState);
  const tol = q.tolerance ?? 0.01;
  const done = state.status === 'correct' || state.status === 'revealed';
  const newNumbers = () => {
    setSeed((s) => s + 1);
    setState(initialNumericState());
    setInput('');
  };
  const submit = () => {
    const { next, accepted, correct } = submitNumericGuess(state, input, inst.answer, tol);
    if (!accepted) return;
    setState(next);
    onAnswer(correct);
  };
  return (
    <>
      <div className="quiz-prompt"><RichText text={inst.prompt} /></div>
      <form
        className="numeric-input"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <input value={input} onChange={(e) => setInput(e.target.value)} inputMode="decimal" placeholder="Your answer" disabled={done} aria-label="Your answer" />
        {!done && <button className="btn primary small" type="submit">Check</button>}
      </form>
      {state.status === 'wrong' && state.lastGuess !== null && (
        <div className="feedback bad">
          <div className="feedback-title">Not quite.</div>
          <RichText block text={inst.hint ?? diagnoseNumericGuess(state.lastGuess, inst.answer, tol)} />
          <div className="btn-row" style={{ marginTop: 10 }}>
            <button type="button" className="btn small" onClick={() => { setState((s) => ({ ...s, status: 'revealed' })); onAnswer(false); }}>Show answer</button>
            <button type="button" className="btn small" onClick={newNumbers}>New numbers</button>
          </div>
        </div>
      )}
      {state.status === 'correct' && (
        <div className="feedback good">
          <div className="feedback-title">Correct.</div>
          <RichText block text={inst.explain} />
          <div className="btn-row" style={{ marginTop: 10 }}>
            <button type="button" className="btn small" onClick={newNumbers}>New numbers</button>
          </div>
        </div>
      )}
      {state.status === 'revealed' && (
        <div className="feedback">
          <div className="feedback-title">The answer is {fmtNum(inst.answer)}.</div>
          <RichText block text={inst.explain} />
          <div className="btn-row" style={{ marginTop: 10 }}>
            <button type="button" className="btn small" onClick={newNumbers}>New numbers</button>
          </div>
        </div>
      )}
    </>
  );
}

function Order({ q, onAnswer }: { q: OrderQuestion; onAnswer: (c: boolean) => void }) {
  const [seed] = useState(() => Math.floor(Math.random() * 1e9));
  const [items, setItems] = useState(() => {
    let s = shuffled(q.items, seed);
    if (s.every((x, i) => x === q.items[i])) s = [...s.slice(1), s[0]];
    return s;
  });
  const [checked, setChecked] = useState<null | boolean>(null);
  const move = (i: number, d: number) => {
    const j = i + d;
    if (j < 0 || j >= items.length) return;
    const a = items.slice();
    [a[i], a[j]] = [a[j], a[i]];
    setItems(a);
    setChecked(null);
  };
  return (
    <>
      <div className="quiz-prompt"><RichText text={q.prompt} /></div>
      <ol className="order-list">
        {items.map((it, i) => (
          <li key={it} className={`order-item ${checked === null ? '' : it === q.items[i] ? 'correct' : 'wrong'}`}>
            <span className="arrows">
              <button type="button" aria-label="Move up" onClick={() => move(i, -1)}>▲</button>
              <button type="button" aria-label="Move down" onClick={() => move(i, 1)}>▼</button>
            </span>
            <span className="mono faint" style={{ width: 18 }}>{i + 1}.</span>
            <span><RichText text={it} /></span>
          </li>
        ))}
      </ol>
      <div className="btn-row" style={{ marginTop: 10 }}>
        <button
          type="button"
          className="btn primary small"
          onClick={() => {
            const ok = items.every((x, i) => x === q.items[i]);
            setChecked(ok);
            onAnswer(ok);
          }}
        >
          Check order
        </button>
      </div>
      {checked !== null && (
        <div className={`feedback ${checked ? 'good' : 'bad'}`}>
          <div className="feedback-title">{checked ? 'Correct order.' : 'Some steps are out of place (marked in red). Rearrange and check again.'}</div>
          {checked && <RichText block text={q.explain} />}
        </div>
      )}
    </>
  );
}
