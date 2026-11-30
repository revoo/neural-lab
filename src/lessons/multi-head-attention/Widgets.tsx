import { useMemo, useState, type ReactNode } from 'react';
import { Widget } from '../../components/Widget';
import { Segmented, Slider } from '../../components/controls';
import { FEATURES, IT, PREDICATE, REFERENT, WORDS, attentionFlops, attentionParams, combinedHead, runHead } from './mha';

const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
const fmt = (n: number) => n.toLocaleString('en-GB');

function Bars({ names, values, color, max = 1, fmtv = pct }: { names: string[]; values: number[]; color: string; max?: number; fmtv?: (v: number) => string }) {
  return (
    <div style={{ display: 'grid', gap: 3 }}>
      {names.map((n, i) => (
        <div key={i} style={{ display: 'grid', gridTemplateColumns: '64px 1fr 40px', gap: 6, alignItems: 'center', fontSize: 12.5 }}>
          <span className="mono" style={{ textAlign: 'right' }}>
            {n}
          </span>
          <div style={{ height: 11, background: 'var(--bg-sunken)', borderRadius: 3 }}>
            <div style={{ width: `${Math.min(1, values[i] / max) * 100}%`, height: '100%', background: color, borderRadius: 3 }} />
          </div>
          <span className="mono">{fmtv(values[i])}</span>
        </div>
      ))}
    </div>
  );
}

function SentenceArcs({
  words,
  mode,
  oneWeights,
  refWeights,
  predWeights,
}: {
  words: string[];
  mode: 'one' | 'two';
  oneWeights: number[];
  refWeights: number[];
  predWeights: number[];
}) {
  const n = words.length;
  const W = 700;
  const padX = 42;
  const xs = words.map((_, i) => padX + (i / (n - 1)) * (W - 2 * padX));
  const baseY = 122;
  const srcX = xs[IT];

  const drawArcs = (weights: number[], color: string, yLift: number, keyPrefix: string) =>
    weights.map((w, j) => {
      if (w < 0.015) return null;
      const dstX = xs[j];
      const dist = Math.abs(j - IT);
      if (j === IT) {
        return (
          <g key={`${keyPrefix}-${j}`}>
            <path
              d={`M ${srcX - 8} ${baseY - 12} C ${srcX - 18} ${baseY - 40 - yLift}, ${srcX + 18} ${baseY - 40 - yLift}, ${srcX + 8} ${baseY - 12}`}
              fill="none"
              stroke={color}
              strokeWidth={1 + 9 * w}
              strokeOpacity={0.22 + 0.78 * w}
            />
          </g>
        );
      }
      const midX = (srcX + dstX) / 2;
      const apexY = Math.max(16, baseY - 26 - dist * 13 - yLift);
      return (
        <g key={`${keyPrefix}-${j}`}>
          <path
            d={`M ${srcX} ${baseY - 12} Q ${midX} ${apexY} ${dstX} ${baseY - 12}`}
            fill="none"
            stroke={color}
            strokeWidth={1 + 10 * w}
            strokeOpacity={0.2 + 0.8 * w}
            strokeLinecap="round"
          />
          {w >= 0.14 && (
            <text
              x={midX}
              y={(baseY - 12 + apexY) / 2 + (yLift < 0 ? 15 : -11)}
              fontSize={11}
              fontFamily="var(--mono)"
              fontWeight={700}
              fill={color}
              textAnchor="middle"
            >
              {pct(w)}
            </text>
          )}
        </g>
      );
    });

  return (
    <div style={{ border: '1px solid var(--border)', borderRadius: 10, background: 'var(--bg-sunken)', padding: '8px 6px', marginBottom: 12 }}>
      <svg viewBox="0 0 700 156" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Bezier attention arcs from 'it' across the sentence">
        <text x={14} y={18} fontSize={11} fontWeight={700} fill="var(--text-muted)">
          {mode === 'one' ? 'One softmax budget (accent)' : 'Two parallel heads: Head 1 referent (blue) · Head 2 predicate (orange)'}
        </text>
        {mode === 'one' ? (
          drawArcs(oneWeights, 'var(--accent)', 0, 'one')
        ) : (
          <>
            {drawArcs(refWeights, 'var(--c-a)', 10, 'ref')}
            {drawArcs(predWeights, 'var(--c-b)', -8, 'pred')}
          </>
        )}
        {words.map((w, i) => {
          const isIt = i === IT;
          const isTarget = i === 1 || i === 3 || i === 9;
          return (
            <g key={i}>
              <rect
                x={xs[i] - 28}
                y={baseY - 10}
                width={56}
                height={24}
                rx={6}
                fill={isIt ? 'var(--accent-soft)' : 'var(--bg-elev)'}
                stroke={isIt ? 'var(--accent)' : isTarget ? 'var(--border-strong)' : 'var(--border)'}
                strokeWidth={isIt ? 1.8 : 1}
              />
              <text
                x={xs[i]}
                y={baseY + 6}
                fontSize={12.5}
                fontFamily="var(--mono)"
                fontWeight={isIt || isTarget ? 700 : 500}
                fill={isIt ? 'var(--accent-text)' : 'var(--text)'}
                textAnchor="middle"
              >
                {w}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ------------------------------------------------------------------ 1. one head vs two

export function OneVsTwoHeads() {
  const [mode, setMode] = useState<'one' | 'two'>('one');
  const [balance, setBalance] = useState(0.5);
  const words = WORDS.map((t) => t.w);
  const one = useMemo(() => runHead(combinedHead(balance))[IT], [balance]);
  const ref = useMemo(() => runHead(REFERENT)[IT], []);
  const pred = useMemo(() => runHead(PREDICATE)[IT], []);
  const refShare = mode === 'one' ? one.weights[1] : ref.weights[1];
  const predShare = mode === 'one' ? one.weights[3] + one.weights[9] : pred.weights[3] + pred.weights[9];

  let note: ReactNode;
  if (mode === 'one')
    note =
      refShare > 0.8 ? (
        <>
          <strong>The referent wins, the predicate starves.</strong> "it" gives {pct(refShare)} of its attention to "animal" and only {pct(predShare)} to "cross" and
          "tired". Softmax has one budget of 100%, and the stronger match takes it. Slide the balance towards the predicate.
        </>
      ) : predShare > 0.8 ? (
        <>
          <strong>Now the opposite.</strong> {pct(predShare)} goes to the predicates and only {pct(refShare)} to "animal": the output has nearly forgotten what "it"
          refers to.
        </>
      ) : (
        <>
          <strong>A compromise, and a blur.</strong> {pct(refShare)} to "animal", {pct(predShare)} to the predicates. Both pieces of information arrive, but each at
          half strength, mixed together in one vector — and they can never both get more than half. The best balance gives each about 46%. Switch to two heads.
        </>
      );
  else
    note = (
      <>
        <strong>Two heads, two budgets.</strong> The referent head gives "animal" {pct(refShare)}; the predicate head gives "cross" and "tired" {pct(predShare)}{' '}
        together. Each head has its own softmax, so neither has to compromise, and their outputs sit side by side in separate halves of the result instead of being
        averaged together.
      </>
    );

  return (
    <Widget
      title="One head or two?"
      wide
      caption={
        <>
          The word "it" needs two things from the sentence: <strong>what it refers to</strong> ("animal") and <strong>what is said about it</strong> (the content verbs and
          adjectives). With one head, a single accent arc shares one 100% budget; slide the balance to see one target starve the other. Switch to <strong>two heads</strong> for parallel blue and orange arcs, each with its own full budget.
        </>
      }
    >
      <div className="controls inline" style={{ marginBottom: 10 }}>
        <Segmented label="heads" value={mode} onChange={setMode} options={[{ value: 'one', label: 'one head' }, { value: 'two', label: 'two heads' }]} />
        {mode === 'one' && (
          <div style={{ flex: '1 1 240px', maxWidth: 340 }}>
            <Slider label="balance: referent ← → predicate" value={balance} min={0} max={1} step={0.01} onChange={setBalance} format={(v) => v.toFixed(2)} color="accent" />
          </div>
        )}
      </div>

      <SentenceArcs words={words} mode={mode} oneWeights={one.weights} refWeights={ref.weights} predWeights={pred.weights} />

      <div className="widget-row">
        {mode === 'one' ? (
          <div className="widget-col">
            <div className="field-label">"it" attends to (one softmax)</div>
            <Bars names={words} values={one.weights} color="var(--accent)" />
          </div>
        ) : (
          <>
            <div className="widget-col">
              <div className="field-label">head 1: referent</div>
              <Bars names={words} values={ref.weights} color="var(--c-a)" />
            </div>
            <div className="widget-col">
              <div className="field-label">head 2: predicate</div>
              <Bars names={words} values={pred.weights} color="var(--c-b)" />
            </div>
          </>
        )}
        <div className="widget-col">
          <div className="field-label">what arrives in "it"'s output</div>
          {mode === 'one' ? (
            <Bars names={FEATURES} values={one.out} color="var(--accent)" fmtv={(v) => v.toFixed(2)} />
          ) : (
            <>
              <div className="muted" style={{ fontSize: 12 }}>
                head 1's block
              </div>
              <Bars names={FEATURES} values={ref.out} color="var(--c-a)" fmtv={(v) => v.toFixed(2)} />
              <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                head 2's block
              </div>
              <Bars names={FEATURES} values={pred.out} color="var(--c-b)" fmtv={(v) => v.toFixed(2)} />
            </>
          )}
        </div>
      </div>
      <div className="readout" style={{ marginTop: 10 }}>
        <span className="k">share to the referent  </span> {pct(refShare)}
        {'\n'}
        <span className="k">share to the predicates</span> {pct(predShare)}
        {'\n'}
        <span className="k">total                  </span> {pct(refShare + predShare)}
        {mode === 'two' ? '  (two softmaxes: up to 200%)' : '  (one softmax: never more than 100%)'}
      </div>
      <div className="live-note" style={{ marginTop: 10 }}>
        {note}
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 2. what heads cost

const WIDTHS = [256, 512, 768, 1024, 4096];
const HEADS = [1, 2, 4, 8, 12, 16, 32, 64];
const SLICE_COLORS = ['var(--c-a)', 'var(--c-b)', 'var(--c-c)', 'var(--accent)'];

function SlicedMatrixSquare({
  x,
  y,
  size,
  heads,
  label,
}: {
  x: number;
  y: number;
  size: number;
  heads: number;
  label: string;
}) {
  const sw = size / heads;
  return (
    <g>
      {Array.from({ length: heads }, (_, i) => {
        const col = SLICE_COLORS[i % SLICE_COLORS.length];
        return (
          <rect
            key={i}
            x={x + i * sw}
            y={y}
            width={sw}
            height={size}
            fill={`color-mix(in srgb, ${col} ${i === 0 ? 44 : 24}%, var(--bg))`}
            stroke={heads <= 16 ? 'var(--bg)' : 'none'}
            strokeWidth={heads <= 16 ? 0.8 : 0}
          />
        );
      })}
      <rect x={x} y={y} width={size} height={size} fill="none" stroke="var(--border-strong)" strokeWidth={1.5} />
      <text x={x + size / 2} y={y + size + 16} fontSize={12} fontFamily="var(--mono)" fontWeight={700} fill="var(--text)" textAnchor="middle">
        {label}
      </text>
    </g>
  );
}

export function HeadCost() {
  const [d, setD] = useState(768);
  const [h, setH] = useState(12);
  const [n, setN] = useState(1024);
  const valid = HEADS.filter((k) => d % k === 0);
  const heads = valid.includes(h) ? h : valid[valid.length - 1];
  const p = attentionParams(d, heads);
  const one = attentionParams(d, 1);

  return (
    <Widget
      title="What do heads cost?"
      wide
      caption={
        <>
          A model of width <em>d</em> slices its four <em>d × d</em> projection squares into <em>h</em> vertical strips of width <em>d</em>/<em>h</em>. Change <em>h</em> and watch the strips get narrower while the total painted area (<strong>4<em>d</em>²</strong> weights) stays completely unchanged. (Width 768 with 12 heads is GPT-2 small.)
        </>
      }
    >
      <div className="controls inline" style={{ marginBottom: 10 }}>
        <Segmented label="model width d" value={d} onChange={setD} options={WIDTHS} />
        <Segmented label="heads h" value={heads} onChange={setH} options={valid} />
        <Segmented label="tokens n" value={n} onChange={setN} options={[128, 1024, 8192]} />
      </div>

      <div style={{ border: '1px solid var(--border)', borderRadius: 10, background: 'var(--bg-sunken)', padding: '10px 8px', marginBottom: 10 }}>
        <svg viewBox="0 0 680 182" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`Four d by d matrices each sliced into ${heads} vertical strips of width ${p.headSize}`}>
          {/* Main detailed d x d matrix W_Q */}
          <text x={24} y={84} fontSize={11.5} fontFamily="var(--mono)" fill="var(--text-muted)" textAnchor="middle">
            d={d}
          </text>
          <SlicedMatrixSquare x={50} y={24} size={114} heads={heads} label={`W_Q (${d}×${d})`} />
          {/* Head-1 width bracket above W_Q */}
          <line x1={50} y1={14} x2={50 + 114 / heads} y2={14} stroke="var(--c-a)" strokeWidth={2} />
          <line x1={50} y1={10} x2={50} y2={18} stroke="var(--c-a)" strokeWidth={1.6} />
          <line x1={50 + 114 / heads} y1={10} x2={50 + 114 / heads} y2={18} stroke="var(--c-a)" strokeWidth={1.6} />
          <text x={50 + Math.max(46, 58 / heads)} y={12} fontSize={11} fontFamily="var(--mono)" fontWeight={700} fill="var(--c-a)">
            strip width d/h = {p.headSize}
          </text>

          {/* Companion matrices W_K, W_V, W_O */}
          <SlicedMatrixSquare x={198} y={44} size={84} heads={heads} label="W_K" />
          <SlicedMatrixSquare x={306} y={44} size={84} heads={heads} label="W_V" />
          <SlicedMatrixSquare x={414} y={44} size={84} heads={heads} label="W_O" />

          {/* Summary callout on the right */}
          <rect x={518} y={30} width={152} height={114} rx={8} fill="var(--bg-elev)" stroke="var(--border)" strokeWidth={1} />
          <text x={594} y={54} fontSize={11} fontWeight={700} fill="var(--text-muted)" textAnchor="middle">
            Total painted area
          </text>
          <text x={594} y={78} fontSize={12.5} fontFamily="var(--mono)" fontWeight={700} fill="var(--accent)" textAnchor="middle">
            4 × {heads} × ({d}×{p.headSize})
          </text>
          <text x={594} y={102} fontSize={12.5} fontFamily="var(--mono)" fontWeight={700} fill="var(--c-good)" textAnchor="middle">
            = 4d² invariant
          </text>
          <text x={594} y={126} fontSize={11} fontFamily="var(--mono)" fill="var(--text-muted)" textAnchor="middle">
            {fmt(p.weights)} wts
          </text>
        </svg>
      </div>

      <div className="readout">
        <span className="k">size of each head (d / h)        </span> {p.headSize}
        {'\n'}
        <span className="k">W_Q, W_K, W_V, W_O (4 × d × d)    </span> {fmt(p.weights)} weights + {fmt(p.biases)} biases = <strong>{fmt(p.total)}</strong>
        {'\n'}
        <span className="k">same layer with a single head     </span> {fmt(one.total)}
        {'\n'}
        <span className="k">multiply–adds for scores and blend </span> {fmt(attentionFlops(n, d, heads))}
        {'\n'}
        <span className="k">same with a single head           </span> {fmt(attentionFlops(n, d, 1))}
        {'\n'}
        <span className="k">separate attention patterns       </span> {heads} per token, each {n.toLocaleString('en-GB')} long
      </div>
      <div className="live-note" style={{ marginTop: 10 }}>
        <strong>The number of heads doesn't change the cost.</strong> {heads} heads of size {p.headSize} use exactly the parameters and arithmetic of one head of size {d}.
        What changes is the <em>shape</em> of the computation: {heads} separate softmaxes, {heads} separate attention patterns, each comparing shorter vectors.
        {n >= 8192 ? ' Notice how the arithmetic grows with the square of the number of tokens: that, not the heads, is what makes long contexts expensive.' : ''}
      </div>
    </Widget>
  );
}
