import { useMemo, useState, type ReactNode } from 'react';
import { Widget } from '../../components/Widget';
import { Segmented, Slider, Toggle } from '../../components/controls';
import { Arrow, Handle, Label, Plot } from '../../components/plot';
import { useTweenedArray } from '../../components/motion';
import {
  FEATURES,
  GRID,
  PUZZLES,
  attend,
  maxWeightStudy,
  queryMap,
  scaleStudyTrial,
  sentenceAttention,
  solve,
  twoLayerSentenceAttention,
  weightsFor,
  type Puzzle,
  type Vec,
} from './attention';

const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
const f2 = (v: number) => v.toFixed(2);

function WeightBars({ names, weights, highlight, colors }: { names: string[]; weights: number[]; highlight?: number[]; colors?: string[] }) {
  return (
    <div style={{ display: 'grid', gap: 4 }}>
      {names.map((n, i) => (
        <div key={i} style={{ display: 'grid', gridTemplateColumns: '70px 1fr 44px', gap: 8, alignItems: 'center', fontSize: 13 }}>
          <span className="mono" style={{ textAlign: 'right', fontWeight: highlight?.includes(i) ? 700 : 500 }}>
            {n}
          </span>
          <div style={{ height: 14, background: 'var(--bg-sunken)', borderRadius: 3 }}>
            <div style={{ width: `${weights[i] * 100}%`, height: '100%', borderRadius: 3, background: colors?.[i] ?? (highlight?.includes(i) ? 'var(--accent)' : 'var(--text-faint)') }} />
          </div>
          <span className="mono" style={{ fontSize: 12.5 }}>
            {pct(weights[i])}
          </span>
        </div>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ 1. the soft lookup

/** Four tokens. Keys are 2D (drawn as arrows); values are colours, so the output is a visible blend. */
const LOOKUP = [
  { name: 'cat', k: [-1, 2.5], v: [230, 80, 60] },
  { name: 'sat', k: [2.5, 1], v: [60, 170, 90] },
  { name: 'mat', k: [-2, -2], v: [70, 110, 230] },
  { name: 'on', k: [1.5, -2.5], v: [230, 180, 40] },
];
const rgb = (v: number[]) => `rgb(${v.map((c) => Math.round(c)).join(',')})`;

export function SoftLookup() {
  const [q, setQ] = useState<Vec>([0.6, 1.0]);
  const r = attend(q, LOOKUP.map((t) => t.k), LOOKUP.map((t) => t.v));
  const top = r.weights.indexOf(Math.max(...r.weights));
  const len = Math.hypot(q[0], q[1]);
  let note: ReactNode;
  if (r.weights[top] > 0.9)
    note = (
      <>
        <strong>Almost a hard lookup.</strong> The query lines up with <strong>{LOOKUP[top].name}</strong>'s key far better than with any other, so it gets{' '}
        {pct(r.weights[top])} of the attention and the output is nearly its value. Now shorten the query (drag it towards the centre) without changing its direction.
      </>
    );
  else if (len < 0.6)
    note = (
      <>
        <strong>A short query barely prefers anything.</strong> Every score is close to zero, so softmax shares the attention almost equally and the output is a muddy
        average of all four values. Length works like the inverse of temperature from the softmax lesson.
      </>
    );
  else
    note = (
      <>
        <strong>A soft lookup.</strong> The query agrees most with <strong>{LOOKUP[top].name}</strong> (score {f2(r.scores[top])}), so it gets the biggest share,{' '}
        {pct(r.weights[top])}, but the others still contribute. The output colour is the attention-weighted blend of all four values.
      </>
    );
  return (
    <Widget
      title="A soft dictionary lookup"
      wide
      caption={
        <>
          Four tokens, each with a <strong>key</strong> (the grey arrows) and a <strong>value</strong> (its colour). Drag the purple <strong>query</strong>. Each token's
          score is how much its key agrees with the query (a dot product, divided by √2); softmax turns the scores into shares that add up to 100%; the output is the
          values blended in those shares.
        </>
      }
    >
      <div className="widget-row">
        <div className="widget-col" style={{ flex: '0 1 360px' }}>
          <Plot x={[-3.2, 3.2]} y={[-3.2, 3.2]} width={340} height={340} ariaLabel="Keys and a draggable query">
            {LOOKUP.map((t, i) => (
              <g key={t.name}>
                <Arrow from={[0, 0]} to={t.k as [number, number]} color={i === top ? 'var(--text)' : 'var(--text-faint)'} width={i === top ? 3 : 2} />
                <Label at={t.k as [number, number]} dx={6} dy={-6} color={rgb(t.v)}>
                  {t.name}
                </Label>
              </g>
            ))}
            <Arrow from={[0, 0]} to={q as [number, number]} color="var(--accent)" width={3} />
            <Handle x={q[0]} y={q[1]} onDrag={(x, y) => setQ([x, y])} label="query" />
          </Plot>
        </div>
        <div className="widget-col" style={{ flex: '1 1 300px' }}>
          <div className="readout" style={{ marginBottom: 10 }}>
            <span className="k">query      </span> [{f2(q[0])}, {f2(q[1])}]
            {LOOKUP.map((t, i) => (
              <span key={t.name}>
                {'\n'}
                <span className="k">{`score ${t.name}`.padEnd(11)}</span>
                {f2(r.scores[i])}
              </span>
            ))}
          </div>
          <div className="field-label">attention weights (softmax of the scores)</div>
          <WeightBars names={LOOKUP.map((t) => t.name)} weights={r.weights} colors={LOOKUP.map((t) => rgb(t.v))} />
          <div className="field-label" style={{ marginTop: 12 }}>
            output = weighted blend of the values
          </div>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
            <div style={{ width: 64, height: 40, borderRadius: 8, background: rgb(r.out), border: '1px solid var(--border-strong)' }} />
            <span className="mono muted" style={{ fontSize: 12.5 }}>
              {r.weights.map((w, i) => `${f2(w)}×${LOOKUP[i].name}`).join(' + ')}
            </span>
          </div>
        </div>
      </div>
      <div className="live-note" style={{ marginTop: 12 }}>
        {note}
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 2. a sentence attending to itself

export function SentenceAttention() {
  const [sel, setSel] = useState(7);
  const [variant, setVariant] = useState<'tired' | 'wide'>('tired');
  const [runLayer2, setRunLayer2] = useState(false);
  const [showArcs, setShowArcs] = useState(true);

  const twoLayer = useMemo(() => twoLayerSentenceAttention(variant), [variant]);
  const oneLayer = useMemo(() => sentenceAttention(twoLayer.words), [twoLayer.words]);
  const words = twoLayer.words;
  const A = runLayer2 ? twoLayer.layer2 : oneLayer;
  const row = A[sel];
  const n = words.length;
  const cell = 30;

  // Arc strip coordinates
  const arcW = 680;
  const arcPad = 40;
  const arcXs = words.map((_, i) => arcPad + (i / (n - 1)) * (arcW - 2 * arcPad));
  const arcBaseY = 108;
  const srcX = arcXs[sel];

  return (
    <Widget
      title="A sentence attending to itself"
      wide
      caption={
        <>
          Every word issues a query and offers a key, built from five hand-chosen features (plus a predicate cue for Layer 2). Row <em>i</em> of the grid is word <em>i</em>'s attention over the sentence. Switch the last word from <strong>tired</strong> to <strong>wide</strong>: in Layer 1, <code>"it"</code> is stuck on <code>"animal"</code>; turn on <strong>Run Layer 2</strong> so <code>"it"</code> gathers <code>"wide"</code> first and swings onto <code>"street"</code>.
        </>
      }
    >
      <div className="controls inline" style={{ marginBottom: 10 }}>
        <Segmented label="last word" value={variant} onChange={setVariant} options={['tired', 'wide'] as const} />
        <Toggle label="Run Layer 2 (context-enriched)" checked={runLayer2} onChange={setRunLayer2} />
        <Toggle label="Show Bezier arcs" checked={showArcs} onChange={setShowArcs} />
      </div>

      {showArcs && (
        <div style={{ border: '1px solid var(--border)', borderRadius: 10, background: 'var(--bg-sunken)', padding: '6px 6px', marginBottom: 12 }}>
          <svg viewBox={`0 0 ${arcW} 134`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={`Attention arcs from ${words[sel].w}`}>
            {row.weights.map((w, j) => {
              if (w < 0.02) return null;
              const dstX = arcXs[j];
              const dist = Math.abs(j - sel);
              const col = j === 5 && runLayer2 && variant === 'wide' ? 'var(--c-c)' : 'var(--accent)';
              if (j === sel) {
                return (
                  <path
                    key={j}
                    d={`M ${srcX - 7} ${arcBaseY - 11} C ${srcX - 16} ${arcBaseY - 36}, ${srcX + 16} ${arcBaseY - 36}, ${srcX + 7} ${arcBaseY - 11}`}
                    fill="none"
                    stroke={col}
                    strokeWidth={1 + 8 * w}
                    strokeOpacity={0.22 + 0.78 * w}
                  />
                );
              }
              const midX = (srcX + dstX) / 2;
              const apexY = Math.max(14, arcBaseY - 22 - dist * 12);
              return (
                <g key={j}>
                  <path
                    d={`M ${srcX} ${arcBaseY - 11} Q ${midX} ${apexY} ${dstX} ${arcBaseY - 11}`}
                    fill="none"
                    stroke={col}
                    strokeWidth={1 + 9 * w}
                    strokeOpacity={0.2 + 0.8 * w}
                    strokeLinecap="round"
                  />
                  {w >= 0.14 && (
                    <text x={midX} y={(arcBaseY - 11 + apexY) / 2 - 10} fontSize={11} fontFamily="var(--mono)" fontWeight={700} fill={col} textAnchor="middle">
                      {pct(w)}
                    </text>
                  )}
                </g>
              );
            })}
            {words.map((t, i) => {
              const active = i === sel;
              return (
                <g key={i} onClick={() => setSel(i)} style={{ cursor: 'pointer' }}>
                  <rect
                    x={arcXs[i] - 27}
                    y={arcBaseY - 9}
                    width={54}
                    height={22}
                    rx={6}
                    fill={active ? 'var(--accent-soft)' : 'var(--bg-elev)'}
                    stroke={active ? 'var(--accent)' : 'var(--border-strong)'}
                    strokeWidth={active ? 1.8 : 1}
                  />
                  <text
                    x={arcXs[i]}
                    y={arcBaseY + 6}
                    fontSize={12}
                    fontFamily="var(--mono)"
                    fontWeight={active || i === 1 || i === 5 || i === 9 ? 700 : 500}
                    fill={active ? 'var(--accent-text)' : 'var(--text)'}
                    textAnchor="middle"
                  >
                    {t.w}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}

      <div className="widget-row">
        <div className="widget-col" style={{ flex: '0 1 450px', overflowX: 'auto' }}>
          <svg viewBox={`0 0 ${100 + n * cell} ${70 + n * cell}`} width={100 + n * cell} height={70 + n * cell} role="img" aria-label="Attention weights between every pair of words">
            {words.map((t, j) => (
              <text key={'c' + j} x={70 + j * cell + cell / 2} y={62} fontSize={11} fill="var(--text-muted)" textAnchor="start" transform={`rotate(-50 ${70 + j * cell + cell / 2} 62)`} fontFamily="var(--font-ui)">
                {t.w}
              </text>
            ))}
            {A.map((r, i) => (
              <g key={i} onClick={() => setSel(i)} style={{ cursor: 'pointer' }}>
                <text x={64} y={70 + i * cell + cell / 2 + 4} fontSize={12} textAnchor="end" fill={i === sel ? 'var(--accent-text)' : 'var(--text)'} fontWeight={i === sel ? 700 : 400} fontFamily="var(--font-ui)">
                  {words[i].w}
                </text>
                {r.weights.map((w, j) => (
                  <rect key={j} x={70 + j * cell} y={70 + i * cell} width={cell - 2} height={cell - 2} rx={3} fill="var(--accent)" fillOpacity={0.06 + 0.94 * w} stroke={i === sel ? 'var(--accent)' : 'none'} />
                ))}
              </g>
            ))}
          </svg>
        </div>
        <div className="widget-col" style={{ flex: '1 1 300px' }}>
          <div className="field-label">
            {runLayer2 ? 'Layer 2 · ' : 'Layer 1 · '}"{words[sel].w}" attends to…
          </div>
          <WeightBars names={words.map((t) => t.w)} weights={row.weights} highlight={[row.weights.indexOf(Math.max(...row.weights))]} />
          <div className="readout" style={{ marginTop: 10, fontSize: 12.5 }}>
            <span className="k">features of "{words[sel].w}" </span>
            {FEATURES.filter((_, i) => words[sel].x[i]).join(', ') || '—'}
            {'\n'}
            <span className="k">its query        </span> [{row.q.map((v) => Number(v.toFixed(2))).join(', ')}]
          </div>
        </div>
      </div>
      <div className="live-note" style={{ marginTop: 12 }}>
        {sel === 7 && variant === 'tired' && (
          <>
            <strong>"it" finds "animal"</strong> ({pct(row.weights[1])}). Its query asks for a noun <em>and</em> for something animate; "animal" is both, "street" only one.
            The output for "it" is now mostly "animal"'s value: the pronoun has picked up what it refers to.
          </>
        )}
        {sel === 7 && variant === 'wide' && !runLayer2 && (
          <>
            <strong>Nothing changed in Layer 1.</strong> Still {pct(row.weights[1])} on "animal" — because in one layer, "it"'s query depends only on its own word features and hasn't seen "wide" yet. Switch on <strong>Run Layer 2</strong> above to let an earlier attention layer pass "wide" into "it" first.
          </>
        )}
        {sel === 7 && variant === 'wide' && runLayer2 && (
          <>
            <strong>Layer 2 flips "it" onto "street" ({pct(row.weights[5])})!</strong> Layer 1's predicate head carried the <code>wide</code> cue into "it"'s residual stream, so Layer 2's query flipped from wanting an animate noun to wanting an inanimate one — dropping "animal" to {pct(row.weights[1])}.
          </>
        )}
        {sel !== 7 && row.q.every((v) => Math.abs(v) < 1e-6) && (
          <>"{words[sel].w}" is a function word: its query is all zeros, so every score is 0 and it spreads its attention evenly. In a trained model even small words learn useful things to look for.</>
        )}
        {sel !== 7 && !row.q.every((v) => Math.abs(v) < 1e-6) && (
          <>"{words[sel].w}" asks for a noun of any kind, so it splits its attention between "animal" and "street" ({pct(row.weights[1])} each).</>
        )}
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 3. why divide by √d

const DIMS = [2, 8, 32, 128, 512];

export function ScaleStudy() {
  const [dimIdx, setDimIdx] = useState(3); // default d = 128 so spike is dramatic
  const [scaled, setScaled] = useState(false);
  const d = DIMS[dimIdx];

  const stats = useMemo(() => maxWeightStudy(d), [d]);
  const trial = useMemo(() => scaleStudyTrial(d), [d]);

  const activeScores = scaled ? trial.scaledScores : trial.rawScores;
  const activeWeights = scaled ? trial.scaledWeights : trial.rawWeights;
  const shownWeights = useTweenedArray(activeWeights, 260);
  const maxShownW = Math.max(...activeWeights);
  const peakIdx = activeWeights.indexOf(maxShownW);
  const maxAbsScore = Math.max(2.5, ...trial.rawScores.map(Math.abs));

  return (
    <Widget
      title="What happens to softmax as vectors get longer"
      wide
      caption={
        <>
          Random queries and keys with <em>d</em> standard-normal components (10 keys per query). Drag <strong>vector length d</strong> from <code>2</code> to <code>512</code> with <strong>Divide by √d</strong> off: scores stretch outward (left) and softmax collapses into a spike on one lucky key (right). Toggle <strong>Divide by √d</strong> on to snap the scores back to unit scale and restore healthy weights.
        </>
      }
    >
      <div className="controls inline" style={{ marginBottom: 12 }}>
        <div style={{ flex: '1 1 220px' }}>
          <Slider
            label="vector length d"
            value={dimIdx}
            min={0}
            max={DIMS.length - 1}
            step={1}
            onChange={setDimIdx}
            format={(i) => `d = ${DIMS[i]} (√d = ${Math.sqrt(DIMS[i]).toFixed(1)})`}
            color="accent"
          />
        </div>
        <Toggle label="Divide scores by √d" checked={scaled} onChange={setScaled} />
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(265px, 100%), 1fr))', gap: 14, marginBottom: 12 }}>
        {/* Left: 10 dot-product scores stretching outward as d grows */}
        <div style={{ border: '1px solid var(--border)', borderRadius: 10, background: 'var(--bg-sunken)', padding: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
            <span>10 dot-product scores {scaled ? '(q·k / √d)' : '(raw q·k)'}</span>
            <span className="mono" style={{ color: 'var(--text-muted)' }}>spread ±{(scaled ? stats.spread / Math.sqrt(d) : stats.spread).toFixed(1)}</span>
          </div>
          <svg viewBox="0 0 300 176" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Score distribution across 10 keys">
            <line x1={150} y1={8} x2={150} y2={166} stroke="var(--border-strong)" strokeWidth={1.2} />
            <text x={24} y={16} fontSize={10} fontFamily="var(--mono)" fill="var(--text-faint)">−{maxAbsScore.toFixed(0)}</text>
            <text x={150} y={16} fontSize={10} fontFamily="var(--mono)" fill="var(--text-faint)" textAnchor="middle">0</text>
            <text x={276} y={16} fontSize={10} fontFamily="var(--mono)" fill="var(--text-faint)" textAnchor="end">+{maxAbsScore.toFixed(0)}</text>
            {activeScores.map((s, i) => {
              const y = 26 + i * 14;
              const px = 150 + (s / maxAbsScore) * 124;
              const isPeak = i === peakIdx;
              return (
                <g key={i}>
                  <line x1={150} y1={y} x2={px} y2={y} stroke={isPeak ? (scaled ? 'var(--c-c)' : 'var(--c-b)') : 'var(--c-a)'} strokeWidth={3} strokeLinecap="round" opacity={isPeak ? 0.95 : 0.6} />
                  <circle cx={px} cy={y} r={isPeak ? 4 : 2.8} fill={isPeak ? (scaled ? 'var(--c-c)' : 'var(--c-b)') : 'var(--c-a)'} />
                </g>
              );
            })}
          </svg>
        </div>

        {/* Right: 10-bar softmax collapsing into a spike */}
        <div style={{ border: '1px solid var(--border)', borderRadius: 10, background: 'var(--bg-sunken)', padding: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
            <span>Softmax attention shares (sum = 100%)</span>
            <span className="mono" style={{ color: scaled ? 'var(--c-c)' : maxShownW > 0.7 ? 'var(--c-bad)' : 'var(--c-b)' }}>
              peak {(maxShownW * 100).toFixed(0)}%
            </span>
          </div>
          <svg viewBox="0 0 300 176" style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="10-bar softmax attention weights">
            {shownWeights.map((w, i) => {
              const bw = 20;
              const x = 16 + i * 27;
              const h = Math.max(2, w * 136);
              const isPeak = i === peakIdx;
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={152 - h}
                    width={bw}
                    height={h}
                    rx={3}
                    fill={isPeak ? (scaled ? 'var(--c-c)' : 'var(--c-b)') : 'var(--c-a)'}
                    opacity={isPeak ? 0.95 : 0.65}
                  />
                  <text x={x + bw / 2} y={168} fontSize={10} fontFamily="var(--mono)" fill="var(--text-muted)" textAnchor="middle">
                    k{i + 1}
                  </text>
                  {w >= 0.08 && (
                    <text x={x + bw / 2} y={Math.max(12, 148 - h)} fontSize={9.5} fontFamily="var(--mono)" fontWeight={700} fill="var(--text)" textAnchor="middle">
                      {(w * 100).toFixed(0)}%
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      <div className="readouts" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(135px, 1fr))', gap: 8, margin: 0 }}>
        <div className="readout">
          <div className="readout-label">400-trial score spread</div>
          <div className="readout-value">{(scaled ? stats.spread / Math.sqrt(d) : stats.spread).toFixed(1)}</div>
        </div>
        <div className="readout">
          <div className="readout-label">Mean max weight (raw)</div>
          <div className="readout-value" style={{ color: stats.raw > 0.7 ? 'var(--c-bad)' : 'var(--c-b)' }}>{pct(stats.raw)}</div>
        </div>
        <div className="readout">
          <div className="readout-label">Mean max weight (÷ √d)</div>
          <div className="readout-value" style={{ color: 'var(--c-c)' }}>{pct(stats.scaled)}</div>
        </div>
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 4. the attention puzzles

const STORE = 'nl-attention-puzzles-v1';
type Saved = Record<string, { solved?: boolean; best?: number; impossible?: boolean }>;
const load = (): Saved => {
  try {
    return JSON.parse(localStorage.getItem(STORE) ?? '{}');
  } catch {
    return {};
  }
};
const KEY_COLORS = ['var(--accent)', 'var(--c-b)', 'var(--c-a)', 'var(--c-c)'];


/** After a solve: every grid query, coloured by pass/fail (or, for the impossible puzzle, by which key wins). */
function QueryMap({ p, q }: { p: Puzzle; q: Vec }) {
  const cells = useMemo(() => queryMap(p), [p]);
  const cell = 20;
  const pad = 14;
  const size = (2 * GRID + 1) * cell;
  const cx = (a: number) => pad + (a + GRID) * cell + cell / 2;
  const cy = (b: number) => pad + (GRID - b) * cell + cell / 2;
  const anyPass = cells.some((c) => c.pass);
  const hidden = p.id === 'hidden';
  const left = p.keys.find((k) => k.name === 'left')?.k;
  const right = p.keys.find((k) => k.name === 'right')?.k;
  return (
    <div style={{ marginTop: 12 }}>
      <svg viewBox={`0 0 ${size + 2 * pad} ${size + 2 * pad}`} width="100%" style={{ maxWidth: 300, display: 'block' }} role="img" aria-label="Map of every query on the grid">
        {cells.map((c) => (
          <rect
            key={`${c.q[0]},${c.q[1]}`}
            x={cx(c.q[0]) - cell / 2 + 1}
            y={cy(c.q[1]) - cell / 2 + 1}
            width={cell - 2}
            height={cell - 2}
            rx={3}
            fill={anyPass ? (c.pass ? 'var(--c-good)' : 'var(--text-faint)') : c.tie ? 'var(--text-faint)' : KEY_COLORS[c.winner]}
            opacity={anyPass ? (c.pass ? 0.75 : 0.15) : c.tie ? 0.35 : 0.25 + 0.6 * c.weights[c.winner]}
          />
        ))}
        {hidden && left && right && (
          <line x1={cx(left[0])} y1={cy(left[1])} x2={cx(right[0])} y2={cy(right[1])} stroke="var(--text)" strokeWidth={1.5} strokeDasharray="4 3" />
        )}
        {p.keys.map((k, i) => (
          <g key={k.name}>
            <circle cx={cx(k.k[0])} cy={cy(k.k[1])} r={4.5} fill={KEY_COLORS[i]} stroke="var(--bg)" strokeWidth={1.5} />
          </g>
        ))}
        <circle cx={cx(q[0])} cy={cy(q[1])} r={8} fill="none" stroke="var(--text)" strokeWidth={2} />
      </svg>
      <p className="muted" style={{ fontSize: 13, margin: '6px 0 0' }}>
        {hidden ? (
          <>
            Each square is a query, coloured by the key that wins it (stronger colour = bigger share); grey squares are ties. No square is ever "middle"'s colour:
            middle sits on the dashed line between left and right, so its score is always their average and at best it ties with both. Dots mark the keys; the ring is your query.
          </>
        ) : (
          <>
            Each square is a query on the grid: green squares pass ({cells.filter((c) => c.pass).length} of {cells.length}). Dots mark the keys; the ring is your
            query. Passing queries are the directions where the dot products line up the way the goal asks, and long enough that softmax turns those
            margins into the right shares.
          </>
        )}
      </p>
    </div>
  );
}


/** The arithmetic behind the bars, key by key: q·k → ÷√2 → exp → share of the total. */
function WorkedTable({ p, q }: { p: Puzzle; q: Vec }) {
  const scores = p.keys.map((k) => q[0] * k.k[0] + q[1] * k.k[1]);
  const scaled = scores.map((v) => v / Math.SQRT2);
  const m = Math.max(...scaled);
  const ex = scaled.map((v) => Math.exp(v - m));
  const tot = ex.reduce((a, b) => a + b, 0);
  return (
    <div style={{ overflowX: 'auto', marginTop: 8 }}>
      <table className="num-table" style={{ width: '100%', fontSize: 12.5 }}>
        <thead>
          <tr>
            <th style={{ textAlign: 'left' }}>key</th>
            <th>q·k</th>
            <th>÷ √2</th>
            <th>exp (relative)</th>
            <th>share</th>
          </tr>
        </thead>
        <tbody>
          {p.keys.map((k, i) => (
            <tr key={k.name}>
              <td style={{ textAlign: 'left', color: KEY_COLORS[i], fontWeight: 700 }}>{k.name}</td>
              <td>{scores[i]}</td>
              <td>{scaled[i].toFixed(2)}</td>
              <td>{ex[i] < 0.001 ? ex[i].toExponential(1) : ex[i].toFixed(3)}</td>
              <td>{pct(ex[i] / tot)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="muted" style={{ fontSize: 11.5 }}>exp is shown relative to the largest (dividing every term by the same number leaves the shares unchanged).</div>
    </div>
  );
}

export function AttentionPuzzles() {
  const [idx, setIdx] = useState(0);
  const [saved, setSaved] = useState<Saved>(load);
  const [qs, setQs] = useState<Record<string, Vec>>({});
  const p = PUZZLES[idx];
  const q = qs[p.id] ?? [0, 0];
  const w = weightsFor(p, q);
  const ok = p.goal(w);
  const units = Math.abs(q[0]) + Math.abs(q[1]);
  const sol = useMemo(() => solve(p), [p]);
  const rec = saved[p.id] ?? {};
  const store = (next: Saved) => {
    setSaved(next);
    try {
      localStorage.setItem(STORE, JSON.stringify(next));
    } catch {
      /* ignore */
    }
  };
  const setQ = (v: Vec) => {
    setQs({ ...qs, [p.id]: v });
    if (p.goal(weightsFor(p, v))) {
      const u = Math.abs(v[0]) + Math.abs(v[1]);
      if (!rec.solved || u < (rec.best ?? Infinity)) store({ ...saved, [p.id]: { ...rec, solved: true, best: Math.min(u, rec.best ?? Infinity) } });
    }
  };
  const impossible = p.id === 'hidden';
  const [showMap, setShowMap] = useState(false);
  const mapUnlocked = !!(rec.solved || rec.impossible);

  return (
    <Widget
      title="Attention puzzles"
      wide
      caption={
        <>
          Each puzzle gives you some tokens' keys (arrows). You control the <strong>query</strong>: drag it to any point with whole-number coordinates from −{GRID} to{' '}
          {GRID}. Weights are softmax(q·k / √2), exactly as in a transformer. First solve each puzzle; then, optionally, solve it with the <strong>smallest query</strong>{' '}
          (fewest units, |q₁| + |q₂|). The smallest possible was found by trying every query on the grid.
        </>
      }
    >
      <div className="clinic-tabs" role="tablist" aria-label="Puzzles">
        {PUZZLES.map((z, i) => (
          <button key={z.id} role="tab" aria-selected={i === idx} className={i === idx ? 'on' : ''} onClick={() => setIdx(i)}>
            {i + 1}. {z.title}
            {saved[z.id]?.solved || saved[z.id]?.impossible ? ' ✓' : ''}
          </button>
        ))}
      </div>
      <p style={{ margin: '4px 0 10px' }}>{p.brief}</p>
      <div className="widget-row">
        <div className="widget-col" style={{ flex: '0 1 360px' }}>
          <Plot x={[-GRID - 0.5, GRID + 0.5]} y={[-GRID - 0.5, GRID + 0.5]} width={340} height={340} ariaLabel="Keys and the query on a whole-number grid">
            {({ x, y }) => (
              <g>
                {Array.from({ length: 2 * GRID + 1 }, (_, a) =>
                  Array.from({ length: 2 * GRID + 1 }, (_, b) => <circle key={`${a}-${b}`} cx={x(a - GRID)} cy={y(b - GRID)} r={1.4} fill="var(--text-faint)" opacity={0.5} />),
                )}
              </g>
            )}
            {p.keys.map((k, i) => (
              <g key={k.name}>
                <Arrow from={[0, 0]} to={k.k as [number, number]} color={KEY_COLORS[i]} width={2.4} />
                <Label at={k.k as [number, number]} dx={6} dy={-6} color={KEY_COLORS[i]}>
                  {k.name}
                </Label>
              </g>
            ))}
            {(q[0] !== 0 || q[1] !== 0) && <Arrow from={[0, 0]} to={q as [number, number]} color="var(--text)" width={2.6} dashed />}
            <Handle x={q[0]} y={q[1]} onDrag={(a, b) => setQ([a, b])} snap={1} color="var(--text)" label="query" />
          </Plot>
        </div>
        <div className="widget-col" style={{ flex: '1 1 300px' }}>
          <div className="readout" style={{ marginBottom: 8 }}>
            <span className="k">query </span> [{q[0]}, {q[1]}] <span className="k"> size</span> {units} units
            {'\n'}
            <span className="k">goal  </span> {p.goalText}
          </div>
          <WeightBars names={p.keys.map((k) => k.name)} weights={w} colors={KEY_COLORS} />
          <WorkedTable p={p} q={q} />
          <div className={`feedback ${ok ? 'good' : ''}`} style={{ marginTop: 10 }}>
            {ok ? (
              <>
                <div className="feedback-title">✓ Solved with a query of {units} units.</div>
                {sol.smallest !== null && units > sol.smallest ? (
                  <p>Optional: the smallest query that solves it has {sol.smallest} units.</p>
                ) : (
                  <p>
                    That's the smallest possible: no query of fewer units on the grid solves it ({sol.solutions.length} of the {sol.total} grid queries solve it at all).
                  </p>
                )}
              </>
            ) : impossible && rec.impossible ? (
              <>
                <div className="feedback-title">Right: it can't be done.</div>
                <p>
                  "middle" = [1, 1] is exactly halfway between "left" [−1, 3] and "right" [3, −1]. A dot product is linear, so for <em>any</em> query, middle's score is
                  the average of left's and right's scores — it can never beat both of them. The best it can ever do is tie, and a three-way tie gives it a third. We
                  checked every query on the grid: the most "middle" ever gets is {pct(sol.bestFirst)}.
                </p>
                <p>
                  In general, a key that sits inside the region spanned by other keys can never be the clear winner of a dot-product lookup. Real models escape this
                  because keys live in hundreds of dimensions, where there's almost always room for every key to stick out in some direction.
                </p>
              </>
            ) : (
              <>Not yet. {sol.solutions.length > 0 ? `${sol.solutions.length} of the ${sol.total} grid queries solve this one.` : ''}</>
            )}
          </div>
          {impossible && !rec.impossible && (
            <button className="btn" style={{ marginTop: 8 }} onClick={() => store({ ...saved, [p.id]: { ...rec, impossible: true } })}>
              I think this is impossible
            </button>
          )}
          {mapUnlocked && (
            <button className="btn" style={{ marginTop: 8, marginLeft: impossible && !rec.impossible ? 8 : 0 }} onClick={() => setShowMap((m) => !m)}>
              {showMap ? 'Hide' : 'Show'} the map of every query
            </button>
          )}
          {mapUnlocked && showMap && <QueryMap p={p} q={q} />}
        </div>
      </div>
    </Widget>
  );
}
