// authored-by: Gemini Antigravity
import { useMemo, useState } from 'react';
import { LabShell, useLabProgress, type LabBrief } from '../../components/LabShell';
import { Segmented, Slider } from '../../components/controls';
import {
  evaluateBrief1,
  evaluateBrief2,
  evaluateBrief3,
  LAB_D,
  LAB_HEAD_OPTIONS,
  type LabHeads,
} from './lab';

const BRIEFS: LabBrief[] = [
  {
    id: 'two-questions',
    tab: '1 · Two Questions',
    title: 'Brief 1 · Ask for both referent and predicates at once',
    text: (
      <>
        Under a fixed model width <code>d = 16</code>, make <code>"it"</code> attend at least <strong>80%</strong> to its referent (<code>"animal"</code>) and{' '}
        <strong>80%</strong> to its predicates (<code>"cross" + "tired"</code>) simultaneously. Optional ★: minimise the number of attention matrices (<code>h n²</code> memory).
      </>
    ),
  },
  {
    id: 'close-neighbours',
    tab: '2 · Close Neighbours',
    title: 'Brief 2 · Separate fine neighbours without starving vector room',
    text: (
      <>
        In a 5-way distractor bank where <code>wolf-pack</code> differs from <code>wolf-alone</code>, <code>fox</code>, and <code>hound</code> only across 4 subtle features, keep head width large enough to isolate <code>wolf-pack</code> at <strong>≥ 80%</strong>. Optional ★: keep attention-matrix overhead as small as possible (<code>h = 1</code>).
      </>
    ),
  },
  {
    id: 'sweet-spot',
    tab: '3 · Sweet Spot',
    title: 'Brief 3 · Three questions AND close neighbours at fixed width d = 16',
    text: (
      <>
        Now run <strong>three</strong> simultaneous lookups (<code>Referent ≥ 80%</code>, <code>Predicate ≥ 80%</code>, <code>Previous-word ≥ 80%</code>) <em>and</em> separate 4D close neighbours (<code>≥ 80%</code>) inside the exact same <code>d = 16</code> budget. Find the unique sweet-spot head count!
      </>
    ),
  },
];

const SLICE_VARS = ['var(--c-a)', 'var(--c-b)', 'var(--c-c)', 'var(--accent)'];

function MetricBar({ label, value, target = 0.8, isDistractor = false }: { label: string; value: number; target?: number; isDistractor?: boolean }) {
  const ok = isDistractor ? value < 0.2 : value >= target;
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'minmax(115px, 140px) 1fr 48px', gap: 8, alignItems: 'center', fontSize: 12.5 }}>
      <span className="mono" style={{ color: isDistractor ? 'var(--text-muted)' : 'var(--text)', fontWeight: isDistractor ? 400 : 600 }}>
        {label}
      </span>
      <div style={{ position: 'relative', height: 12, borderRadius: 4, background: 'var(--bg-elev)', overflow: 'hidden', border: '1px solid var(--border)' }}>
        <div
          style={{
            width: `${Math.min(100, value * 100).toFixed(1)}%`,
            height: '100%',
            background: isDistractor ? (value >= 0.2 ? 'var(--c-bad)' : 'var(--c-a)') : ok ? 'var(--c-good)' : 'var(--c-bad)',
          }}
        />
        {!isDistractor && (
          <div
            style={{
              position: 'absolute',
              left: `${target * 100}%`,
              top: 0,
              bottom: 0,
              width: 2,
              background: 'var(--text)',
              opacity: 0.45,
            }}
          />
        )}
      </div>
      <span className="mono" style={{ fontWeight: 700, textAlign: 'right', color: isDistractor ? (value >= 0.2 ? 'var(--c-bad)' : 'var(--text-muted)') : ok ? 'var(--c-good)' : 'var(--c-bad)' }}>
        {(value * 100).toFixed(0)}%
      </span>
    </div>
  );
}

export function MhaLab() {
  const progress = useLabProgress('nl-mha-lab-v1');
  const [active, setActive] = useState(0);
  const [h, setH] = useState<LabHeads>(1);
  const [balance, setBalance] = useState(0.5);

  const b1 = useMemo(() => evaluateBrief1(h, balance), [h, balance]);
  const b2 = useMemo(() => evaluateBrief2(h), [h]);
  const b3 = useMemo(() => evaluateBrief3(h, balance), [h, balance]);

  const cur = active === 0 ? b1 : active === 1 ? b2 : b3;
  const passing = cur.passing;
  const optimal = cur.optimal;
  const dh = LAB_D / h;

  const status = (() => {
    if (active === 0) {
      return `h = ${h} (d_h = ${dh}) · Referent ${(b1.q1Referent * 100).toFixed(0)}% · Predicates ${(b1.q2Predicate * 100).toFixed(0)}% · params = ${b1.params}${b1.optimal ? ' · ★ minimal softmax budget (h = 2)' : b1.passing ? ' · passing (fewer heads still pass?)' : ' · softmax budget crowding'}`;
    }
    if (active === 1) {
      return `h = ${h} (d_h = ${dh} coords visible) · target share ${(b2.neighbourShare * 100).toFixed(0)}%${b2.optimal ? ' · ★ crisp separation with h = 1' : b2.passing ? ' · clear 4D separation' : ` · chopped to ${Math.min(dh, 4)} coords — distractors tie!`}`;
    }
    return `h = ${h} (d_h = ${dh}) · min(Q1, Q2, Q3) = ${(Math.min(b3.q1Three, b3.q2Three, b3.q3Three) * 100).toFixed(0)}% · neighbours ${(b3.neighbourShare * 100).toFixed(0)}%${b3.passing ? ' · ★ unique sweet spot!' : ''}`;
  })();

  const hint = (() => {
    if (active === 0) {
      return <>With <code>h = 1</code>, moving the balance slider only trades one question for the other because both share one 100% softmax. Give the second question its own softmax.</>;
    }
    if (active === 1) {
      return <>Four features distinguish <code>wolf-pack</code> from its near-twins. When <code>h ≥ 8</code> under width <code>d = 16</code>, each head drops to <code>d_h = 2</code> or <code>1</code> coordinates — literally blind to features 3 and 4.</>;
    }
    return <>To keep three independent softmax budgets non-crowded you need at least <code>3</code> heads (<code>h ≥ 4</code> for clean power-of-2 splits), yet to preserve all <code>4</code> discriminating dimensions each head needs <code>d_h = 16/h ≥ 4</code>.</>;
  })();

  const reveal = (() => {
    if (active === 0) {
      return {
        label: 'Why 1 head never clears Brief 1 (50% ceiling)',
        content: (
          <>
            Across all balances <code>0 → 1</code> with <code>h = 1</code>, the best compromise hits only <strong>39.6%</strong> on the weaker query (max sum ≤ 100%). Any multi-head split <code>h ∈ {'{2, 4, 8, 16}'}</code> clears <strong>98%</strong> on both, with <code>h = 2</code> optimal because it stores only two <code>n × n</code> softmax tables.
          </>
        ),
      };
    }
    if (active === 1) {
      return {
        label: 'Why tiny heads (h = 8, 16) collide on close keys',
        content: (
          <>
            With <code>h = 8</code> (<code>d_h = 2</code>), keys differing only in coordinate 3 or 4 collapse onto identical 2D vectors and split 3 ways (<strong>33.2%</strong>); at <code>h = 16</code> (<code>d_h = 1</code>), all four split 4 ways (<strong>25.0%</strong>). Heads of width <code>d_h ≥ 4</code> (<code>h ∈ {'{1, 2, 4}'}</code>) reach <strong>89.5%</strong>.
          </>
        ),
      };
    }
    return {
      label: 'Exhaustive sweep across all 5 divisors of d = 16',
      content: (
        <>
          <code>h = 1</code> (33%) and <code>h = 2</code> (50%) suffer softmax crowding across 3 questions; <code>h = 8</code> (33%) and <code>h = 16</code> (25%) starve head width below 4 coordinates. Only <strong>h = 4</strong> (<code>d_h = 4</code>) passes all four targets simultaneously (<code>Q1 = 98%</code>, <code>Q2 = 99%</code>, <code>Q3 = 99%</code>, <code>neighbours = 89%</code>).
        </>
      ),
    };
  })();

  return (
    <LabShell
      title="Lab: Budget the Heads"
      caption="Under a fixed width d = 16 (total parameters stay 1,088 regardless of h), slice the model into 1, 2, 4, 8, or 16 heads and discover the two opposing walls."
      briefs={BRIEFS}
      active={active}
      onSelect={setActive}
      progress={progress}
      passing={passing}
      optimal={optimal}
      status={status}
      statusTone={passing ? 'good' : 'neutral'}
      hint={hint}
      reveal={reveal}
      actions={
        <button
          type="button"
          className="btn small"
          onClick={() => {
            setH(1);
            setBalance(0.5);
          }}
        >
          Reset
        </button>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'flex-end', marginBottom: 12 }}>
        <Segmented
          label="heads h (width d = 16)"
          value={h}
          onChange={(v) => setH(v)}
          options={LAB_HEAD_OPTIONS.map((v) => ({ value: v, label: `h = ${v} (d_h=${LAB_D / v})` }))}
        />
        {(active === 0 || active === 2) && (
          <div style={{ flex: '1 1 200px', maxWidth: 300 }}>
            <Slider
              label="shared-head balance (when h < questions)"
              value={balance}
              min={0}
              max={1}
              step={0.05}
              onChange={setBalance}
              format={(v) => v.toFixed(2)}
              color="accent"
            />
          </div>
        )}
      </div>

      {/* Live d = 16 width partition bar */}
      <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--bg-sunken)', border: '1px solid var(--border)', marginBottom: 12 }}>
        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
          <span>FIXED WIDTH d = {LAB_D} PARTITIONED ACROSS {h} {h === 1 ? 'HEAD' : 'HEADS'}</span>
          <span>total weights: {cur.params.toLocaleString('en-GB')} · d_h = {dh} per head</span>
        </div>
        <div style={{ display: 'flex', gap: 3, height: 22 }}>
          {Array.from({ length: h }, (_, i) => (
            <div
              key={i}
              style={{
                flex: 1,
                borderRadius: 4,
                background: `color-mix(in srgb, ${SLICE_VARS[i % SLICE_VARS.length]} 38%, var(--bg-elev))`,
                border: `1px solid ${SLICE_VARS[i % SLICE_VARS.length]}`,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: 10.5,
                fontFamily: 'var(--mono)',
                color: 'var(--text)',
                overflow: 'hidden',
              }}
            >
              {h <= 8 ? `H${i + 1} (${dh}d)` : `${dh}`}
            </div>
          ))}
        </div>
      </div>

      {/* Active brief telemetry */}
      <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--bg-sunken)', border: '1px solid var(--border)', display: 'grid', gap: 8 }}>
        {active === 0 && (
          <>
            <MetricBar label="Referent (animal)" value={b1.q1Referent} />
            <MetricBar label="Predicates (cross+tired)" value={b1.q2Predicate} />
          </>
        )}
        {active === 1 && (
          <>
            {b2.keys.map((k, idx) => (
              <MetricBar key={k} label={k} value={b2.neighbourWeights[idx]} target={idx === 0 ? 0.8 : 0.0} isDistractor={idx > 0} />
            ))}
          </>
        )}
        {active === 2 && (
          <>
            <MetricBar label="Q1 · Referent" value={b3.q1Three} />
            <MetricBar label="Q2 · Predicate" value={b3.q2Three} />
            <MetricBar label="Q3 · Prev-word" value={b3.q3Three} />
            <MetricBar label="Close neighbours" value={b3.neighbourShare} />
          </>
        )}
      </div>
    </LabShell>
  );
}
