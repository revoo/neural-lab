// authored-by: Gemini Antigravity
import { useMemo, useState } from 'react';
import { LabShell, useLabProgress, type LabBrief } from '../../components/LabShell';
import { Segmented, Toggle } from '../../components/controls';
import {
  BRIEF1_BROKEN_TRACE,
  BRIEF2_GAINS,
  evaluateBrief1,
  evaluateBrief2,
  evaluateBrief3,
  type Brief1Diagnosis,
  type Brief2Gain,
  type MaskMode,
} from './lab';
import { STREAM_LABELS } from './sentenceMicro';

const BRIEFS: LabBrief[] = [
  {
    id: 'identify-ablation',
    tab: '1 · Silent Wire',
    title: 'Brief 1 · Identify the severed wire from telemetry',
    text: (
      <>
        Inside a 1-block transformer reading <code>"The cat sat on"</code>, one component was cut and confidence in <code>"mat"</code> crashed from{' '}
        <strong>90.0%</strong> down to <strong>5.3%</strong>. Read the captured stream stages below — both attention heads are still looking sharply at{' '}
        <code>"cat"</code> and <code>"sat"</code> — then test which missing wire fixes the block.
      </>
    ),
  },
  {
    id: 'deep-stack',
    tab: '2 · 48-Layer Stack',
    title: 'Brief 2 · Stabilise 48 layers with minimal pieces',
    text: (
      <>
        A plain 48-layer tanh stack loses 99.9%+ of its gradient before reaching layer 1 (<code>grad = 0.037</code>). Bring the 48-layer stack inside the healthy band{' '}
        (<code>0.5 ≤ grad ≤ 2.5</code> and <code>0.5 ≤ norm ≤ 2.5</code>). Optional ★: achieve it using the fewest architectural modifications possible (only{' '}
        <strong>2</strong>).
      </>
    ),
  },
  {
    id: 'mask-leak',
    tab: '3 · Mask Leak',
    title: 'Brief 3 · Stop future peeking in the 5-token batch',
    text: (
      <>
        In batch training over <code>["The", "cat", "sat", "on", "mat"]</code>, earlier tokens are silently peeking at later words — making training loss look wrong and breaking autoregressive generation. Seal every upper-triangle leak (<code>0.0%</code> future attention, <code>0.000</code> prefix drift) while keeping <code>p("mat") ≥ 85%</code>.
      </>
    ),
  },
];

const PATCH_OPTIONS: { value: Brief1Diagnosis; label: string }[] = [
  { value: 'attention', label: 'Patch Attention' },
  { value: 'residual', label: 'Patch Residual skips' },
  { value: 'positions', label: 'Patch Positions' },
  { value: 'causal-mask', label: 'Patch Causal mask' },
];

export function BlockLab() {
  const progress = useLabProgress('nl-transformer-block-lab-v1');
  const [active, setActive] = useState(0);

  // Brief 1 state
  const [diagnosis, setDiagnosis] = useState<Brief1Diagnosis | null>(null);
  const b1 = useMemo(() => evaluateBrief1(diagnosis), [diagnosis]);

  // Brief 2 state
  const [residual, setResidual] = useState(false);
  const [normed, setNormed] = useState(false);
  const [gain, setGain] = useState<Brief2Gain>(1.0);
  const b2 = useMemo(() => evaluateBrief2({ residual, normed, gain }), [residual, normed, gain]);

  // Brief 3 state
  const [mask, setMask] = useState<MaskMode>('none');
  const [useAttn3, setUseAttn3] = useState(true);
  const [usePos3, setUsePos3] = useState(true);
  const b3 = useMemo(() => evaluateBrief3({ mask, useAttention: useAttn3, usePositions: usePos3 }), [mask, useAttn3, usePos3]);

  const passing = active === 0 ? b1.passing : active === 1 ? b2.passing : b3.passing;
  const optimal = active === 1 ? b2.optimal : passing;

  const status = (() => {
    if (active === 0) {
      if (b1.passing) {
        return `Solved: restoring Residual skips recovers p("mat") = ${(b1.pMat * 100).toFixed(1)}% (top word "${b1.topWord}").`;
      }
      if (diagnosis) {
        return `Patching ${diagnosis} leaves p("mat") at ${(b1.pMat * 100).toFixed(1)}% (top guess "${b1.topWord}") — keep looking at c₂ (prep) before and after stage 3.`;
      }
      return `Broken telemetry: p("mat") = ${(b1.pMat * 100).toFixed(1)}% (top guess "${b1.topWord}"). Pick the severed wire below.`;
    }
    if (active === 1) {
      return `Depth 48 · grad = ${b2.grad.toFixed(3)} · norm = ${b2.size.toFixed(2)} · pieces = ${b2.pieces}${b2.optimal ? ' · ★ minimal 2-piece solution' : b2.passing ? ' · stable (can you drop one piece?)' : ' · out of healthy [0.5, 2.5] band'}`;
    }
    return `Upper-triangle leak = ${(b3.maxUpperLeak * 100).toFixed(1)}% · Prefix drift = ${b3.prefixDrift.toFixed(3)} · p("mat") = ${(b3.pMatOn * 100).toFixed(1)}%`;
  })();

  const hint = (() => {
    if (active === 0) {
      return (
        <>
          Look at the numbers captured at <code>"on"</code>: Head 1 still puts <strong>87%</strong> on <code>"cat"</code> and Head 2 still puts <strong>97%</strong> on{' '}
          <code>"sat"</code>, so attention is awake. Yet <code>x₀</code>'s <code>prep</code> channel (<strong>+1.40</strong>) vanished right when stage 3/4 executed. What wire preserves <code>x₀</code> alongside a sublayer's output?
        </>
      );
    }
    if (active === 1) {
      return (
        <>
          Plain layers without skips starve gradients unless gains explode. Try enabling skips first, then compare why raw depth-1 weights blow up by layer 48 — shrinking branch weights to match depth (<code>~1/√L</code>) tames the sum without extra pieces.
        </>
      );
    }
    return (
      <>
        Look at row <code>"The"</code> (token 0) in Head 1 and Head 2: blocking only the immediate next word still leaves tokens 2, 3, and 4 visible above the diagonal. Every entry with key index &gt; query index must be zeroed.
      </>
    );
  })();

  const reveal = (() => {
    if (active === 0) {
      return {
        label: 'How the telemetry pinpointed Residual skips',
        content: (
          <>
            With attention intact (87% on <code>"cat"</code>, 97% on <code>"sat"</code>) and positional channels active, only a broken residual addition lets sublayer outputs <em>overwrite</em> <code>"on"</code>'s own <code>+1.40</code> preposition signal instead of adding to it — starving the MLP of all four clues together (<code>5.3% → 90.0%</code>).
          </>
        ),
      };
    }
    if (active === 1) {
      return {
        label: 'Exhaustive 16-config grid results (depth 48)',
        content: (
          <>
            Across all 16 combinations of <code>(residual, normed, gain ∈ {'{0.15, 0.5, 1.0, 2.0}'})</code>, only <strong>2 configs</strong> keep both <code>grad</code> and <code>norm</code> inside <code>[0.5, 2.5]</code>: minimal 2-piece <code>Residual + gain 0.15</code> (<code>grad = 1.578</code>, <code>size = 1.606</code>) and 3-piece <code>Residual + LayerNorm + gain 0.15</code> (<code>grad = 1.414</code>, <code>size = 1.379</code>).
          </>
        ),
      };
    }
    return {
      label: 'Why partial masking still fails prefix invariance',
      content: (
        <>
          Among all 12 configs of <code>(mask, attention, positions)</code>, only <code>Full causal mask (k &gt; q)</code> with Attention and Positions ON achieves <code>0.0%</code> leakage, <code>0.000</code> prefix drift, and <code>90.0%</code> prediction accuracy. Blocking only <code>k = q + 1</code> leaves token 0 peeking 100% into tokens 2–4!
        </>
      ),
    };
  })();

  const resetActive = () => {
    if (active === 0) setDiagnosis(null);
    else if (active === 1) {
      setResidual(false);
      setNormed(false);
      setGain(1.0);
    } else {
      setMask('none');
      setUseAttn3(true);
      setUsePos3(true);
    }
  };

  const brokenOn = BRIEF1_BROKEN_TRACE.tokens[3];
  const brokenH1 = BRIEF1_BROKEN_TRACE.attnWeights[0][3];
  const brokenH2 = BRIEF1_BROKEN_TRACE.attnWeights[1][3];

  return (
    <LabShell
      title="Lab: Debug the Transformer Block"
      caption="Three real diagnostic briefs running on the 4-channel block and the 48-layer depth stack — find the exact fault and apply the clean repair."
      briefs={BRIEFS}
      active={active}
      onSelect={setActive}
      progress={progress}
      passing={passing}
      optimal={optimal}
      status={status}
      statusTone={passing ? 'good' : active === 0 && diagnosis ? 'bad' : 'neutral'}
      hint={hint}
      reveal={reveal}
      actions={
        <button type="button" className="btn small" onClick={resetActive}>
          Reset brief
        </button>
      }
    >
      {active === 0 && (
        <div style={{ display: 'grid', gap: 12 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(260px, 100%), 1fr))', gap: 10 }}>
            <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
              <div className="field-label" style={{ marginBottom: 6 }}>Captured telemetry at “on” (faulty block)</div>
              <div className="mono" style={{ fontSize: 12, lineHeight: 1.65 }}>
                <div>
                  Head 1 (“cat”): <strong>{(brokenH1[1] * 100).toFixed(0)}%</strong> · Head 2 (“sat”): <strong>{(brokenH2[2] * 100).toFixed(0)}%</strong>
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  x₀ (emb+pos): [{brokenOn.x0.map((v) => v.toFixed(2)).join(', ')}]
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  attn Δ:       [{brokenOn.attnOut.map((v) => v.toFixed(2)).join(', ')}]
                </div>
                <div style={{ color: 'var(--c-bad)' }}>
                  x₁ (after 3): [{brokenOn.x1.map((v) => v.toFixed(2)).join(', ')}]  ← where did prep (+1.40) go?
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  x₂ (final):   [{brokenOn.x2.map((v) => v.toFixed(2)).join(', ')}]
                </div>
              </div>
              <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-faint)', marginTop: 6 }}>
                {STREAM_LABELS.join(' · ')}
              </div>
            </div>

            <div style={{ padding: '10px 12px', borderRadius: 10, background: 'var(--bg-sunken)', border: '1px solid var(--border)', display: 'grid', gap: 8, alignContent: 'start' }}>
              <div className="field-label" style={{ marginBottom: 2 }}>Select &amp; test repair patch</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 6 }}>
                {PATCH_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    className={`btn small${diagnosis === opt.value ? ' primary' : ''}`}
                    onClick={() => setDiagnosis(opt.value)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <div className="readout" style={{ marginTop: 4 }}>
                <span className="k">p(“mat”) after patch </span>{' '}
                <strong style={{ color: b1.passing ? 'var(--c-good)' : 'var(--c-bad)' }}>
                  {(b1.pMat * 100).toFixed(1)}%
                </strong>
                {'\n'}
                <span className="k">top next word        </span> “{b1.topWord}”
              </div>
            </div>
          </div>
        </div>
      )}

      {active === 1 && (
        <div style={{ display: 'grid', gap: 12 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'center' }}>
            <Toggle label="Residual skips (x + f(x))" checked={residual} onChange={setResidual} />
            <Toggle label="Pre-LayerNorm (LN(x))" checked={normed} onChange={setNormed} />
            <Segmented
              label="weight scale (gain)"
              value={gain}
              onChange={(g) => setGain(g)}
              options={BRIEF2_GAINS.map((g) => ({ value: g, label: g === 0.15 ? '0.15 (≈1/√L)' : String(g) }))}
            />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 8 }}>
            <div style={{ padding: '9px 11px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
              <div className="field-label" style={{ marginBottom: 2 }}>Depth-48 Gradient</div>
              <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: b2.grad >= 0.5 && b2.grad <= 2.5 ? 'var(--c-good)' : 'var(--c-bad)' }}>
                {b2.grad >= 100 ? b2.grad.toFixed(0) : b2.grad.toFixed(3)}
              </div>
              <div className="mono faint" style={{ fontSize: 11 }}>target 0.50 – 2.50</div>
            </div>
            <div style={{ padding: '9px 11px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
              <div className="field-label" style={{ marginBottom: 2 }}>Stream Norm (RMS)</div>
              <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: b2.size >= 0.5 && b2.size <= 2.5 ? 'var(--c-good)' : 'var(--c-bad)' }}>
                {b2.size.toFixed(3)}
              </div>
              <div className="mono faint" style={{ fontSize: 11 }}>target 0.50 – 2.50</div>
            </div>
            <div style={{ padding: '9px 11px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
              <div className="field-label" style={{ marginBottom: 2 }}>Pieces Added</div>
              <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: b2.optimal ? 'var(--accent)' : 'var(--text)' }}>
                {b2.pieces} / 3
              </div>
              <div className="mono faint" style={{ fontSize: 11 }}>★ optimal: 2 pieces</div>
            </div>
          </div>
        </div>
      )}

      {active === 2 && (
        <div style={{ display: 'grid', gap: 12 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'center' }}>
            <Segmented
              label="attention mask"
              value={mask}
              onChange={(m) => setMask(m)}
              options={[
                { value: 'none', label: 'None (leaking)' },
                { value: 'next-only', label: 'Block k = q + 1 only' },
                { value: 'full-causal', label: 'Full causal (all k > q)' },
              ]}
            />
            <Toggle label="Attention ON" checked={useAttn3} onChange={setUseAttn3} />
            <Toggle label="Positions ON" checked={usePos3} onChange={setUsePos3} />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(260px, 100%), 1fr))', gap: 10 }}>
            <div style={{ padding: '9px 11px', borderRadius: 10, background: 'var(--bg-sunken)', border: '1px solid var(--border)', overflowX: 'auto' }}>
              <div className="field-label" style={{ marginBottom: 6 }}>
                Head 1 attention matrix on ["The", "cat", "sat", "on", "mat"]
              </div>
              <table className="num-table">
                <thead>
                  <tr>
                    <th />
                    {['The', 'cat', 'sat', 'on', 'mat'].map((w) => (
                      <th key={w}>{w}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {b3.batch5.attnWeights[0].slice(0, 4).map((row, q) => {
                    const denom =
                      mask === 'next-only' && q + 1 < 5 ? Math.max(1e-6, 1 - row[q + 1]) : 1;
                    return (
                      <tr key={q}>
                        <th>{['The', 'cat', 'sat', 'on'][q]}</th>
                        {row.map((rawW, k) => {
                          const w = !useAttn3
                            ? 0
                            : mask === 'next-only' && k === q + 1
                              ? 0
                              : rawW / denom;
                          const isFuture = k > q;
                          const leaking = isFuture && w > 0.005;
                          return (
                            <td
                              key={k}
                              style={{
                                background: leaking
                                  ? 'color-mix(in srgb, var(--c-bad) 28%, transparent)'
                                  : `color-mix(in srgb, var(--accent) ${Math.round(w * 42)}%, transparent)`,
                                color: leaking ? 'var(--c-bad)' : 'var(--text)',
                                fontWeight: leaking ? 700 : 400,
                              }}
                            >
                              {isFuture && mask === 'full-causal' ? '—' : w.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div style={{ display: 'grid', gap: 8, alignContent: 'start' }}>
              <div style={{ padding: '9px 11px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
                <div className="field-label" style={{ marginBottom: 2 }}>Max row future leakage (k &gt; q)</div>
                <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: b3.maxUpperLeak < 1e-9 ? 'var(--c-good)' : 'var(--c-bad)' }}>
                  {(b3.maxUpperLeak * 100).toFixed(1)}%
                </div>
              </div>
              <div style={{ padding: '9px 11px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
                <div className="field-label" style={{ marginBottom: 2 }}>Prefix generation drift</div>
                <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: b3.prefixDrift < 1e-9 ? 'var(--c-good)' : 'var(--c-bad)' }}>
                  {b3.prefixDrift.toFixed(3)}
                </div>
              </div>
              <div style={{ padding: '9px 11px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)' }}>
                <div className="field-label" style={{ marginBottom: 2 }}>p(“mat”) at “on”</div>
                <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: b3.pMatOn >= 0.85 ? 'var(--c-good)' : 'var(--c-bad)' }}>
                  {(b3.pMatOn * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </LabShell>
  );
}
