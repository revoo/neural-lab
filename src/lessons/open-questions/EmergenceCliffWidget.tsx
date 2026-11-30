// authored-by: Gemini Antigravity
import { useMemo, useState } from 'react';
import { Widget } from '../../components/Widget';
import { Slider } from '../../components/controls';
import { Plot } from '../../components/plot';
import { emergenceCurve, exactMatchAt, tokenAccuracyAt } from './emergence';

const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

export function EmergenceCliffWidget() {
  const [L, setL] = useState(6);
  const curve = useMemo(() => emergenceCurve(L, 48), [L]);
  const midScale = 0.45;
  const midP = tokenAccuracyAt(midScale);
  const midExact = exactMatchAt(midScale, L);
  const cliffJump = exactMatchAt(0.9, L) - exactMatchAt(0.45, L);

  return (
    <Widget
      title="Metric cliff: how raising a smooth curve to power L creates a sudden jump"
      caption={
        <>
          Per-token probability <em>p</em> climbs smoothly across compute scale (dashed blue). Drag <strong>tokens required L</strong> from <code>1</code> to{' '}
          <code>10</code> to see an all-or-nothing exact-match metric (<em>p</em><sup>L</sup>, accent) crush small-scale scores near zero until it snaps upward.
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center', marginBottom: 10 }}>
        <div style={{ flex: '1 1 230px' }}>
          <Slider
            label="answer length L (tokens scored exact-match)"
            value={L}
            min={1}
            max={10}
            step={1}
            onChange={setL}
            format={(v) => `${v} ${v === 1 ? 'token' : 'tokens'}`}
            color="accent"
          />
        </div>
        <div className="btn-row">
          {[1, 4, 6, 10].map((v) => (
            <button key={v} type="button" className={`btn small${L === v ? ' primary' : ''}`} onClick={() => setL(v)}>
              L = {v}
            </button>
          ))}
        </div>
      </div>

      <div className="widget-row" style={{ alignItems: 'center' }}>
        <div className="widget-col" style={{ flex: '1 1 340px' }}>
          <Plot x={[0, 1]} y={[0, 1]} width={420} height={210} pad={38} ariaLabel="Smooth per-token probability vs p to the L exact-match curve">
            {({ x, y }) => {
              const pPts = curve.map((c) => `${x(c.scale).toFixed(1)},${y(c.tokenProb).toFixed(1)}`).join(' ');
              const ePts = curve.map((c) => `${x(c.scale).toFixed(1)},${y(c.exactMatch).toFixed(1)}`).join(' ');
              return (
                <g>
                  <line className="plot-grid" x1={x(midScale)} x2={x(midScale)} y1={y(0)} y2={y(1)} strokeDasharray="3 3" />
                  <polyline fill="none" stroke="var(--c-a)" strokeWidth={2.2} strokeDasharray="5 4" points={pPts} />
                  <polyline fill="none" stroke="var(--accent)" strokeWidth={3} points={ePts} />
                  <circle cx={x(midScale)} cy={y(midP)} r={4.5} fill="var(--c-a)" stroke="var(--bg)" strokeWidth={1.5} />
                  <circle cx={x(midScale)} cy={y(midExact)} r={5} fill="var(--accent)" stroke="var(--bg)" strokeWidth={1.5} />
                  <text x={x(0.03)} y={y(0.92)} fontSize={10.5} fontFamily="var(--mono)" fontWeight={700} fill="var(--c-a)">
                    - - per-token p
                  </text>
                  <text x={x(0.03)} y={y(0.81)} fontSize={10.5} fontFamily="var(--mono)" fontWeight={700} fill="var(--accent)">
                    ── exact-match p^{L}
                  </text>
                  <text x={x(0.5)} y={y(0) + 24} fontSize={10.5} fill="var(--text-muted)" textAnchor="middle">
                    compute scale (smooth model progression)
                  </text>
                </g>
              );
            }}
          </Plot>
        </div>

        <div className="widget-col" style={{ flex: '1 1 210px', display: 'grid', gap: 8 }}>
          <div className="readout" style={{ fontSize: 12.5 }}>
            <span className="k">at mid-scale (0.45):</span>
            {'\n'}
            <span className="k">per-token p        </span> <strong>{pct(midP)}</strong>
            {'\n'}
            <span className="k">exact-match (p^{String(L).padEnd(2)}) </span>{' '}
            <strong style={{ color: midExact < 0.15 ? 'var(--c-bad)' : 'var(--accent)' }}>{pct(midExact)}</strong>
            {'\n'}
            <span className="k">gain (0.45 → 0.90) </span> +{pct(cliffJump)}
          </div>
          <div className="live-note" style={{ fontSize: 13 }}>
            {L === 1 ? (
              <>At <code>L = 1</code>, exact match and per-token probability are identical: zero cliff.</>
            ) : (
              <>
                No internal jump happened inside the model: at mid-scale, every single token is already right <strong>{pct(midP)}</strong> of the time — yet needing all{' '}
                <strong>{L}</strong> tokens right pushes exact match down to <strong>{pct(midExact)}</strong> before surging +{pct(cliffJump)} at the top end.
              </>
            )}
          </div>
        </div>
      </div>
    </Widget>
  );
}
