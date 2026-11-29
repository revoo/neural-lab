// authored-by: Gemini Antigravity
import { useMemo, useState } from "react";
import { Widget } from "../../components/Widget";
import { Segmented, Slider } from "../../components/controls";
import { Clip, FnPath, Label, Plot, Seg, usePlot } from "../../components/plot";
import {
  ESTIMATOR_LABELS,
  HALLWAY_BRIEF,
  LAB_ALPHAS,
  LAB_ESTIMATORS,
  PPO_ACTIONS,
  PPO_FAIL,
  PPO_MEANS,
  clipInactive,
  clippedObjective,
  drawBatch,
  evaluateHallwayLab,
  expectedPPOReward,
  meanOf,
  ppoRobustness,
  reuseBatch,
  seededRng,
  softmax,
  solveHallwayLabExhaustive,
  type HallwayConfig,
} from "./ppo";

const signed = (v: number, d = 2) =>
  (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);

/** Moving average for smoothing noisy learning curves (window w, trailing). */
function smooth(xs: number[], w: number): number[] {
  const out: number[] = [];
  let s = 0;
  for (let i = 0; i < xs.length; i++) {
    s += xs[i];
    if (i >= w) s -= xs[i - w];
    out.push(s / Math.min(i + 1, w));
  }
  return out;
}

function Polyline({
  pts,
  color,
  width = 2.2,
  dash,
}: {
  pts: [number, number][];
  color: string;
  width?: number;
  dash?: string;
}) {
  const { x, y } = usePlot();
  if (pts.length < 2) return null;
  const d = pts
    .map(
      ([px, py], i) =>
        `${i === 0 ? "M" : "L"}${x(px).toFixed(1)},${y(py).toFixed(1)}`,
    )
    .join(" ");
  return (
    <path
      d={d}
      fill="none"
      stroke={color}
      strokeWidth={width}
      strokeDasharray={dash}
    />
  );
}

const ACTION_COLORS = ["var(--c-c)", "var(--c-b)", "var(--c-a)"];

// ------------------------------------------------------------------ 1. The clipped objective

export function ClipObjective() {
  const [sign, setSign] = useState<"good" | "bad">("good");
  const [eps, setEps] = useState(0.2);
  const A = sign === "good" ? 1 : -1;
  return (
    <Widget
      title="PPO’s clip: a fence around the old policy"
      caption={
        <>
          The horizontal axis is the ratio r = π<sub>new</sub>(a) / π
          <sub>old</sub>(a): how much more (or less) likely the new policy makes
          an action the batch tried. The dashed line is the unclipped objective
          r·A; the solid line is PPO’s. Where the solid line goes flat, the
          gradient is zero — that sample stops pulling. Flip the advantage’s
          sign and watch which side the fence moves to.
        </>
      }
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 14,
          alignItems: "end",
          marginBottom: 8,
        }}
      >
        <Segmented
          value={sign}
          onChange={setSign}
          options={[
            { value: "good", label: "better than usual (A = +1)" },
            { value: "bad", label: "worse than usual (A = −1)" },
          ]}
        />
        <div style={{ minWidth: 180, flex: "1 1 180px" }}>
          <Slider
            label="clip range ε"
            value={eps}
            min={0.05}
            max={0.5}
            step={0.05}
            onChange={setEps}
            color="accent"
          />
        </div>
      </div>
      <Plot
        width={440}
        height={250}
        x={[0, 2]}
        y={[-2.2, 2.2]}
        xLabel="ratio r"
        yLabel="objective"
        ariaLabel="Clipped and unclipped PPO objective"
      >
        {({ x, y }) => {
          const lo = sign === "good" ? 1 + eps : 0;
          const hi = sign === "good" ? 2 : 1 - eps;
          return (
            <rect
              x={x(lo)}
              y={y(2.2)}
              width={x(hi) - x(lo)}
              height={y(-2.2) - y(2.2)}
              fill="color-mix(in srgb, var(--c-bad) 10%, transparent)"
            />
          );
        }}
        <FnPath f={(r) => r * A} color="var(--text-faint)" dashed width={1.8} />
        <FnPath
          f={(r) => clippedObjective(r, A, eps)}
          color="var(--accent)"
          width={3}
        />
        <Seg
          from={[1, -2.2]}
          to={[1, 2.2]}
          color="var(--text-faint)"
          dash="2 3"
        />
        <Label
          at={[sign === "good" ? 1 + eps : 0.04, sign === "good" ? -1.6 : 1.6]}
          dx={4}
          color="var(--c-bad)"
          size={11.5}
        >
          flat: no more push
        </Label>
      </Plot>
      <div className="live-note" style={{ marginTop: 8 }}>
        {sign === "good" ? (
          <>
            For an action that went <strong>better</strong> than usual, PPO
            happily raises its probability — until it is {(1 + eps).toFixed(2)}×
            what the old policy gave it. Past that the objective is flat, so
            this sample adds nothing more. There is no fence on the left: if an
            update accidentally made a good action <em>rarer</em>, the gradient
            still pulls it back.
          </>
        ) : (
          <>
            For an action that went <strong>worse</strong> than usual, PPO
            lowers its probability — down to {(1 - eps).toFixed(2)}× the old
            value, then stops. On the right there is no fence: if an update made
            a bad action <em>more</em> likely, the full penalty still applies.
            The clip only ever removes the incentive to move further in the
            direction you were already going.
          </>
        )}
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 2. Reusing one batch

export function BatchReuse() {
  const [batchSeed, setBatchSeed] = useState(2);
  const [epochs, setEpochs] = useState(10);
  const lr = 1;
  const theta0 = [0, 0, 0];
  const batch = useMemo(
    () => drawBatch(theta0, seededRng(batchSeed)),
    [batchSeed],
  );
  const plain = useMemo(() => reuseBatch(theta0, batch, 20, lr, null), [batch]);
  const clipped = useMemo(
    () => reuseBatch(theta0, batch, 20, lr, 0.2),
    [batch],
  );
  const sweep = useMemo(
    () => ({ plain: ppoRobustness(10, null), clip: ppoRobustness(10, 0.2) }),
    [],
  );

  const pOld = softmax(theta0);
  const pPlain = softmax(plain[epochs]);
  const pClip = softmax(clipped[epochs]);
  const counts = [0, 1, 2].map(
    (a) => batch.actions.filter((x) => x === a).length,
  );
  const avgAdv = [0, 1, 2].map((a) => {
    const xs = batch.advantages.filter((_, n) => batch.actions[n] === a);
    return xs.length ? meanOf(xs) : NaN;
  });
  const switchedOff = batch.actions.filter((a, n) =>
    clipInactive(pClip[a] / pOld[a], batch.advantages[n], 0.2),
  ).length;
  const looksBest = avgAdv.indexOf(
    Math.max(...avgAdv.map((v) => (Number.isNaN(v) ? -Infinity : v))),
  );

  const bars = (label: string, p: number[], color: string) => (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "92px 1fr",
        gap: 8,
        alignItems: "center",
      }}
    >
      <span style={{ fontSize: 12.5, color }}>{label}</span>
      <div
        style={{
          display: "flex",
          height: 22,
          borderRadius: 4,
          overflow: "hidden",
          border: "1px solid var(--border)",
        }}
      >
        {p.map((q, a) => (
          <div
            key={a}
            title={`${PPO_ACTIONS[a]}: ${q.toFixed(2)}`}
            style={{
              width: `${q * 100}%`,
              background: ACTION_COLORS[a],
              opacity: 0.85,
              color: "var(--bg)",
              fontSize: 11,
              lineHeight: "22px",
              textAlign: "center",
              overflow: "hidden",
            }}
          >
            {q > 0.12 ? q.toFixed(2) : ""}
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <Widget
      title="Reusing one batch: plain policy gradient vs PPO’s clip"
      wide
      caption={
        <>
          The policy starts uniform over Dull, Decent and Great (true average
          rewards 1, 2, 3; noise ±2). It collects a batch of 8 tries, then takes
          several gradient steps (epochs) on that same batch, with step size 1.
          Slide the epochs up. Batch 2 is an unlucky one where Decent happened
          to look best — try others with ◀ ▶.
        </>
      }
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 14,
          alignItems: "end",
          marginBottom: 10,
        }}
      >
        <div className="btn-row">
          <button
            type="button"
            className="btn small"
            onClick={() => setBatchSeed((s) => Math.max(1, s - 1))}
          >
            ◀
          </button>
          <span className="mono">batch {batchSeed}</span>
          <button
            type="button"
            className="btn small"
            onClick={() => setBatchSeed((s) => s + 1)}
          >
            ▶
          </button>
        </div>
        <div style={{ minWidth: 220, flex: "1 1 220px" }}>
          <Slider
            label="epochs on this batch"
            value={epochs}
            min={0}
            max={20}
            step={1}
            onChange={setEpochs}
            format={(v) => String(v)}
            color="accent"
          />
        </div>
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns:
            "repeat(auto-fit, minmax(min(270px, 100%), 1fr))",
          gap: 16,
          alignItems: "start",
        }}
      >
        <div style={{ display: "grid", gap: 8 }}>
          <div className="readout">
            {[0, 1, 2].map((a) => (
              <span key={a}>
                <span style={{ color: ACTION_COLORS[a] }}>
                  {PPO_ACTIONS[a].padEnd(7)}
                </span>
                <span className="k"> tried </span>
                {counts[a]}×<span className="k"> · avg advantage </span>
                {Number.isNaN(avgAdv[a]) ? "—" : signed(avgAdv[a], 2)}
                {a < 2 ? "\n" : ""}
              </span>
            ))}
          </div>
          {bars("old policy", pOld, "var(--text-muted)")}
          {bars("plain", pPlain, "var(--c-b)")}
          {bars("PPO clip 0.2", pClip, "var(--accent)")}
          <div className="readout">
            <span className="k">expected reward </span>old{" "}
            {expectedPPOReward(theta0).toFixed(2)} · plain{" "}
            {expectedPPOReward(plain[epochs]).toFixed(2)} · clip{" "}
            {expectedPPOReward(clipped[epochs]).toFixed(2)}
            {"\n"}
            <span className="k">largest ratio π/π_old </span>plain{" "}
            {Math.max(...pPlain.map((q, a) => q / pOld[a])).toFixed(2)} · clip{" "}
            {Math.max(...pClip.map((q, a) => q / pOld[a])).toFixed(2)}
            {"\n"}
            <span className="k">samples switched off by the clip </span>
            {switchedOff} of 8
          </div>
          <div className="live-note">
            {epochs === 0 ? (
              <>No steps yet. Slide the epochs up.</>
            ) : epochs === 1 ? (
              <>
                After one epoch the two are identical: on a fresh batch the
                ratio is 1 everywhere, so the clip hasn’t engaged and PPO{" "}
                <em>is</em> the plain policy gradient.
              </>
            ) : (
              <>
                After {epochs} epochs, plain reuse has squeezed{" "}
                {(Math.max(...pPlain) * 100).toFixed(0)}% of the probability
                onto{" "}
                <strong>
                  {PPO_ACTIONS[pPlain.indexOf(Math.max(...pPlain))]}
                </strong>{" "}
                on the strength of 8 noisy tries
                {looksBest !== 2
                  ? " — and in this batch the wrong action looked best"
                  : ""}
                . PPO stopped pulling once each tried action’s ratio left [0.8,
                1.2]: {switchedOff} of the 8 samples are now switched off.
              </>
            )}
          </div>
        </div>
        <div style={{ display: "grid", gap: 6 }}>
          <div style={{ fontSize: 13, fontWeight: 600 }}>
            Over 100 seeds: 20 batches, 10 epochs each
          </div>
          <table className="num-table" style={{ width: "100%" }}>
            <thead>
              <tr>
                <th>step size</th>
                <th>plain: reward / stuck</th>
                <th>clip: reward / stuck</th>
              </tr>
            </thead>
            <tbody>
              {sweep.plain.map((row, i) => (
                <tr key={row.lr}>
                  <td>{row.lr}</td>
                  <td
                    style={{
                      color: row.failures > 10 ? "var(--c-bad)" : undefined,
                    }}
                  >
                    {row.mean.toFixed(2)} / {row.failures}
                  </td>
                  <td
                    style={{
                      color:
                        sweep.clip[i].failures > 10
                          ? "var(--c-bad)"
                          : undefined,
                    }}
                  >
                    {sweep.clip[i].mean.toFixed(2)} / {sweep.clip[i].failures}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ fontSize: 12.5, color: "var(--text-muted)" }}>
            “reward” = expected reward after training (best possible{" "}
            {PPO_MEANS[2]}); “stuck” = seeds that finished below {PPO_FAIL},
            committed to the wrong action. Each method at its own best step size
            is about equally good; the clip’s gift is that it stays good across
            a much wider range of step sizes.
          </div>
        </div>
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 3. Lab: Tame the noisy hallway

const LAB_STORAGE_KEY = "nl-ppo-hallway-lab-v1";
type LabSave = { cfg: HallwayConfig; solved: boolean; best: number | null };

const defaultSave = (): LabSave => ({
  cfg: { est: "none", alpha: 0.1 },
  solved: false,
  best: null,
});

function loadLab(): LabSave {
  try {
    const raw = localStorage.getItem(LAB_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<LabSave>;
      const d = defaultSave();
      if (
        parsed.cfg &&
        LAB_ESTIMATORS.includes(parsed.cfg.est) &&
        (LAB_ALPHAS as readonly number[]).includes(parsed.cfg.alpha)
      ) {
        return { ...d, ...parsed, cfg: parsed.cfg };
      }
    }
  } catch {
    // ignore storage errors
  }
  return defaultSave();
}

export function HallwayLab() {
  const [save, setSave] = useState<LabSave>(() => loadLab());
  const [ran, setRan] = useState<HallwayConfig | null>(null);
  const [showHint, setShowHint] = useState(false);
  const [showOpt, setShowOpt] = useState(false);

  const cfg = save.cfg;
  const result =
    ran && ran.est === cfg.est && ran.alpha === cfg.alpha
      ? evaluateHallwayLab(cfg)
      : null;
  const exhaustive = useMemo(
    () => (save.solved ? solveHallwayLabExhaustive() : null),
    [save.solved],
  );

  const persist = (next: LabSave) => {
    setSave(next);
    try {
      localStorage.setItem(LAB_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  };

  const setCfg = (c: Partial<HallwayConfig>) => {
    persist({ ...save, cfg: { ...cfg, ...c } });
  };

  const run = () => {
    const r = evaluateHallwayLab(cfg);
    setRan({ ...cfg });
    persist({
      ...save,
      solved: save.solved || r.pass,
      best: r.pass ? Math.max(save.best ?? -Infinity, r.score) : save.best,
    });
  };

  const curve = result ? smooth(result.curve, 10) : null;
  const fmtScore = (s: number) => s.toFixed(2);

  return (
    <Widget
      title="Lab: Tame the long noisy hallway"
      wide
      caption={
        <>
          PPO needs clean advantage estimates A<sub>t</sub> before its clip can
          protect the update. Test all four advantage estimators and eight step
          sizes α on an 8-square noisy corridor (critic rate β = 0.1, averaged
          over 20 fixed seeds). Find a combination that averages at least 3.0
          return over the last 50 episodes — and then inspect the exhaustive
          32-setting table.
        </>
      }
    >
      <div style={{ margin: "4px 0 12px" }}>
        <div style={{ fontWeight: 650, marginBottom: 4 }}>
          {HALLWAY_BRIEF.title}
        </div>
        <div style={{ fontSize: 14.5, lineHeight: 1.55 }}>
          {HALLWAY_BRIEF.story}
        </div>
        <div
          style={{ fontSize: 13.5, color: "var(--text-muted)", marginTop: 6 }}
        >
          Goal: {HALLWAY_BRIEF.metric} ≥{" "}
          <strong>{HALLWAY_BRIEF.threshold.toFixed(1)}</strong> (budget:{" "}
          {HALLWAY_BRIEF.budget}).
        </div>
      </div>

      <div style={{ display: "grid", gap: 10, marginBottom: 12 }}>
        <Segmented
          value={cfg.est}
          onChange={(est) => setCfg({ est })}
          options={LAB_ESTIMATORS.map((e) => ({
            value: e,
            label: ESTIMATOR_LABELS[e],
          }))}
          label="Advantage estimator"
        />
        <Segmented
          value={cfg.alpha}
          onChange={(alpha) => setCfg({ alpha })}
          options={LAB_ALPHAS.map((a) => ({ value: a, label: String(a) }))}
          label="Step size"
        />
        <div className="btn-row">
          <button type="button" className="btn primary" onClick={run}>
            Train 20 seeds
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setShowHint((h) => !h)}
          >
            {showHint ? "Hide hint" : "Hint"}
          </button>
          {save.solved && (
            <span className="status good">
              Solved
              {save.best !== null ? ` · your best ${fmtScore(save.best)}` : ""}
            </span>
          )}
        </div>
        {showHint && (
          <div className="live-note">
            Each episode is 8 to 40 noisy steps. A Monte-Carlo return adds up
            the noise of every remaining step, so the push for an early step is
            mostly noise. Which estimator judges a step by its own reward plus
            the critic’s estimate of where it landed?
          </div>
        )}
      </div>

      {result && curve && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns:
              "repeat(auto-fit, minmax(min(280px, 100%), 1fr))",
            gap: 16,
            alignItems: "start",
          }}
        >
          <Plot
            width={440}
            height={230}
            x={[0, curve.length]}
            y={[-15, 6]}
            xLabel="episode"
            yLabel="return"
            ariaLabel="Average learning curve for the chosen hallway settings"
          >
            {({ x, y }) => (
              <line
                x1={x(0)}
                x2={x(curve.length)}
                y1={y(HALLWAY_BRIEF.threshold)}
                y2={y(HALLWAY_BRIEF.threshold)}
                stroke="var(--c-good)"
                strokeDasharray="5 4"
              />
            )}
            <Clip>
              {result.curves.map((c, k) => (
                <g key={k} opacity={0.28}>
                  <Polyline
                    pts={smooth(c, 10).map(
                      (v, t) => [t + 1, v] as [number, number],
                    )}
                    color={
                      result.perSeed[k] >= HALLWAY_BRIEF.threshold
                        ? "var(--c-good)"
                        : "var(--text-faint)"
                    }
                    width={1}
                  />
                </g>
              ))}
              <Polyline
                pts={curve.map((v, t) => [t + 1, v] as [number, number])}
                color={result.pass ? "var(--c-good)" : "var(--c-bad)"}
                width={2.6}
              />
            </Clip>
          </Plot>
          <div style={{ display: "grid", gap: 10 }}>
            <div>
              <span className={`status ${result.pass ? "good" : "bad"}`}>
                {result.pass ? "Pass" : "Not yet"} · {fmtScore(result.score)}
              </span>
            </div>
            <div className="readout">
              <span className="k">per seed </span>
              {result.perSeed.map((s) => s.toFixed(1)).join(" ")}
              {"\n"}
              <span className="k">seeds that individually reach the goal </span>
              {
                result.perSeed.filter((s) => s >= HALLWAY_BRIEF.threshold)
                  .length
              }{" "}
              / 20
              {"\n"}
              <span className="k">
                faint lines: each seed (green if ≥ 3.0); bold: average
              </span>
            </div>
            <div className="live-note">
              {result.pass
                ? `It works: ${ESTIMATOR_LABELS[cfg.est].toLowerCase()} at α = ${cfg.alpha} averages ${fmtScore(result.score)} over the final 50 episodes. Reveal the exhaustive search below to see how every other setting fared.`
                : result.score < HALLWAY_BRIEF.threshold * 0.5
                  ? `Far off (${fmtScore(result.score)}). Look at the per-seed lines: noisy full-episode returns keep knocking early squares off course.`
                  : `Close (${fmtScore(result.score)}), but not there yet. Try neighbouring step sizes — or switch to an estimator with less future noise.`}
            </div>
          </div>
        </div>
      )}

      {save.solved && exhaustive && (
        <div style={{ marginTop: 14 }}>
          <button
            type="button"
            className="btn"
            onClick={() => setShowOpt((s) => !s)}
          >
            {showOpt ? "Hide" : "Show"} the exhaustive search
          </button>
          {showOpt && (
            <div style={{ marginTop: 10, display: "grid", gap: 8 }}>
              <div className="live-note">
                All {exhaustive.total} settings were tried:{" "}
                <strong>{exhaustive.passing.length}</strong> pass. The best is{" "}
                {ESTIMATOR_LABELS[exhaustive.best.cfg.est].toLowerCase()} at α ={" "}
                {exhaustive.best.cfg.alpha} ({fmtScore(exhaustive.best.score)}).
              </div>
              <div style={{ overflowX: "auto" }}>
                <table className="num-table">
                  <thead>
                    <tr>
                      <th />
                      {LAB_ALPHAS.map((a) => (
                        <th key={a}>{a}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {LAB_ESTIMATORS.map((e) => (
                      <tr key={e}>
                        <th style={{ textAlign: "left" }}>
                          {ESTIMATOR_LABELS[e]}
                        </th>
                        {LAB_ALPHAS.map((a) => {
                          const cell = exhaustive.all.find(
                            (x) => x.cfg.est === e && x.cfg.alpha === a,
                          )!;
                          return (
                            <td
                              key={a}
                              style={{
                                color: cell.pass
                                  ? "var(--c-good)"
                                  : "var(--text-faint)",
                                fontWeight: cell.pass ? 700 : 400,
                              }}
                            >
                              {cell.score.toFixed(1)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </Widget>
  );
}
