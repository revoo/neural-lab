// authored-by: Gemini Antigravity
// Off-policy importance sampling, PPO's clipped surrogate, batch reuse, and the noisy hallway lab.
// Everything is tabular and self-contained: every number quoted in the lesson is pinned in ppo.test.ts.
import { createRng, type Rng } from '../../lib/rng';

// ------------------------------------------------------------------ shared helpers

/** Scramble a small integer seed so neighbouring seeds don't give correlated first draws. */
export function mixSeed(seed: number): number {
  let x = (seed + 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

export const seededRng = (seed: number): Rng => createRng(mixSeed(seed));

export function softmax(z: readonly number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export function sampleIndex(p: readonly number[], rng: Rng): number {
  let u = rng.next();
  for (let i = 0; i < p.length; i++) {
    u -= p[i];
    if (u < 0) return i;
  }
  return p.length - 1;
}

export const meanOf = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
export const stdOf = (xs: readonly number[]) => {
  const m = meanOf(xs);
  return Math.sqrt(xs.reduce((s, v) => s + (v - m) * (v - m), 0) / Math.max(1, xs.length - 1));
};

// ------------------------------------------------------------------ 1. PPO's clipped surrogate & batch reuse

export const PPO_ACTIONS = ['Dull', 'Decent', 'Great'] as const;
export const PPO_MEANS = [1, 2, 3] as const;
export const PPO_NOISE = 2;
export const PPO_BATCH = 8;

/** The clipped objective for one sample: min(r·A, clip(r, 1−ε, 1+ε)·A). */
export function clippedObjective(ratio: number, adv: number, eps: number): number {
  const clipped = Math.min(Math.max(ratio, 1 - eps), 1 + eps);
  return Math.min(ratio * adv, clipped * adv);
}

/** Is the gradient of the clipped objective switched off for this sample? */
export function clipInactive(ratio: number, adv: number, eps: number): boolean {
  return (adv > 0 && ratio > 1 + eps) || (adv < 0 && ratio < 1 - eps);
}

export type Batch = { actions: number[]; rewards: number[]; advantages: number[] };

export function drawBatch(theta: readonly number[], rng: Rng, size = PPO_BATCH): Batch {
  const p = softmax(theta);
  const actions: number[] = [];
  const rewards: number[] = [];
  for (let n = 0; n < size; n++) {
    const a = sampleIndex(p, rng);
    actions.push(a);
    rewards.push(rng.normal(PPO_MEANS[a], PPO_NOISE));
  }
  const m = meanOf(rewards);
  return { actions, rewards, advantages: rewards.map((r) => r - m) };
}

/**
 * K full-batch gradient-ascent epochs on the surrogate mean(r·A) (clip = null) or PPO's clipped version.
 * Returns the logits after every epoch.
 */
export function reuseBatch(theta0: readonly number[], batch: Batch, epochs: number, lr: number, clip: number | null): number[][] {
  const pOld = softmax(theta0);
  const th = theta0.slice();
  const trace = [th.slice()];
  const k = th.length;
  for (let e = 0; e < epochs; e++) {
    const p = softmax(th);
    const g = new Array<number>(k).fill(0);
    for (let n = 0; n < batch.actions.length; n++) {
      const a = batch.actions[n];
      const A = batch.advantages[n];
      const r = p[a] / pOld[a];
      if (clip !== null && clipInactive(r, A, clip)) continue;
      for (let i = 0; i < k; i++) g[i] += (A * r * ((i === a ? 1 : 0) - p[i])) / batch.actions.length;
    }
    for (let i = 0; i < k; i++) th[i] += lr * g[i];
    trace.push(th.slice());
  }
  return trace;
}

export const expectedPPOReward = (theta: readonly number[]) => softmax(theta).reduce((s, p, i) => s + p * PPO_MEANS[i], 0);

/** A short training run: `iters` batches, each reused for `epochs` epochs. Returns the final expected reward. */
export function ppoTrain(epochs: number, lr: number, clip: number | null, iters: number, seed: number): number {
  const rng = seededRng(seed);
  let th = [0, 0, 0];
  for (let it = 0; it < iters; it++) {
    const batch = drawBatch(th, rng);
    const tr = reuseBatch(th, batch, epochs, lr, clip);
    th = tr[tr.length - 1];
  }
  return expectedPPOReward(th);
}

export const PPO_LRS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5] as const;
export const PPO_SEEDS = 100;
export const PPO_ITERS = 20;
export const PPO_FAIL = 2.5;

/** For each step size: mean final expected reward and how many of 100 seeds ended below 2.5 (stuck off the best action). */
export function ppoRobustness(epochs: number, clip: number | null) {
  return PPO_LRS.map((lr) => {
    const finals: number[] = [];
    for (let s = 1; s <= PPO_SEEDS; s++) finals.push(ppoTrain(epochs, lr, clip, PPO_ITERS, s));
    return { lr, mean: meanOf(finals), failures: finals.filter((f) => f < PPO_FAIL).length };
  });
}

// ------------------------------------------------------------------ 2. Lab: The long noisy hallway

export const HALL = { cells: 8, stepReward: -0.5, noise: 2, goal: 10, gamma: 0.95, cap: 40 } as const;

/** Return of walking straight to the goal (the best any policy can expect). */
export function hallwayOptimalReturn(): number {
  let ret = 0;
  let d = 1;
  for (let t = 0; t < HALL.cells; t++) {
    ret += d * (HALL.stepReward + (t === HALL.cells - 1 ? HALL.goal : 0));
    d *= HALL.gamma;
  }
  return ret;
}

export type Estimator = 'none' | 'average' | 'state' | 'td';
export const ESTIMATOR_LABELS: Record<Estimator, string> = {
  none: 'No baseline',
  average: 'One running average',
  state: 'Per-state V(s)',
  td: 'Actor-critic (TD)',
};

export const LAB_ESTIMATORS: Estimator[] = ['none', 'average', 'state', 'td'];
export const LAB_ALPHAS = [0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5] as const;
export const LAB_BETA = 0.1;
export const LAB_SEEDS = 20;

export type HallwayConfig = { est: Estimator; alpha: number };

export const HALLWAY_BRIEF = {
  title: 'Brief · The long noisy hallway',
  story:
    'Eight squares to the exit (+10). Every step costs 0.5 on average, but each step’s reward is jittered by noise of ±2. Discount γ = 0.95, at most 40 steps per episode.',
  metric: 'average return over the last 50 of 150 episodes',
  threshold: 3.0,
  budget: '150 episodes',
} as const;

const criticRate = (beta: number, n: number) => Math.max(beta, 1 / n);

export function runHallway(est: Estimator, alpha: number, beta: number, episodes: number, seed: number): { returns: number[]; pRight: number[] } {
  const { cells, stepReward, noise, goal, gamma, cap } = HALL;
  const rng = seededRng(seed);
  const theta = Array.from({ length: cells }, () => [0, 0]);
  const V = new Array<number>(cells).fill(0);
  const visits = new Array<number>(cells).fill(0);
  let avg = 0;
  let avgN = 0;
  const returns: number[] = [];
  for (let ep = 0; ep < episodes; ep++) {
    let s = 0;
    let ret = 0;
    let disc = 1;
    const S: number[] = [];
    const A: number[] = [];
    const R: number[] = [];
    const P: number[][] = [];
    for (let t = 0; t < cap; t++) {
      const p = softmax(theta[s]);
      const a = sampleIndex(p, rng);
      const ns = a === 1 ? s + 1 : Math.max(0, s - 1);
      const done = ns === cells;
      const r = stepReward + rng.normal(0, noise) + (done ? goal : 0);
      ret += disc * r;
      disc *= gamma;
      if (est === 'td') {
        const delta = r + (done ? 0 : gamma * V[ns]) - V[s];
        V[s] += criticRate(beta, ++visits[s]) * delta;
        for (let i = 0; i < 2; i++) theta[s][i] += alpha * delta * ((i === a ? 1 : 0) - p[i]);
      } else {
        S.push(s);
        A.push(a);
        R.push(r);
        P.push(p);
      }
      if (done) break;
      s = ns;
    }
    if (est !== 'td') {
      let G = 0;
      const Gs = new Array<number>(S.length);
      for (let t = S.length - 1; t >= 0; t--) {
        G = R[t] + gamma * G;
        Gs[t] = G;
      }
      for (let t = 0; t < S.length; t++) {
        const s0 = S[t];
        const b = est === 'none' ? 0 : est === 'average' ? avg : V[s0];
        const adv = Gs[t] - b;
        for (let i = 0; i < 2; i++) theta[s0][i] += alpha * adv * ((i === A[t] ? 1 : 0) - P[t][i]);
      }
      for (let t = 0; t < S.length; t++) {
        if (est === 'average') avg += criticRate(beta, ++avgN) * (Gs[t] - avg);
        if (est === 'state') V[S[t]] += criticRate(beta, ++visits[S[t]]) * (Gs[t] - V[S[t]]);
      }
    }
    returns.push(ret);
  }
  return { returns, pRight: theta.map((th) => softmax(th)[1]) };
}

export type HallwayLabResult = { score: number; perSeed: number[]; curve: number[]; curves: number[][]; pass: boolean };

const hallwayCache = new Map<string, HallwayLabResult>();

export function evaluateHallwayLab(cfg: HallwayConfig): HallwayLabResult {
  const key = `${cfg.est}|${cfg.alpha}`;
  const hit = hallwayCache.get(key);
  if (hit) return hit;
  const perSeed: number[] = [];
  const curves: number[][] = [];
  let curve: number[] = [];
  for (let sd = 1; sd <= LAB_SEEDS; sd++) {
    const run = runHallway(cfg.est, cfg.alpha, LAB_BETA, 150, sd);
    const s = meanOf(run.returns.slice(-50));
    const c = run.returns;
    perSeed.push(s);
    curves.push(c);
    if (curve.length === 0) curve = new Array<number>(c.length).fill(0);
    c.forEach((v, i) => (curve[i] += v / LAB_SEEDS));
  }
  const score = meanOf(perSeed);
  const res = { score, perSeed, curve, curves, pass: score >= HALLWAY_BRIEF.threshold };
  hallwayCache.set(key, res);
  return res;
}

export function solveHallwayLabExhaustive() {
  const all: { cfg: HallwayConfig; score: number; pass: boolean }[] = [];
  for (const est of LAB_ESTIMATORS)
    for (const alpha of LAB_ALPHAS) {
      const r = evaluateHallwayLab({ est, alpha });
      all.push({ cfg: { est, alpha }, score: r.score, pass: r.pass });
    }
  const passing = all.filter((x) => x.pass);
  const best = all.reduce((a, b) => (b.score > a.score ? b : a));
  return { total: all.length, passing, best, all };
}
