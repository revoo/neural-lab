// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import {
  clippedObjective,
  clipInactive,
  drawBatch,
  evaluateHallwayLab,
  expectedPPOReward,
  hallwayOptimalReturn,
  ppoRobustness,
  reuseBatch,
  seededRng,
  softmax,
  solveHallwayLabExhaustive,
} from './ppo';

describe('PPO clipped objective and batch reuse', () => {
  it('flattens outside [1 − ε, 1 + ε] only in the direction the advantage pushes', () => {
    expect(clippedObjective(1.5, 2, 0.2)).toBeCloseTo(2.4, 10);
    expect(clippedObjective(0.5, 2, 0.2)).toBeCloseTo(1.0, 10); // no floor when a good action becomes rarer
    expect(clippedObjective(0.5, -2, 0.2)).toBeCloseTo(-1.6, 10);
    expect(clippedObjective(1.5, -2, 0.2)).toBeCloseTo(-3.0, 10); // no ceiling on penalty when bad action gets more likely
    expect(clipInactive(1.5, 2, 0.2)).toBe(true);
    expect(clipInactive(0.5, 2, 0.2)).toBe(false);
    expect(clipInactive(0.5, -2, 0.2)).toBe(true);
    expect(clipInactive(1.5, -2, 0.2)).toBe(false);
  });

  it('matches plain policy gradient identically on epoch 1 (r = 1 everywhere)', () => {
    const b = drawBatch([0, 0, 0], seededRng(3));
    const v = reuseBatch([0, 0, 0], b, 1, 1, null);
    const c = reuseBatch([0, 0, 0], b, 1, 1, 0.2);
    expect(v[1]).toEqual(c[1]);
  });

  it('pins batch-2 reuse: plain squeezes 96% onto Decent, PPO stops at 52%', () => {
    const b = drawBatch([0, 0, 0], seededRng(2));
    const v = reuseBatch([0, 0, 0], b, 10, 1, null);
    const c = reuseBatch([0, 0, 0], b, 10, 1, 0.2);
    expect(softmax(v[10])[1]).toBeCloseTo(0.96, 2);
    expect(softmax(v[10])[2]).toBeCloseTo(0.02, 2);
    expect(softmax(c[10])[1]).toBeCloseTo(0.52, 2);
    expect(expectedPPOReward(v[10])).toBeCloseTo(2.004, 3);
    expect(expectedPPOReward(c[10])).toBeCloseTo(2.059, 3);
  });

  it('pins the 100-seed robustness sweep at 10 epochs per batch', () => {
    const plain = ppoRobustness(10, null);
    const clip = ppoRobustness(10, 0.2);
    const byLr = (rows: typeof plain, lr: number) => rows.find((r) => r.lr === lr)!;
    expect(byLr(plain, 0.2).mean).toBeCloseTo(2.907, 2);
    expect(byLr(plain, 0.2).failures).toBe(5);
    expect(byLr(clip, 1).mean).toBeCloseTo(2.925, 2);
    expect(byLr(clip, 1).failures).toBe(3);
    expect(byLr(plain, 1).failures).toBe(31);
    expect(plain.filter((r) => r.failures <= 5).map((r) => r.lr)).toEqual([0.05, 0.1, 0.2]);
    expect(clip.filter((r) => r.failures <= 5).map((r) => r.lr)).toEqual([0.05, 0.1, 0.2, 0.5, 1, 2]);
  });
});

describe('Lab: Tame the long noisy hallway (exhaustive 4 × 8 = 32 settings, 20 seeds)', () => {
  it('pins passing settings, optimum, and Monte-Carlo ceiling', () => {
    expect(hallwayOptimalReturn()).toBeCloseTo(3.618, 3);
    const hall = solveHallwayLabExhaustive();
    expect(hall.total).toBe(32);
    expect(hall.passing.length).toBe(3);
    expect(hall.passing.every((p) => p.cfg.est === 'td')).toBe(true);
    expect(hall.best.cfg).toEqual({ est: 'td', alpha: 0.1 });
    expect(hall.best.score).toBeCloseTo(3.388, 2);
    const mcBest = Math.max(...hall.all.filter((x) => x.cfg.est !== 'td').map((x) => x.score));
    expect(mcBest).toBeGreaterThan(2.5);
    expect(mcBest).toBeLessThan(2.95);
    expect(evaluateHallwayLab({ est: 'td', alpha: 0.1 }).pass).toBe(true);
  });
});
