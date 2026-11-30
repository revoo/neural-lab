// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import { evaluateBrief1, evaluateBrief2, evaluateBrief3, LAB_HEAD_OPTIONS, solveAllBriefs } from './lab';

describe('multi-head-attention: Lab: Budget the Heads (exhaustive fixed d = 16 search)', () => {
  it('Brief 1: h = 1 fails at <= 0.40 balance floor; all h >= 2 pass with h = 2 optimal', () => {
    const { b1 } = solveAllBriefs();
    expect(b1.find((r) => r.h === 1)!.passing).toBe(false);
    expect(b1.find((r) => r.h === 1)!.bestMin).toBeCloseTo(0.396, 2);
    for (const h of [2, 4, 8, 16] as const) {
      expect(evaluateBrief1(h).passing).toBe(true);
    }
    expect(evaluateBrief1(2).optimal).toBe(true);
    expect(evaluateBrief1(4).optimal).toBe(false);
  });

  it('Brief 2: wide heads h = 1, 2, 4 (d_h >= 4) separate close neighbours at 89.5%, while h = 8, 16 starve', () => {
    for (const h of [1, 2, 4] as const) {
      const r = evaluateBrief2(h);
      expect(r.passing).toBe(true);
      expect(r.neighbourShare).toBeCloseTo(0.895, 3);
    }
    expect(evaluateBrief2(1).optimal).toBe(true);
    const r8 = evaluateBrief2(8);
    expect(r8.passing).toBe(false);
    expect(r8.neighbourShare).toBeCloseTo(0.332, 3);
    const r16 = evaluateBrief2(16);
    expect(r16.passing).toBe(false);
    expect(r16.neighbourShare).toBeCloseTo(0.250, 3);
  });

  it('Brief 3: across all 5 divisors of d = 16, ONLY h = 4 (d_h = 4) clears all 3 questions and close neighbours', () => {
    const { b3 } = solveAllBriefs();
    const passing = b3.filter((r) => r.passing);
    expect(passing.length).toBe(1);
    expect(passing[0].h).toBe(4);
    expect(evaluateBrief3(4).optimal).toBe(true);
    for (const h of LAB_HEAD_OPTIONS) {
      expect(evaluateBrief3(h).params).toBe(1088);
    }
  });
});
