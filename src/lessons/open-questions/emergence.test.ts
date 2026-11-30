// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import { exactMatchAt, tokenAccuracyAt } from './emergence';

describe('open-questions: emergence cliff metric math', () => {
  it('smooth per-token accuracy produces a sharp exact-match drop as L grows', () => {
    const pMid = tokenAccuracyAt(0.45);
    expect(pMid).toBeCloseTo(0.6457, 3);
    expect(exactMatchAt(0.45, 1)).toBeCloseTo(pMid, 12);
    expect(exactMatchAt(0.45, 6)).toBeCloseTo(pMid ** 6, 12);
    expect(exactMatchAt(0.45, 6)).toBeLessThan(0.08);
    expect(exactMatchAt(0.45, 10)).toBeLessThan(0.015);
    expect(exactMatchAt(0.9, 6)).toBeGreaterThan(0.8);
  });
});
