// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import { traceSentence } from './sentenceMicro';
import { BRIEF1_BROKEN_TRACE, evaluateBrief1, evaluateBrief2, evaluateBrief3, solveBrief1, solveBrief2, solveBrief3 } from './lab';

describe('transformer-block: "The dog sat on" & Lab: Debug the Transformer Block', () => {
  it('unlocks "dog" and n5: at "sat" (pos 2), Head 1 puts 58% on "dog" and fires n5 = 1.37', () => {
    const dog = traceSentence({ tokens: [0, 5, 2, 3] });
    expect(dog.attnWeights[0][2][1]).toBeCloseTo(0.58, 2);
    expect(dog.tokens[2].mlpHidden[5]).toBeCloseTo(1.37, 2);
    expect(dog.tokens[3].probs[4]).toBeCloseTo(0.908, 2);
  });

  it('Brief 1: identifies severed Residual skips uniquely across all 4 patch candidates', () => {
    expect(BRIEF1_BROKEN_TRACE.tokens[3].probs[4]).toBeCloseTo(0.053, 2);
    const results = solveBrief1();
    const passing = results.filter((r) => r.passing);
    expect(passing.length).toBe(1);
    expect(passing[0].diagnosis).toBe('residual');
    expect(evaluateBrief1('residual').pMat).toBeCloseTo(0.900, 2);
    expect(evaluateBrief1('attention').passing).toBe(false);
    expect(evaluateBrief1('positions').passing).toBe(false);
    expect(evaluateBrief1('causal-mask').passing).toBe(false);
  });

  it('Brief 2: exhaustive 16-config depth-48 search finds 2 passing configs and 1 minimal 2-piece optimum', () => {
    const res = solveBrief2();
    expect(res.total).toBe(16);
    expect(res.passing.length).toBe(2);
    expect(res.minPieces).toBe(2);
    expect(res.optimal.length).toBe(1);
    expect(res.optimal[0]).toMatchObject({ residual: true, normed: false, gain: 0.15 });
    expect(res.optimal[0].grad).toBeCloseTo(1.578, 3);
    expect(res.optimal[0].size).toBeCloseTo(1.606, 3);

    const full = evaluateBrief2({ residual: true, normed: true, gain: 0.15 });
    expect(full.passing).toBe(true);
    expect(full.pieces).toBe(3);
    expect(full.grad).toBeCloseTo(1.414, 3);
    expect(full.size).toBeCloseTo(1.379, 3);
  });

  it('Brief 3: exhaustive 12-config causal-mask check isolates Full causal + Attention + Positions as unique pass', () => {
    const leak = evaluateBrief3({ mask: 'none', useAttention: true, usePositions: true });
    expect(leak.maxUpperLeak).toBeCloseTo(1.0, 2);
    expect(leak.prefixDrift).toBeGreaterThan(0.5);
    expect(leak.passing).toBe(false);

    const partial = evaluateBrief3({ mask: 'next-only', useAttention: true, usePositions: true });
    expect(partial.maxUpperLeak).toBeGreaterThan(0.5);
    expect(partial.prefixDrift).toBeGreaterThan(0.1);
    expect(partial.passing).toBe(false);

    const res = solveBrief3();
    expect(res.total).toBe(12);
    expect(res.passing.length).toBe(1);
    expect(res.passing[0]).toMatchObject({ mask: 'full-causal', useAttention: true, usePositions: true });
    expect(res.passing[0].maxUpperLeak).toBe(0);
    expect(res.passing[0].prefixDrift).toBe(0);
    expect(res.passing[0].pMatOn).toBeCloseTo(0.900, 2);
  });
});
