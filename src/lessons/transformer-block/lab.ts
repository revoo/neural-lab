// authored-by: Gemini Antigravity
/**
 * Lab: Debug the Transformer Block — domain logic & exhaustive searches for 3 briefs:
 *   1. Identify which single block wire was silently cut from stream/attention traces.
 *   2. Stabilise a 48-layer deep stack (min pieces: Residual skips + depth-scaled gain 0.15).
 *   3. Diagnose and seal an unmasked upper-triangle causal leak across 5 tokens.
 */
import { depthStudy } from './block';
import { TARGET_AT_LAST, traceSentence, VOCAB, type SentenceTrace } from './sentenceMicro';

// ------------------------------------------------------------------ Brief 1: Identify silent ablation

export type Brief1Diagnosis = 'attention' | 'residual' | 'positions' | 'causal-mask';

export const BRIEF1_BROKEN_TRACE: SentenceTrace = traceSentence({
  useAttention: true,
  useResidual: false,
  usePositions: true,
  useCausalMask: true,
});

export function evaluateBrief1(diagnosis: Brief1Diagnosis | null): {
  diagnosis: Brief1Diagnosis | null;
  pMat: number;
  topWord: string;
  passing: boolean;
  trace: SentenceTrace;
} {
  if (diagnosis === null) {
    const on = BRIEF1_BROKEN_TRACE.tokens[3];
    const topIdx = on.probs.indexOf(Math.max(...on.probs));
    return {
      diagnosis,
      pMat: on.probs[TARGET_AT_LAST],
      topWord: VOCAB[topIdx],
      passing: false,
      trace: BRIEF1_BROKEN_TRACE,
    };
  }
  // Applying the candidate patch to the broken block (residual was cut; restoring residual fixes it)
  const trace = traceSentence({
    useAttention: diagnosis === 'attention' ? false : true,
    useResidual: diagnosis === 'residual' ? true : false,
    usePositions: diagnosis === 'positions' ? false : true,
    useCausalMask: diagnosis === 'causal-mask' ? false : true,
  });
  const on = trace.tokens[3];
  const topIdx = on.probs.indexOf(Math.max(...on.probs));
  const pMat = on.probs[TARGET_AT_LAST];
  return {
    diagnosis,
    pMat,
    topWord: VOCAB[topIdx],
    passing: diagnosis === 'residual' && pMat >= 0.85,
    trace,
  };
}

export function solveBrief1() {
  const candidates: Brief1Diagnosis[] = ['attention', 'residual', 'positions', 'causal-mask'];
  return candidates.map((d) => evaluateBrief1(d));
}

// ------------------------------------------------------------------ Brief 2: Stabilise a 48-layer stack

export const BRIEF2_GAINS = [0.15, 0.5, 1.0, 2.0] as const;
export type Brief2Gain = (typeof BRIEF2_GAINS)[number];

export type Brief2Config = {
  residual: boolean;
  normed: boolean;
  gain: Brief2Gain;
};

export type Brief2Result = Brief2Config & {
  grad: number;
  size: number;
  pieces: number;
  passing: boolean;
  optimal: boolean;
};

const BRIEF2_TABLE = new Map<string, { grad: number; size: number }>();

function getDepth48(cfg: Brief2Config): { grad: number; size: number } {
  const key = `${cfg.residual ? 1 : 0}:${cfg.normed ? 1 : 0}:${cfg.gain}`;
  const cached = BRIEF2_TABLE.get(key);
  if (cached) return cached;
  const r = depthStudy(48, cfg.residual, cfg.normed, 32, 8, cfg.gain);
  const val = { grad: r.grad, size: r.size };
  BRIEF2_TABLE.set(key, val);
  return val;
}

export function brief2Pieces(cfg: Brief2Config): number {
  return (cfg.residual ? 1 : 0) + (cfg.normed ? 1 : 0) + (cfg.gain !== 1.0 ? 1 : 0);
}

export function evaluateBrief2(cfg: Brief2Config): Brief2Result {
  const { grad, size } = getDepth48(cfg);
  const pieces = brief2Pieces(cfg);
  const passing = grad >= 0.5 && grad <= 2.5 && size >= 0.5 && size <= 2.5;
  const optimal = passing && pieces === 2;
  return { ...cfg, grad, size, pieces, passing, optimal };
}

export function solveBrief2() {
  const all: Brief2Result[] = [];
  for (const residual of [false, true]) {
    for (const normed of [false, true]) {
      for (const gain of BRIEF2_GAINS) {
        all.push(evaluateBrief2({ residual, normed, gain }));
      }
    }
  }
  const passing = all.filter((r) => r.passing);
  const minPieces = Math.min(...passing.map((r) => r.pieces));
  const optimal = passing.filter((r) => r.pieces === minPieces);
  return { total: all.length, all, passing, minPieces, optimal };
}

// ------------------------------------------------------------------ Brief 3: Catch the causal-mask leak

export type MaskMode = 'none' | 'next-only' | 'full-causal';

export type Brief3Config = {
  mask: MaskMode;
  useAttention: boolean;
  usePositions: boolean;
};

/**
 * Evaluate a 5-token batch ["The", "cat", "sat", "on", "mat"] vs the 4-token causal
 * generation prefix ["The", "cat", "sat", "on"] at positions 0..3.
 */
export function evaluateBrief3(cfg: Brief3Config) {
  const batch5 = traceSentence({
    tokens: [0, 1, 2, 3, 4],
    useAttention: cfg.useAttention,
    useResidual: true,
    usePositions: cfg.usePositions,
    useCausalMask: cfg.mask === 'full-causal',
  });
  const prefixRuns = [0, 1, 2, 3].map((q) =>
    traceSentence({
      tokens: [0, 1, 2, 3, 4].slice(0, q + 1),
      useAttention: cfg.useAttention,
      useResidual: true,
      usePositions: cfg.usePositions,
      useCausalMask: cfg.mask === 'full-causal',
    }),
  );

  let maxUpperLeak = 0;
  let totalFutureLeak = 0;
  if (cfg.useAttention) {
    for (let h = 0; h < 2; h++) {
      for (let q = 0; q < 4; q++) {
        let rowFuture = 0;
        let rowNextBlocked = 0;
        for (let k = q + 1; k < 5; k++) {
          const w = batch5.attnWeights[h][q][k];
          if (cfg.mask === 'none') {
            rowFuture += w;
          } else if (cfg.mask === 'next-only') {
            if (k === q + 1) rowNextBlocked += w;
            else rowFuture += w;
          }
        }
        const renormalised = rowNextBlocked < 0.999 ? rowFuture / (1 - rowNextBlocked) : 0;
        if (renormalised > maxUpperLeak) maxUpperLeak = renormalised;
        totalFutureLeak += renormalised;
      }
    }
  }

  // Prefix drift: max difference in probability distributions between full 5-token batch and autoregressive prefixes [0..q]
  let prefixDrift = 0;
  for (let q = 0; q < 4; q++) {
    for (let v = 0; v < VOCAB.length; v++) {
      const diff = Math.abs(batch5.tokens[q].probs[v] - prefixRuns[q].tokens[q].probs[v]);
      if (diff > prefixDrift) prefixDrift = diff;
    }
  }

  const pMatOn = batch5.tokens[3].probs[TARGET_AT_LAST];
  const passing = maxUpperLeak < 1e-9 && prefixDrift < 1e-9 && pMatOn >= 0.85;
  return {
    ...cfg,
    maxUpperLeak,
    totalFutureLeak,
    prefixDrift,
    pMatOn,
    batch5,
    passing,
  };
}

export function solveBrief3() {
  const masks: MaskMode[] = ['none', 'next-only', 'full-causal'];
  const all = [];
  for (const mask of masks) {
    for (const useAttention of [false, true]) {
      for (const usePositions of [false, true]) {
        all.push(evaluateBrief3({ mask, useAttention, usePositions }));
      }
    }
  }
  return {
    total: all.length,
    all,
    passing: all.filter((r) => r.passing),
  };
}
