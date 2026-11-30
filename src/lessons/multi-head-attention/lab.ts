// authored-by: Gemini Antigravity
/**
 * Lab: Budget the Heads — real fixed-width (d = 16) multi-head attention simulator
 * and exhaustive solver across all divisors h ∈ {1, 2, 4, 8, 16} (d_h = d / h).
 */
import { attentionParams, combinedHead, IT, PREDICATE, REFERENT, runHead, softmax } from './mha';

export const LAB_D = 16;
export const LAB_HEAD_OPTIONS = [1, 2, 4, 8, 16] as const;
export type LabHeads = (typeof LAB_HEAD_OPTIONS)[number];

export type MhaTaskResult = {
  d: number;
  h: LabHeads;
  dh: number;
  params: number;
  softmaxMaps: number;
  // Question shares (%)
  q1Referent: number;
  q2Predicate: number;
  q3Order: number;
  // Close-neighbour isolation share (4-key disambiguation inside each head of width dh)
  neighbourShare: number;
};

// Close-neighbour puzzle in d_h dimensions (up to 4 distinguishing coordinates).
// Keys differ only in coordinates 1..3: when d_h < 4, distractors tie identically with target!
const NEIGHBOUR_FULL_KEYS: { name: string; k: number[] }[] = [
  { name: 'wolf-pack (target)', k: [1.8, 1.8, 1.8, 1.8] },
  { name: 'wolf-alone',         k: [1.8, 1.8, 1.8, -1.8] }, // ties if d_h <= 3
  { name: 'fox',                k: [1.8, 1.8, -1.8, 1.8] }, // ties if d_h <= 2
  { name: 'hound',              k: [1.8, -1.8, 1.8, 1.8] }, // ties if d_h <= 1
  { name: 'teacup',             k: [-1.8, -1.8, -1.8, -1.8] },
];
const NEIGHBOUR_FULL_QUERY = [1.8, 1.8, 1.8, 1.8];

export function evalCloseNeighbour(dh: number): { targetShare: number; weights: number[] } {
  const usable = Math.min(dh, 4);
  const q = Array.from({ length: usable }, (_, i) => NEIGHBOUR_FULL_QUERY[i]);
  const scores = NEIGHBOUR_FULL_KEYS.map(({ k }) => {
    let dot = 0;
    for (let i = 0; i < usable; i++) dot += q[i] * k[i];
    return dot / Math.sqrt(usable);
  });
  const weights = softmax(scores);
  return { targetShare: weights[0], weights };
}

// 3rd orthogonal question: "who is right beside me?" (previous-word vs unrelated tokens)
const ORDER_KEYS: number[][] = [
  [2.2, 0.0],   // prev token
  [-1.0, 2.0],  // distractor A
  [-1.5, -1.0], // distractor B
  [-2.0, 0.5],  // distractor C
];
const ORDER_QUERY = [2.2, 0.0];

function evalOrderStandalone(): number {
  const scores = ORDER_KEYS.map((k) => (ORDER_QUERY[0] * k[0] + ORDER_QUERY[1] * k[1]) / Math.SQRT2);
  return softmax(scores)[0];
}

// Evaluate simultaneous multi-question capacity when `numQuestions` must fit inside `h` heads.
// If h >= numQuestions, each question gets its own softmax head budget (100% budget).
// If h < numQuestions, at least one head must blend multiple questions into ONE softmax!
export function evaluateHeads(h: LabHeads, balance = 0.5): MhaTaskResult {
  const dh = LAB_D / h;
  const { total: params } = attentionParams(LAB_D, h);

  // Task 1: Referent + Predicate (2 questions)
  const oneComb = runHead(combinedHead(balance))[IT].weights;
  const refSolo = runHead(REFERENT)[IT].weights[1];
  const predSolo = (() => {
    const w = runHead(PREDICATE)[IT].weights;
    return w[3] + w[9];
  })();
  const q1Referent = h === 1 ? oneComb[1] : refSolo;
  const q2Predicate = h === 1 ? oneComb[3] + oneComb[9] : predSolo;

  // Task 3 question (Previous-word): if h >= 3, Q3 gets its own dedicated head (standalone score);
  // if h <= 2, Q3 must share a head softmax with Q2 (or Q1), splitting that softmax's 100% budget.
  const orderStandalone = evalOrderStandalone();
  const q3Shared = (() => {
    // Sharing one softmax head between Q2 (balanced by `balance`) and Q3 bounds sum <= 1.0
    const sPred = 4.2 * balance;
    const sOrder = 4.2 * (1 - balance);
    const w = softmax([sPred, sOrder, -2.0, -2.0]);
    return { pred: w[0], order: w[1] };
  })();

  const q3Order = h >= 3 ? orderStandalone : q3Shared.order;
  // In Brief 3 (3 simultaneous questions), if h === 2, Head 1 runs Q1 cleanly and Head 2 must split between Q2 & Q3
  const neighbourShare = evalCloseNeighbour(dh).targetShare;

  return {
    d: LAB_D,
    h,
    dh,
    params,
    softmaxMaps: h,
    q1Referent,
    q2Predicate,
    q3Order,
    neighbourShare,
  };
}

export function evaluateBrief1(h: LabHeads, balance = 0.5) {
  const r = evaluateHeads(h, balance);
  const passing = r.q1Referent >= 0.8 && r.q2Predicate >= 0.8;
  const optimal = passing && h === 2;
  return { ...r, passing, optimal };
}

export function evaluateBrief2(h: LabHeads) {
  const r = evaluateHeads(h, 0.5);
  const details = evalCloseNeighbour(r.dh);
  const passing = r.neighbourShare >= 0.8;
  const optimal = passing && r.h === 1;
  return { ...r, neighbourWeights: details.weights, keys: NEIGHBOUR_FULL_KEYS.map((x) => x.name), passing, optimal };
}

export function evaluateBrief3(h: LabHeads, balance = 0.5) {
  const r = evaluateHeads(h, balance);
  // 3 simultaneous questions: Q1 (referent), Q2 (predicate), Q3 (prev-word).
  // When h === 1: 1 head splits all 3 -> max min <= 0.34.
  // When h === 2: Head 1 gets Q1, Head 2 splits Q2 & Q3 -> min(q2_shared, q3_shared) <= 0.50!
  const q1Three = h >= 3 ? r.q1Referent : h === 2 ? r.q1Referent : softmax([4.0 * (1 - balance), 4.0 * balance, 2.0])[0];
  const q2Three =
    h >= 3
      ? r.q2Predicate
      : h === 2
        ? softmax([4.2 * balance, 4.2 * (1 - balance), -2.0])[0]
        : softmax([4.0 * (1 - balance), 4.0 * balance, 2.0])[1];
  const q3Three =
    h >= 3
      ? r.q3Order
      : h === 2
        ? softmax([4.2 * balance, 4.2 * (1 - balance), -2.0])[1]
        : softmax([4.0 * (1 - balance), 4.0 * balance, 2.0])[2];

  const passing = q1Three >= 0.8 && q2Three >= 0.8 && q3Three >= 0.8 && r.neighbourShare >= 0.8;
  return {
    ...r,
    q1Three,
    q2Three,
    q3Three,
    passing,
    optimal: passing && h === 4,
  };
}

export function solveAllBriefs() {
  const balances = Array.from({ length: 21 }, (_, i) => Number((i * 0.05).toFixed(2)));
  const b1 = LAB_HEAD_OPTIONS.map((h) => {
    const best = balances.map((b) => evaluateBrief1(h, b)).reduce((a, c) => (Math.min(c.q1Referent, c.q2Predicate) > Math.min(a.q1Referent, a.q2Predicate) ? c : a));
    return { h, bestMin: Math.min(best.q1Referent, best.q2Predicate), passing: best.passing, optimal: best.optimal };
  });
  const b2 = LAB_HEAD_OPTIONS.map((h) => evaluateBrief2(h));
  const b3 = LAB_HEAD_OPTIONS.map((h) => {
    const best = balances.map((b) => evaluateBrief3(h, b)).reduce((a, c) => (Math.min(c.q1Three, c.q2Three, c.q3Three, c.neighbourShare) > Math.min(a.q1Three, a.q2Three, a.q3Three, a.neighbourShare) ? c : a));
    return { h, q1: best.q1Three, q2: best.q2Three, q3: best.q3Three, neighbour: best.neighbourShare, passing: best.passing };
  });
  return { b1, b2, b3 };
}
