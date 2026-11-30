// authored-by: Gemini Antigravity
/**
 * Smooth per-token accuracy p(scale) vs all-or-nothing L-token exact-match score p(scale)^L,
 * demonstrating Schaeffer et al. (2023)'s metric-induced emergence cliff without any model phase transition.
 */

export function tokenAccuracyAt(scale: number): number {
  const z = 6 * (scale - 0.35);
  return 1 / (1 + Math.exp(-z));
}

export function exactMatchAt(scale: number, L: number): number {
  return tokenAccuracyAt(scale) ** L;
}

export function emergenceCurve(L: number, steps = 40): { scale: number; tokenProb: number; exactMatch: number }[] {
  return Array.from({ length: steps + 1 }, (_, i) => {
    const scale = i / steps;
    const tokenProb = tokenAccuracyAt(scale);
    return { scale, tokenProb, exactMatch: tokenProb ** L };
  });
}
