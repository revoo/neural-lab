// authored-by: Gemini Antigravity
import type { Question } from '../../components/quizTypes';

export const questions: Question[] = [
  {
    id: 'open-questions.double-descent',
    kind: 'choice',
    concepts: ['overfitting'],
    prompt: 'In our minimum-norm random-features experiment with 24 noisy training points, where does test error peak — and why does it fall again past that point?',
    options: [
      {
        text: 'Right at p = 24, where only one exact fit exists and huge weights fight the noise; beyond 24, infinitely many exact fits exist and the smallest-norm preference picks calmer curves.',
        correct: true,
        why: 'Exactly. At p = n = 24 the model has no slack at all, so fitting noisy labels forces huge cancelling weights. Past p = 24, the extra freedom lets the minimum-norm rule pick a smoother interpolator.',
      },
      {
        text: 'At p = 160, because more parameters always mean worse generalisation.',
        why: 'In this experiment, test error at p = 160 isn’t the peak at all — it has already fallen back down to 0.070, contradicting the claim that more parameters always hurt.',
      },
      {
        text: 'At p = 24 even when label noise is zero, because exact interpolation always fails.',
        why: 'Toggle label noise to σ = 0 in the widget: with clean labels, the error spike vanishes completely, so exact interpolation on its own isn’t what causes the blow-up.',
      },
      {
        text: 'At p = 16, where training error first drops below 0.05.',
        why: 'At p = 16, test error is actually near its classical low (median MSE 0.056), not at a peak.',
      },
    ],
  },
  {
    id: 'open-questions.grokking',
    kind: 'choice',
    concepts: ['overfitting', 'regularization'],
    prompt: 'What is the surprise reported in Power et al.’s 2022 paper on “grokking”?',
    options: [
      {
        text: 'On small algorithmic datasets, a network can jump from random-chance to perfect generalisation well after it has already overfit the training set.',
        correct: true,
        why: 'Right. Classical early stopping assumes that once a model has memorised the training set with terrible validation accuracy, further training can only hurt — grokking shows a delayed transition to generalisation.',
      },
      {
        text: 'Smaller training sets make networks generalise in fewer optimisation steps.',
        why: 'Power et al. observed the opposite: smaller datasets required increasing amounts of optimisation before generalisation appeared.',
      },
      {
        text: 'Networks never memorise algorithmic datasets; they always learn the rule on epoch 1.',
        why: 'In Power et al.’s experiments, the networks do memorise the training set first — they don’t immediately learn the rule on epoch 1.',
      },
      {
        text: 'Grokking happens only in trillion-parameter language models, never in small networks.',
        why: 'Power et al. demonstrated the phenomenon in tiny networks (small transformers) — you don’t need a trillion-parameter model to see it.',
      },
    ],
  },
  {
    id: 'open-questions.emergence',
    kind: 'choice',
    concepts: ['scaling-law'],
    prompt: 'In the debate over “emergent abilities” of large language models, what alternative explanation did Schaeffer, Miranda and Koyejo (2023) propose?',
    options: [
      {
        text: 'Sharp jumps can be produced by nonlinear or discontinuous metrics (like exact-match accuracy), whereas smooth, continuous metrics on the same model outputs change gradually with scale.',
        correct: true,
        why: 'Exactly. Their analysis showed that changing how the same fixed model outputs are scored can turn a cliff into a smooth curve — and even create apparent emergence on vision tasks by choosing a discontinuous metric.',
      },
      {
        text: 'Larger models never outperform smaller models on reasoning benchmarks.',
        why: 'Larger models clearly do outperform smaller ones on these benchmarks — nobody in the debate disputes that capability grows with scale.',
      },
      {
        text: 'Emergent abilities are caused solely by data contamination in the training set.',
        why: 'Data contamination is a real evaluation hazard, but it isn’t the alternative explanation Schaeffer et al. proposed for apparent emergent jumps.',
      },
      {
        text: 'Scaling laws prove mathematically that every benchmark must have a sudden jump at 100 billion parameters.',
        why: 'Scaling laws describe smooth power-law drops in loss — the exact opposite of a sudden discontinuity, which is why emergent jumps looked puzzling in the first place.',
      },
    ],
  },
];
