// authored-by: Gemini Antigravity
import type { Question } from '../../components/quizTypes';

export const questions: Question[] = [
  {
    id: 'ppo.clip-what',
    kind: 'choice',
    concepts: ['ppo'],
    prompt: 'What does PPO’s clip actually do?',
    options: [
      {
        text: 'When a sample’s probability ratio has already moved more than ε in the direction its advantage wants, that sample’s gradient is switched off, so reusing a batch can’t push the policy far from the one that collected it.',
        correct: true,
        why: 'Inside [1 − ε, 1 + ε] PPO is the ordinary policy gradient. Outside it, in the direction of improvement, the objective goes flat.',
      },
      {
        text: 'It clips the gradient’s length, like gradient clipping in supervised learning.',
        why: 'PPO clips the probability ratio inside the objective, per sample, and only on one side. Gradient-norm clipping is a different (and complementary) trick.',
      },
      {
        text: 'It clips the rewards to the range [−1, 1].',
        why: 'Reward clipping was used in DQN on Atari; PPO’s clip is on π_new(a)/π_old(a), not on rewards.',
      },
    ],
  },
  {
    id: 'ppo.lopsided',
    kind: 'choice',
    concepts: ['ppo', 'advantage'],
    prompt: 'Suppose an action had positive advantage (A > 0), but updates from other samples accidentally pushed its probability ratio down to r = 0.5 (below 1 − ε = 0.8). What does PPO’s min(r·A, clip(r, 1−ε, 1+ε)·A) do?',
    options: [
      {
        text: 'It switches off the gradient because r is outside [0.8, 1.2].',
        why: 'Look at the min: with A > 0 and r = 0.5, r·A = 0.5A is smaller than 0.8A, so min picks the unclipped r·A. The gradient stays on to undo the mistake.',
      },
      {
        text: 'It keeps the full unclipped gradient active so the update can pull the good action back up.',
        correct: true,
        why: 'The fence is deliberately one-sided: it only caps further movement in the direction the advantage is already pushing, never blocking a correction.',
      },
      {
        text: 'It reverses the sign of the advantage to keep r near 0.5.',
        why: 'The sign of A never flips. PPO takes the more pessimistic of the unclipped and clipped values, which here is r·A itself.',
      },
    ],
  },
  {
    id: 'ppo.ratio-numeric',
    kind: 'numeric',
    concepts: ['ppo'],
    tolerance: 0.01,
    make: (r) => {
      const ratio = [1.5, 1.6, 0.5][r.int(3)];
      const adv = [2, -2][r.int(2)];
      const eps = 0.2;
      const clipped = Math.min(Math.max(ratio, 1 - eps), 1 + eps);
      const val = Math.min(ratio * adv, clipped * adv);
      return {
        prompt: `An action has probability ratio r = ${ratio}, advantage A = ${adv}, and PPO clip range ε = ${eps}. What is the value of the clipped objective L^CLIP = min(r·A, clip(r, 1−ε, 1+ε)·A)?`,
        answer: Number(val.toFixed(2)),
        explain: `clip(${ratio}, 0.8, 1.2) = ${clipped.toFixed(1)}. Unclipped r·A = ${(ratio * adv).toFixed(2)}; clipped·A = ${(clipped * adv).toFixed(2)}. Taking the smaller of the two gives ${val.toFixed(2)}.`,
      };
    },
  },
  {
    id: 'ppo.first-epoch',
    kind: 'choice',
    concepts: ['ppo', 'policy-gradient'],
    prompt: 'On the very first gradient step (epoch 1) using a freshly collected batch, how does PPO’s update compare with an unclipped policy gradient?',
    options: [
      {
        text: 'They are mathematically identical, because π_new = π_old at the start, so r = 1 everywhere and no sample is clipped.',
        correct: true,
        why: 'The ratio r = π_new(a|s) / π_old(a|s) starts at exactly 1.0, safely inside [1 − ε, 1 + ε]. The clip only engages on subsequent epochs reusing the same batch.',
      },
      {
        text: 'PPO takes a step smaller by a factor of ε = 0.2 on epoch 1.',
        why: 'ε sets the fence width around r = 1, not a step-size multiplier. Inside [1 − ε, 1 + ε], the slope is unchanged.',
      },
      {
        text: 'PPO skips epoch 1 and waits for a second batch before updating.',
        why: 'PPO updates immediately on epoch 1 and then reuses the same batch for several more epochs while watching the ratio.',
      },
    ],
  },
];
