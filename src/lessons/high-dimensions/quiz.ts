// authored-by: Claude Opus 5.5
import type { Question } from '../../components/quizTypes';

export const questions: Question[] = [
  {
    id: 'hd.shell-numeric',
    kind: 'numeric',
    concepts: ['curse-of-dimensionality'],
    tolerance: 0.005,
    make: (r) => {
      const d = [10, 50, 200][r.int(3)];
      const eps = [0.01, 0.05][r.int(2)];
      const f = 1 - (1 - eps) ** d;
      return {
        prompt: `In ${d} dimensions, what fraction of a ball’s volume lies within ${eps * 100}% of its surface? (Answer as a decimal, e.g. 0.25.)`,
        answer: Number(f.toFixed(3)),
        explain: `The inner ball has radius (1 − ${eps}) times the full one, so volume (1 − ${eps})^${d} = ${((1 - eps) ** d).toFixed(3)} of it. The peel holds the rest: ${f.toFixed(3)}.`,
      };
    },
  },
  {
    id: 'hd.why-perpendicular',
    kind: 'choice',
    concepts: ['curse-of-dimensionality', 'cosine-similarity'],
    prompt: 'Why are two random 768-dimensional vectors almost always nearly perpendicular?',
    options: [
      {
        text: 'Their dot product is a sum of 768 independent ± terms that mostly cancel, growing only like √768, while their lengths grow like √768 each; so the cosine shrinks like 1/√768 ≈ 0.036.',
        correct: true,
        why: 'It’s the statistics lesson’s √n law: a sum of independent pieces has spread √n, while each length is about √d. The ratio goes to zero.',
      },
      {
        text: 'Because high-dimensional vectors are always normalised to length 1.',
        why: 'Normalising changes lengths, not angles. Unnormalised random vectors are just as perpendicular.',
      },
      {
        text: 'Because most of their entries are zero.',
        why: 'Every entry here is a non-zero random number — random high-dimensional vectors aren’t sparse, yet they are still nearly perpendicular.',
      },
    ],
  },
  {
    id: 'hd.cosine-signal',
    kind: 'choice',
    concepts: ['cosine-similarity'],
    prompt: 'Two sentence embeddings (768 dimensions) have cosine similarity 0.3. A colleague says “0.3 is low, they’re basically unrelated.” What’s the better reading?',
    options: [
      {
        text: '0.3 is about 8 standard deviations above what random directions give (spread 0.036), so it’s a strong sign the two are related. What counts as “high” depends on the dimension.',
        correct: true,
        why: 'In 768 dimensions a random pair reaches |cos| ≥ 0.3 with probability around 2 × 10⁻¹⁷.',
      },
      {
        text: 'The colleague is right: anything below 0.5 means unrelated.',
        why: 'That intuition comes from 2D and 3D, where random directions often have cosines of 0.5 or more. In 768 dimensions they almost never do.',
      },
      {
        text: 'Cosine similarity is meaningless in high dimensions.',
        why: 'Cosine similarity still measures alignment accurately in high dimensions; what breaks down is the distance gap for *uniformly random* data, not cosine similarity itself.',
      },
    ],
  },
  {
    id: 'hd.knn',
    kind: 'choice',
    concepts: ['curse-of-dimensionality'],
    prompt: 'For 1,000 uniformly random points in a 1,000-dimensional cube, the farthest point from a query is only about 12% farther than the nearest. Why does nearest-neighbour search on real embeddings still work?',
    options: [
      {
        text: 'Real data isn’t uniformly random: it clusters and lies near much lower-dimensional structure, so genuinely similar items are much closer than the crowd.',
        correct: true,
        why: 'Distance concentration is a statement about structureless data. Learned embeddings are trained precisely to put related things close together.',
      },
      {
        text: 'Because vector databases use cosine similarity instead of distance, which doesn’t concentrate.',
        why: 'For uniformly random directions, cosine similarity concentrates just as tightly (around 0), so switching from Euclidean distance to cosine does not remove the concentration effect.',
      },
      {
        text: 'It doesn’t; nearest-neighbour search on embeddings is essentially random.',
        why: 'Nearest-neighbour retrieval on real embeddings works reliably in practice — the 12% gap only applies to uniformly random points.',
      },
    ],
  },
  {
    id: 'hd.superposition',
    kind: 'choice',
    concepts: ['superposition'],
    prompt: 'In 6 dimensions you can have at most 6 exactly perpendicular directions — yet the lab packed 16 vectors with every |cos| ≤ 1/3. What does this suggest about how a network can store features?',
    options: [
      {
        text: 'If small overlaps are tolerable, a d-dimensional space can hold far more than d nearly independent feature directions. The gap grows enormously with d.',
        correct: true,
        why: 'This is the idea behind “superposition” in interpretability research: models appear to represent more features than they have neurons, accepting a little interference.',
      },
      {
        text: 'Nothing: 16 vectors in 6 dimensions must be linearly dependent, so they carry no more information than 6.',
        why: 'Linear dependence only stops all 16 directions from being active and decoded independently at the exact same time; it doesn’t mean those extra directions carry no extra information.',
      },
      {
        text: 'That ±1 vectors are special; real vectors can’t do this.',
        why: 'Real-valued vectors can do even better. ±1 vectors are just a version where the search can be exhaustive.',
      },
    ],
  },
  {
    id: 'hd.attention-scale',
    kind: 'choice',
    concepts: ['curse-of-dimensionality', 'softmax'],
    prompt: 'When feeding dot products q·k of d-dimensional random vectors into a softmax, models divide the dot product by √d. Which fact from this lesson explains why?',
    options: [
      {
        text: 'A dot product of two vectors with independent unit-variance entries is a sum of d products, so its spread grows like √d; dividing by √d keeps the scores at a similar scale whatever the dimension d.',
        correct: true,
        why: 'Without dividing by √d, wider vectors produce larger dot products and push the softmax into near one-hot saturation — the exact reason transformer attention scales by 1/√d.',
      },
      {
        text: 'Because most of the volume lies near the surface.',
        why: 'That’s a real fact about high-dimensional balls, but volume near the surface doesn’t explain how dot products of random vectors scale with d.',
      },
      {
        text: 'To make the vectors unit length.',
        why: 'Making the vectors unit length would mean dividing each vector by its own norm, not dividing their dot product by a fixed √d.',
      },
    ],
  },
];
