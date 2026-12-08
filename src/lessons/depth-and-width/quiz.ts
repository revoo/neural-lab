import type { Question } from '../../components/quizTypes';

export const questions: Question[] = [
  {
    id: 'depth.params',
    kind: 'numeric',
    concepts: ['parameter'],
    tolerance: 0,
    make: (r) => {
      const sizes = [
        [10, 20, 5],
        [784, 32, 10],
        [4, 16, 16, 3],
        [100, 50, 50, 1],
      ][r.int(4)];
      const parts = sizes.slice(1).map((n, l) => sizes[l] * n + n);
      const total = parts.reduce((a, b) => a + b, 0);
      return {
        prompt: `A fully connected network has layer sizes ${sizes.join(' → ')} (input first). How many parameters does it have?`,
        answer: total,
        explain: `For each layer, inputs × neurons + neurons: ${sizes
          .slice(1)
          .map((n, l) => `$${sizes[l]} \\times ${n} + ${n} = ${sizes[l] * n + n}$`)
          .join(', ')}. Total: $${total}$.`,
      };
    },
  },
  {
    id: 'depth.double-width',
    kind: 'choice',
    concepts: ['parameter', 'layer'],
    prompt: 'A network has many hidden layers, all 1,000 neurons wide. Roughly what happens to its parameter count if you make every hidden layer 2,000 wide?',
    options: [
      { text: 'It roughly quadruples.', correct: true, why: 'A layer between two hidden layers has inputs × neurons weights, and both numbers doubled: 2 × 2 = 4 times as many. Only the first and last layers (tied to the fixed input and output sizes) merely double.' },
      { text: 'It roughly doubles.', why: 'That’s what doubling the *depth* does — widening hidden layers doesn’t scale the hidden-to-hidden weight matrices in the same linear way.' },
      { text: 'It stays about the same.', why: 'Every weight connects a pair of neurons, so more neurons per layer means many more pairs.' },
    ],
  },
  {
    id: 'depth.fold-count',
    kind: 'numeric',
    concepts: ['layer'],
    tolerance: 0,
    make: (r) => {
      const L = [3, 5, 6, 7][r.int(4)];
      return {
        prompt: `Each folding layer (2 ReLU neurons) folds the interval in half. How many straight pieces does a stack of ${L} folding layers produce?`,
        answer: 2 ** L,
        explain: `Every layer folds every existing piece, so the count doubles each time: $2^{${L}} = ${2 ** L}$. A single wide layer would need at least ${2 ** L - 1} neurons for that many pieces.`,
      };
    },
  },
  {
    id: 'depth.why-doubles',
    kind: 'choice',
    concepts: ['layer'],
    prompt: 'Why does adding a folding layer *double* the number of pieces, while adding a neuron to a wide layer adds only one?',
    options: [
      { text: 'The new layer’s fold is applied to everything the earlier layers produced, so it acts on every existing piece at once.', correct: true, why: 'Like one cut through a stack of folded paper: the later layer’s work is reused across every region the earlier layers created. A wide layer’s neurons all act on the raw input, so each contributes only its own single kink.' },
      { text: 'Deeper layers have bigger weights.', why: 'Every folding layer actually uses the exact same weights, so larger weights aren’t what causes the doubling.' },
      { text: 'Each folding layer has two neurons, and 2 neurons make 2 pieces.', why: 'Two neurons in a *wide* layer would add only two kinks. In a stack, the same two neurons double the existing count, whatever it is.' },
    ],
  },
  {
    id: 'depth.random',
    kind: 'choice',
    concepts: ['layer'],
    prompt: 'A deep ReLU network *could* represent a function with exponentially many pieces. What did the random-network experiment show about typical networks?',
    options: [
      { text: 'With ordinary random weights, deep networks have roughly one bend per neuron or fewer — nowhere near the exponential maximum.', correct: true, why: 'The exponential construction needs carefully arranged weights. Depth gives the *capacity*; whether a trained network uses it depends on the data and the training.' },
      { text: 'Random deep networks always reach the maximum number of pieces.', why: 'Try the widget: the averages are tiny compared with the ceiling.' },
      { text: 'Deep networks have fewer pieces than they have parameters, so depth is useless.', why: 'Depth’s value is the *possibility* of reuse and composition, which training exploits when the data has that structure. Typical behaviour at random initialisation doesn’t rule that out.' },
    ],
  },
  {
    id: 'depth.bottleneck',
    kind: 'choice',
    concepts: ['layer'],
    prompt: 'A classifier for 2D points has a hidden layer of just **one** neuron somewhere in the middle. What does that do to every layer after it?',
    options: [
      { text: 'They only ever see one number per input, so any information that didn’t fit into that number is gone for good.', correct: true, why: 'A layer can only pass on what its neurons output. Squeeze through a width-1 layer and two inputs that give the same value there look identical to every later layer, however wide or deep it is.' },
      { text: 'Nothing much — later layers can be made wider to compensate.', why: 'Adding width downstream gives later layers more capacity, but it cannot undo a pinch earlier in the network.' },
      { text: 'It makes the network faster without changing what it can compute.', why: 'It is cheaper, but it also limits what the network can represent.' },
    ],
  },
  {
    id: 'depth.composition',
    kind: 'choice',
    concepts: ['layer', 'parameter'],
    prompt: 'Two networks have the same parameter budget (~220k parameters): one has a single 2,000-neuron hidden layer, and the other has six 200-neuron hidden layers. Why does the deeper shape usually win on images or language?',
    options: [
      { text: 'Real data is hierarchical — edges build parts, parts build objects — so stacked layers reuse early features instead of re-learning them separately.', correct: true, why: 'Depth pays off when a problem is compositional: each layer acts on the features built by the layers before it, rather than starting from raw pixels or tokens every time.' },
      { text: 'A single wide hidden layer cannot approximate smooth functions even with unlimited neurons.', why: 'The universal approximation theorem guarantees that a single wide hidden layer *can* approximate any continuous function given enough neurons — so impossibility isn’t the reason.' },
      { text: 'Deeper networks are always easier to train with plain gradient descent.', why: 'The opposite is true: deeper stacks are harder to train because gradients have to survive many layers, which is why modern networks need careful initialisation, normalisation and skip connections.' },
    ],
  },
];
