// authored-by: Gemini Antigravity
import type { Question } from '../../components/quizTypes';

export const questions: Question[] = [
  {
    id: 'seq2seq-bottleneck',
    kind: 'choice',
    concepts: ['seq2seq', 'encoder-decoder'],
    prompt: 'Why does a plain fixed-vector LSTM Encoder–Decoder degrade sharply as sentence length L grows from 4 words to 24 words, even when the LSTM has no vanishing-gradient problem?',
    options: [
      {
        text: 'Because the entire source sentence must be squeezed into ONE fixed-size context vector c ∈ ℝᵈ, so cramming L ≫ d tokens into a single vector creates unavoidable superposition cross-talk.',
        correct: true,
        why: 'Memory capacity of a single vector is O(d), independent of sentence length L. Cross-attention fixes this by letting the decoder query ALL L encoder states — scaling memory linearly as O(L·d).',
      },
      {
        text: 'Because LSTMs cannot process sequences longer than 16 tokens.',
        why: 'An LSTM can step through sequences of any length — there is no hard cap at 16 tokens.',
      },
      {
        text: 'Because softmax outputs cannot sum to 1 when L > 16.',
        why: 'Softmax always sums to 1 for any length L.',
      },
    ],
  },
  {
    id: 'seq2seq-cross-attention',
    kind: 'choice',
    concepts: ['cross-attention', 'attention'],
    prompt: 'In Bahdanau/Luong cross-attention during English → French translation (“the black cat” → “le chat noir”), what does the decoder compute at every output step t?',
    options: [
      {
        text: 'A single static average of all source hidden states, reused unchanged for every French word.',
        why: 'A static average cannot focus on “cat” when generating “chat” and then jump back to “black” when generating “noir”.',
      },
      {
        text: 'A fresh softmax distribution α_{t,1…S} over all source hidden states h_1…h_S scored against the current decoder state s_t, producing a custom context vector c_t = Σ_s α_{t,s} h_s.',
        correct: true,
        why: 'Computing a fresh soft lookup at every output step lets the decoder reorder words effortlessly (off-diagonal attention!) and gives every source word an O(1) direct path.',
      },
      {
        text: 'It runs the encoder again from scratch for every output token.',
        why: 'The encoder runs only once on the source sentence, saving its hidden states rather than recomputing them for each output word.',
      },
    ],
  },
  {
    id: 'seq2seq-parallelism',
    kind: 'numeric',
    concepts: ['seq2seq', 'rnn'],
    tolerance: 0,
    make: (rng) => {
      const lengths = [128, 256, 512, 1024];
      const L = lengths[Math.floor(rng.next() * lengths.length)];
      const depth = 2 * L;
      return {
        prompt: `An LSTM Encoder–Decoder with cross-attention processes a source sentence of length L = ${L} and generates a target sentence of length L = ${L}. Even though cross-attention cuts the maximum dependency path to O(1), how many sequential recurrent steps (encoder + decoder) must still execute one after another?`,
        answer: depth,
        explain: `The encoder must step L = ${L} times sequentially and the decoder L = ${L} times sequentially, giving 2L = ${depth} serial steps — which is why Transformers removed the RNN altogether!`,
      };
    },
  },
  {
    id: 'seq2seq-bridge-to-transformer',
    kind: 'choice',
    concepts: ['cross-attention', 'transformer'],
    prompt: 'Bahdanau’s RNN + Cross-Attention already broke the fixed-vector bottleneck and achieved O(1) dependency path length. What single remaining limitation motivated Vaswani et al. (2017) to invent the Transformer (“Attention Is All You Need”)?',
    options: [
      {
        text: 'Recurrent hidden states h_t still depend on h_{t−1}, forcing O(L) sequential steps that starve modern GPUs of parallelism during training.',
        correct: true,
        why: 'Replacing recurrence with parallel self-attention drops training sequential depth from O(L) to O(1), letting GPUs process all 512+ tokens in one matrix multiplication.',
      },
      {
        text: 'Cross-attention could only translate between English and French.',
        why: 'Cross-attention is completely language-agnostic — it works on any pair of sequences, not just English and French.',
      },
      {
        text: 'Transformers have O(L) attention memory instead of O(L²).',
        why: 'Standard self-attention actually uses O(L²) memory and compute, not O(L) — memory savings weren’t the reason.',
      },
    ],
  },
];
