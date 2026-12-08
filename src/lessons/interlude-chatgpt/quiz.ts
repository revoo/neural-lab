// authored-by: Gemini Antigravity
import type { Question } from '../../components/quizTypes';

export const questions: Question[] = [
  {
    id: 'interlude-chatgpt.old-new',
    kind: 'choice',
    concepts: ['transformer', 'rlhf'],
    prompt: 'Inside ChatGPT (released 30 November 2022), which part was the relatively recent addition on top of older ideas?',
    options: [
      {
        text: 'Post-training on human preferences to turn a next-token predictor into a conversational assistant; the transformer came from 2017 and statistical next-symbol prediction of English from Shannon in 1951.',
        correct: true,
        why: 'Language models built on the 2017 transformer and Shannon’s 1951 next-symbol framework already existed (like GPT-3 in 2020); post-training shaped them into an assistant people could converse with.',
      },
      {
        text: 'The transformer architecture was invented specifically in November 2022.',
        why: 'The transformer architecture was already years old by November 2022 — it wasn’t invented for ChatGPT.',
      },
      {
        text: 'Predicting the next symbol of English text was tried for the first time in 2020.',
        why: 'Statistical next-symbol prediction of English text goes back decades before 2020 — it was already studied in early information theory.',
      },
    ],
  },
  {
    id: 'interlude-chatgpt.nobel',
    kind: 'choice',
    concepts: ['transformer', 'rlhf'],
    prompt: 'Which two 2024 Nobel Prizes recognised work rooted in artificial neural networks and computational modelling?',
    options: [
      {
        text: 'Physics (John Hopfield and Geoffrey Hinton, for foundational discoveries enabling machine learning with neural networks) and Chemistry (David Baker for protein design, and Demis Hassabis and John Jumper for protein structure prediction).',
        correct: true,
        why: 'Both 2024 science prizes highlighted how neural-network methods moved from computer science into foundational physics and biology.',
      },
      {
        text: 'Physics (for the invention of CUDA) and Literature (for ChatGPT).',
        why: 'Neither CUDA nor ChatGPT won a 2024 Nobel Prize — and Literature wasn’t one of the two prizes recognising neural-network research.',
      },
      {
        text: 'Economics (for ImageNet) and Medicine (for backpropagation).',
        why: 'Neither the Economics prize nor the Medicine prize went to ImageNet or backpropagation in 2024.',
      },
    ],
  },
];
