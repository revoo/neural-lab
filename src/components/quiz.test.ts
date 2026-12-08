// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import { createElement as h } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { Quiz } from './Quiz';
import {
  choiceFeedback,
  choiceOptionVisual,
  diagnoseNumericGuess,
  fmtNum,
  initialChoiceState,
  initialNumericState,
  pickChoiceOption,
  submitNumericGuess,
} from './quizLogic';
import type { ChoiceQuestion, Question } from './quizTypes';
import { createRng } from '../lib/rng';

const quizModules = import.meta.glob<{ questions: Question[] }>('../lessons/*/quiz.ts', { eager: true });

describe('Quiz wrong-answer behaviour and non-spoiler rules', () => {
  const sampleChoice: ChoiceQuestion = {
    id: 'test.choice',
    kind: 'choice',
    prompt: 'You multiply a vector by -0.5. What happens to its arrow?',
    options: [
      { text: 'Opposite way and half as long.', correct: true, why: 'Correct explanation.' },
      { text: 'Same way and half as long.', why: 'That ignores the minus sign.' },
      { text: 'Rotates by 90 degrees.', why: 'Scaling never moves a vector off its line.' },
    ],
    explain: 'Extra summary only shown after solving.',
  };

  it('Choice: picking a wrong option does not reveal the correct option or its explanation, and leaves remaining options clickable', () => {
    let state = initialChoiceState();
    expect(choiceFeedback(state, sampleChoice.options, sampleChoice.explain)).toBeNull();
    for (let i = 0; i < sampleChoice.options.length; i++) {
      expect(choiceOptionVisual(state, i, !!sampleChoice.options[i].correct)).toEqual({
        cls: '',
        marker: String.fromCharCode(65 + i),
        disabled: false,
      });
    }

    // Pick wrong option 2
    const step1 = pickChoiceOption(state, 2, false);
    expect(step1.accepted).toBe(true);
    state = step1.next;

    // Correct option (0) MUST NOT be marked correct or disabled; untried wrong option (1) stays clickable
    expect(choiceOptionVisual(state, 0, true)).toEqual({ cls: '', marker: 'A', disabled: false });
    expect(choiceOptionVisual(state, 1, false)).toEqual({ cls: '', marker: 'B', disabled: false });
    expect(choiceOptionVisual(state, 2, false)).toEqual({ cls: 'wrong', marker: '✕', disabled: true });

    // Feedback shows ONLY why option 2 doesn't work — never option 0's why or q.explain
    const fb1 = choiceFeedback(state, sampleChoice.options, sampleChoice.explain);
    expect(fb1).toEqual({
      good: false,
      title: 'Not quite.',
      why: 'Scaling never moves a vector off its line.',
    });

    // Re-clicking already-tried wrong option 2 is ignored
    expect(pickChoiceOption(state, 2, false).accepted).toBe(false);

    // Pick another wrong option (1) directly with no "Try again" gate
    const step2 = pickChoiceOption(state, 1, false);
    expect(step2.accepted).toBe(true);
    state = step2.next;
    expect(choiceOptionVisual(state, 0, true)).toEqual({ cls: '', marker: 'A', disabled: false });
    expect(choiceOptionVisual(state, 1, false)).toEqual({ cls: 'wrong', marker: '✕', disabled: true });
    expect(choiceOptionVisual(state, 2, false)).toEqual({ cls: 'wrong', marker: '✕', disabled: true });
    expect(choiceFeedback(state, sampleChoice.options, sampleChoice.explain)).toEqual({
      good: false,
      title: 'Not quite.',
      why: 'That ignores the minus sign.',
    });

    // Finally pick the correct option (0)
    const step3 = pickChoiceOption(state, 0, true);
    expect(step3.accepted).toBe(true);
    state = step3.next;
    expect(choiceOptionVisual(state, 0, true)).toEqual({ cls: 'correct', marker: '✓', disabled: true });
    expect(choiceOptionVisual(state, 1, false)).toEqual({ cls: '', marker: 'B', disabled: true });
    expect(choiceOptionVisual(state, 2, false)).toEqual({ cls: '', marker: 'C', disabled: true });
    expect(choiceFeedback(state, sampleChoice.options, sampleChoice.explain)).toEqual({
      good: true,
      title: 'Exactly right.',
      why: 'Correct explanation.',
      explain: 'Extra summary only shown after solving.',
    });

    // Further clicks after solving are ignored
    expect(pickChoiceOption(state, 1, false).accepted).toBe(false);
  });

  it('Numeric: handles validation, keeps input active after wrong guess, and handles sign/precision/magnitude hints without giving away the answer', () => {
    let state = initialNumericState();
    expect(submitNumericGuess(state, '', 10, 0.01).accepted).toBe(false);
    expect(submitNumericGuess(state, '   ', 10, 0.01).accepted).toBe(false);
    expect(submitNumericGuess(state, 'abc', 10, 0.01).accepted).toBe(false);

    // Wrong guess keeps state open for another immediate submission
    const r1 = submitNumericGuess(state, '−5,5', 10, 0.01);
    expect(r1).toEqual({
      next: { status: 'wrong', lastGuess: -5.5 },
      accepted: true,
      correct: false,
    });
    state = r1.next;

    // Can submit right away without resetting through a "Try again" button
    const r2 = submitNumericGuess(state, '10', 10, 0.01);
    expect(r2).toEqual({
      next: { status: 'correct', lastGuess: 10 },
      accepted: true,
      correct: true,
    });
    state = r2.next;
    expect(submitNumericGuess(state, '12', 10, 0.01).accepted).toBe(false);

    // Diagnostics never include the answer
    expect(diagnoseNumericGuess(-3, 5, 0.01)).toBe('Check the sign — a negative value doesn’t work here.');
    expect(diagnoseNumericGuess(3, -5, 0.01)).toBe('Check the sign — a positive value doesn’t work here.');
    expect(diagnoseNumericGuess(0.32, 0.316, 0.005)).toContain('outside the accepted precision');
    expect(diagnoseNumericGuess(200, 15, 0.01)).toContain('far too high');
    expect(diagnoseNumericGuess(18, 15, 0.01)).toContain('too high');
    expect(diagnoseNumericGuess(1.5, 20, 0.01)).toContain('far too low');
    expect(diagnoseNumericGuess(12, 15, 0.01)).toContain('too low');
    expect(diagnoseNumericGuess(0, 0.5, 0.01)).toContain('too low');
    expect(diagnoseNumericGuess(-50, -3, 0.01)).toContain('far too low');
    expect(fmtNum(0)).toBe('0');
    expect(fmtNum(0.00005)).toBe('0.00005');
    expect(fmtNum(1.23456)).toBe('1.2346');
  });

  it('Numeric: diagnoseNumericGuess works across all real numeric quiz questions without leaking answers or explanations', () => {
    let numericCount = 0;
    for (const mod of Object.values(quizModules)) {
      for (const q of mod.questions) {
        if (q.kind !== 'numeric') continue;
        numericCount++;
        const tol = q.tolerance ?? 0.01;
        for (let seed = 1; seed <= 3; seed++) {
          const inst = q.make(createRng(seed));
          const wrongGuesses = [inst.answer + Math.max(10, Math.abs(inst.answer)), inst.answer - Math.max(10, Math.abs(inst.answer))];
          if (inst.answer !== 0) wrongGuesses.push(-inst.answer);
          for (const g of wrongGuesses) {
            const msg = diagnoseNumericGuess(g, inst.answer, tol);
            expect(msg.length).toBeGreaterThan(10);
            expect(msg.toLowerCase()).not.toContain('the answer is');
            expect(msg).not.toBe(inst.explain);
          }
        }
      }
    }
    expect(numericCount).toBeGreaterThanOrEqual(80);
  });

  it('Quiz SSR markup starts neutral with no revealed answers or Try again buttons', () => {
    const html = renderToStaticMarkup(h(Quiz, { questions: [sampleChoice] }));
    expect(html).toContain('You multiply a vector by -0.5.');
    expect(html).not.toContain('Try again');
    expect(html).not.toContain('option correct');
    expect(html).not.toContain('option wrong');
    expect(html).not.toContain('feedback');
  });
});
