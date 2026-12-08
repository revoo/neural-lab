// authored-by: Gemini Antigravity
import type { ChoiceQuestion } from './quizTypes';

export type ChoiceState = {
  solved: boolean;
  wrongIndices: number[];
  lastPicked: number | null;
};

export function initialChoiceState(): ChoiceState {
  return { solved: false, wrongIndices: [], lastPicked: null };
}

export function pickChoiceOption(
  state: ChoiceState,
  index: number,
  isCorrect: boolean,
): { next: ChoiceState; accepted: boolean } {
  if (state.solved || state.wrongIndices.includes(index)) {
    return { next: state, accepted: false };
  }
  if (isCorrect) {
    return {
      next: { solved: true, wrongIndices: state.wrongIndices, lastPicked: index },
      accepted: true,
    };
  }
  return {
    next: { solved: false, wrongIndices: [...state.wrongIndices, index], lastPicked: index },
    accepted: true,
  };
}

export function choiceOptionVisual(
  state: ChoiceState,
  index: number,
  isCorrect: boolean,
): { cls: '' | 'correct' | 'wrong'; marker: string; disabled: boolean } {
  const letter = String.fromCharCode(65 + index);
  if (state.solved) {
    return {
      cls: isCorrect ? 'correct' : '',
      marker: isCorrect ? '✓' : letter,
      disabled: true,
    };
  }
  const tried = state.wrongIndices.includes(index);
  return {
    cls: tried ? 'wrong' : '',
    marker: tried ? '✕' : letter,
    disabled: tried,
  };
}

export function choiceFeedback(
  state: ChoiceState,
  opts: ChoiceQuestion['options'],
  explain?: string,
): null | { good: boolean; title: string; why?: string; explain?: string } {
  if (state.lastPicked === null) return null;
  const picked = opts[state.lastPicked];
  if (state.solved) {
    return {
      good: true,
      title: 'Exactly right.',
      why: picked?.why,
      explain,
    };
  }
  return {
    good: false,
    title: 'Not quite.',
    why: picked?.why,
  };
}

export type NumericState = {
  status: 'idle' | 'wrong' | 'correct' | 'revealed';
  lastGuess: number | null;
};

export function initialNumericState(): NumericState {
  return { status: 'idle', lastGuess: null };
}

export function fmtNum(x: number): string {
  if (x === 0) return '0';
  const abs = Math.abs(x);
  if (abs >= 1e-4 && abs < 1e9) return String(Math.round(x * 1e4) / 1e4);
  return String(Number(x.toPrecision(4)));
}

export function submitNumericGuess(
  state: NumericState,
  rawInput: string,
  answer: number,
  tol: number,
): { next: NumericState; accepted: boolean; correct: boolean } {
  if (state.status === 'correct' || state.status === 'revealed') {
    return { next: state, accepted: false, correct: false };
  }
  const v = Number(rawInput.replace(',', '.').replace('−', '-'));
  if (rawInput.trim() === '' || Number.isNaN(v)) {
    return { next: state, accepted: false, correct: false };
  }
  const ok = Math.abs(v - answer) <= tol + 1e-12;
  return {
    next: { status: ok ? 'correct' : 'wrong', lastGuess: v },
    accepted: true,
    correct: ok,
  };
}

export function diagnoseNumericGuess(guess: number, answer: number, tol: number): string {
  if (guess !== 0 && answer !== 0 && Math.sign(guess) !== Math.sign(answer)) {
    return `Check the sign — a ${guess < 0 ? 'negative' : 'positive'} value doesn’t work here.`;
  }
  if (tol > 0 && Math.abs(guess - answer) <= tol * 5 && Math.abs(answer) > tol * 5) {
    return `${fmtNum(guess)} is close, but outside the accepted precision — check your rounding or keep an extra decimal place.`;
  }
  if (guess > answer) {
    if (answer > 0 && guess >= answer * 10) {
      return `${fmtNum(guess)} is far too high — double-check your units or order of magnitude.`;
    }
    return `${fmtNum(guess)} is too high — check your calculation and try another value.`;
  }
  if ((answer > 0 && guess > 0 && guess <= answer / 10) || (answer < 0 && guess <= answer * 10)) {
    return `${fmtNum(guess)} is far too low — double-check your units or order of magnitude.`;
  }
  return `${fmtNum(guess)} is too low — check your calculation and try another value.`;
}
