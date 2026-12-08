// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import type { Question } from './components/quizTypes';
import { GLOSSARY } from './glossary';
import { createRng } from './lib/rng';
import { filterGlossary } from './pages/GlossaryPage';

type Fs = {
  readdirSync: (p: string) => string[];
  existsSync: (p: string) => boolean;
  readFileSync: (p: string, enc: string) => string;
};
const loadFs = async () => (await import(/* @vite-ignore */ 'node:' + 'fs')) as Fs;

async function lessonSources() {
  const fs = await loadFs();
  const out: { id: string; raw: string; prose: string }[] = [];
  for (const dir of fs.readdirSync('src/lessons').sort()) {
    const path = `src/lessons/${dir}/index.mdx`;
    if (!fs.existsSync(path)) continue;
    const raw = fs.readFileSync(path, 'utf8');
    const prose = raw.replace(/```[\s\S]*?```/g, '').replace(/\{\/\*[\s\S]*?\*\/\}/g, '');
    out.push({ id: dir, raw, prose });
  }
  return out;
}

const VALID_CALLOUT_KINDS = new Set(['note', 'analogy', 'insight', 'misconception', 'wild', 'takeaways']);
const GLOSSARY_IDS = new Set(GLOSSARY.map((g) => g.id));
const quizModules = import.meta.glob<{ questions: Question[] }>('./lessons/*/quiz.ts', { eager: true });

describe('MDX, quiz and glossary hygiene guardrails', () => {
  it('1. no top-level # H1 headings outside fenced code blocks in any lesson MDX', async () => {
    const bad: string[] = [];
    for (const l of await lessonSources()) {
      if (/^#\s+/m.test(l.prose)) bad.push(l.id);
    }
    expect(bad).toEqual([]);
  });

  it('2. every <Eq> has legend children, no legend= prop, and valid words (with \\text{ and no unescaped %)', async () => {
    const bad: string[] = [];
    for (const l of await lessonSources()) {
      for (const m of l.prose.matchAll(/<Eq\b([\s\S]*?)(?:\/>|>([\s\S]*?)<\/Eq>)/g)) {
        const attrs = m[1];
        const body = m[2];
        if (body === undefined || !body.trim()) bad.push(`${l.id}: self-closing or empty <Eq>`);
        if (/\blegend\s*=/.test(attrs)) bad.push(`${l.id}: invalid <Eq legend=...> prop`);
        const wm = attrs.match(/\bwords="([^"]*)"/);
        if (wm) {
          if (!wm[1].includes('\\text{')) bad.push(`${l.id}: <Eq words> missing \\text{...}: ${wm[1].slice(0, 50)}`);
          if (/(?<!\\)%/.test(wm[1])) bad.push(`${l.id}: unescaped % in <Eq words>: ${wm[1].slice(0, 50)}`);
        }
      }
    }
    expect(bad).toEqual([]);
  });

  it('3. every <Predict> uses string options, no explain= prop, and non-empty children', async () => {
    const bad: string[] = [];
    for (const l of await lessonSources()) {
      for (const m of l.prose.matchAll(/<Predict\b([\s\S]*?)(?:\/>|>([\s\S]*?)<\/Predict>)/g)) {
        const attrs = m[1];
        const body = m[2];
        if (body === undefined || !body.trim()) bad.push(`${l.id}: self-closing or empty <Predict>`);
        if (/\bexplain\s*=/.test(attrs)) bad.push(`${l.id}: invalid <Predict explain=...> prop`);
        if (/\{\s*label\s*:/.test(attrs)) bad.push(`${l.id}: <Predict options> uses { label: ... } objects`);
      }
    }
    expect(bad).toEqual([]);
  });

  it('4. every <Callout kind="..."> uses a valid Kind', async () => {
    const bad: string[] = [];
    for (const l of await lessonSources()) {
      for (const m of l.prose.matchAll(/<Callout\b[^>]*\bkind="([^"]+)"/g)) {
        if (!VALID_CALLOUT_KINDS.has(m[1])) bad.push(`${l.id}: kind="${m[1]}"`);
      }
    }
    expect(bad).toEqual([]);
  });

  it('5. no raw (#/learn/...) markdown links in MDX prose', async () => {
    const bad: string[] = [];
    for (const l of await lessonSources()) {
      if (/\(#\/learn\//.test(l.prose)) bad.push(l.id);
    }
    expect(bad).toEqual([]);
  });

  it('6. every quiz NumericQuestion omits tolerance inside make(), and every quiz concept exists in GLOSSARY', () => {
    const badTol: string[] = [];
    const badConcepts: string[] = [];
    expect(Object.keys(quizModules).length).toBeGreaterThan(70);
    for (const [path, mod] of Object.entries(quizModules)) {
      const lessonId = path.split('/').at(-2)!;
      for (const q of mod.questions) {
        if (q.kind === 'numeric') {
          for (let seed = 1; seed <= 5; seed++) {
            const inst = q.make(createRng(seed)) as Record<string, unknown>;
            if ('tolerance' in inst) {
              badTol.push(`${lessonId}/${q.id}`);
              break;
            }
          }
        }
        for (const c of q.concepts ?? []) {
          if (!GLOSSARY_IDS.has(c)) badConcepts.push(`${lessonId}/${q.id}: ${c}`);
        }
      }
    }
    expect(badTol).toEqual([]);
    expect(badConcepts).toEqual([]);
  });

  it('7. every <Term id="..."> exists in GLOSSARY, and Glossary search matches uppercase aka aliases case-insensitively', async () => {
    const badTerms: string[] = [];
    for (const l of await lessonSources()) {
      for (const m of l.prose.matchAll(/<Term\s+id="([^"]+)"/g)) {
        if (!GLOSSARY_IDS.has(m[1])) badTerms.push(`${l.id}: ${m[1]}`);
      }
    }
    expect(badTerms).toEqual([]);

    for (const g of GLOSSARY) {
      for (const alias of g.aka ?? []) {
        const idsUpper = filterGlossary(alias.toUpperCase()).map((x) => x.id);
        const idsLower = filterGlossary(alias.toLowerCase()).map((x) => x.id);
        expect(idsUpper, `Glossary search for "${alias.toUpperCase()}" should match ${g.id}`).toContain(g.id);
        expect(idsLower, `Glossary search for "${alias.toLowerCase()}" should match ${g.id}`).toContain(g.id);
      }
    }
  });

  it('8. every ChoiceQuestion has 1 correct option, non-empty why on every option, no redundant "Not quite" prefix, and no control characters', () => {
    const bad: string[] = [];
    for (const [path, mod] of Object.entries(quizModules)) {
      const lessonId = path.split('/').at(-2)!;
      for (const q of mod.questions) {
        if (q.kind !== 'choice') continue;
        if (q.options.length < 2) bad.push(`${lessonId}/${q.id}: fewer than 2 options`);
        const correctCount = q.options.filter((o) => o.correct).length;
        if (correctCount !== 1) bad.push(`${lessonId}/${q.id}: expected 1 correct option, got ${correctCount}`);
        for (const o of q.options) {
          if (!o.why || !o.why.trim()) bad.push(`${lessonId}/${q.id}: empty why on "${o.text.slice(0, 30)}"`);
          else {
            if (/[\x00-\x1f]/.test(o.why)) bad.push(`${lessonId}/${q.id}: control char in why "${o.why.slice(0, 40)}"`);
            if (!o.correct && /^Not quite\b/i.test(o.why)) bad.push(`${lessonId}/${q.id}: redundant "Not quite" prefix in why`);
          }
        }
      }
    }
    expect(bad).toEqual([]);
  });
});
