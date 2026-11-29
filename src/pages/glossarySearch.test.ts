// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import { filterGlossary } from './GlossaryPage';

describe('Glossary search', () => {
  it('matches uppercase and mixed-case aka aliases case-insensitively', () => {
    const cases: [string, string][] = [
      ['LLM', 'language-model'],
      ['llm', 'language-model'],
      ['RoPE', 'rope'],
      ['rope', 'rope'],
      ['PPL', 'perplexity'],
      ['ppl', 'perplexity'],
      ['Gaussian', 'normal-distribution'],
      ['gaussian', 'normal-distribution'],
      ['INT4', 'quantization'],
      ['int4', 'quantization'],
    ];
    for (const [query, expectedId] of cases) {
      const ids = filterGlossary(query).map((g) => g.id);
      expect(ids, `query "${query}" should find "${expectedId}"`).toContain(expectedId);
    }
  });
});
