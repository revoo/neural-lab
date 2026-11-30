/**
 * Components available in every lesson's MDX without importing them.
 * Lesson-specific widgets are imported explicitly inside each lesson.
 */
import { useEffect, useRef, useState, type ComponentProps } from 'react';
import { Callout, Analogy, Insight, Misconception, InTheWild, Takeaways, Deeper, MathExhibit } from './components/Callout';
import { Predict } from './components/Predict';
import { Quiz } from './components/Quiz';
import { Term, LessonLink, ModuleRef } from './components/Term';
import { Src } from './components/Src';
import { MachineMap } from './components/MachineMap';
import { Bridge } from './components/Bridge';
import { Tex } from './components/Tex';
import { Eq } from './components/Eq';
import { LabJob, ForReal } from './components/LabJob';
import { HistoryCard } from './components/HistoryCard';
import { RivalTable } from './components/RivalTable';
import { EraStrip } from './components/EraStrip';

function CodeBlock(props: ComponentProps<'pre'>) {
  const preRef = useRef<HTMLPreElement>(null);
  const timerRef = useRef<number | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  const handleCopy = async () => {
    const codeText = preRef.current?.querySelector('code')?.textContent ?? preRef.current?.textContent ?? '';
    if (!codeText) return;
    try {
      await navigator.clipboard.writeText(codeText);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = codeText;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setCopied(true);
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="code-block">
      <button
        type="button"
        className={`code-copy-btn${copied ? ' copied' : ''}`}
        aria-label="Copy code"
        onClick={handleCopy}
      >
        {copied ? 'Copied' : 'Copy'}
      </button>
      <pre ref={preRef} {...props} />
    </div>
  );
}

export const mdxComponents = {
  Callout,
  Analogy,
  Insight,
  Misconception,
  InTheWild,
  Takeaways,
  Deeper,
  MathExhibit,
  Predict,
  Quiz,
  Term,
  LessonLink,
  ModuleRef,
  Src,
  MachineMap,
  Bridge,
  Tex,
  Eq,
  LabJob,
  ForReal,
  HistoryCard,
  RivalTable,
  EraStrip,
  pre: CodeBlock,
  a: (p: ComponentProps<'a'>) => <a {...p} target={p.href?.startsWith('http') ? '_blank' : undefined} rel={p.href?.startsWith('http') ? 'noreferrer' : undefined} />,
};
