import { useEffect, useRef } from 'react';

/**
 * The matrix theme's backdrop: columns of falling glyphs on a fixed, full-viewport canvas behind the
 * app. Purely decorative (aria-hidden) — the reading column is painted opaque on top of it (see
 * `.page` in the matrix block of global.css), so the rain lives in the margins and never behind text.
 *
 * The glyphs are the course's own alphabet: Greek letters and operators from the equations, digits,
 * and hex. Now and then a column rains a real term ("BACKPROP", "∇L", "σ(w·x+b)") top to bottom, so
 * if you look closely the rain is made of the things you're learning.
 *
 * Uses a pre-rendered glyph sprite atlas (`drawImage` blits instead of per-cell `fillText`), skips
 * columns hidden behind the opaque sidebar and reading column, defers startup onto the first rAF,
 * and pauses while the tab is hidden.
 */

const GLYPHS = '0123456789ABCDEFθλσΣ∂∇ηεμπφψωΔ∫√≈±×÷·→∞⊗αβγ'.split('');
const WORDS = [
  'NEURON', 'WEIGHT', 'BIAS', 'RELU', 'SIGMOID', 'SOFTMAX', 'BACKPROP', 'GRADIENT', 'ADAM', 'LOSS',
  'EPOCH', 'TENSOR', 'DROPOUT', 'ATTENTION', '∇L', 'σ(w·x+b)', 'w ← w − η∇L', 'Σ wᵢxᵢ', '∂L/∂w', 'y = Wx + b',
];

const CELL = 18; // px between columns and rows
const FONT = 15;
const FPS = 20;
const SIDEBAR_W = 290;
const CENTER_SAFE_HALF = 390;

const CHARS: string[] = [];
const CHAR_IDX = new Map<string, number>();
for (const ch of [...GLYPHS, ...WORDS.join('')]) {
  if (ch === ' ' || CHAR_IDX.has(ch)) continue;
  CHAR_IDX.set(ch, CHARS.length);
  CHARS.push(ch);
}

// 8 pre-shaded sprite rows: 0 = head, 1..4 = normal trail shades, 5..7 = word trail shades
const SHADE_STYLES = [
  'rgba(215, 255, 228, 0.95)',
  'rgba(40, 220, 110, 0.68)',
  'rgba(40, 220, 110, 0.42)',
  'rgba(40, 220, 110, 0.21)',
  'rgba(40, 220, 110, 0.07)',
  'rgba(120, 255, 170, 0.78)',
  'rgba(120, 255, 170, 0.45)',
  'rgba(120, 255, 170, 0.18)',
];

function createGlyphAtlas(): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const atlas = document.createElement('canvas');
  atlas.width = CHARS.length * CELL;
  atlas.height = SHADE_STYLES.length * CELL;
  const actx = atlas.getContext('2d');
  if (!actx) return null;
  actx.font = `${FONT}px 'JetBrains Mono Variable', ui-monospace, monospace`;
  actx.textAlign = 'center';
  actx.textBaseline = 'middle';
  for (let row = 0; row < SHADE_STYLES.length; row++) {
    actx.fillStyle = SHADE_STYLES[row];
    const y = row * CELL + CELL / 2;
    for (let i = 0; i < CHARS.length; i++) {
      actx.fillText(CHARS[i], i * CELL + CELL / 2, y);
    }
  }
  return atlas;
}

let cachedAtlas: HTMLCanvasElement | null = null;
let atlasBuiltWithFonts = false;
function getGlyphAtlas(): HTMLCanvasElement | null {
  if (!cachedAtlas) {
    cachedAtlas = createGlyphAtlas();
    atlasBuiltWithFonts = typeof document !== 'undefined' && document.fonts?.status === 'loaded';
  }
  return cachedAtlas;
}

interface Drop {
  head: number; // row of the leading glyph (fractional)
  speed: number; // rows per frame
  len: number; // trail length in rows
  word: string | null; // if set, the column spells this word
  wait: number; // frames to wait before (re)starting
}

export function computeVisibleRainCols(w: number, cols: number, sidebarCollapsed: boolean): number[] {
  const hasSidebar = w > 900 && !sidebarCollapsed;
  const mainLeft = hasSidebar ? SIDEBAR_W : 0;
  const cx = mainLeft + (w - mainLeft) / 2;
  const centerL = cx - CENTER_SAFE_HALF;
  const centerR = cx + CENTER_SAFE_HALF;

  const vis: number[] = [];
  for (let c = 0; c < cols; c++) {
    const colL = c * CELL;
    const colR = colL + CELL;
    const behindSidebar = hasSidebar && colR <= SIDEBAR_W;
    const behindCenter = colL >= centerL && colR <= centerR;
    if (!behindSidebar && !behindCenter) vis.push(c);
  }
  return vis;
}

export function DigitalRain({ animate = true, sidebarCollapsed = false }: { animate?: boolean; sidebarCollapsed?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const collapsedRef = useRef(sidebarCollapsed);
  const recomputeRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    collapsedRef.current = sidebarCollapsed;
    recomputeRef.current?.();
  }, [sidebarCollapsed]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const moving = animate && !reduced;

    let alive = true;
    let w = 0;
    let h = 0;
    let rows = 0;
    let cols = 0;
    let drops: Drop[] = [];
    let visibleCols: number[] = [];
    let grid: Uint16Array = new Uint16Array(0);
    let atlas: HTMLCanvasElement | null = null;
    const rand = Math.random;

    const newDrop = (initial: boolean): Drop => {
      const word = rand() < 0.12 ? WORDS[Math.floor(rand() * WORDS.length)] + '   ' : null;
      return {
        head: initial ? rand() * rows : -rand() * 20,
        speed: 0.22 + rand() * 0.45,
        len: word ? Math.max(word.length + 6, 14) : 8 + Math.floor(rand() * 18),
        word,
        wait: initial ? 0 : Math.floor(rand() * 50),
      };
    };

    const resize = () => {
      w = window.innerWidth;
      h = window.innerHeight;
      canvas.width = w;
      canvas.height = h;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(1, 0, 0, 1, 0, 0);

      cols = Math.ceil(w / CELL);
      rows = Math.ceil(h / CELL) + 1;
      visibleCols = computeVisibleRainCols(w, cols, collapsedRef.current);
      drops = Array.from({ length: cols }, () => newDrop(true));
      grid = new Uint16Array(cols * rows);
      const glyphCount = GLYPHS.length;
      for (let i = 0; i < grid.length; i++) {
        grid[i] = CHAR_IDX.get(GLYPHS[Math.floor(rand() * glyphCount)]) ?? 0;
      }
    };

    const draw = () => {
      ctx.fillStyle = '#030805';
      ctx.fillRect(0, 0, w, h);
      if (!atlas || visibleCols.length === 0) return;
      for (let vi = 0; vi < visibleCols.length; vi++) {
        const c = visibleCols[vi];
        const d = drops[c];
        const head = Math.floor(d.head);
        const dx = c * CELL;
        for (let k = 0; k < d.len; k++) {
          const r = head - k;
          if (r < 0 || r >= rows) continue;
          let charIdx: number | undefined;
          if (d.word) {
            const ch = d.word[((r % d.word.length) + d.word.length) % d.word.length];
            if (ch === ' ') continue;
            charIdx = CHAR_IDX.get(ch);
          } else {
            charIdx = grid[c * rows + r];
          }
          if (charIdx === undefined) continue;
          const fade = 1 - k / d.len;
          let shadeRow: number;
          if (k === 0) {
            shadeRow = 0;
          } else if (d.word) {
            shadeRow = fade > 0.66 ? 5 : fade > 0.33 ? 6 : 7;
          } else {
            shadeRow = fade > 0.72 ? 1 : fade > 0.45 ? 2 : fade > 0.22 ? 3 : 4;
          }
          ctx.drawImage(atlas, charIdx * CELL, shadeRow * CELL, CELL, CELL, dx, r * CELL, CELL, CELL);
        }
      }
    };

    const step = () => {
      if (visibleCols.length === 0) return;
      const glyphCount = GLYPHS.length;
      for (let vi = 0; vi < visibleCols.length; vi++) {
        const c = visibleCols[vi];
        const d = drops[c];
        if (d.wait > 0) {
          d.wait--;
          continue;
        }
        d.head += d.speed;
        if (d.head - d.len > rows) drops[c] = newDrop(false);
        // mutate 1 visible cell occasionally per column
        if (rand() < 0.25) {
          const r = Math.floor(rand() * rows);
          grid[c * rows + r] = CHAR_IDX.get(GLYPHS[Math.floor(rand() * glyphCount)]) ?? 0;
        }
      }
    };

    let raf = 0;
    let last = 0;
    const loop = (t: number) => {
      if (!alive) return;
      raf = requestAnimationFrame(loop);
      if (document.hidden || visibleCols.length === 0 || t - last < 1000 / FPS) return;
      last = t;
      step();
      draw();
    };

    const onResize = () => {
      if (!alive) return;
      resize();
      draw();
    };

    recomputeRef.current = () => {
      if (!alive || cols === 0) return;
      visibleCols = computeVisibleRainCols(w, cols, collapsedRef.current);
      draw();
    };

    const initRaf = requestAnimationFrame(() => {
      if (!alive) return;
      atlas = getGlyphAtlas();
      resize();
      draw();
      window.addEventListener('resize', onResize);
      if (moving) raf = requestAnimationFrame(loop);
    });

    if (document.fonts?.ready) {
      document.fonts.ready.then(() => {
        if (!alive || atlasBuiltWithFonts) return;
        cachedAtlas = createGlyphAtlas();
        atlasBuiltWithFonts = true;
        atlas = cachedAtlas;
        if (cols > 0) draw();
      });
    }

    return () => {
      alive = false;
      recomputeRef.current = null;
      cancelAnimationFrame(initRaf);
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', onResize);
    };
  }, [animate]);

  return <canvas ref={ref} className="digital-rain" aria-hidden="true" />;
}
