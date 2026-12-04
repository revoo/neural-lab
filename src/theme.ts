import { useSyncExternalStore } from 'react';

/**
 * Colour themes. `light` and `dark` are the everyday themes; `matrix` is the green-phosphor terminal
 * theme with digital rain (see `components/DigitalRain.tsx` and the `[data-theme='matrix']` block in
 * `styles/global.css`). The choice is stored in localStorage under `nl-theme`; `index.html` applies it
 * before first paint so there's no flash.
 */
export type Theme = 'light' | 'dark' | 'matrix';
export const THEMES: Theme[] = ['light', 'dark', 'matrix'];

export type RGB = [number, number, number];
export interface ThemePalette {
  bgElev: RGB;
  text: RGB;
  a: RGB;
  b: RGB;
  bad: RGB;
  good: RGB;
  faint: RGB;
}

const KEY = 'nl-theme';
const RAIN_KEY = 'nl-rain';

function readDomTheme(): Theme {
  if (typeof document !== 'undefined') {
    const t = document.documentElement.dataset.theme;
    if (t === 'light' || t === 'dark' || t === 'matrix') return t;
  }
  if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
    return 'dark';
  }
  return 'light';
}

function readRain(): boolean {
  try {
    return typeof localStorage === 'undefined' || localStorage.getItem(RAIN_KEY) !== 'off';
  } catch {
    return true;
  }
}

let currentTheme: Theme = readDomTheme();
let currentRain: boolean = readRain();
let currentBooting = false;

const themeListeners = new Set<() => void>();
const rainListeners = new Set<() => void>();
const bootingListeners = new Set<() => void>();

let paletteCacheKey = '';
let paletteCache: ThemePalette | null = null;
let sharedObserver: MutationObserver | null = null;

function clearPaletteCache(): void {
  paletteCache = null;
  paletteCacheKey = '';
}

function syncFromDom(): void {
  const next = readDomTheme();
  if (next === currentTheme) return;
  clearPaletteCache();
  currentTheme = next;
  if (next !== 'matrix' && currentBooting) {
    currentBooting = false;
    bootingListeners.forEach((l) => l());
  }
  themeListeners.forEach((l) => l());
}

function ensureObserver(): void {
  if (sharedObserver || typeof MutationObserver === 'undefined' || typeof document === 'undefined') return;
  sharedObserver = new MutationObserver(syncFromDom);
  sharedObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

function maybeDisconnectObserver(): void {
  if (sharedObserver && themeListeners.size === 0) {
    sharedObserver.disconnect();
    sharedObserver = null;
  }
}

export function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}

export function getTheme(): Theme {
  return currentTheme;
}

function setBooting(next: boolean): void {
  if (next === currentBooting) return;
  currentBooting = next;
  bootingListeners.forEach((l) => l());
}

export function getBooting(): boolean {
  return currentBooting;
}

export function endBoot(): void {
  setBooting(false);
}

export function subscribeBooting(listener: () => void): () => void {
  bootingListeners.add(listener);
  return () => {
    bootingListeners.delete(listener);
  };
}

export function setTheme(next: Theme): void {
  const domTheme = typeof document !== 'undefined' ? document.documentElement.dataset.theme : next;
  if (next === currentTheme && domTheme === next) return;
  const prev = currentTheme;
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = next;
  }
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(KEY, next);
  } catch {
    /* ignore */
  }
  clearPaletteCache();
  currentTheme = next;
  if (next === 'matrix' && prev !== 'matrix' && !prefersReducedMotion()) {
    setBooting(true);
  } else if (next !== 'matrix' && currentBooting) {
    setBooting(false);
  }
  themeListeners.forEach((l) => l());
}

export function subscribeTheme(listener: () => void): () => void {
  if (themeListeners.size === 0) {
    const dom = readDomTheme();
    if (dom !== currentTheme) {
      clearPaletteCache();
      currentTheme = dom;
    }
    ensureObserver();
  }
  themeListeners.add(listener);
  return () => {
    themeListeners.delete(listener);
    maybeDisconnectObserver();
  };
}

export function useTheme(): { theme: Theme; setTheme: (next: Theme) => void } {
  const theme = useSyncExternalStore(subscribeTheme, getTheme, getTheme);
  return { theme, setTheme };
}

export function useBooting(): { booting: boolean; endBoot: () => void } {
  const booting = useSyncExternalStore(subscribeBooting, getBooting, getBooting);
  return { booting, endBoot };
}

export function getRain(): boolean {
  return currentRain;
}

export function setRain(on: boolean): void {
  if (on === currentRain) return;
  currentRain = on;
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(RAIN_KEY, on ? 'on' : 'off');
  } catch {
    /* ignore */
  }
  rainListeners.forEach((l) => l());
}

export function subscribeRain(listener: () => void): () => void {
  rainListeners.add(listener);
  return () => {
    rainListeners.delete(listener);
  };
}

/** Whether the digital rain animates (matrix theme only). Defaults to on; persisted. */
export function useRain(): { rain: boolean; setRain: (on: boolean) => void } {
  const rain = useSyncExternalStore(subscribeRain, getRain, getRain);
  return { rain, setRain };
}

const clamp255 = (n: number) => Math.max(0, Math.min(255, Math.round(n)));

/** Parse #hex or rgb()/rgba() into an [r, g, b] tuple; falls back if unrecognised. */
export function parseCssColor(raw: string, fallback: RGB): RGB {
  const s = raw.trim();
  if (!s) return fallback;
  if (s[0] === '#') {
    const hex = s.slice(1);
    if (hex.length === 3 || hex.length === 4) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      if (!Number.isNaN(r) && !Number.isNaN(g) && !Number.isNaN(b)) return [r, g, b];
    } else if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      if (!Number.isNaN(r) && !Number.isNaN(g) && !Number.isNaN(b)) return [r, g, b];
    }
    return fallback;
  }
  const m = /^rgba?\(\s*([+-]?[\d.]+)\s*[,\s]\s*([+-]?[\d.]+)\s*[,\s]\s*([+-]?[\d.]+)/i.exec(s);
  if (m) {
    const r = Number(m[1]);
    const g = Number(m[2]);
    const b = Number(m[3]);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [clamp255(r), clamp255(g), clamp255(b)];
    }
  }
  return fallback;
}

const FALLBACK_LIGHT: ThemePalette = {
  bgElev: [255, 255, 255],
  text: [29, 28, 26],
  a: [47, 111, 228],
  b: [232, 104, 47],
  bad: [214, 58, 74],
  good: [22, 160, 109],
  faint: [143, 139, 130],
};

/**
 * Read the current theme's canvas colours from `:root` at most once per theme key across the entire app,
 * avoiding per-canvas `getComputedStyle()` style flushes on theme changes.
 */
export function getThemePalette(theme: Theme): ThemePalette {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return FALLBACK_LIGHT;
  }
  const dom = document.documentElement.dataset.theme ?? '';
  const darkMq = typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-color-scheme: dark)').matches;
  const key = `${theme}|${dom}|${darkMq ? 1 : 0}`;
  if (paletteCache && paletteCacheKey === key) return paletteCache;
  const css = getComputedStyle(document.documentElement);
  const read = (name: string, fb: RGB) => parseCssColor(css.getPropertyValue(name), fb);
  paletteCache = {
    bgElev: read('--bg-elev', FALLBACK_LIGHT.bgElev),
    text: read('--text', FALLBACK_LIGHT.text),
    a: read('--c-a', FALLBACK_LIGHT.a),
    b: read('--c-b', FALLBACK_LIGHT.b),
    bad: read('--c-bad', FALLBACK_LIGHT.bad),
    good: read('--c-good', FALLBACK_LIGHT.good),
    faint: read('--text-faint', FALLBACK_LIGHT.faint),
  };
  paletteCacheKey = key;
  return paletteCache;
}
