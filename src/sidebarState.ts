// authored-by: Gemini Antigravity
/**
 * Persisted desktop sidebar collapse state (`localStorage` key `'nl-sidebar-collapsed'`).
 * Defaults to `false` (expanded). Applies on desktop viewports (`> 900px`); mobile
 * drawer navigation stays independent.
 */
import { useSyncExternalStore } from 'react';

const KEY = 'nl-sidebar-collapsed';

function load(): boolean {
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem(KEY) === '1';
  } catch {
    return false;
  }
}

let current: boolean = load();
const listeners = new Set<() => void>();

export function getSidebarCollapsed(): boolean {
  return current;
}

export function setSidebarCollapsed(next: boolean): void {
  if (next === current) return;
  current = next;
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(KEY, next ? '1' : '0');
  } catch {
    /* ignore storage write failures */
  }
  listeners.forEach((l) => l());
}

export function subscribeSidebarCollapsed(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useSidebarCollapsed(): {
  collapsed: boolean;
  setCollapsed: (next: boolean) => void;
  toggleCollapsed: () => void;
} {
  const collapsed = useSyncExternalStore(subscribeSidebarCollapsed, getSidebarCollapsed, getSidebarCollapsed);
  return {
    collapsed,
    setCollapsed: setSidebarCollapsed,
    toggleCollapsed: () => setSidebarCollapsed(!getSidebarCollapsed()),
  };
}
