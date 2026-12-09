// authored-by: Gemini Antigravity
import { afterEach, describe, expect, it } from 'vitest';
import { getSidebarCollapsed, setSidebarCollapsed, subscribeSidebarCollapsed } from './sidebarState';
import { computeVisibleRainCols } from './components/DigitalRain';

afterEach(() => {
  setSidebarCollapsed(false);
});

describe('sidebarState', () => {
  it('defaults to expanded (false), persists idempotently, and notifies subscribers only on changes', () => {
    expect(getSidebarCollapsed()).toBe(false);
    let calls = 0;
    const unsub = subscribeSidebarCollapsed(() => {
      calls += 1;
    });
    setSidebarCollapsed(false); // idempotent
    setSidebarCollapsed(true);
    expect(getSidebarCollapsed()).toBe(true);
    setSidebarCollapsed(true); // idempotent
    setSidebarCollapsed(false);
    expect(getSidebarCollapsed()).toBe(false);
    unsub();
    setSidebarCollapsed(true);
    expect(calls).toBe(2);
  });
});

describe('computeVisibleRainCols', () => {
  it('excludes sidebar and centers safe band around remaining space when sidebar is expanded', () => {
    const w = 1300;
    const cols = Math.ceil(w / 18);
    const vis = computeVisibleRainCols(w, cols, false);
    // Sidebar covers [0, 290], so columns with colR <= 290 are skipped
    expect(vis.some((c) => c * 18 + 18 <= 290)).toBe(false);
    // Center of remaining space is 290 + (1300 - 290)/2 = 795 -> safe band [405, 1185]
    expect(vis.some((c) => c * 18 >= 405 && c * 18 + 18 <= 1185)).toBe(false);
    // Left gutter between sidebar (290) and prose (405) should have rain columns
    expect(vis.some((c) => c * 18 >= 290 && c * 18 + 18 <= 405)).toBe(true);
    // Right gutter past 1185 should have rain columns
    expect(vis.some((c) => c * 18 >= 1185)).toBe(true);
  });

  it('fills both left and right gutters symmetrically around viewport center when sidebar is collapsed', () => {
    const w = 1300;
    const cols = Math.ceil(w / 18);
    const vis = computeVisibleRainCols(w, cols, true);
    // Center of viewport is 650 -> safe band [260, 1040]
    expect(vis.some((c) => c * 18 < 260)).toBe(true);
    expect(vis.some((c) => c * 18 >= 260 && c * 18 + 18 <= 1040)).toBe(false);
    expect(vis.some((c) => c * 18 >= 1040)).toBe(true);
  });

  it('produces identical columns at mobile width regardless of desktop collapse state', () => {
    const w = 390;
    const cols = Math.ceil(w / 18);
    expect(computeVisibleRainCols(w, cols, true)).toEqual(computeVisibleRainCols(w, cols, false));
  });
});
