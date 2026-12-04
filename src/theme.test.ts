// authored-by: Gemini Antigravity
import { describe, expect, it } from 'vitest';
import {
  endBoot,
  getBooting,
  getRain,
  getTheme,
  parseCssColor,
  setRain,
  setTheme,
  subscribeBooting,
  subscribeRain,
  subscribeTheme,
} from './theme';

describe('theme utilities and external store', () => {
  it('parses 3/6/8-digit hex and rgb/rgba strings with fallback', () => {
    const fb: [number, number, number] = [1, 2, 3];
    expect(parseCssColor('#1a2b3c', fb)).toEqual([26, 43, 60]);
    expect(parseCssColor(' #fff ', fb)).toEqual([255, 255, 255]);
    expect(parseCssColor('#abc', fb)).toEqual([170, 187, 204]);
    expect(parseCssColor('#10203080', fb)).toEqual([16, 32, 48]);
    expect(parseCssColor('rgb(47, 111, 228)', fb)).toEqual([47, 111, 228]);
    expect(parseCssColor('rgba(232, 104, 47, 0.5)', fb)).toEqual([232, 104, 47]);
    expect(parseCssColor('rgb(10 20 30 / 0.8)', fb)).toEqual([10, 20, 30]);
    expect(parseCssColor('rgb(300, -10, 127.6)', fb)).toEqual([255, 0, 128]);
    expect(parseCssColor('', fb)).toEqual(fb);
    expect(parseCssColor('not-a-color', fb)).toEqual(fb);
    expect(parseCssColor('#zz1122', fb)).toEqual(fb);
  });

  it('deduplicates theme/rain changes and manages matrix boot state', () => {
    setTheme('light');
    endBoot();
    setRain(true);

    let themeCalls = 0;
    let bootCalls = 0;
    let rainCalls = 0;
    const unsubTheme = subscribeTheme(() => themeCalls++);
    const unsubBoot = subscribeBooting(() => bootCalls++);
    const unsubRain = subscribeRain(() => rainCalls++);

    try {
      setTheme('light');
      expect(themeCalls).toBe(0);

      setTheme('dark');
      expect(getTheme()).toBe('dark');
      expect(getBooting()).toBe(false);
      expect(themeCalls).toBe(1);

      setTheme('dark');
      expect(themeCalls).toBe(1);

      setTheme('matrix');
      expect(getTheme()).toBe('matrix');
      expect(getBooting()).toBe(true);
      expect(themeCalls).toBe(2);
      expect(bootCalls).toBe(1);

      setTheme('matrix');
      expect(themeCalls).toBe(2);
      expect(bootCalls).toBe(1);

      // Switching away from matrix clears boot overlay immediately.
      setTheme('light');
      expect(getTheme()).toBe('light');
      expect(getBooting()).toBe(false);
      expect(themeCalls).toBe(3);
      expect(bootCalls).toBe(2);

      endBoot();
      expect(bootCalls).toBe(2);

      setRain(true);
      expect(rainCalls).toBe(0);
      setRain(false);
      expect(getRain()).toBe(false);
      expect(rainCalls).toBe(1);
      setRain(false);
      expect(rainCalls).toBe(1);
    } finally {
      unsubTheme();
      unsubBoot();
      unsubRain();
      setTheme('light');
      setRain(true);
      endBoot();
    }
  });
});
