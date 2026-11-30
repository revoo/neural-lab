// authored-by: Gemini Antigravity
import { useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { Widget } from '../../components/Widget';
import { LabShell, useLabProgress } from '../../components/LabShell';
import { LiveCode } from '../../components/LabJob';
import { useMachineLog } from '../../components/MachineLog';
import { ReplayControls } from '../../components/ReplayControls';
import { usePrefersReducedMotion, useReplay } from '../../components/motion';
import { Segmented, Slider } from '../../components/controls';
import {
  CONV_LAB_BRIEFS,
  KERNEL_PRESETS,
  LAB_EDGE_SCENE,
  PATCH_DIAG,
  PATCH_FLAT,
  PATCH_HORIZ,
  PATCH_VERT,
  TEST_IMAGES,
  compareDenseVsConvParams,
  conv2d,
  convLabExhaustive,
  convLabHint,
  droppedBorderPixels,
  evalDiagonalKernel,
  evalStackShape,
  evalVerticalKernel,
  outSize,
  patchAt,
  validStackShrinkage,
  verifyEquivariance,
  type ConvBriefId,
  type Grid,
  type Kernel3,
} from './conv';
import { convCodeLines } from './realCode';

function fmtK(v: number): string {
  if (Math.abs(v - 1 / 9) < 1e-4) return '1/9';
  return Number.isInteger(v) ? String(v) : v.toFixed(2);
}

/** Map signed activation to theme-safe CSS colour + opacity */
function actStyle(v: number, maxAbs: number): { background: string; color: string } {
  if (maxAbs < 1e-9 || Math.abs(v) < 1e-6) {
    return { background: 'var(--bg-sunken)', color: 'var(--text-muted)' };
  }
  const t = Math.min(1, Math.abs(v) / maxAbs);
  const pct = Math.round(14 + 66 * t);
  const base = v > 0 ? 'var(--c-a)' : 'var(--c-b)';
  return {
    background: `color-mix(in srgb, ${base} ${pct}%, var(--bg))`,
    color: t > 0.55 ? 'var(--bg)' : 'var(--text)',
  };
}

function actSvgFill(v: number, maxAbs: number): string {
  if (maxAbs < 1e-9 || Math.abs(v) < 1e-6) return 'var(--bg-sunken)';
  const t = Math.min(1, Math.abs(v) / maxAbs);
  const pct = Math.round(16 + 70 * t);
  const base = v > 0 ? 'var(--c-a)' : 'var(--c-b)';
  return `color-mix(in srgb, ${base} ${pct}%, var(--bg))`;
}

const STARTER_DRAW_GRID: Grid = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
  [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
  [0, 0, 1, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 1, 1, 0, 1, 1, 0, 0, 0],
  [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
  [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

// ------------------------------------------------------------------ 1. Sliding-Window Kernel Explorer

export function SlidingKernelWidget() {
  const [imgId, setImgId] = useState<string>(TEST_IMAGES[0].id);
  const [customGrid, setCustomGrid] = useState<Grid>(() => STARTER_DRAW_GRID.map((r) => [...r]));
  const [presetId, setPresetId] = useState<string>('sobel-x');
  const [kernel, setKernel] = useState<Kernel3>(KERNEL_PRESETS[0].kernel);
  const [sel, setSel] = useState<[number, number]>([4, 1]);
  const [paintVal, setPaintVal] = useState<0 | 1 | null>(null);
  const reduced = usePrefersReducedMotion();

  // Scan frames 0..99 map to (r, c) = (floor(i/10), i%10)
  const replay = useReplay(99, 70, imgId, false);
  const prevReplayI = useRef(replay.i);
  useEffect(() => {
    if (replay.i !== prevReplayI.current) {
      prevReplayI.current = replay.i;
      setSel([Math.floor(replay.i / 10), replay.i % 10]);
    }
  }, [replay.i]);

  const activeGrid = useMemo(
    () => (imgId === 'custom' ? customGrid : (TEST_IMAGES.find((i) => i.id === imgId) ?? TEST_IMAGES[0]).grid),
    [imgId, customGrid],
  );
  const out = useMemo(() => conv2d(activeGrid, kernel, 1, 1), [activeGrid, kernel]);
  const patch = useMemo(() => patchAt(activeGrid, sel[0], sel[1], 1, 1, 3), [activeGrid, sel]);

  const products = useMemo(
    () => patch.map((row, u) => row.map((px, v) => px * kernel[u][v])),
    [patch, kernel],
  );

  const maxAbs = useMemo(() => {
    let m = 0;
    for (const row of out) for (const v of row) if (Math.abs(v) > m) m = Math.abs(v);
    return m || 1;
  }, [out]);

  const maxProdAbs = useMemo(() => {
    let m = 0;
    for (const row of products) for (const v of row) if (Math.abs(v) > m) m = Math.abs(v);
    return m || 1;
  }, [products]);

  const selectPreset = (id: string) => {
    setPresetId(id);
    const p = KERNEL_PRESETS.find((k) => k.id === id);
    if (p) setKernel(p.kernel.map((r) => [...r]) as Kernel3);
  };

  const cycleCell = (kr: number, kc: number) => {
    const vals = [-2, -1, 0, 1, 2];
    setPresetId('custom');
    setKernel((prev) => {
      const next = prev.map((r) => [...r]) as Kernel3;
      const cur = Math.round(next[kr][kc]);
      const idx = vals.indexOf(cur);
      next[kr][kc] = vals[(idx + 1) % vals.length];
      return next;
    });
  };

  const pickCell = (r: number, c: number) => {
    setSel([r, c]);
    const nextIdx = r * 10 + c;
    prevReplayI.current = nextIdx;
    replay.seek(nextIdx);
  };

  const cellFromSvg = (e: RPointerEvent<SVGSVGElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    const c = Math.max(0, Math.min(9, Math.floor(((e.clientX - rect.left) / rect.width) * 10)));
    const r = Math.max(0, Math.min(9, Math.floor(((e.clientY - rect.top) / rect.height) * 10)));
    return [r, c];
  };

  const paintAt = (r: number, c: number, val: 0 | 1) => {
    setCustomGrid((prev) => {
      if (prev[r][c] === val) return prev;
      const next = prev.map((row) => [...row]);
      next[r][c] = val;
      return next;
    });
  };

  const onInputDown = (e: RPointerEvent<SVGSVGElement>) => {
    const [r, c] = cellFromSvg(e);
    if (imgId === 'custom') {
      e.currentTarget.setPointerCapture(e.pointerId);
      const nextVal: 0 | 1 = customGrid[r][c] > 0.5 ? 0 : 1;
      setPaintVal(nextVal);
      paintAt(r, c, nextVal);
    } else {
      pickCell(r, c);
    }
  };

  const onInputMove = (e: RPointerEvent<SVGSVGElement>) => {
    if (imgId !== 'custom' || paintVal === null) return;
    const [r, c] = cellFromSvg(e);
    paintAt(r, c, paintVal);
  };

  const onInputUp = () => setPaintVal(null);

  const presetDesc = KERNEL_PRESETS.find((k) => k.id === presetId)?.desc ?? 'Custom kernel — click any of the 9 kernel weights to cycle through −2, −1, 0, +1, +2.';
  const outVal = out[sel[0]][sel[1]];

  return (
    <Widget
      title="Slide a 3×3 kernel across an image — and watch every dot product"
      wide
      caption={
        <>
          Press <strong>Scan 10×10</strong> to glide the <code>3×3</code> lens across the image, or click any cell in the <strong>Feature map</strong> (right) to inspect its <code>patch × weight</code> product grid and sum. Blue = positive, orange = negative. Try <strong>Draw your own 10×10</strong> to sketch pixels by dragging directly on the input grid.
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'flex-end', marginBottom: 10 }}>
        <Segmented
          label="Input image"
          value={imgId}
          onChange={setImgId}
          options={[
            ...TEST_IMAGES.map((i) => ({ value: i.id, label: i.name })),
            { value: 'custom', label: 'Draw your own 10×10' },
          ]}
        />
        {imgId === 'custom' && (
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" className="btn small" onClick={() => setCustomGrid(Array.from({ length: 10 }, () => new Array(10).fill(0)))}>
              Clear
            </button>
            <button type="button" className="btn small" onClick={() => setCustomGrid(STARTER_DRAW_GRID.map((r) => [...r]))}>
              Starter shape
            </button>
          </div>
        )}
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
        {KERNEL_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className="btn"
            style={{
              fontSize: 12.5,
              padding: '4px 9px',
              borderColor: presetId === p.id ? 'var(--accent)' : 'var(--border)',
              background: presetId === p.id ? 'var(--bg-sunken)' : 'transparent',
              fontWeight: presetId === p.id ? 600 : 400,
            }}
            onClick={() => selectPreset(p.id)}
          >
            {p.name}
          </button>
        ))}
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', marginBottom: 12 }}>
        <button
          type="button"
          className="btn small primary"
          onClick={() => {
            if (replay.playing) replay.pause();
            else {
              if (replay.i >= replay.frames) replay.reset();
              replay.play();
            }
          }}
        >
          {replay.playing ? '❚❚ Pause scan' : '▶ Scan 10×10'}
        </button>
        <div style={{ flex: '1 1 220px' }}>
          <ReplayControls r={replay} label="cell" />
        </div>
        <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
          Window ({sel[0]}, {sel[1]})
        </span>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'center' }}>
        {/* Input 10x10 SVG with smoothly gliding 3x3 lens */}
        <div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>
            {imgId === 'custom' ? 'Draw on 10×10 input (drag to paint)' : 'Input (10×10, pad=1)'}
          </div>
          <svg
            viewBox="0 0 220 220"
            width={220}
            height={220}
            style={{
              borderRadius: 6,
              border: '1px solid var(--border)',
              background: 'var(--bg-sunken)',
              display: 'block',
              touchAction: imgId === 'custom' ? 'none' : 'auto',
              cursor: imgId === 'custom' ? 'crosshair' : 'pointer',
            }}
            onPointerDown={onInputDown}
            onPointerMove={onInputMove}
            onPointerUp={onInputUp}
            onPointerCancel={onInputUp}
            role="img"
            aria-label="10 by 10 input grid with sliding 3 by 3 convolution lens"
          >
            <defs>
              <clipPath id="conv-in-clip">
                <rect x={0} y={0} width={220} height={220} rx={6} />
              </clipPath>
            </defs>
            {activeGrid.map((row, r) =>
              row.map((v, c) => (
                <g key={`${r}-${c}`}>
                  <rect
                    x={c * 22 + 0.5}
                    y={r * 22 + 0.5}
                    width={21}
                    height={21}
                    fill={v > 0.5 ? 'var(--text)' : 'var(--bg)'}
                    stroke="var(--border)"
                    strokeWidth={0.5}
                  />
                  <text
                    x={c * 22 + 11}
                    y={r * 22 + 14.5}
                    fontSize={9.5}
                    fontFamily="var(--mono)"
                    textAnchor="middle"
                    fill={v > 0.5 ? 'var(--bg)' : 'var(--text-muted)'}
                  >
                    {v}
                  </text>
                </g>
              )),
            )}
            {/* Smoothly sliding 3x3 translucent lens */}
            <g clipPath="url(#conv-in-clip)" pointerEvents="none">
              <rect
                x={(sel[1] - 1) * 22}
                y={(sel[0] - 1) * 22}
                width={66}
                height={66}
                fill="var(--c-a)"
                fillOpacity={0.22}
                stroke="var(--accent)"
                strokeWidth={2.5}
                style={{ transition: reduced ? 'none' : 'x 65ms linear, y 65ms linear' }}
              />
              <rect
                x={sel[1] * 22}
                y={sel[0] * 22}
                width={22}
                height={22}
                fill="none"
                stroke="var(--c-a)"
                strokeWidth={2}
                style={{ transition: reduced ? 'none' : 'x 65ms linear, y 65ms linear' }}
              />
            </g>
          </svg>
        </div>

        {/* Middle: projection rays -> editable 3x3 kernel + live 3x3 element-wise product grid */}
        <div style={{ flex: '1 1 255px', minWidth: 245 }}>
          <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', alignItems: 'center', marginBottom: 8 }}>
            <div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>3×3 Kernel (click to edit)</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 42px)', gap: 4 }}>
                {kernel.map((row, kr) =>
                  row.map((w, kc) => (
                    <button
                      key={`${kr}-${kc}`}
                      type="button"
                      onClick={() => cycleCell(kr, kc)}
                      style={{
                        height: 36,
                        borderRadius: 6,
                        border: '1px solid var(--border)',
                        ...actStyle(w, 2),
                        fontFamily: 'var(--mono)',
                        fontSize: 12.5,
                        fontWeight: 600,
                        cursor: 'pointer',
                      }}
                    >
                      {fmtK(w)}
                    </button>
                  )),
                )}
              </div>
            </div>

            <div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>3×3 Products (patch × W)</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 44px)', gap: 4 }}>
                {products.map((row, u) =>
                  row.map((prod, v) => (
                    <div
                      key={`${u}-${v}`}
                      style={{
                        height: 36,
                        borderRadius: 6,
                        border: '1px solid var(--border)',
                        ...actStyle(prod, maxProdAbs),
                        fontFamily: 'var(--mono)',
                        fontSize: 11,
                        fontWeight: 700,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}
                      title={`${patch[u][v]} × ${fmtK(kernel[u][v])} = ${prod.toFixed(2)}`}
                    >
                      {Math.abs(prod) < 1e-4 ? '0' : Number.isInteger(prod) ? (prod > 0 ? `+${prod}` : prod) : prod.toFixed(1)}
                    </div>
                  )),
                )}
              </div>
            </div>
          </div>

          {/* SVG projection rays converging the 9 products into the output pixel */}
          <svg viewBox="0 0 260 54" style={{ width: '100%', maxWidth: 280, height: 'auto', display: 'block', marginBottom: 6 }} aria-hidden="true">
            <text x={112} y={12} fontSize={10.5} fontFamily="var(--mono)" fill="var(--text-muted)" textAnchor="middle">
              Σ 9 products → Y[{sel[0]}, {sel[1]}]
            </text>
            <line x1={12} y1={21} x2={215} y2={35} stroke="var(--accent)" strokeWidth={1.3} strokeOpacity={0.45} strokeDasharray="3 2" />
            <line x1={12} y1={35} x2={215} y2={35} stroke="var(--c-a)" strokeWidth={1.8} strokeOpacity={0.6} />
            <line x1={12} y1={49} x2={215} y2={35} stroke="var(--accent)" strokeWidth={1.3} strokeOpacity={0.45} strokeDasharray="3 2" />
            <rect x={214} y={20} width={36} height={30} rx={6} fill={actSvgFill(outVal, maxAbs)} stroke="var(--accent)" strokeWidth={2} />
            <text x={232} y={39} fontSize={11.5} fontFamily="var(--mono)" fontWeight={700} fill="var(--text)" textAnchor="middle">
              {outVal.toFixed(1)}
            </text>
          </svg>

          <div style={{ padding: '7px 10px', borderRadius: 8, border: '1px solid var(--border)', background: 'var(--bg-sunken)', fontSize: 12, fontFamily: 'var(--mono)', lineHeight: 1.5 }}>
            <div>
              Sum at <code>({sel[0]}, {sel[1]})</code> ={' '}
              <strong style={{ color: outVal > 0 ? 'var(--c-a)' : outVal < 0 ? 'var(--c-b)' : 'var(--text)' }}>{outVal.toFixed(2)}</strong>
            </div>
            <div style={{ color: 'var(--text-muted)', fontSize: 11 }}>
              Patch active: {patch.flat().filter((x) => x > 0).length}/9 · Kernel sum: {kernel.flat().reduce((a, b) => a + b, 0).toFixed(2)}
            </div>
          </div>
        </div>

        {/* Output 10x10 feature map */}
        <div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Feature map (10×10, click cell)</div>
          <svg
            viewBox="0 0 220 220"
            width={220}
            height={220}
            style={{ borderRadius: 6, border: '1px solid var(--border)', background: 'var(--bg-sunken)', display: 'block', cursor: 'pointer' }}
            onPointerDown={(e) => {
              const [r, c] = cellFromSvg(e);
              pickCell(r, c);
            }}
            role="img"
            aria-label="10 by 10 output feature map"
          >
            {out.map((row, r) =>
              row.map((v, c) => {
                const isSel = r === sel[0] && c === sel[1];
                const t = maxAbs > 1e-9 ? Math.min(1, Math.abs(v) / maxAbs) : 0;
                return (
                  <g key={`${r}-${c}`}>
                    <rect
                      x={c * 22 + 0.5}
                      y={r * 22 + 0.5}
                      width={21}
                      height={21}
                      fill={actSvgFill(v, maxAbs)}
                      stroke={isSel ? 'var(--accent)' : 'var(--border)'}
                      strokeWidth={isSel ? 2.4 : 0.4}
                    />
                    <text
                      x={c * 22 + 11}
                      y={r * 22 + 14.5}
                      fontSize={9}
                      fontFamily="var(--mono)"
                      textAnchor="middle"
                      fontWeight={isSel ? 700 : 500}
                      fill={t > 0.55 ? 'var(--bg)' : 'var(--text)'}
                    >
                      {Math.abs(v) < 0.05 ? '0' : Number.isInteger(v) ? v : v.toFixed(1)}
                    </text>
                  </g>
                );
              }),
            )}
          </svg>
        </div>
      </div>

      <div style={{ fontSize: 13, color: 'var(--text-muted)', marginTop: 10 }}>{presetDesc}</div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 2. Padding, Stride & Output Geometry

export function PadStrideWidget() {
  const [h, setH] = useState<number>(8);
  const [k, setK] = useState<number>(3);
  const [pad, setPad] = useState<number>(1);
  const [stride, setStride] = useState<number>(2);

  const outH = outSize(h, k, pad, stride);
  const dropped = droppedBorderPixels(h, k, pad, stride);
  const paddedSize = h + 2 * pad;
  const shrink = useMemo(() => validStackShrinkage(12, 5, 3), []);

  return (
    <Widget
      title="Padding, stride, and why even sizes drop a border pixel"
      wide
      caption={
        <>
          Adjust input size <code>H</code>, kernel <code>K</code>, zero-padding <code>P</code>, and stride <code>S</code>. The dashed outer ring is zero-padding; blue = first window; orange = second window (shifted by <code>S</code>). Notice that with <code>H = 8, K = 3, P = 1, S = 2</code>, <code>(8 + 2 − 3) mod 2 = 1</code>, so the last padded column is silently dropped! Switch <code>H</code> to <code>9</code> (odd) and dropped pixels hit <strong>0</strong>.
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'flex-end', marginBottom: 12 }}>
        <div style={{ flex: '1 1 150px' }}>
          <Slider label="Input size" value={h} min={5} max={12} step={1} onChange={setH} format={(v) => `${v}×${v}`} />
        </div>
        <Segmented
          label="Kernel"
          value={k}
          onChange={setK}
          options={[
            { value: 1, label: '1×1' },
            { value: 3, label: '3×3' },
            { value: 5, label: '5×5' },
          ]}
        />
        <Segmented
          label="Padding"
          value={pad}
          onChange={setPad}
          options={[
            { value: 0, label: '0 (valid)' },
            { value: 1, label: '1' },
            { value: 2, label: '2' },
          ]}
        />
        <Segmented
          label="Stride"
          value={stride}
          onChange={setStride}
          options={[
            { value: 1, label: '1' },
            { value: 2, label: '2' },
            { value: 3, label: '3' },
          ]}
        />
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'center' }}>
        {/* 1D-extended 2D top row visual showing padded strip + window 0 + window 1 + dropped tail */}
        <div style={{ flex: '1 1 260px' }}>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 6 }}>
            Padded row ({paddedSize} cells: {pad} pad + {h} input + {pad} pad)
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 2, marginBottom: 8 }}>
            {Array.from({ length: paddedSize }, (_, idx) => {
              const isPad = idx < pad || idx >= pad + h;
              const inWin0 = idx < k;
              const inWin1 = outH >= 2 && idx >= stride && idx < stride + k;
              const isDropped = idx >= (outH - 1) * stride + k;
              return (
                <div
                  key={idx}
                  style={{
                    width: 24,
                    height: 24,
                    borderRadius: 4,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontSize: 11,
                    fontFamily: 'var(--mono)',
                    border: isPad ? '1px dashed var(--text-muted)' : '1px solid var(--border)',
                    background: isDropped
                      ? 'color-mix(in srgb, var(--c-bad) 25%, var(--bg))'
                      : inWin0 && inWin1
                        ? 'color-mix(in srgb, var(--accent) 30%, var(--bg))'
                        : inWin0
                          ? 'color-mix(in srgb, var(--c-a) 28%, var(--bg))'
                          : inWin1
                            ? 'color-mix(in srgb, var(--c-b) 28%, var(--bg))'
                            : 'var(--bg-sunken)',
                    color: isDropped ? 'var(--c-bad)' : 'var(--text)',
                  }}
                >
                  {isPad ? '0' : idx - pad}
                </div>
              );
            })}
          </div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', gap: 12, flexWrap: 'wrap' }}>
            <span style={{ color: 'var(--c-a)' }}>■ Window 0</span>
            <span style={{ color: 'var(--c-b)' }}>■ Window 1 (shift +{stride})</span>
            {dropped > 0 && <span style={{ color: 'var(--c-bad)' }}>■ Dropped border ({dropped} px)</span>}
          </div>
        </div>

        <div className="readouts" style={{ flex: '1 1 250px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(115px, 1fr))', gap: 8, margin: 0 }}>
          <div className="readout">
            <div className="readout-label">Output shape</div>
            <div className="readout-value" style={{ color: 'var(--accent)' }}>{outH}×{outH}</div>
          </div>
          <div className="readout">
            <div className="readout-label">Dropped px/side</div>
            <div className="readout-value" style={{ color: dropped === 0 ? 'var(--c-good)' : 'var(--c-bad)' }}>{dropped}</div>
          </div>
          <div className="readout">
            <div className="readout-label">5 valid 3×3s on 12×12</div>
            <div className="readout-value" style={{ fontSize: 14 }}>→ {shrink.validH}×{shrink.validH} ({(100 * shrink.pixelLoss).toFixed(1)}% lost)</div>
          </div>
        </div>
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 3. Translation Equivariance & Parameter Sharing

export function EquivarianceWidget() {
  const [cx, setCx] = useState<number>(3);
  const [cy, setCy] = useState<number>(3);
  const [dragging, setDragging] = useState(false);

  const res = useMemo(() => verifyEquivariance(cx, cy), [cx, cy]);
  const params = useMemo(() => compareDenseVsConvParams(224, 224, 3, 32, 3), []);

  const moveToPointer = (e: RPointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const c = Math.max(1, Math.min(7, Math.floor(((e.clientX - rect.left) / rect.width) * 9)));
    const r = Math.max(1, Math.min(7, Math.floor(((e.clientY - rect.top) / rect.height) * 9)));
    setCx(c);
    setCy(r);
  };

  return (
    <Widget
      title="Translation equivariance & the 270-million-times parameter discount"
      wide
      caption={
        <>
          Click or drag the cross directly on the <code>9×9</code> input grid. Because the exact same 9 kernel weights scan every location, shifting the input by <code>(Δr, Δc) = ({cy - 3 >= 0 ? `+${cy - 3}` : cy - 3}, {cx - 3 >= 0 ? `+${cx - 3}` : cx - 3})</code> shifts the activation peak (<strong>+5</strong>) to the exact same coordinates <code>({res.peakR}, {res.peakC})</code>.
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', marginBottom: 12 }}>
        <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>Drag cross on grid or nudge:</span>
        <div style={{ display: 'flex', gap: 4 }}>
          <button type="button" className="btn small" aria-label="Move cross left" onClick={() => setCx((v) => Math.max(1, v - 1))}>←</button>
          <button type="button" className="btn small" aria-label="Move cross up" onClick={() => setCy((v) => Math.max(1, v - 1))}>↑</button>
          <button type="button" className="btn small" aria-label="Move cross down" onClick={() => setCy((v) => Math.min(7, v + 1))}>↓</button>
          <button type="button" className="btn small" aria-label="Move cross right" onClick={() => setCx((v) => Math.min(7, v + 1))}>→</button>
        </div>
        <span className="mono" style={{ fontSize: 12, color: 'var(--accent)', fontWeight: 600 }}>
          centre = ({cy}, {cx}) · shift from (3, 3) = ({cy - 3 >= 0 ? `+${cy - 3}` : cy - 3}, {cx - 3 >= 0 ? `+${cx - 3}` : cx - 3})
        </span>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'center' }}>
        <div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Input cross at ({cy}, {cx}) — drag me</div>
          <svg
            viewBox="0 0 198 198"
            width={198}
            height={198}
            style={{
              borderRadius: 6,
              border: '1px solid var(--border)',
              background: 'var(--bg-sunken)',
              display: 'block',
              touchAction: 'none',
              cursor: dragging ? 'grabbing' : 'grab',
            }}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
              moveToPointer(e);
            }}
            onPointerMove={(e) => {
              if (dragging) moveToPointer(e);
            }}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
            role="img"
            aria-label="9 by 9 draggable cross input grid"
          >
            {res.img.map((row, r) =>
              row.map((v, c) => (
                <rect
                  key={`${r}-${c}`}
                  x={c * 22 + 0.5}
                  y={r * 22 + 0.5}
                  width={21}
                  height={21}
                  fill={v ? 'var(--c-a)' : 'var(--bg)'}
                  stroke="var(--border)"
                  strokeWidth={0.5}
                />
              )),
            )}
            <circle cx={cx * 22 + 11} cy={cy * 22 + 11} r={8} fill="none" stroke="var(--accent)" strokeWidth={2} pointerEvents="none" />
          </svg>
        </div>

        <div style={{ fontSize: 20, color: 'var(--text-muted)' }}>→</div>

        <div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Cross-detector feature map</div>
          <svg
            viewBox="0 0 198 198"
            width={198}
            height={198}
            style={{ borderRadius: 6, border: '1px solid var(--border)', background: 'var(--bg-sunken)', display: 'block' }}
            role="img"
            aria-label="9 by 9 cross-detector output feature map"
          >
            {res.feat.map((row, r) =>
              row.map((v, c) => {
                const isPeak = r === res.peakR && c === res.peakC;
                return (
                  <g key={`${r}-${c}`}>
                    <rect
                      x={c * 22 + 0.5}
                      y={r * 22 + 0.5}
                      width={21}
                      height={21}
                      fill={actSvgFill(v, 5)}
                      stroke={isPeak ? 'var(--accent)' : 'var(--border)'}
                      strokeWidth={isPeak ? 2.4 : 0.5}
                    />
                    {v > 0 && (
                      <text
                        x={c * 22 + 11}
                        y={r * 22 + 14.5}
                        fontSize={10}
                        fontFamily="var(--mono)"
                        fontWeight={isPeak ? 700 : 500}
                        fill={v >= 3 ? 'var(--bg)' : 'var(--text)'}
                        textAnchor="middle"
                      >
                        {v}
                      </text>
                    )}
                  </g>
                );
              }),
            )}
          </svg>
        </div>

        <div className="readouts" style={{ flex: '1 1 220px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 8, margin: 0 }}>
          <div className="readout">
            <div className="readout-label">Peak location</div>
            <div className="readout-value" style={{ color: 'var(--c-good)' }}>({res.peakR}, {res.peakC}) = +{res.peakVal}</div>
          </div>
          <div className="readout">
            <div className="readout-label">Dense 224²×3 → 32ch</div>
            <div className="readout-value" style={{ color: 'var(--c-bad)', fontSize: 15 }}>241.7 B params</div>
          </div>
          <div className="readout">
            <div className="readout-label">3×3 Conv 3 → 32ch</div>
            <div className="readout-value" style={{ color: 'var(--c-good)', fontSize: 15 }}>{params.convParams} params</div>
          </div>
        </div>
      </div>
    </Widget>
  );
}

// ------------------------------------------------------------------ 4. Lab: Design the Kernel

type ConvLabState = {
  vertW: number[];
  diagW: number[];
  k: 3 | 5;
  pad: 0 | 1 | 2;
  stride: 1 | 2;
  solved: Record<ConvBriefId, boolean>;
};

const CLAB_KEY = 'nl-conv-lab-v1';
const CLAB_DEFAULT: ConvLabState = {
  vertW: [0, 0, 0, -1, 0, 1, 0, 0, 0],
  diagW: [0, 0, 0, 0, 0, 0, 0, 0, 0],
  k: 3,
  pad: 0,
  stride: 2,
  solved: { vertical: false, diagonal: false, 'stack-shape': false },
};

function loadConvLab(): ConvLabState {
  try {
    const raw = localStorage.getItem(CLAB_KEY);
    if (!raw) return CLAB_DEFAULT;
    const p = JSON.parse(raw);
    return { ...CLAB_DEFAULT, ...p, solved: { ...CLAB_DEFAULT.solved, ...(p.solved ?? {}) } };
  } catch {
    return CLAB_DEFAULT;
  }
}

function seedConvProgress() {
  const old = loadConvLab();
  const solved: Record<string, boolean> = {};
  for (const b of CONV_LAB_BRIEFS) {
    if (old.solved[b.id]) solved[b.id] = true;
  }
  return { solved, optimal: {} };
}

function toKernel3(arr: readonly number[]): Kernel3 {
  return [
    [arr[0], arr[1], arr[2]],
    [arr[3], arr[4], arr[5]],
    [arr[6], arr[7], arr[8]],
  ];
}

function dotPatch(w: readonly number[], p: readonly number[]) {
  let s = 0;
  for (let i = 0; i < 9; i++) s += w[i] * p[i];
  return s;
}

export function KernelDesignLab() {
  const [briefIdx, setBriefIdx] = useState(0);
  const [st, setSt] = useState<ConvLabState>(loadConvLab);
  const progress = useLabProgress('nl-conv-lab-v1-shell', seedConvProgress);
  const log = useMachineLog();

  useEffect(() => {
    try {
      localStorage.setItem(CLAB_KEY, JSON.stringify(st));
    } catch {
      /* ignore */
    }
  }, [st]);

  const brief = CONV_LAB_BRIEFS[briefIdx];
  const briefId = brief.id;

  const vRes = useMemo(() => evalVerticalKernel(st.vertW), [st.vertW]);
  const dRes = useMemo(() => evalDiagonalKernel(st.diagW), [st.diagW]);
  const sRes = useMemo(() => evalStackShape(st.k, st.pad, st.stride), [st.k, st.pad, st.stride]);
  const exhaust = useMemo(() => convLabExhaustive(briefId), [briefId]);

  const curPass = briefId === 'vertical' ? vRes.pass : briefId === 'diagonal' ? dRes.pass : sRes.pass;
  const curOpt =
    curPass &&
    (briefId === 'vertical' ? vRes.nnz === 4 : briefId === 'diagonal' ? dRes.diag === 3 : sRes.weightsPerFilter === 18);

  useEffect(() => {
    if (curPass && !st.solved[briefId]) {
      setSt((p) => ({ ...p, solved: { ...p.solved, [briefId]: true } }));
    }
  }, [curPass, briefId, st.solved]);

  const activeKernel = briefId === 'vertical' ? st.vertW : st.diagW;

  // Live 10x10 feature map of the learner's 3x3 kernel convolved (pad=1) over LAB_EDGE_SCENE
  const sceneMap = useMemo(() => {
    if (briefId === 'stack-shape') return null;
    const out = conv2d(LAB_EDGE_SCENE, toKernel3(activeKernel), 1, 1);
    let maxAbs = 1;
    for (const row of out) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
    return { out, maxAbs };
  }, [briefId, activeKernel]);

  const cycleLabWeight = (which: 'vertW' | 'diagW', idx: number) => {
    const arr = [...st[which]];
    const nextVal = arr[idx] === -1 ? 0 : arr[idx] === 0 ? 1 : -1;
    arr[idx] = nextVal;
    const next = { ...st, [which]: arr };
    setSt(next);
    const r = Math.floor(idx / 3);
    const c = idx % 3;
    if (which === 'vertW') {
      const ev = evalVerticalKernel(arr);
      log.push(
        `cell(${r},${c})→${nextVal > 0 ? '+1' : nextVal} · flat=${ev.flat} horiz=${ev.horiz} vert=+${ev.vertPeak} nnz=${ev.nnz} ${ev.pass ? '✓' : '✗'}`,
        ev.pass ? 'good' : 'info',
      );
    } else {
      const ev = evalDiagonalKernel(arr);
      log.push(
        `cell(${r},${c})→${nextVal > 0 ? '+1' : nextVal} · flat=${ev.flat} V/H=${ev.vert}/${ev.horiz} diag=${ev.diag >= 0 ? `+${ev.diag}` : ev.diag} ${ev.pass ? '✓' : '✗'}`,
        ev.pass ? 'good' : 'info',
      );
    }
  };

  const updateStack = (patch: Partial<Pick<ConvLabState, 'k' | 'pad' | 'stride'>>) => {
    const next = { ...st, ...patch };
    setSt(next);
    const r = evalStackShape(next.k, next.pad, next.stride);
    log.push(
      `K=${next.k} P=${next.pad} S=${next.stride} → 17→${r.h1}→${r.h2} · drops (${r.drop1},${r.drop2}) · ${r.weightsPerFilter} w/filter ${r.pass ? '✓' : '✗'}`,
      r.pass ? 'good' : 'info',
    );
  };

  const resetBrief = () => {
    if (briefId === 'vertical') setSt((p) => ({ ...p, vertW: [...CLAB_DEFAULT.vertW] }));
    else if (briefId === 'diagonal') setSt((p) => ({ ...p, diagW: [...CLAB_DEFAULT.diagW] }));
    else updateStack({ k: 3, pad: 0, stride: 2 });
  };

  const liveCode = useMemo(() => convCodeLines(briefId, st), [briefId, st]);
  const shellBriefs = useMemo(
    () => CONV_LAB_BRIEFS.map((b, i) => ({ id: b.id, tab: `Brief ${i + 1}`, title: b.title, text: b.story })),
    [],
  );

  const renderTernaryEditor = (which: 'vertW' | 'diagW', arr: number[]) => (
    <div>
      <div className="field-label" style={{ marginBottom: 6 }}>Your 3×3 kernel (click to cycle −1 → 0 → +1)</div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 52px)', gap: 5 }}>
        {arr.map((w, idx) => (
          <button
            key={idx}
            type="button"
            onClick={() => cycleLabWeight(which, idx)}
            style={{
              height: 46,
              borderRadius: 6,
              border: '1px solid var(--border)',
              ...actStyle(w, 1),
              fontFamily: 'var(--font-mono)',
              fontSize: 15,
              fontWeight: 700,
              cursor: 'pointer',
            }}
          >
            {w > 0 ? '+1' : String(w)}
          </button>
        ))}
      </div>
    </div>
  );

  const renderPatchCard = (label: string, patch: number[], val: number, ok: boolean, rule: string) => (
    <div
      style={{
        padding: '7px 8px',
        borderRadius: 7,
        border: `1.5px solid ${ok ? 'var(--c-good)' : 'var(--c-bad)'}`,
        background: 'var(--bg)',
        display: 'grid',
        gap: 4,
        justifyItems: 'center',
      }}
    >
      <div style={{ fontSize: 11, fontWeight: 600 }}>{label}</div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 13px)', gap: 1.5 }}>
        {patch.map((px, i) => (
          <div
            key={i}
            style={{
              width: 13,
              height: 13,
              borderRadius: 2,
              background: px === 1 ? 'var(--text)' : 'var(--bg-sunken)',
              border: '1px solid var(--border)',
              opacity: px === 1 ? 0.85 : 1,
            }}
          />
        ))}
      </div>
      <div className="mono" style={{ fontSize: 12, fontWeight: 700, color: ok ? 'var(--c-good)' : 'var(--c-bad)' }}>
        {val > 0 ? `+${val}` : val} {ok ? '✓' : '✗'}
      </div>
      <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>{rule}</div>
    </div>
  );

  const statusNode =
    briefId === 'vertical' ? (
      vRes.pass ? (
        <>
          <strong>{curOpt ? 'Optimal — 4 non-zero weights (proven minimum)!' : 'Passing vertical-edge kernel!'}</strong>{' '}
          Peak +{vRes.vertPeak} · flat 0 · horiz leak 0 · {vRes.nnz} non-zero weights.{' '}
          {!curOpt && 'Optional: can you zero out extra weights down to 4 non-zeros and still pass?'}
        </>
      ) : (
        <>
          <strong>Not yet.</strong> Flat sum {vRes.flat} (= 0) · horiz leak {vRes.horiz} (= 0) · vert peak +{vRes.vertPeak} (≥ +2). Watch the patch responses and 10×10 feature map update live as you click cells.
        </>
      )
    ) : briefId === 'diagonal' ? (
      dRes.pass ? (
        <>
          <strong>{curOpt ? 'Optimal — maximum +3 diagonal response!' : 'Passing 45° diagonal-edge kernel!'}</strong>{' '}
          Diag +{dRes.diag} · flat 0 · V/H leak {dRes.vert}/{dRes.horiz}.{' '}
          {!curOpt && 'Optional: can you push the diagonal response all the way to +3 while keeping V/H leak ≤ 1?'}
        </>
      ) : (
        <>
          <strong>Not yet.</strong> Flat {dRes.flat} (= 0) · V/H leak {dRes.vert}/{dRes.horiz} (≤ 1) · diag {dRes.diag >= 0 ? `+${dRes.diag}` : dRes.diag} (≥ +2).
        </>
      )
    ) : sRes.pass ? (
      <>
        <strong>{curOpt ? 'Optimal — 18 weights/filter!' : 'Passing zero-drop stack!'}</strong> 17 → {sRes.h1} → {sRes.h2} with 0 dropped border pixels ({sRes.weightsPerFilter} weights/filter).{' '}
        {!curOpt && 'Optional: can you hit 17 → 9 → 5 with fewer weights per filter?'}
      </>
    ) : (
      <>
        <strong>Not yet.</strong> Shape 17 → {sRes.h1} → {sRes.h2} (target 5) · dropped border pixels L1={sRes.drop1}, L2={sRes.drop2} (need 0, 0).
      </>
    );

  const revealContent = (
    <div style={{ display: 'grid', gap: 8 }}>
      <div style={{ fontSize: 13.5, lineHeight: 1.55 }}>
        Exhaustive check of all <strong>{exhaust.total.toLocaleString()}</strong> configurations: <strong>{exhaust.passing}</strong> pass. {exhaust.summary}.
      </div>
      {exhaust.sampleOptKernel && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>One optimal 3×3 kernel:</span>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 30px)', gap: 3 }}>
            {exhaust.sampleOptKernel.map((w, idx) => (
              <div
                key={idx}
                className="mono"
                style={{
                  height: 28,
                  borderRadius: 4,
                  border: '1px solid var(--border)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: 12,
                  fontWeight: 700,
                  ...actStyle(w, 1),
                }}
              >
                {w > 0 ? '+1' : String(w)}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );

  // Brief 3: 1D stride coverage ruler for Layer 1 (H = 17 + 2*pad)
  const l1Total = 17 + 2 * st.pad;
  const l1Covered = st.k + (Math.max(1, sRes.h1) - 1) * st.stride;

  return (
    <LabShell
      title="Lab: Design the Kernel"
      caption={
        <>
          Craft real <code>3×3</code> ternary kernels (exhaustively verified against all <strong>19,683</strong> possible ternary 3×3 kernels) and watch them convolve live over the test patches and a 10×10 edge scene — then engineer a zero-drop 2-layer convolutional stack.
        </>
      }
      briefs={shellBriefs}
      active={briefIdx}
      onSelect={(i) => setBriefIdx(i)}
      progress={progress}
      passing={curPass}
      optimal={curOpt}
      status={statusNode}
      statusTone={curPass ? 'good' : 'neutral'}
      hint={convLabHint(briefId, st)}
      reveal={{ label: `the exhaustive search (${exhaust.total.toLocaleString()} configs)`, content: revealContent }}
      log={{
        lines: log.lines,
        onClear: log.clear,
        title: 'Kernel bench log',
        empty: 'Click a kernel cell or change K/P/S to record a test run.',
      }}
      actions={
        <button type="button" className="btn small" onClick={resetBrief}>
          Reset brief
        </button>
      }
    >
      {/* Briefs 1 & 2: Ternary 3x3 Editor + Live Patch Responses + 10x10 Feature Map */}
      {briefId !== 'stack-shape' && sceneMap && (
        <div style={{ display: 'grid', gap: 12 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(260px, 100%), 1fr))', gap: 14, alignItems: 'start' }}>
            {/* Left: Editor + Patch Response Cards */}
            <div style={{ display: 'grid', gap: 12 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'flex-start' }}>
                {renderTernaryEditor(briefId === 'vertical' ? 'vertW' : 'diagW', activeKernel)}
                <div style={{ flex: '1 1 160px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(84px, 1fr))', gap: 6 }}>
                  {briefId === 'vertical' ? (
                    <>
                      {renderPatchCard('Flat', PATCH_FLAT, vRes.flat, vRes.flat === 0, 'need = 0')}
                      {renderPatchCard('Horiz', PATCH_HORIZ, vRes.horiz, vRes.horiz === 0, 'need = 0')}
                      {renderPatchCard('Vert', PATCH_VERT, vRes.vertPeak, vRes.vertPeak >= 2, 'need ≥ +2')}
                    </>
                  ) : (
                    <>
                      {renderPatchCard('Flat', PATCH_FLAT, dRes.flat, dRes.flat === 0, 'need = 0')}
                      {renderPatchCard('Vert', PATCH_VERT, dotPatch(st.diagW, PATCH_VERT), dRes.vert <= 1, '|r| ≤ 1')}
                      {renderPatchCard('Horiz', PATCH_HORIZ, dotPatch(st.diagW, PATCH_HORIZ), dRes.horiz <= 1, '|r| ≤ 1')}
                      {renderPatchCard('Diag ↘', PATCH_DIAG, dRes.diag, dRes.diag >= 2, 'need ≥ +2')}
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* Right: Live 10x10 Scene Input -> Your Convolved Feature Map */}
            <div style={{ padding: '10px 12px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)', display: 'grid', gap: 8 }}>
              <div className="field-label" style={{ margin: 0 }}>Live convolution on a 10×10 edge scene (box + 45° diagonal)</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, justifyContent: 'center', alignItems: 'center' }}>
                <div style={{ display: 'grid', gap: 3, justifyItems: 'center' }}>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Input scene</div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(10, 14px)', gap: 1 }}>
                    {LAB_EDGE_SCENE.flatMap((row, r) =>
                      row.map((v, c) => (
                        <div
                          key={`in-${r}-${c}`}
                          style={{
                            width: 14,
                            height: 14,
                            borderRadius: 2,
                            background: v === 1 ? 'var(--text)' : 'var(--bg)',
                            border: '1px solid var(--border)',
                            opacity: v === 1 ? 0.85 : 1,
                          }}
                        />
                      )),
                    )}
                  </div>
                </div>
                <span className="mono" style={{ fontSize: 16, color: 'var(--text-muted)' }}>* K →</span>
                <div style={{ display: 'grid', gap: 3, justifyItems: 'center' }}>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Your feature map</div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(10, 14px)', gap: 1 }}>
                    {sceneMap.out.flatMap((row, r) =>
                      row.map((v, c) => (
                        <div
                          key={`out-${r}-${c}`}
                          title={`(${r},${c}): ${v}`}
                          style={{
                            width: 14,
                            height: 14,
                            borderRadius: 2,
                            border: '1px solid var(--border)',
                            ...actStyle(v, sceneMap.maxAbs),
                          }}
                        />
                      )),
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Brief 3: 2-Layer Shape Pyramid + 1D Stride-Drop Ruler */}
      {briefId === 'stack-shape' && (
        <div style={{ display: 'grid', gap: 12 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
            <Segmented
              label="Kernel"
              value={st.k}
              onChange={(v) => updateStack({ k: v })}
              options={[
                { value: 3, label: '3×3' },
                { value: 5, label: '5×5' },
              ]}
            />
            <Segmented
              label="Padding"
              value={st.pad}
              onChange={(v) => updateStack({ pad: v })}
              options={[
                { value: 0, label: '0' },
                { value: 1, label: '1' },
                { value: 2, label: '2' },
              ]}
            />
            <Segmented
              label="Stride"
              value={st.stride}
              onChange={(v) => updateStack({ stride: v })}
              options={[
                { value: 1, label: '1' },
                { value: 2, label: '2' },
              ]}
            />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(260px, 100%), 1fr))', gap: 12, alignItems: 'center' }}>
            {/* Visual spatial pyramid */}
            <div style={{ padding: '10px 12px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)', display: 'flex', alignItems: 'center', justifyContent: 'space-around', gap: 8 }}>
              {[
                { label: 'Input', size: 17, ok: true },
                { label: 'After L1', size: sRes.h1, ok: sRes.drop1 === 0 },
                { label: 'After L2', size: sRes.h2, ok: sRes.h2 === 5 && sRes.drop2 === 0 },
              ].map((stage, i) => {
                const px = Math.max(18, Math.min(72, Math.round(stage.size * 4)));
                return (
                  <div key={stage.label} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    {i > 0 && <span className="mono" style={{ color: 'var(--text-muted)' }}>→</span>}
                    <div style={{ display: 'grid', gap: 4, justifyItems: 'center' }}>
                      <div
                        style={{
                          width: px,
                          height: px,
                          borderRadius: 4,
                          border: `2px solid ${stage.ok ? 'var(--c-a)' : 'var(--c-bad)'}`,
                          background: `color-mix(in srgb, ${stage.ok ? 'var(--c-a)' : 'var(--c-bad)'} 22%, var(--bg))`,
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          fontSize: 11,
                          fontWeight: 700,
                        }}
                        className="mono"
                      >
                        {stage.size}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{stage.label}</div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* 1D Stride-Drop Ruler for Layer 1 */}
            <div style={{ padding: '10px 12px', borderRadius: 8, background: 'var(--bg-sunken)', border: '1px solid var(--border)', display: 'grid', gap: 6 }}>
              <div className="field-label" style={{ margin: 0 }}>Layer 1 row ruler (17 px + {2 * st.pad} pad · dropped={sRes.drop1})</div>
              <div style={{ display: 'flex', gap: 2, flexWrap: 'wrap' }}>
                {Array.from({ length: l1Total }, (_, idx) => {
                  const isPad = idx < st.pad || idx >= st.pad + 17;
                  const dropped = idx >= l1Covered;
                  return (
                    <div
                      key={idx}
                      title={dropped ? 'Dropped border pixel!' : isPad ? 'Zero padding' : 'Active input pixel'}
                      style={{
                        width: 11,
                        height: 18,
                        borderRadius: 2,
                        border: '1px solid var(--border)',
                        background: dropped ? 'var(--c-bad)' : isPad ? 'var(--bg)' : 'var(--c-a)',
                        opacity: dropped ? 0.95 : isPad ? 0.5 : 0.78,
                      }}
                    />
                  );
                })}
              </div>
              <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                Weights/filter: <strong>{sRes.weightsPerFilter}</strong> · L1 drops {sRes.drop1}, L2 drops {sRes.drop2}
              </div>
            </div>
          </div>
        </div>
      )}

      <LiveCode code={liveCode} note="PyTorch F.conv2d / nn.Conv2d" />
    </LabShell>
  );
}
