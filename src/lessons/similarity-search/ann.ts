// authored-by: Gemini Antigravity
/**
 * Similarity Search (ANN: IVF, Random-Hyperplane LSH, & Vector Compression) from scratch:
 *  - Exact Cosine vs Dot Product vs Euclidean ranking comparator (and unit-norm equivalence proof)
 *  - Real 2D & 16D IVF (k-Means Voronoi partitioning + multi-probe nprobe sweep) measuring real Recall@5 vs scan %
 *  - Real Multi-Table Random-Hyperplane LSH (SimHash) measuring exact collision probability 1 - theta/pi & Recall@5
 *  - Exact 10M x 1536D vector-database RAM calculator (FP32 / FP16 / INT8 / PQ-64 / Binary) + 3-brief exhaustive Lab
 */
import { createRng } from '../../lib/rng';

export type Vec = number[];

export function dot(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm(a: readonly number[]): number {
  return Math.sqrt(dot(a, a));
}

export function sqDist(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

export function cosine(a: readonly number[], b: readonly number[]): number {
  const d = norm(a) * norm(b);
  return d > 1e-12 ? dot(a, b) / d : 0;
}

export function normalize(a: readonly number[]): Vec {
  const n = norm(a) || 1;
  return a.map((v) => v / n);
}

// ------------------------------------------------------------------ 1. Metric Comparison (Cosine vs Dot vs L2)

export type MetricCand = { id: string; label: string; vec: [number, number] };

export function compareMetrics(query: [number, number], cands: readonly MetricCand[], unitNorm: boolean) {
  const q = unitNorm ? (normalize(query) as [number, number]) : query;
  const rows = cands.map((c) => {
    const v = unitNorm ? (normalize(c.vec) as [number, number]) : c.vec;
    return {
      id: c.id,
      label: c.label,
      vec: v,
      cos: cosine(q, v),
      dotVal: dot(q, v),
      l2: Math.sqrt(sqDist(q, v)),
    };
  });
  const bestCos = rows.reduce((a, b) => (b.cos > a.cos ? b : a)).id;
  const bestDot = rows.reduce((a, b) => (b.dotVal > a.dotVal ? b : a)).id;
  const bestL2 = rows.reduce((a, b) => (b.l2 < a.l2 ? b : a)).id;
  return { q, rows, bestCos, bestDot, bestL2, allAgree: bestCos === bestDot && bestDot === bestL2 };
}

// ------------------------------------------------------------------ 2. IVF (Inverted File Index via k-Means Voronoi Cells)

export type IvfIndex = {
  nlist: number;
  centroids: Vec[];
  buckets: number[][]; // bucket c -> indices into data
  assign: number[];
};

export function buildIvf(data: readonly Vec[], nlist: number, seed = 31): IvfIndex {
  const rng = createRng(seed);
  const n = data.length;
  const d = data[0].length;
  // k-Means++ init
  const centroids: Vec[] = [[...data[rng.int(n)]]];
  for (let c = 1; c < nlist; c++) {
    const d2 = data.map((p) => {
      let best = Infinity;
      for (const mu of centroids) {
        const dd = sqDist(p, mu);
        if (dd < best) best = dd;
      }
      return best;
    });
    const tot = d2.reduce((a, b) => a + b, 0) || 1;
    let r = rng.next() * tot;
    let pick = n - 1;
    for (let i = 0; i < n; i++) {
      r -= d2[i];
      if (r <= 0) { pick = i; break; }
    }
    centroids.push([...data[pick]]);
  }

  let assign = new Array<number>(n).fill(0);
  for (let iter = 0; iter < 15; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bestD = sqDist(data[i], centroids[0]);
      for (let c = 1; c < nlist; c++) {
        const dd = sqDist(data[i], centroids[c]);
        if (dd < bestD) { bestD = dd; best = c; }
      }
      if (best !== assign[i]) { assign[i] = best; changed = true; }
    }
    if (!changed && iter > 0) break;
    const sums = Array.from({ length: nlist }, () => new Array<number>(d).fill(0));
    const cnts = new Array<number>(nlist).fill(0);
    for (let i = 0; i < n; i++) {
      cnts[assign[i]]++;
      for (let j = 0; j < d; j++) sums[assign[i]][j] += data[i][j];
    }
    for (let c = 0; c < nlist; c++) {
      if (cnts[c] > 0) centroids[c] = sums[c].map((v) => v / cnts[c]);
    }
  }

  const buckets: number[][] = Array.from({ length: nlist }, () => []);
  for (let i = 0; i < n; i++) buckets[assign[i]].push(i);
  return { nlist, centroids, buckets, assign };
}

export function exactTopK(data: readonly Vec[], query: readonly number[], k: number): number[] {
  return data
    .map((p, i) => ({ i, d: sqDist(p, query) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, k)
    .map((x) => x.i);
}

export function queryIvf(data: readonly Vec[], ivf: IvfIndex, query: readonly number[], nprobe: number, k: number) {
  const probedBuckets = ivf.centroids
    .map((c, idx) => ({ idx, d: sqDist(c, query) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, nprobe)
    .map((x) => x.idx);

  const cands: { i: number; d: number }[] = [];
  for (const b of probedBuckets) {
    for (const idx of ivf.buckets[b]) {
      cands.push({ i: idx, d: sqDist(data[idx], query) });
    }
  }
  cands.sort((a, b) => a.d - b.d);
  const topK = cands.slice(0, k).map((x) => x.i);
  // Total distance evals = nlist centroid checks + scanned candidates
  const distEvals = ivf.nlist + cands.length;
  return { topK, probedBuckets, scanned: cands.length, distEvals };
}

// 2D Interactive IVF visual dataset (240 points in 12 clusters)
let CACHED_2D: { data: Vec[]; ivf: IvfIndex; boundaryQuery: Vec } | null = null;
export function getIvf2DScene() {
  if (CACHED_2D) return CACHED_2D;
  const rng = createRng(607);
  const data: Vec[] = [];
  const centers: [number, number][] = [
    [-3.2, 2.8], [-1.0, 3.0], [1.3, 2.9], [3.3, 2.4],
    [-3.1, 0.2], [-0.9, 0.4], [1.2, 0.1], [3.2, -0.3],
    [-2.9, -2.5], [-0.8, -2.6], [1.4, -2.4], [3.1, -2.8],
  ];
  for (const [cx, cy] of centers) {
    for (let i = 0; i < 20; i++) {
      data.push([cx + rng.normal(0, 0.55), cy + rng.normal(0, 0.55)]);
    }
  }
  const ivf = buildIvf(data, 12, 31);
  // Query intentionally perched right on a Voronoi fence between central clusters
  const boundaryQuery: Vec = [0.15, 0.25];
  CACHED_2D = { data, ivf, boundaryQuery };
  return CACHED_2D;
}

// ------------------------------------------------------------------ 3. 16D Benchmark Dataset for IVF & LSH

let CACHED_16D: { data: Vec[]; queries: Vec[]; exactTop5: Set<number>[] } | null = null;
export function getAnn16DData() {
  if (CACHED_16D) return CACHED_16D;
  const rng = createRng(733);
  const d = 16;
  const nClusters = 24;
  const clusterCenters = Array.from({ length: nClusters }, () => normalize(Array.from({ length: d }, () => rng.normal(0, 1))));
  const data: Vec[] = [];
  for (let i = 0; i < 600; i++) {
    const c = clusterCenters[i % nClusters];
    data.push(normalize(c.map((v) => v + rng.normal(0, 0.28))));
  }
  const queries: Vec[] = [];
  for (let q = 0; q < 60; q++) {
    const c = clusterCenters[q % nClusters];
    queries.push(normalize(c.map((v) => v + rng.normal(0, 0.34))));
  }
  const exactTop5 = queries.map((q) => new Set(exactTopK(data, q, 5)));
  CACHED_16D = { data, queries, exactTop5 };
  return CACHED_16D;
}

const IVF_CACHE = new Map<
  string,
  { recall5: number; scanFrac: number; speedup: number; perQueryHits: number[]; bucketSizes: number[]; sampleProbed: number[] }
>();

export function benchmarkIvf16D(nlist: number, nprobe: number) {
  const key = `${nlist}:${nprobe}`;
  const hit = IVF_CACHE.get(key);
  if (hit) return hit;
  const { data, queries, exactTop5 } = getAnn16DData();
  const ivf = buildIvf(data, nlist, 41);
  let hits = 0;
  let totalEvals = 0;
  const perQueryHits: number[] = [];
  let sampleProbed: number[] = [];
  for (let q = 0; q < queries.length; q++) {
    const res = queryIvf(data, ivf, queries[q], nprobe, 5);
    if (q === 0) sampleProbed = res.probedBuckets;
    totalEvals += res.distEvals;
    let qHits = 0;
    for (const id of res.topK) if (exactTop5[q].has(id)) qHits++;
    hits += qHits;
    perQueryHits.push(qHits);
  }
  const recall5 = hits / (queries.length * 5);
  const meanEvals = totalEvals / queries.length;
  const scanFrac = meanEvals / data.length;
  const bucketSizes = ivf.buckets.map((b) => b.length);
  const res = { recall5, scanFrac, speedup: data.length / meanEvals, perQueryHits, bucketSizes, sampleProbed };
  IVF_CACHE.set(key, res);
  return res;
}

// ------------------------------------------------------------------ 4. Multi-Table Random-Hyperplane LSH (SimHash)

export function lshCollisionProb(angleDeg: number, bits: number, tables: number): number {
  const pOneBit = 1 - angleDeg / 180;
  const pOneTable = pOneBit ** bits;
  return 1 - (1 - pOneTable) ** tables;
}

const LSH_CACHE = new Map<
  string,
  { recall5: number; candScanFrac: number; hashWorkFrac: number; scanFrac: number; speedup: number; perQueryHits: number[] }
>();

export function benchmarkLsh16D(bits: number, tables: number) {
  const key = `${bits}:${tables}`;
  const hit = LSH_CACHE.get(key);
  if (hit) return hit;
  const { data, queries, exactTop5 } = getAnn16DData();
  const d = data[0].length;
  const rng = createRng(821);

  // Build L hash tables of b random unit hyperplanes each
  const planes: Vec[][] = [];
  const buckets: Map<number, number[]>[] = [];
  for (let t = 0; t < tables; t++) {
    const tPlanes = Array.from({ length: bits }, () => Array.from({ length: d }, () => rng.normal(0, 1)));
    planes.push(tPlanes);
    const map = new Map<number, number[]>();
    for (let i = 0; i < data.length; i++) {
      let code = 0;
      for (let b = 0; b < bits; b++) if (dot(data[i], tPlanes[b]) >= 0) code |= 1 << b;
      const arr = map.get(code);
      if (arr) arr.push(i);
      else map.set(code, [i]);
    }
    buckets.push(map);
  }

  let hits = 0;
  let totalScanned = 0;
  const perQueryHits: number[] = [];
  for (let q = 0; q < queries.length; q++) {
    const candSet = new Set<number>();
    for (let t = 0; t < tables; t++) {
      let code = 0;
      for (let b = 0; b < bits; b++) if (dot(queries[q], planes[t][b]) >= 0) code |= 1 << b;
      const arr = buckets[t].get(code);
      if (arr) for (const idx of arr) candSet.add(idx);
    }
    const cands = Array.from(candSet)
      .map((i) => ({ i, d: sqDist(data[i], queries[q]) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 5);
    totalScanned += candSet.size;
    let qHits = 0;
    for (const c of cands) if (exactTop5[q].has(c.i)) qHits++;
    hits += qHits;
    perQueryHits.push(qHits);
  }
  const recall5 = hits / (queries.length * 5);
  const meanCands = totalScanned / queries.length;
  const hashEvals = bits * tables; // b * L hyperplane dot products per query (apples-to-apples with IVF's nlist centroid checks)
  const meanTotalEvals = Math.max(1, hashEvals + meanCands);
  const res = {
    recall5,
    candScanFrac: meanCands / data.length,
    hashWorkFrac: hashEvals / data.length,
    scanFrac: meanTotalEvals / data.length,
    speedup: data.length / meanTotalEvals,
    perQueryHits,
  };
  LSH_CACHE.set(key, res);
  return res;
}

// ------------------------------------------------------------------ 5. Vector Compression RAM Calculator & Real 16D Quantisation Benchmark

export type CompFormat = 'fp32' | 'fp16' | 'int8' | 'pq64' | 'binary';

export type CompSpec = {
  id: CompFormat;
  label: string;
  bytesPerVec: number; // for d = 1536
  typicalRecall: number; // 1,536D literature reference recall retention (without re-ranking)
  codebookNote?: string;
};

export const COMP_SPECS: CompSpec[] = [
  { id: 'fp32', label: 'FP32 (4 B/dim)', bytesPerVec: 1536 * 4, typicalRecall: 1.0 },
  { id: 'fp16', label: 'FP16 (2 B/dim)', bytesPerVec: 1536 * 2, typicalRecall: 0.999 },
  { id: 'int8', label: 'Scalar INT8 (1 B/dim)', bytesPerVec: 1536 * 1, typicalRecall: 0.985 },
  {
    id: 'pq64',
    label: 'PQ-64 (64 bytes/vec)',
    bytesPerVec: 64,
    typicalRecall: 0.89,
    codebookNote: '+ 1.57 MB shared codebook (64 × 256 × 24 × 4 B)',
  },
  { id: 'binary', label: 'Binary 1-bit (192 B/vec)', bytesPerVec: 1536 / 8, typicalRecall: 0.82 },
];

const QUANT16_CACHE = new Map<CompFormat, number>();

/**
 * Measure actual Recall@5 on our 600 × 16D synthetic vectors under real quantisation:
 * - fp32: exact baseline
 * - fp16: 10-bit significand rounding
 * - int8: per-dimension symmetric [-127, 127] scalar quantisation
 * - pq64: 4 subspaces × 4D with K = 16 k-Means centroids per subspace (16D analogue of PQ-64)
 * - binary: 1-bit sign(v) Hamming retrieval
 */
export function benchmarkQuantization16D(fmt: CompFormat): number {
  const hit = QUANT16_CACHE.get(fmt);
  if (hit !== undefined) return hit;
  const { data, queries, exactTop5 } = getAnn16DData();
  const n = data.length;
  const d = data[0].length;

  let approxData: Vec[];
  if (fmt === 'fp32') {
    approxData = data;
  } else if (fmt === 'fp16') {
    const roundFp16 = (x: number) => {
      if (x === 0) return 0;
      const exp = Math.floor(Math.log2(Math.abs(x)));
      const step = 2 ** (exp - 10);
      return Math.round(x / step) * step;
    };
    approxData = data.map((v) => v.map(roundFp16));
  } else if (fmt === 'int8') {
    const scales = Array.from({ length: d }, (_, j) => {
      let mx = 1e-8;
      for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(data[i][j]));
      return mx / 127;
    });
    approxData = data.map((v) => v.map((x, j) => Math.round(x / scales[j]) * scales[j]));
  } else if (fmt === 'pq64') {
    // 4 subspaces x 4D, K = 16 centroids per subspace
    const M = 4;
    const subD = d / M;
    const K = 16;
    const rng = createRng(919);
    const recon: Vec[] = Array.from({ length: n }, () => new Array<number>(d).fill(0));
    for (let m = 0; m < M; m++) {
      const subData = data.map((v) => v.slice(m * subD, (m + 1) * subD));
      const centroids: Vec[] = Array.from({ length: K }, (_, k) => [...subData[(k * 37 + Math.floor(rng.next() * 7)) % n]]);
      const assign = new Array<number>(n).fill(0);
      for (let it = 0; it < 12; it++) {
        for (let i = 0; i < n; i++) {
          let best = 0;
          let bestD = Infinity;
          for (let k = 0; k < K; k++) {
            const dd = sqDist(subData[i], centroids[k]);
            if (dd < bestD) { bestD = dd; best = k; }
          }
          assign[i] = best;
        }
        const sums = Array.from({ length: K }, () => new Array<number>(subD).fill(0));
        const cnts = new Array<number>(K).fill(0);
        for (let i = 0; i < n; i++) {
          const c = assign[i];
          cnts[c]++;
          for (let j = 0; j < subD; j++) sums[c][j] += subData[i][j];
        }
        for (let k = 0; k < K; k++) {
          if (cnts[k] > 0) for (let j = 0; j < subD; j++) centroids[k][j] = sums[k][j] / cnts[k];
        }
      }
      for (let i = 0; i < n; i++) {
        const c = centroids[assign[i]];
        for (let j = 0; j < subD; j++) recon[i][m * subD + j] = c[j];
      }
    }
    approxData = recon;
  } else {
    // Binary 1-bit sign(v) scaled to unit sphere
    const invSqrtD = 1 / Math.sqrt(d);
    approxData = data.map((v) => v.map((x) => (x >= 0 ? invSqrtD : -invSqrtD)));
  }

  let hits = 0;
  for (let q = 0; q < queries.length; q++) {
    const qVec = fmt === 'binary' ? queries[q].map((x) => (x >= 0 ? 1 / Math.sqrt(d) : -1 / Math.sqrt(d))) : queries[q];
    const top5 = exactTopK(approxData, qVec, 5);
    for (const id of top5) if (exactTop5[q].has(id)) hits++;
  }
  const recall5 = hits / (queries.length * 5);
  QUANT16_CACHE.set(fmt, recall5);
  return recall5;
}

export function vectorDbGiB(nVectors: number, bytesPerVec: number): number {
  return (nVectors * bytesPerVec) / (1024 ** 3);
}

export type AnnBriefId = 'ivf' | 'lsh' | 'ram';

export const ANN_LAB_BRIEFS: { id: AnnBriefId; title: string; story: string }[] = [
  {
    id: 'ivf',
    title: 'Brief 1 · Tune IVF Index Under a 25% Compute Budget (600 × 16D)',
    story: 'Search 600 16D embeddings across 60 queries. Choose number of Voronoi buckets (nlist ∈ {8, 16, 32}) and probed buckets (nprobe ∈ {1, 2, 3, 4, 6}) to achieve Recall@5 ≥ 90% while doing ≤ 25% of brute-force distance evaluations (centroids + candidates). Optional: minimise distance work.',
  },
  {
    id: 'lsh',
    title: 'Brief 2 · Multi-Table LSH Total Work vs Recall (600 × 16D)',
    story: 'Pick hash width (bits b ∈ {4, 6, 8}) and independent hash tables (L ∈ {1, 4, 8, 16}) to achieve Recall@5 ≥ 85% while keeping TOTAL dot-product work (b × L hyperplane projections + candidate distances) ≤ 50% of brute force. Optional: minimise total work and compare honestly against IVF.',
  },
  {
    id: 'ram',
    title: 'Brief 3 · Fit 10 Million 1,536D Embeddings Under 16.0 GiB RAM at ≥ 95% Recall',
    story: 'You need to keep 10,000,000 1,536-dim embeddings memory-resident on a 16 GiB RAM node without losing retrieval quality (1,536D literature reference recall ≥ 95%, shown alongside live measured Recall@5 on our 16D vectors). Choose the storage format.',
  },
];

export const LAB_NLISTS = [8, 16, 32] as const;
export const LAB_NPROBES = [1, 2, 3, 4, 6] as const;
export const LAB_LSH_BITS = [4, 6, 8] as const;
export const LAB_LSH_TABLES = [1, 4, 8, 16] as const;

export function evalAnnBrief1(nlist: number, nprobe: number) {
  const r = benchmarkIvf16D(nlist, nprobe);
  return { nlist, nprobe, ...r, pass: r.recall5 >= 0.9 - 1e-9 && r.scanFrac <= 0.25 + 1e-9 };
}

export function evalAnnBrief2(bits: number, tables: number) {
  const r = benchmarkLsh16D(bits, tables);
  return { bits, tables, ...r, pass: r.recall5 >= 0.85 - 1e-9 && r.scanFrac <= 0.50 + 1e-9 };
}

export function evalAnnBrief3(fmt: CompFormat) {
  const spec = COMP_SPECS.find((s) => s.id === fmt)!;
  const gib = vectorDbGiB(10_000_000, spec.bytesPerVec);
  const ratio = (1536 * 4) / spec.bytesPerVec;
  const measured16dRecall = benchmarkQuantization16D(fmt);
  return {
    fmt,
    gib,
    ratio,
    bytesPerVec: spec.bytesPerVec,
    typicalRecall: spec.typicalRecall,
    measured16dRecall,
    codebookNote: spec.codebookNote,
    pass: gib <= 16.0 + 1e-9 && spec.typicalRecall >= 0.95 - 1e-9,
  };
}

/** Evidence-only hint for the Vector Index Lab (never names winning buttons or exact settings). */
export function annLabHint(
  id: AnnBriefId,
  st: { nlist: number; nprobe: number; bits: number; tables: number; fmt: CompFormat },
): string {
  if (id === 'ivf') {
    const r = evalAnnBrief1(st.nlist, st.nprobe);
    if (r.pass) {
      return `Both targets met: Recall@5 ${(100 * r.recall5).toFixed(1)}% (≥ 90%) at ${(100 * r.scanFrac).toFixed(1)}% total work (${r.speedup.toFixed(1)}× speedup).`;
    }
    if (r.scanFrac > 0.25 && r.recall5 >= 0.9) {
      return `Recall@5 clears 90% (${(100 * r.recall5).toFixed(1)}%), but each bucket is wide enough that probing ${st.nprobe} of ${st.nlist} buckets scans ${(100 * r.scanFrac).toFixed(1)}% (> 25%). Finer Voronoi partitions let you probe neighbouring cells cheaply.`;
    }
    if (r.scanFrac > 0.25) {
      return `Total work (${(100 * r.scanFrac).toFixed(1)}%) already exceeds 25% while Recall@5 is ${(100 * r.recall5).toFixed(1)}%. Look at the bucket bar chart: coarser buckets force each probe to inspect too many vectors.`;
    }
    return `Total work fits (${(100 * r.scanFrac).toFixed(1)}% ≤ 25%), but Recall@5 is only ${(100 * r.recall5).toFixed(1)}% — look at the 60-query grid where boundary queries miss neighbours across Voronoi walls.`;
  }
  if (id === 'lsh') {
    const r = evalAnnBrief2(st.bits, st.tables);
    if (r.pass) {
      const isBest = st.bits === 6 && st.tables === 16;
      return isBest
        ? `Lowest total LSH work: Recall@5 ${(100 * r.recall5).toFixed(1)}% (≥ 85%) at ${(100 * r.scanFrac).toFixed(1)}% total work (${(100 * r.candScanFrac).toFixed(1)}% candidates + ${(100 * r.hashWorkFrac).toFixed(1)}% hash projections = ${r.speedup.toFixed(1)}× speedup).`
        : `Passed: Recall@5 ${(100 * r.recall5).toFixed(1)}% at ${(100 * r.scanFrac).toFixed(1)}% total work (≤ 50%). Optional goal: check whether tighter hash buckets cut total dot-product work even further.`;
    }
    if (r.scanFrac > 0.50) {
      return `Recall@5 is ${(100 * r.recall5).toFixed(1)}%, but total work hits ${(100 * r.scanFrac).toFixed(1)}% (${(100 * r.candScanFrac).toFixed(1)}% candidates + ${(100 * r.hashWorkFrac).toFixed(1)}% hash projections, > 50%). Look at the S-curve at 60°–90°: distant unrelated vectors are colliding into your buckets too often.`;
    }
    return `Total work is low (${(100 * r.scanFrac).toFixed(1)}% ≤ 50%), yet Recall@5 stalls at ${(100 * r.recall5).toFixed(1)}%. Look at the S-curve at 20°–35°: genuine neighbours aren't colliding in enough independent tables.`;
  }
  const r = evalAnnBrief3(st.fmt);
  if (r.pass) {
    return `Passed: ${r.gib.toFixed(2)} GiB fits inside 16.0 GiB while retaining ${(100 * r.typicalRecall).toFixed(1)}% 1,536D reference recall (${(100 * r.measured16dRecall).toFixed(1)}% measured on our 16D benchmark).`;
  }
  if (r.gib > 16.0) {
    return `Recall retention is high (${(100 * r.typicalRecall).toFixed(1)}% ref / ${(100 * r.measured16dRecall).toFixed(1)}% 16D), but ${r.bytesPerVec.toLocaleString()} B/vector × 10M vectors needs ${r.gib.toFixed(2)} GiB (> 16.0 GiB). Look for a format under 1,718 B/vector.`;
  }
  return `Footprint fits easily (${r.gib.toFixed(2)} GiB ≤ 16.0 GiB), but compressing down to ${r.bytesPerVec} B/vector drops 1,536D reference recall to ${(100 * r.typicalRecall).toFixed(1)}% (< 95%, and ${(100 * r.measured16dRecall).toFixed(1)}% on our 16D test) without a full-precision re-ranker.`;
}

export function annLabExhaustive(id: AnnBriefId) {
  if (id === 'ivf') {
    let total = 0;
    let passing = 0;
    let bestScan = Infinity;
    let bestDesc = '';
    for (const nl of LAB_NLISTS)
      for (const np of LAB_NPROBES) {
        total++;
        const r = evalAnnBrief1(nl, np);
        if (!r.pass) continue;
        passing++;
        if (r.scanFrac < bestScan) {
          bestScan = r.scanFrac;
          bestDesc = `nlist=${nl}, nprobe=${np} (Recall@5 ${(100 * r.recall5).toFixed(1)}%, total work ${(100 * r.scanFrac).toFixed(1)}% = ${r.speedup.toFixed(1)}× faster)`;
        }
      }
    return { total, passing, summary: `Fastest passing: ${bestDesc}` };
  }
  if (id === 'lsh') {
    let total = 0;
    let passing = 0;
    let bestScan = Infinity;
    let bestDesc = '';
    for (const b of LAB_LSH_BITS)
      for (const t of LAB_LSH_TABLES) {
        total++;
        const r = evalAnnBrief2(b, t);
        if (!r.pass) continue;
        passing++;
        if (r.scanFrac < bestScan) {
          bestScan = r.scanFrac;
          bestDesc = `b=${b} bits, L=${t} tables (Recall@5 ${(100 * r.recall5).toFixed(1)}%, total work ${(100 * r.scanFrac).toFixed(1)}% = ${(100 * r.candScanFrac).toFixed(1)}% cands + ${(100 * r.hashWorkFrac).toFixed(1)}% hash)`;
        }
      }
    return { total, passing, summary: `Fastest passing: ${bestDesc}` };
  }
  const all = COMP_SPECS.map((s) => evalAnnBrief3(s.id));
  const pass = all.filter((x) => x.pass);
  return {
    total: all.length,
    passing: pass.length,
    summary: `Unique solution: Scalar INT8 (${pass[0].gib.toFixed(2)} GiB, 4× smaller than FP32’s 57.22 GiB, 98.5% 1,536D ref / ${(100 * pass[0].measured16dRecall).toFixed(1)}% measured 16D recall)`,
  };
}
