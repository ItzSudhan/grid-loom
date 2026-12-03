// v2: damped belief propagation (sum-product over each line's automaton), whose row/column messages seed
// difference-map (divide-and-concur) threads at several snapshot points. All puzzles share one deterministic work
// budget, handed out round-robin in quanta so cheap puzzles finish first and the rest goes to the hard ones.
const fs = require('fs');
const E = {};
const BUDGET = +(E.BUDGET || 1.5e9);     // total work units for the set (~ns on this Mac)
const QUANT = +(E.QUANT || 2e6);         // work units per puzzle per round
const SNAP = (E.SNAP || '100,300').split(',').map(Number);
const BD = +(E.BD || 0.5), BETA = +(E.BETA || 0.8);
let work = 0;

const ids = fs.readdirSync('/input').sort();
const Ps = ids.map(id => {
  const t = fs.readFileSync('/input/' + id + '/puzzle.txt', 'utf8').trim().split('\n');
  const [W, H] = t[0].split(' ').map(Number), N = W * H, L = W + H;
  const lines = [];
  for (let l = 0; l < L; l++) {
    const clue = t[l + 1].split(' ').map(Number).filter(x => x), n = l < H ? W : H;
    const idx = new Int32Array(n);
    for (let i = 0; i < n; i++) idx[i] = l < H ? l * W + i : i * W + l - H;
    const p = [0];
    for (const b of clue) { for (let i = 0; i < b; i++) p.push(1); p.push(0); }
    lines.push({ idx, off: l < H ? 0 : N, clue, p: Uint8Array.from(p), n, m: p.length, sum: clue.reduce((a, b) => a + b, 0) + clue.length - 1 });
  }
  const mr = new Float64Array(N).fill(0.5), mc = new Float64Array(N).fill(0.5);
  return { id, W, H, N, L, lines, mr, mc, bpIt: 0, th: [], cur: 0, p: new Float64Array(2 * N), sol: null };
});

// ---- BP: forward-backward over the line automaton (states windowed to the line's slack)
const A = new Float64Array(80 * 80), Bk = new Float64Array(80 * 80);
function bpLine(ln, prior, out) {
  const { idx, p, n, m } = ln;
  work += 6 * n * (n - m + 3);
  for (let i = 0; i < n; i++) {
    const q = prior[idx[i]], base = i * m;
    const lo = Math.max(0, i + m - 1 - n), hi = Math.min(m - 1, i + 1);
    let sum = 0;
    if (lo > 0) A[base + lo - 1] = 0;
    if (hi < m - 1) A[base + hi + 1] = 0;
    for (let s = lo; s <= hi; s++) {
      let v = i == 0 ? (s < 2 ? 1 : 0) : (p[s] ? 0 : A[base - m + s]) + (s ? A[base - m + s - 1] : 0);
      v *= p[s] ? q : 1 - q;
      A[base + s] = v; sum += v;
    }
    sum = 1 / sum;
    for (let s = lo; s <= hi; s++) A[base + s] *= sum;
  }
  for (let s = 0; s < m; s++) Bk[(n - 1) * m + s] = s >= m - 2 ? 1 : 0;
  for (let i = n - 2; i >= 0; i--) {
    const q = prior[idx[i + 1]], base = i * m, nb = base + m;
    const lo = Math.max(0, i + m - 1 - n), hi = Math.min(m - 1, i + 1);
    let sum = 0;
    if (lo > 0) Bk[base + lo - 1] = 0;
    if (hi < m - 1) Bk[base + hi + 1] = 0;
    for (let s = lo; s <= hi; s++) {
      let v = 0;
      if (!p[s]) v += Bk[nb + s] * (1 - q);
      if (s + 1 < m) v += Bk[nb + s + 1] * (p[s + 1] ? q : 1 - q);
      Bk[base + s] = v; sum += v;
    }
    sum = 1 / sum;
    for (let s = lo; s <= hi; s++) Bk[base + s] *= sum;
  }
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i + m - 1 - n), hi = Math.min(m - 1, i + 1);
    let f = 0, e = 0;
    for (let s = lo; s <= hi; s++) { const v = A[i * m + s] * Bk[i * m + s]; if (p[s]) f += v; else e += v; }
    const c = idx[i], q = prior[c];
    let r = (f / q) / (f / q + e / (1 - q));
    if (!(r >= 0)) r = 0.5;
    r = Math.min(1 - 1e-9, Math.max(1e-9, r));
    out[c] = BD * out[c] + (1 - BD) * r;
  }
}
function bpIter(P) {
  for (let l = 0; l < P.H; l++) bpLine(P.lines[l], P.mc, P.mr);
  for (let l = P.H; l < P.L; l++) bpLine(P.lines[l], P.mr, P.mc);
  P.bpIt++;
  if (SNAP.includes(P.bpIt)) {
    const x = new Float64Array(2 * P.N);
    x.set(P.mr); x.set(P.mc, P.N);
    P.th.push(x);
  }
}

// ---- DM: exact Euclidean projection of a line's replica onto its arrangements (block DP over slack windows)
const Pf = new Float64Array(81), D = new Float64Array(81 * 40), Cc = new Uint8Array(81 * 40);
function proj(ln, src, dst) {
  const { idx, off, clue, n, sum } = ln, k = clue.length;
  work += 3 * n + 4 * k * (n - sum);
  Pf[0] = 0;
  for (let i = 0; i < n; i++) Pf[i + 1] = Pf[i] + 2 * src[off + idx[i]] - 1;
  const S = n + 1;
  let lo = 0, hi = n - sum;
  for (let j = 1; j <= k; j++) {
    const a = clue[j - 1], b = j * S, pb = b - S - a - 1;
    lo += a + (j > 1); hi += a + (j > 1);
    D[b + lo - 1] = -1e18;
    for (let i = lo; i <= hi; i++) {
      let v = D[b + i - 1], c = 0;
      const u = (j > 1 ? D[pb + i] : 0) + Pf[i] - Pf[i - a]; if (u > v) { v = u; c = 1; }
      D[b + i] = v; Cc[b + i] = c;
    }
  }
  for (let i = 0; i < n; i++) dst[off + idx[i]] = 0;
  let i = n;
  for (let j = k; j > 0; j--) {
    while (!Cc[j * S + i]) i--;
    const a = clue[j - 1];
    for (let q = i - a; q < i; q++) dst[off + idx[q]] = 1;
    i -= a + 1;
  }
}
function dmIter(P, x) {
  const { N, lines, p } = P;
  for (const ln of lines) proj(ln, x, p);
  let bad = 0;
  work += 4 * N;
  for (let c = 0; c < N; c++) {
    if (p[c] !== p[N + c]) bad++;
    const m = (2 * p[c] - x[c] + 2 * p[N + c] - x[N + c]) / 2;
    x[c] += BETA * (m - p[c]); x[N + c] += BETA * (m - p[N + c]);
  }
  if (!bad) P.sol = p.slice(0, N);
}

// one quantum: BP until the last snapshot, then DM threads in turn (each thread a few iterations)
function run(P, q) {
  const end = Math.min(BUDGET, work + q);
  while (!P.sol && work < end) {
    if (P.bpIt < SNAP[SNAP.length - 1]) {
      bpIter(P);
      if (P.th.length && P.bpIt == SNAP[P.th.length - 1]) dmIter(P, P.th[P.th.length - 1]); // check fresh snapshot
    } else {
      const x = P.th[P.cur];
      for (let k = 0; k < 10 && !P.sol; k++) dmIter(P, x);
      P.cur = (P.cur + 1) % P.th.length;
    }
  }
}
let open = Ps.slice();
while (open.length && work < BUDGET) {
  for (const P of open) run(P, QUANT);
  open = open.filter(P => !P.sol);
}
for (const P of Ps) {
  const g = P.sol || P.p;
  let s = '';
  for (let y = 0; y < P.H; y++) { for (let x = 0; x < P.W; x++) s += g[y * P.W + x] > 0.5 ? '#' : '.'; s += '\n'; }
  fs.mkdirSync('/output/' + P.id, { recursive: true });
  fs.writeFileSync('/output/' + P.id + '/solution.txt', s);
}
