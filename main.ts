// Nonogram solver: damped belief propagation (sum-product over each line's automaton) whose row and column messages
// seed difference-map (divide-and-concur) threads at several snapshot points. The hot loops are s.c, compiled to
// s.wasm. Once the BP run ends, a resumable BP-guided depth-first search with exact line propagation takes a share
// (DFSR) of each puzzle's work, time-sliced against the DM threads and restarted after DRS, 2 DRS, 4 DRS, ... work.
// All puzzles share one deterministic work budget, handed out round-robin in quanta, so cheap puzzles finish first
// and the rest goes to the hard ones; an unsolved puzzle still gets a full grid.
const fs = require('fs');
const E = {};
const BUDGET = +(E.BUDGET || 4.2e9);     // total work (counted inner-loop ops, ~1.05 ns each on this Mac)
const QUANT = +(E.QUANT || 2e6);         // work units per puzzle per round
const SNAP = (E.SNAP || '100,300').split(',').map(Number);
const BD = +(E.BD || 0.5), BETA = +(E.BETA || 0.8), DMK = +(E.DMK || 10);
const WBP = +(E.WBP || 1), WDM = +(E.WDM || 1);
let work = 0;

const wasm = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(__dirname + '/s.wasm'))).exports;
const mem = wasm.memory;
let top = (wasm.__heap_base.value + 7) & ~7;
const alloc = bytes => {
  const at = top;
  top = (top + bytes + 7) & ~7;
  const need = Math.ceil(top / 65536) - mem.buffer.byteLength / 65536;
  if (need > 0) mem.grow(need);
  return at;
};
const I32 = (ptr, n) => new Int32Array(mem.buffer, ptr, n), F64 = (ptr, n) => new Float64Array(mem.buffer, ptr, n);

const ids = fs.readdirSync('/input').sort();
const Ps = ids.map(id => {
  const t = fs.readFileSync('/input/' + id + '/puzzle.txt', 'utf8').trim().split('\n');
  const [W, H] = t[0].split(' ').map(Number), N = W * H, L = W + H;
  const linesPtr = alloc(32 * L);
  let bpCost = 0, dmCost = 4 * N;
  for (let l = 0; l < L; l++) {
    const clue = t[l + 1].split(' ').map(Number).filter(x => x), n = l < H ? W : H, k = clue.length;
    const p = [0];
    for (const b of clue) { for (let i = 0; i < b; i++) p.push(1); p.push(0); }
    const m = p.length, sum = clue.reduce((a, b) => a + b, 0) + k - 1;
    const idxPtr = alloc(4 * n), pPtr = alloc(4 * m), cluePtr = alloc(4 * Math.max(k, 1));
    const idx = I32(idxPtr, n);
    for (let i = 0; i < n; i++) idx[i] = l < H ? l * W + i : i * W + l - H;
    I32(pPtr, m).set(p);
    I32(cluePtr, k).set(clue);
    I32(linesPtr + 32 * l, 8).set([n, m, k, sum, l < H ? 0 : N, idxPtr, pPtr, cluePtr]);
    bpCost += 6 * n * (n - m + 3);
    dmCost += 3 * n + 4 * k * (n - sum);
  }
  const pp = alloc(16 * N);
  return { id, W, H, N, L, linesPtr, pp, bpCost: bpCost * WBP, dmCost: dmCost * WDM, bpIt: 0, th: [], cur: 0, sol: null };
});

const CHAINS = (E.CHAINS || '0.5:100,300').split('|').map(c => { const [bd, sn] = c.split(':'); return { bd: parseFloat(bd), seed: +(bd.split('r')[1] || 0), snaps: sn.split(',').map(Number) }; });
const INITK = +(E.INITK || 1), RND = +(E.RND || 0);
const DFSR = +(E.DFSR ?? 0.75), DSL = +(E.DSL || 1e6), DFSCAP = +(E.DFSCAP || 1e12), DRS = +(E.DRS || 4e8);
const DSW = +(E.DSW || 1e15), DFSR2 = +(E.DFSR2 || DFSR), WDFS = +(E.WDFS || 1.3);  // a search op costs ~1.3 others
function setup(P) {
  P.chains = CHAINS.map(c => {
    const mr = alloc(8 * P.N), mc = alloc(8 * P.N), a = F64(mr, P.N), b = F64(mc, P.N);
    for (let i = 0; i < P.N; i++) {
      a[i] = c.seed ? 0.1 + 0.8 * (((Math.sin((i + c.seed * 7919) * 12.9898) * 43758.5453) % 1 + 1) % 1) : 0.5;
      b[i] = c.seed ? 0.1 + 0.8 * (((Math.sin((i + c.seed * 7919 + 5e5) * 12.9898) * 43758.5453) % 1 + 1) % 1) : 0.5;
    }
    return { ...c, mr, mc, it: 0 };
  });
  P.ci = 0; P.burst = 0; P.rnd = []; P.wDfs = 0; P.wDm = 0; P.rlen = DRS; P.rcap = DRS;
  for (let k = 0; k < RND; k++) {
    const x = alloc(16 * P.N), v = F64(x, 2 * P.N);
    for (let i = 0; i < 2 * P.N; i++) v[i] = ((Math.sin((i + k * 7919 + 1) * 12.9898) * 43758.5453) % 1 + 1) % 1;
    P.rnd.push(x);
  }
}
function dmIter(P, x) {
  const bad = wasm.dm(P.linesPtr, P.L, P.N, x, P.pp, BETA);
  work += WDM * wasm.ops_take();
  if (!bad) P.sol = F64(P.pp, P.N).slice();
}
function run(P, q) {
  const end = Math.min(BUDGET, work + q);
  while (!P.sol && work < end) {
    if (P.burst > 0) { dmIter(P, P.th[P.th.length - 1]); P.burst--; continue; }
    if (P.ci < P.chains.length) {
      const c = P.chains[P.ci];
      wasm.bp(P.linesPtr, P.H, P.L, c.mr, c.mc, c.bd);
      work += WBP * wasm.ops_take();
      c.it++;
      if (c.snaps.includes(c.it)) {
        const x = alloc(16 * P.N);
        F64(x, P.N).set(F64(c.mr, P.N));
        F64(x + 8 * P.N, P.N).set(F64(c.mc, P.N));
        P.th.push(x);
        P.burst = INITK;
        if (c.it == c.snaps[c.snaps.length - 1]) { P.ci++; if (P.ci == P.chains.length) P.th.push(...P.rnd); }
      }
    } else if (DFSR && !P.dfsDone && (P.wDfs < DSW ? P.wDfs * (1 - DFSR) <= P.wDm * DFSR
        : (P.dm0 ??= P.wDm, (P.wDfs - DSW) * (1 - DFSR2) <= (P.wDm - P.dm0) * DFSR2))) {
      if (!P.ds) { P.dg = alloc(P.N + P.L); P.ds = alloc(4 * (4 + 4 * P.N)); I32(P.ds, 4 + 4 * P.N).fill(0); }
      const c = P.chains[P.chains.length - 1];
      const r = wasm.dfs_run(P.linesPtr, P.W, P.H, P.dg, P.dg + P.N, c.mr, c.mc, P.ds, Math.min(DSL, (end - work) / WDFS));
      const o = WDFS * wasm.ops_take();
      work += o; P.wDfs += o;
      if (r == 1) P.sol = Float64Array.from(new Int8Array(mem.buffer, P.dg, P.N));
      if (r == 0 || P.wDfs >= DFSCAP) P.dfsDone = 1;
      if (DRS && P.wDfs >= P.rcap) { I32(P.ds, 4).fill(0); P.rcap = P.wDfs + (P.rlen *= 2); }
    } else {
      const x = P.th[P.cur], w0 = work;
      for (let k = 0; k < DMK && !P.sol; k++) dmIter(P, x);
      P.cur = (P.cur + 1) % P.th.length;
      P.wDm += work - w0;
    }
  }
}
Ps.forEach(setup);
let open = Ps.slice();
while (open.length && work < BUDGET) {
  for (const P of open) run(P, QUANT);
  open = open.filter(P => !P.sol);
}
for (const P of Ps) {
  const g = P.sol || F64(P.pp, P.N);
  let s = '';
  for (let y = 0; y < P.H; y++) { for (let x = 0; x < P.W; x++) s += g[y * P.W + x] > 0.5 ? '#' : '.'; s += '\n'; }
  fs.mkdirSync('/output/' + P.id, { recursive: true });
  fs.writeFileSync('/output/' + P.id + '/solution.txt', s);
}
