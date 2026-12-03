// Nonogram solver. Damped belief propagation (sum-product over each line's automaton) runs 300 sweeps; its row and
// column messages at sweeps 100 and 300 seed difference-map (divide-and-concur) threads. After that, a resumable
// BP-guided depth-first search with exact line propagation takes 3/4 of the puzzle's work, time-sliced against the DM
// threads and restarted after 4e8, 8e8, 16e8, ... work. The hot loops are s.c, compiled to s.wasm, and count their
// operations: all puzzles share one deterministic work budget, handed out round-robin, so cheap puzzles finish first
// and the rest goes to the hard ones. An unsolved puzzle still gets a full grid.
const fs = require('fs');
const BUDGET = 4.2e9, QUANT = 2e6;     // work units (~1.05 ns each on the dev Mac) for the set, and per puzzle per round
const SNAP = [100, 300], BD = 0.5, BETA = 0.8, DMK = 10;
const DFSR = 0.75, DSL = 1e6, DRS = 4e8, WDFS = 1.3;  // search share, slice, first restart; a search op costs ~1.3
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

const Ps = fs.readdirSync('/input').sort().map(id => {
  const t = fs.readFileSync('/input/' + id + '/puzzle.txt', 'utf8').trim().split('\n');
  const [W, H] = t[0].split(' ').map(Number), N = W * H, L = W + H;
  const linesPtr = alloc(32 * L);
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
  }
  const mr = alloc(8 * N), mc = alloc(8 * N);
  F64(mr, N).fill(0.5); F64(mc, N).fill(0.5);
  return { id, W, H, N, L, linesPtr, mr, mc, pp: alloc(16 * N), it: 0, th: [], cur: 0, burst: 0,
    wDfs: 0, wDm: 0, rlen: DRS, rcap: DRS, sol: null };
});

function dmIter(P, x) {
  const bad = wasm.dm(P.linesPtr, P.L, P.N, x, P.pp, BETA);
  work += wasm.ops_take();
  if (!bad) P.sol = F64(P.pp, P.N).slice();
}
function run(P, q) {
  const end = Math.min(BUDGET, work + q);
  while (!P.sol && work < end) {
    if (P.burst > 0) { dmIter(P, P.th[P.th.length - 1]); P.burst--; continue; }
    if (P.it < SNAP[1]) {
      wasm.bp(P.linesPtr, P.H, P.L, P.mr, P.mc, BD);
      work += wasm.ops_take();
      if (SNAP.includes(++P.it)) {   // new DM thread: x_row = row messages, x_col = column messages
        const x = alloc(16 * P.N);
        F64(x, P.N).set(F64(P.mr, P.N));
        F64(x + 8 * P.N, P.N).set(F64(P.mc, P.N));
        P.th.push(x);
        P.burst = 1;
      }
    } else if (!P.dfsDone && P.wDfs * (1 - DFSR) <= P.wDm * DFSR) {
      if (!P.ds) { P.dg = alloc(P.N + P.L); P.ds = alloc(4 * (4 + 4 * P.N)); I32(P.ds, 4 + 4 * P.N).fill(0); }
      const r = wasm.dfs_run(P.linesPtr, P.W, P.H, P.dg, P.dg + P.N, P.mr, P.mc, P.ds, Math.min(DSL, (end - work) / WDFS));
      const o = WDFS * wasm.ops_take();
      work += o; P.wDfs += o;
      if (r == 1) P.sol = Float64Array.from(new Int8Array(mem.buffer, P.dg, P.N));
      if (r == 0) P.dfsDone = 1;
      if (P.wDfs >= P.rcap) { I32(P.ds, 4).fill(0); P.rcap = P.wDfs + (P.rlen *= 2); }
    } else {
      const x = P.th[P.cur], w0 = work;
      for (let k = 0; k < DMK && !P.sol; k++) dmIter(P, x);
      P.cur = (P.cur + 1) % P.th.length;
      P.wDm += work - w0;
    }
  }
}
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
