// Hot loops of the nonogram solver, compiled to WebAssembly (see main.ts):
//   bp(lines, H, L, mr, mc, damp)        one damped sum-product sweep: rows (prior mc -> mr), then columns (mr -> mc)
//   dm(lines, L, N, x, p, beta)          one divide-and-concur difference-map step; returns the disagreeing cells
//   dfs_run(lines, W, H, g, dirty, mr, mc, S, cap)  resumable BP-guided search, see below
// Every inner loop adds to `ops`, read and cleared by ops_take(): the solver's deterministic work clock.
// A line is 8 ints: n, m (automaton states), k (blocks), sum (blocks + gaps), off (replica offset), idx*, p*, clue*.
typedef struct { int n, m, k, sum, off; int *idx; int *p; int *clue; } Line;

static double A[80 * 80], B[80 * 80], Pf[81], D[81 * 40];
static unsigned char C[81 * 40];
static double ops;          // inner-loop work actually done, read by ops_take()
double ops_take(void) { double o = ops; ops = 0; return o; }

static void bp_line(const Line *ln, const double *prior, double *out, double bd) {
  int n = ln->n, m = ln->m;
  const int *idx = ln->idx, *p = ln->p;
  for (int i = 0; i < n; i++) {
    double q = prior[idx[i]], sum = 0;
    int base = i * m, lo = i + m - 1 - n, hi = i + 1;
    if (lo < 0) lo = 0;
    if (hi > m - 1) hi = m - 1;
    ops += hi - lo + 4;
    if (lo > 0) A[base + lo - 1] = 0;
    if (hi < m - 1) A[base + hi + 1] = 0;
    for (int s = lo; s <= hi; s++) {
      double v;
      if (i == 0) v = s < 2 ? 1 : 0;
      else v = (p[s] ? 0 : A[base - m + s]) + (s ? A[base - m + s - 1] : 0);
      v *= p[s] ? q : 1 - q;
      A[base + s] = v; sum += v;
    }
    sum = 1 / sum;
    for (int s = lo; s <= hi; s++) A[base + s] *= sum;
  }
  for (int s = 0; s < m; s++) B[(n - 1) * m + s] = s >= m - 2 ? 1 : 0;
  for (int i = n - 2; i >= 0; i--) {
    double q = prior[idx[i + 1]], sum = 0;
    int base = i * m, nb = base + m, lo = i + m - 1 - n, hi = i + 1;
    if (lo < 0) lo = 0;
    if (hi > m - 1) hi = m - 1;
    ops += hi - lo + 4;
    if (lo > 0) B[base + lo - 1] = 0;
    if (hi < m - 1) B[base + hi + 1] = 0;
    for (int s = lo; s <= hi; s++) {
      double v = 0;
      if (!p[s]) v += B[nb + s] * (1 - q);
      if (s + 1 < m) v += B[nb + s + 1] * (p[s + 1] ? q : 1 - q);
      B[base + s] = v; sum += v;
    }
    sum = 1 / sum;
    for (int s = lo; s <= hi; s++) B[base + s] *= sum;
  }
  for (int i = 0; i < n; i++) {
    int lo = i + m - 1 - n, hi = i + 1, c = idx[i];
    if (lo < 0) lo = 0;
    if (hi > m - 1) hi = m - 1;
    ops += hi - lo + 6;
    double f = 0, e = 0;
    for (int s = lo; s <= hi; s++) { double v = A[i * m + s] * B[i * m + s]; if (p[s]) f += v; else e += v; }
    double q = prior[c], a = f / q, b = e / (1 - q), r = a / (a + b);
    if (!(r >= 0)) r = 0.5;
    if (r < 1e-9) r = 1e-9;
    if (r > 1 - 1e-9) r = 1 - 1e-9;
    out[c] = bd * out[c] + (1 - bd) * r;
  }
}

void bp(const Line *lines, int H, int L, double *mr, double *mc, double bd) {
  for (int l = 0; l < H; l++) bp_line(lines + l, mc, mr, bd);
  for (int l = H; l < L; l++) bp_line(lines + l, mr, mc, bd);
}

static void proj(const Line *ln, const double *src, double *dst) {
  int n = ln->n, k = ln->k, off = ln->off, S = n + 1;
  const int *idx = ln->idx, *clue = ln->clue;
  Pf[0] = 0;
  for (int i = 0; i < n; i++) Pf[i + 1] = Pf[i] + 2 * src[off + idx[i]] - 1;
  int lo = 0, hi = n - ln->sum;
  for (int j = 1; j <= k; j++) {
    int a = clue[j - 1], b = j * S, pb = b - S - a - 1;
    lo += a + (j > 1); hi += a + (j > 1);
    ops += hi - lo + 4;
    D[b + lo - 1] = -1e18;
    for (int i = lo; i <= hi; i++) {
      double v = D[b + i - 1], u = (j > 1 ? D[pb + i] : 0) + Pf[i] - Pf[i - a];
      unsigned char c = 0;
      if (u > v) { v = u; c = 1; }
      D[b + i] = v; C[b + i] = c;
    }
  }
  ops += 3 * n + 8;
  for (int i = 0; i < n; i++) dst[off + idx[i]] = 0;
  int i = n;
  for (int j = k; j > 0; j--) {
    while (!C[j * S + i]) i--;
    int a = clue[j - 1];
    for (int q = i - a; q < i; q++) dst[off + idx[q]] = 1;
    i -= a + 1;
  }
}

int dm(const Line *lines, int L, int N, double *x, double *p, double beta) {
  for (int l = 0; l < L; l++) proj(lines + l, x, p);
  int bad = 0;
  ops += 2 * N;
  for (int c = 0; c < N; c++) {
    if (p[c] != p[N + c]) bad++;
    double m = (2 * p[c] - x[c] + 2 * p[N + c] - x[N + c]) / 2;
    x[c] += beta * (m - p[c]);
    x[N + c] += beta * (m - p[N + c]);
  }
  return bad;
}

// ---------- BP-guided complete depth-first search (exact line propagation), for the portfolio
// g: one signed char a cell, -1 unknown, 0 empty, 1 filled. Marginal masses of the line given known cells (unknown
// cells weighted by prior, or 1/2 when prior is 0) land in Fm/Em; returns 0 when the line has no arrangement.
static double Fm[80], Em[80];
static int fbm(const Line *ln, const signed char *g, const double *prior) {
  int n = ln->n, m = ln->m;
  const int *idx = ln->idx, *p = ln->p;
  for (int i = 0; i < n; i++) {
    int c = idx[i];
    double q = g[c] >= 0 ? g[c] : prior ? prior[c] : 0.5, sum = 0;
    int base = i * m, lo = i + m - 1 - n, hi = i + 1;
    if (lo < 0) lo = 0;
    if (hi > m - 1) hi = m - 1;
    ops += hi - lo + 4;
    if (lo > 0) A[base + lo - 1] = 0;
    if (hi < m - 1) A[base + hi + 1] = 0;
    for (int s = lo; s <= hi; s++) {
      double v;
      if (i == 0) v = s < 2 ? 1 : 0;
      else v = (p[s] ? 0 : A[base - m + s]) + (s ? A[base - m + s - 1] : 0);
      v *= p[s] ? q : 1 - q;
      A[base + s] = v; sum += v;
    }
    if (!(sum > 0)) return 0;
    sum = 1 / sum;
    for (int s = lo; s <= hi; s++) A[base + s] *= sum;
  }
  for (int s = 0; s < m; s++) B[(n - 1) * m + s] = s >= m - 2 ? 1 : 0;
  for (int i = n - 2; i >= 0; i--) {
    int c = idx[i + 1];
    double q = g[c] >= 0 ? g[c] : prior ? prior[c] : 0.5, sum = 0;
    int base = i * m, nb = base + m, lo = i + m - 1 - n, hi = i + 1;
    if (lo < 0) lo = 0;
    if (hi > m - 1) hi = m - 1;
    ops += hi - lo + 4;
    if (lo > 0) B[base + lo - 1] = 0;
    if (hi < m - 1) B[base + hi + 1] = 0;
    for (int s = lo; s <= hi; s++) {
      double v = 0;
      if (!p[s]) v += B[nb + s] * (1 - q);
      if (s + 1 < m) v += B[nb + s + 1] * (p[s + 1] ? q : 1 - q);
      B[base + s] = v; sum += v;
    }
    if (!(sum > 0)) return 0;
    sum = 1 / sum;
    for (int s = lo; s <= hi; s++) B[base + s] *= sum;
  }
  for (int i = 0; i < n; i++) {
    int lo = i + m - 1 - n, hi = i + 1;
    if (lo < 0) lo = 0;
    if (hi > m - 1) hi = m - 1;
    ops += hi - lo + 4;
    double f = 0, e = 0;
    for (int s = lo; s <= hi; s++) { double v = A[i * m + s] * B[i * m + s]; if (p[s]) f += v; else e += v; }
    Fm[i] = f; Em[i] = e;
  }
  return 1;
}

static int W_, H_, L_, N_;
static const Line *LN;
static signed char *G;       // current grid
static unsigned char *DIRTY;
static double *MR, *MC;
static int *TR, TN;          // trail of assigned cells, for undo

static int prop(void) {
  for (int more = 1; more;) {
    more = 0;
    for (int l = 0; l < L_; l++) {
      if (!DIRTY[l]) continue;
      DIRTY[l] = 0;
      const Line *ln = LN + l;
      if (!fbm(ln, G, 0)) return 0;
      for (int i = 0; i < ln->n; i++) {
        int c = ln->idx[i];
        if (Fm[i] <= 0 && Em[i] <= 0) return 0;
        if (G[c] < 0 && (Fm[i] <= 0 || Em[i] <= 0)) {
          G[c] = Fm[i] > 0; TR[TN++] = c;
          DIRTY[c / W_] = 1; DIRTY[H_ + c % W_] = 1; more = 1;
        }
      }
    }
  }
  return 1;
}

static void bpk(void) {   // one BP sweep given the known cells
  for (int pass = 0; pass < 2; pass++) {
    int from = pass ? H_ : 0, to = pass ? L_ : H_;
    double *pri = pass ? MR : MC, *out = pass ? MC : MR;
    for (int l = from; l < to; l++) {
      const Line *ln = LN + l;
      int unk = 0;
      for (int i = 0; i < ln->n; i++) unk += G[ln->idx[i]] < 0;
      if (!unk) continue;
      fbm(ln, G, pri);
      for (int i = 0; i < ln->n; i++) {
        int c = ln->idx[i];
        if (G[c] >= 0) continue;
        double q = pri[c], a = Fm[i] / q, b = Em[i] / (1 - q), r = a / (a + b);
        if (!(r >= 0)) r = 0.5;
        if (r < 1e-9) r = 1e-9;
        if (r > 1 - 1e-9) r = 1 - 1e-9;
        out[c] = r;
      }
    }
  }
}

// Resumable search: runs until about `cap` more ops are spent, then returns -1; 1 = solved (grid in g), 0 = exhausted.
// All state lives in caller memory: g (N bytes), dirty (L bytes), mr/mc (N doubles, overwritten), and S (4 + 4N
// ints, zeroed before the first call): S[0] depth, S[1] trail length, S[2] 0 fresh / 1 expand next; then per
// depth the decision (cell * 2 + first value), the trail mark and whether the second branch was taken; then the trail.
int dfs_run(const Line *lines, int W, int H, signed char *g, unsigned char *dirty, double *mr, double *mc,
            int *S, double cap) {
  LN = lines; W_ = W; H_ = H; L_ = W + H; N_ = W * H; G = g; DIRTY = dirty; MR = mr; MC = mc;
  int *dec = S + 4, *mark = dec + N_, *br = mark + N_;
  TR = br + N_;
  int d = S[0];
  TN = S[1];
  if (!S[2]) {
    for (int c = 0; c < N_; c++) g[c] = -1;
    for (int l = 0; l < L_; l++) dirty[l] = 1;
    d = 0; TN = 0; S[2] = 1;
  }
  double end = ops + cap;
  int res = -1;
  while (ops < end) {
    if (prop()) {
      bpk();
      int best = -1, bv = 0; double bc = -1;
      for (int c = 0; c < N_; c++) if (G[c] < 0) {
        double a = MR[c] * MC[c], b = (1 - MR[c]) * (1 - MC[c]), cf = (a > b ? a : b) / (a + b);
        if (cf > bc) { bc = cf; best = c; bv = a > b; }
      }
      ops += N_;
      if (best < 0) { res = 1; break; }
      dec[d] = best * 2 + bv; mark[d] = TN; br[d] = 0; d++;
      G[best] = bv; TR[TN++] = best;
      DIRTY[best / W_] = 1; DIRTY[H_ + best % W_] = 1;
      continue;
    }
    for (int l = 0; l < L_; l++) DIRTY[l] = 0;     // contradiction: undo to the deepest untried branch
    while (d > 0 && br[d - 1]) d--;
    if (!d) { res = 0; break; }
    int f = d - 1, c = dec[f] >> 1;
    while (TN > mark[f]) G[TR[--TN]] = -1;
    br[f] = 1; G[c] = !(dec[f] & 1); TR[TN++] = c;
    DIRTY[c / W_] = 1; DIRTY[H_ + c % W_] = 1;
  }
  S[0] = d; S[1] = TN;
  return res;
}
