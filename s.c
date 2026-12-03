// Hot loops of the nonogram solver, compiled to WebAssembly (see main.ts):
//   bp(lines, H, L, mr, mc, damp)        one damped sum-product sweep: rows (prior mc -> mr), then columns (mr -> mc)
//   dm(lines, L, N, x, p, beta)          one divide-and-concur difference-map step; returns the disagreeing cells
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
