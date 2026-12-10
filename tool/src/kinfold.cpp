// KinFold: root-level orthogroup inference from multi-genome protein sets.
// Original implementation (C++17, no external dependencies).
//
// Pipeline:
//   1. read flat tar of *.faa
//   2. hashed spaced-seed index over a reduced amino-acid alphabet
//   3. per-query two-hit-per-diagonal prefilter + ungapped x-drop extension
//   4. banded affine-gap local alignment (BLOSUM62, 11/1) of selected pairs
//   5. length / genome-pair score normalisation, reciprocal-best-hit
//      thresholds, edge selection
//   6. Markov clustering (own sparse implementation) of the edge graph
//   7. TSV output
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace std;
typedef uint32_t u32;
typedef uint64_t u64;

// ----------------------------------------------------------------------------
// utilities
// ----------------------------------------------------------------------------
static int NT = 1;
static chrono::steady_clock::time_point T0;
static double now_s() {
  return chrono::duration<double>(chrono::steady_clock::now() - T0).count();
}
static void logmsg(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#include <cstdarg>
static void logmsg(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "[kinfold %8.2fs] ", now_s());
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
}

template <class F>
static void pfor(size_t n, size_t grain, F&& f) {
  if (n == 0) return;
  if (grain == 0) grain = 1;
  atomic<size_t> next(0);
  auto worker = [&](int tid) {
    for (;;) {
      size_t b = next.fetch_add(grain);
      if (b >= n) break;
      size_t e = min(n, b + grain);
      f(tid, b, e);
    }
  };
  int nt = (int)min<size_t>((size_t)NT, (n + grain - 1) / grain);
  if (nt <= 1) {
    worker(0);
    return;
  }
  vector<thread> th;
  for (int t = 1; t < nt; t++) th.emplace_back(worker, t);
  worker(0);
  for (auto& t : th) t.join();
}

static double envd(const char* name, double def) {
  const char* v = getenv(name);
  if (!v || !*v) return def;
  return atof(v);
}

// ----------------------------------------------------------------------------
// alphabet and scoring
// ----------------------------------------------------------------------------
static const char* AA = "ARNDCQEGHILKMFPSTWYV";
static const int8_t B62[20][20] = {
    {4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0},
    {-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3},
    {-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3},
    {-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3},
    {0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1},
    {-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2},
    {-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2},
    {0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3},
    {-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3},
    {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3},
    {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1},
    {-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2},
    {-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1},
    {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1},
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2},
    {1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2},
    {0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0},
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3},
    {-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1},
    {0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4}};

enum { CX = 20, CSENT = 24, NCODE = 25 };
static int8_t MAT[NCODE][NCODE];
static uint8_t ENC[256];
static uint8_t RED[NCODE];  // reduced alphabet letter, 255 = invalid
static const int NRED = 10;
static const int GAP_OPEN = 12;  // cost of the first gap residue (11 + 1)
static const int GAP_EXT = 1;

static void init_tables() {
  for (int i = 0; i < 256; i++) ENC[i] = CX;
  for (int i = 0; i < 20; i++) {
    ENC[(uint8_t)AA[i]] = (uint8_t)i;
    ENC[(uint8_t)(AA[i] + 32)] = (uint8_t)i;
  }
  for (int i = 0; i < NCODE; i++)
    for (int j = 0; j < NCODE; j++) {
      int v;
      if (i == CSENT || j == CSENT) v = -100;
      else if (i >= 20 || j >= 20) v = -1;
      else v = B62[i][j];
      MAT[i][j] = (int8_t)v;
    }
  // reduced alphabet groups (own grouping from BLOSUM62 positive pairs)
  const char* groups[NRED] = {"AST", "C", "DENQ", "KR", "H", "G", "P", "ILVM", "FY", "W"};
  for (int i = 0; i < NCODE; i++) RED[i] = 255;
  for (int g = 0; g < NRED; g++)
    for (const char* c = groups[g]; *c; c++) RED[ENC[(uint8_t)*c]] = (uint8_t)g;
}

// ----------------------------------------------------------------------------
// input
// ----------------------------------------------------------------------------
struct DB {
  vector<string> ids;
  vector<u32> sp;      // genome index per protein
  vector<u64> off;     // start offset in S per protein (size N+1 semantics: off[i]+len[i] is a sentinel)
  vector<u32> len;
  vector<uint8_t> S;   // concatenated residues with sentinels
  int G = 0;
  size_t N = 0;
};

static u64 tar_num(const unsigned char* p, int n) {
  if (p[0] & 0x80) {  // base-256
    u64 v = p[0] & 0x7f;
    for (int i = 1; i < n; i++) v = (v << 8) | p[i];
    return v;
  }
  u64 v = 0;
  for (int i = 0; i < n; i++) {
    if (p[i] >= '0' && p[i] <= '7') v = v * 8 + (p[i] - '0');
    else if (p[i] == 0) break;
  }
  return v;
}

static void parse_fasta(const char* buf, size_t n, int genome, DB& db) {
  size_t i = 0;
  bool have = false;
  while (i < n) {
    size_t e = i;
    while (e < n && buf[e] != '\n') e++;
    if (e > i && buf[i] == '>') {
      if (have) {
        db.len.push_back((u32)(db.S.size() - db.off.back()));
        db.S.push_back(CSENT);
      }
      size_t a = i + 1, b = a;
      while (b < e && !isspace((unsigned char)buf[b])) b++;
      db.ids.emplace_back(buf + a, b - a);
      db.sp.push_back((u32)genome);
      db.off.push_back(db.S.size());
      have = true;
    } else if (have) {
      for (size_t k = i; k < e; k++) {
        unsigned char c = (unsigned char)buf[k];
        if (c == '*' || c == '-' || c == '.' || isspace(c)) continue;
        db.S.push_back(ENC[c]);
      }
    }
    i = e + 1;
  }
  if (have) {
    db.len.push_back((u32)(db.S.size() - db.off.back()));
    db.S.push_back(CSENT);
  }
}

static bool read_tar(const char* path, DB& db) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  db.S.push_back(CSENT);
  unsigned char hdr[512];
  vector<char> buf;
  string longname;
  int genome = 0;
  while (fread(hdr, 1, 512, f) == 512) {
    bool allzero = true;
    for (int i = 0; i < 512; i++)
      if (hdr[i]) { allzero = false; break; }
    if (allzero) continue;
    u64 size = tar_num(hdr + 124, 12);
    char type = (char)hdr[156];
    string name;
    if (!longname.empty()) {
      name = longname;
      longname.clear();
    } else {
      char nm[101];
      memcpy(nm, hdr, 100);
      nm[100] = 0;
      name = nm;
      if (memcmp(hdr + 257, "ustar", 5) == 0 && hdr[345]) {
        char pf[156];
        memcpy(pf, hdr + 345, 155);
        pf[155] = 0;
        name = string(pf) + "/" + name;
      }
    }
    u64 padded = (size + 511) / 512 * 512;
    if (type == 'L') {  // GNU long name
      buf.resize(padded);
      if (fread(buf.data(), 1, padded, f) != padded) break;
      longname.assign(buf.data(), strnlen(buf.data(), size));
      continue;
    }
    bool regular = (type == '0' || type == 0 || type == '7');
    bool faa = name.size() >= 4 && name.compare(name.size() - 4, 4, ".faa") == 0;
    if (regular && faa) {
      buf.resize(padded);
      if (padded && fread(buf.data(), 1, padded, f) != padded) break;
      size_t before = db.ids.size();
      parse_fasta(buf.data(), size, genome, db);
      if (db.ids.size() > before) genome++;
    } else {
      if (fseeko(f, (off_t)padded, SEEK_CUR) != 0) break;
    }
  }
  fclose(f);
  db.G = genome;
  db.N = db.ids.size();
  return true;
}

// ----------------------------------------------------------------------------
// seed index
// ----------------------------------------------------------------------------
struct Shape {
  int w = 0, span = 0;
  int offs[16];
};

static vector<Shape> make_shapes(int w, int ns) {
  // deterministic pseudo-random spaced patterns: first and last position fixed
  vector<Shape> out;
  u64 st = 0x243F6A8885A308D3ULL;
  auto rnd = [&]() {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17;
    return st;
  };
  vector<u64> seen;
  int tries = 0;
  while ((int)out.size() < ns && tries < 100000) {
    tries++;
    int k = (int)out.size();
    int gaps = (k == 0) ? 0 : 2 + (k % 4);  // number of don't-care positions
    int span = w + gaps;
    vector<int> pat(span, 1);
    int placed = 0, guard = 0;
    while (placed < gaps && guard < 1000) {
      guard++;
      int p = 1 + (int)(rnd() % (u64)(span - 2));
      if (pat[p]) { pat[p] = 0; placed++; }
    }
    u64 key = 0;
    for (int i = 0; i < span; i++) key = key * 2 + pat[i];
    key = key * 64 + span;
    if (find(seen.begin(), seen.end(), key) != seen.end()) continue;
    seen.push_back(key);
    Shape s;
    s.w = w; s.span = span;
    int c = 0;
    for (int i = 0; i < span; i++)
      if (pat[i]) s.offs[c++] = i;
    out.push_back(s);
  }
  return out;
}

struct Index {
  int bits = 0;
  vector<Shape> shapes;
  vector<vector<u32>> starts;   // per shape: 2^bits+1
  vector<vector<u32>> entries;  // per shape
};

// returns false if seed invalid / low complexity
static inline bool seed_hash(const uint8_t* s, const Shape& sh, int bits, u32& h) {
  u64 code = 0;
  unsigned mask = 0;
  for (int k = 0; k < sh.w; k++) {
    uint8_t r = RED[s[sh.offs[k]]];
    if (r == 255) return false;
    code = code * NRED + r;
    mask |= 1u << r;
  }
  if (__builtin_popcount(mask) < 3) return false;
  h = (u32)((code * 0x9E3779B97F4A7C15ULL + 0x7F4A7C15ULL) >> (64 - bits));
  return true;
}

static void build_index(const DB& db, Index& ix, u32 bucket_cap) {
  size_t ns = ix.shapes.size();
  ix.starts.assign(ns, {});
  ix.entries.assign(ns, {});
  const size_t nb = (size_t)1 << ix.bits;
  const size_t R = db.S.size();
  const uint8_t* S = db.S.data();
  const u32 NONE = 0xFFFFFFFFu;
  vector<u32> hv(R);   // seed hash per position for the current shape
  vector<u32> cur(nb);
  const size_t T = (size_t)NT;
  for (size_t si = 0; si < ns; si++) {
    const Shape& sh = ix.shapes[si];
    // seeds spanning a sentinel are invalid by construction (reduced code 255)
    const size_t lim = R >= (size_t)sh.span ? R - (size_t)sh.span + 1 : 0;
    pfor(R, 1 << 16, [&](int, size_t b, size_t e) {
      for (size_t pos = b; pos < e; pos++) {
        u32 h;
        hv[pos] = (pos < lim && seed_hash(S + pos, sh, ix.bits, h)) ? h : NONE;
      }
    });
    vector<u32>& st = ix.starts[si];
    st.assign(nb + 1, 0);
    // count; each worker owns a contiguous hash range, so writes never collide
    pfor(T, 1, [&](int, size_t tb, size_t te) {
      for (size_t t = tb; t < te; t++) {
        u32 lo = (u32)((u64)nb * t / T), hi = (u32)((u64)nb * (t + 1) / T);
        for (size_t pos = 0; pos < R; pos++) {
          u32 h = hv[pos];
          if (h >= lo && h < hi) st[(size_t)h + 1]++;
        }
      }
    });
    for (size_t k = 1; k <= nb; k++)
      if (st[k] > bucket_cap) st[k] = 0;  // drop overfull buckets
    for (size_t k = 1; k <= nb; k++) st[k] += st[k - 1];
    memcpy(cur.data(), st.data(), nb * sizeof(u32));
    vector<u32>& en = ix.entries[si];
    en.resize(st[nb]);
    pfor(T, 1, [&](int, size_t tb, size_t te) {
      for (size_t t = tb; t < te; t++) {
        u32 lo = (u32)((u64)nb * t / T), hi = (u32)((u64)nb * (t + 1) / T);
        for (size_t pos = 0; pos < R; pos++) {
          u32 h = hv[pos];
          if (h >= lo && h < hi && st[(size_t)h + 1] != st[h]) en[cur[h]++] = (u32)pos;
        }
      }
    });
  }
}

// ----------------------------------------------------------------------------
// prefilter
// ----------------------------------------------------------------------------
struct HSP {
  u32 t;
  int diag;   // target pos - query pos
  int score;
};
struct PairRec {
  u32 a, b;      // a < b
  int dlo, dhi;  // diag = pos_b - pos_a
};

static void radix_sort_hits(vector<u64>& a, vector<u64>& tmp, int lowbit, int nbits) {
  size_t n = a.size();
  if (n < 512) {
    sort(a.begin(), a.end());
    return;
  }
  tmp.resize(n);
  u64* src = a.data();
  u64* dst = tmp.data();
  const int RB = 11;
  size_t cnt[1 << RB];
  for (int sh = lowbit; sh < lowbit + nbits; sh += RB) {
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0; i < n; i++) cnt[(src[i] >> sh) & ((1 << RB) - 1)]++;
    size_t sum = 0;
    for (int k = 0; k < (1 << RB); k++) {
      size_t c = cnt[k];
      cnt[k] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; i++) dst[cnt[(src[i] >> sh) & ((1 << RB) - 1)]++] = src[i];
    swap(src, dst);
  }
  if (src != a.data()) memcpy(a.data(), src, n * sizeof(u64));
}

static inline int ungapped_extend(const uint8_t* q, const uint8_t* t, int xdrop, int& qs, int& qe) {
  // q,t point at the seed start (same diagonal). Sentinels bound both sequences.
  int s = 0, best = 0, be = 0;
  for (int k = 0;; k++) {
    s += MAT[q[k]][t[k]];
    if (s > best) { best = s; be = k + 1; }
    else if (best - s > xdrop) break;
  }
  int s2 = 0, best2 = 0, bs = 0;
  for (int k = 1;; k++) {
    s2 += MAT[q[-k]][t[-k]];
    if (s2 > best2) { best2 = s2; bs = k; }
    else if (best2 - s2 > xdrop) break;
  }
  qs = -bs;
  qe = be;
  return best + best2;
}

struct Params {
  int w = 0, nshape = 8, bits = 0;
  u32 bucket_cap = 0;
  int xdrop = 20;
  int t_hsp = 24;
  int t_cand = 48, t_cand0 = 48, t_cand2 = 72;
  int kper = 0, ktotal = 0, cmax = 4000;
  int band_pad = 24, band_max = 256;
  double evalue = 1e-3;
  double infl = 1.5;
  int mcl_k = 120;
  double mcl_prune = 1e-4;
};

// ----------------------------------------------------------------------------
// banded local alignment; a = profile sequence (columns), b = row sequence
// band over e = pos_a - pos_b in [elo, ehi]
// ----------------------------------------------------------------------------
struct AlignWS {
  vector<int> H, F, h0, g;
  vector<int16_t> prof;  // NCODE x (la)
  int la = 0;
};

static void build_profile(const uint8_t* a, int la, AlignWS& ws) {
  ws.la = la;
  ws.prof.resize((size_t)21 * la);
  for (int c = 0; c < 21; c++) {
    int16_t* p = ws.prof.data() + (size_t)c * la;
    const int8_t* m = MAT[c];
    for (int j = 0; j < la; j++) p[j] = m[a[j]];
  }
}

static int banded_sw(const uint8_t* b, int lb, int elo, int ehi, AlignWS& ws) {
  const int la = ws.la;
  if (elo < -(lb - 1)) elo = -(lb - 1);
  if (ehi > la - 1) ehi = la - 1;
  if (elo > ehi) return 0;
  const int W = ehi - elo + 1;
  const int NEG = -1000000;
  ws.H.assign(W + 2, 0);
  ws.F.assign(W + 2, NEG);
  ws.h0.resize(W + 2);
  ws.g.resize(W + 2);
  int* H = ws.H.data();
  int* F = ws.F.data();
  int* h0 = ws.h0.data();
  int best = 0;
  int i0 = max(0, -ehi), i1 = min(lb - 1, la - 1 - elo);
  for (int i = i0; i <= i1; i++) {
    int c = b[i];
    if (c > 20) c = 20;
    const int16_t* pr = ws.prof.data() + (size_t)c * la + (i + elo);
    int klo = max(0, -i - elo), khi = min(W - 1, la - 1 - i - elo);
    // pass 1: diagonal and vertical moves (vectorisable)
    for (int k = klo; k <= khi; k++) {
      int f = max(H[k + 1] - GAP_OPEN, F[k + 1] - GAP_EXT);
      int h = H[k] + pr[k];
      h = max(h, 0);
      h = max(h, f);
      F[k] = f;
      h0[k] = h;
    }
    // pass 2: horizontal gaps as running max (sequential but cheap)
    int run = NEG;  // max over m<k of h[m] - GAP_OPEN - (k-1-m)*GAP_EXT
    int rowbest = 0;
    for (int k = klo; k <= khi; k++) {
      int h = max(h0[k], run);
      run = max(run - GAP_EXT, h - GAP_OPEN);
      H[k] = h;
      rowbest = max(rowbest, h);
    }
    if (rowbest > best) best = rowbest;
  }
  return best;
}

// ----------------------------------------------------------------------------
// main pipeline
// ----------------------------------------------------------------------------
struct UF {
  vector<u32> p;
  explicit UF(size_t n) : p(n) { iota(p.begin(), p.end(), 0u); }
  u32 find(u32 x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
  }
  void unite(u32 a, u32 b) {
    a = find(a); b = find(b);
    if (a == b) return;
    if (a < b) p[b] = a; else p[a] = b;
  }
};

struct Edge {
  u32 t;
  float s;
};

int main(int argc, char** argv) {
  T0 = chrono::steady_clock::now();
  if (argc < 4) {
    fprintf(stderr, "usage: %s <proteomes.tar> <out.tsv> <threads>\n", argv[0]);
    return 2;
  }
  NT = max(1, atoi(argv[3]));
  init_tables();
  DB db;
  if (!read_tar(argv[1], db)) {
    fprintf(stderr, "cannot read %s\n", argv[1]);
    return 1;
  }
  const size_t N = db.N;
  const int G = db.G;
  const u64 R = db.S.size();
  logmsg("read %zu proteins, %d genomes, %llu residues", N, G, (unsigned long long)R);
  if (N == 0) {
    FILE* fo = fopen(argv[2], "w");
    if (fo) fclose(fo);
    return 0;
  }
  if (R >= 0xFFF00000ULL) {
    fprintf(stderr, "input too large for 32-bit positions\n");
    return 1;
  }

  // ---------------- parameters ----------------
  Params P;
  {
    // reduced-letter composition -> per-position random match probability
    double cnt[NRED] = {0};
    double tot = 0;
    for (size_t i = 0; i < db.S.size(); i += 1 + db.S.size() / 5000000) {
      uint8_t r = RED[db.S[i]];
      if (r != 255) { cnt[r]++; tot++; }
    }
    double pm = 0;
    for (int k = 0; k < NRED; k++) pm += (cnt[k] / max(1.0, tot)) * (cnt[k] / max(1.0, tot));
    if (pm <= 0) pm = 0.18;
    {
      // work per query grows with (number of shapes) x (homologues per query ~ genomes):
      // fewer shapes for very large or many-genome inputs keeps time and memory bounded
      int byres = R <= 300000000ULL ? 8 : (R <= 1200000000ULL ? 4 : 2);
      int bygen = G <= 40 ? 8 : (G <= 80 ? 6 : (G <= 160 ? 4 : 2));
      P.nshape = (int)envd("OG_NSHAPE", min(byres, bygen));
    }
    double budget = envd("OG_BUDGET", 6e10);
    int w = 5;
    for (; w < 12; w++) {
      double occ = (double)R * pow(pm, w);         // random hits per query position per shape
      double total = (double)R * P.nshape * occ;   // total random seed hits
      double h = 500.0 * P.nshape * occ;           // per average query
      double rand2 = h * h / (2.0 * (double)R);    // random two-hit diagonals per query
      if (total <= budget && rand2 <= 3000) break;
    }
    P.w = (int)envd("OG_W", w);
    int bits = 16;
    while (bits < 27 && ((u64)2 << bits) < R) bits++;
    P.bits = (int)envd("OG_BITS", bits);
    P.bucket_cap = (u32)envd("OG_CAP", max(400.0, 24.0 * G));
    P.kper = (int)envd("OG_KPER", max(3.0, min(20.0, ceil(240.0 / max(1, G)))));
    P.ktotal = (int)envd("OG_KTOTAL", 400);
    P.cmax = (int)envd("OG_CMAX", max(200.0, min(4000.0, 4e9 / (20.0 * (double)N))));
    P.t_hsp = (int)envd("OG_THSP", P.t_hsp);
    P.t_cand = (int)envd("OG_TCAND", P.t_cand);
    P.xdrop = (int)envd("OG_XDROP", P.xdrop);
    P.band_pad = (int)envd("OG_BANDPAD", P.band_pad);
    P.band_max = (int)envd("OG_BANDMAX", P.band_max);
    P.evalue = envd("OG_EVALUE", P.evalue);
    P.infl = envd("OG_INFL", P.infl);
    P.mcl_k = (int)envd("OG_MCLK", P.mcl_k);
    P.mcl_prune = envd("OG_MCLPRUNE", P.mcl_prune);
    logmsg("params: pm=%.3f w=%d nshape=%d bits=%d cap=%u kper=%d ktotal=%d", pm, P.w, P.nshape,
           P.bits, P.bucket_cap, P.kper, P.ktotal);
  }

  // ---------------- index ----------------
  Index ix;
  ix.bits = P.bits;
  ix.shapes = make_shapes(P.w, P.nshape);
  build_index(db, ix, P.bucket_cap);
  {
    u64 tot = 0;
    for (auto& e : ix.entries) tot += e.size();
    logmsg("index built: %llu entries", (unsigned long long)tot);
  }

  // ---------------- prefilter ----------------
  vector<vector<PairRec>> tl_pairs(NT);
  struct CandRec { u32 q, t; int rank, dlo, dhi; };
  vector<vector<CandRec>> tl_cands(NT);
  {
    const int SEG = 1024;
    struct TL {
      vector<u64> hits, tmp;
      vector<HSP> hsps;
      vector<int> qpos;
      struct Cand { u32 t; int rank, dlo, dhi; u32 spc; };
      vector<Cand> cands;
    };
    vector<TL> tls(NT);
    atomic<u64> n_hits(0), n_ext(0);
    pfor(N, 16, [&](int tid, size_t qb, size_t qe_) {
      TL& tl = tls[tid];
      u64 lhits = 0, lext = 0;
      for (size_t q = qb; q < qe_; q++) {
        const int L = (int)db.len[q];
        const u64 qoff = db.off[q];
        const uint8_t* qs = db.S.data() + qoff;
        const u64 qend = qoff + (u64)L;
        tl.hsps.clear();
        for (int seg0 = 0; seg0 < L; seg0 += SEG) {
          int seg1 = min(L, seg0 + SEG);
          tl.hits.clear();
          for (size_t si = 0; si < ix.shapes.size(); si++) {
            const Shape& sh = ix.shapes[si];
            const u32* st = ix.starts[si].data();
            const u32* en = ix.entries[si].data();
            for (int i = seg0; i < seg1 && i + sh.span <= L; i++) {
              u32 h;
              if (!seed_hash(qs + i, sh, ix.bits, h)) continue;
              u32 a = st[h], b = st[h + 1];
              if (a == b) continue;
              // entries are position-sorted: keep only targets located after this query
              const u32* lo = en + a;
              const u32* hi = en + b;
              if ((u64)*lo < qend) lo = lower_bound(lo, hi, (u32)qend);
              for (; lo < hi; lo++) {
                u64 p = *lo;
                tl.hits.push_back(((p + (u64)L - (u64)i) << 20) | (u64)i);
              }
            }
          }
          lhits += tl.hits.size();
          if (tl.hits.size() < 2) continue;
          radix_sort_hits(tl.hits, tl.tmp, 20, 33);
          const u64* hv = tl.hits.data();
          size_t nh = tl.hits.size();
          size_t r0 = 0;
          u32 lastt = 0;
          while (r0 < nh) {
            u64 dk = hv[r0] >> 20;
            size_t r1 = r0 + 1;
            while (r1 < nh && (hv[r1] >> 20) == dk) r1++;
            if (r1 - r0 >= 2) {
              tl.qpos.clear();
              for (size_t k = r0; k < r1; k++) tl.qpos.push_back((int)(hv[k] & 0xFFFFF));
              sort(tl.qpos.begin(), tl.qpos.end());
              // locate target
              u64 p0 = dk - (u64)L + (u64)tl.qpos[0];
              u32 t = lastt;
              if (!(p0 >= db.off[t] && p0 < db.off[t] + db.len[t])) {
                t = (u32)(upper_bound(db.off.begin(), db.off.end(), p0) - db.off.begin() - 1);
                lastt = t;
              }
              if (p0 < db.off[t] + db.len[t]) {
                int best = 0, lastend = -1;
                for (int i : tl.qpos) {
                  if (i < lastend) continue;
                  u64 p = dk - (u64)L + (u64)i;
                  if (p < db.off[t] || p >= db.off[t] + db.len[t]) continue;
                  int a, b;
                  int sc = ungapped_extend(qs + i, db.S.data() + p, P.xdrop, a, b);
                  lext++;
                  lastend = i + b;
                  if (sc > best) best = sc;
                }
                if (best >= P.t_hsp) {
                  int diag = (int)((long long)(p0 - db.off[t]) - (long long)tl.qpos[0]);
                  tl.hsps.push_back({t, diag, best});
                }
              }
            }
            r0 = r1;
          }
        }
        if (tl.hsps.empty()) continue;
        // aggregate per target
        sort(tl.hsps.begin(), tl.hsps.end(), [](const HSP& x, const HSP& y) {
          if (x.t != y.t) return x.t < y.t;
          if (x.score != y.score) return x.score > y.score;
          return x.diag < y.diag;
        });
        tl.cands.clear();
        size_t n = tl.hsps.size();
        for (size_t a = 0; a < n;) {
          size_t b = a;
          while (b < n && tl.hsps[b].t == tl.hsps[a].t) b++;
          int best = tl.hsps[a].score;
          bool ok = best >= P.t_cand;
          if (!ok && best >= P.t_cand0) {
            for (size_t k = a + 1; k < b; k++)
              if (tl.hsps[k].diag != tl.hsps[a].diag) { ok = best + tl.hsps[k].score >= P.t_cand2; break; }
          }
          if (ok) {
            int dbest = tl.hsps[a].diag;
            int second = 0;
            int dlo = dbest, dhi = dbest;
            int half = P.band_max / 2;
            for (size_t k = a + 1; k < b; k++) {
              int d = tl.hsps[k].diag;
              if (d == dbest) continue;
              if (second == 0) second = tl.hsps[k].score;
              if (d < dbest - half || d > dbest + half) continue;
              dlo = min(dlo, d);
              dhi = max(dhi, d);
            }
            u32 t = tl.hsps[a].t;
            tl.cands.push_back({t, best + second / 2, dlo - P.band_pad, dhi + P.band_pad, db.sp[t]});
          }
          a = b;
        }
        if (tl.cands.size() > (size_t)P.cmax) {
          nth_element(tl.cands.begin(), tl.cands.begin() + P.cmax, tl.cands.end(), [](const TL::Cand& x, const TL::Cand& y) {
            if (x.rank != y.rank) return x.rank > y.rank;
            return x.t < y.t;
          });
          tl.cands.resize(P.cmax);
        }
        for (auto& c : tl.cands) tl_cands[tid].push_back({(u32)q, c.t, c.rank, c.dlo, c.dhi});
      }
      n_hits += lhits;
      n_ext += lext;
    });
    logmsg("prefilter done: %llu seed hits, %llu ungapped extensions", (unsigned long long)n_hits.load(),
           (unsigned long long)n_ext.load());
  }
  // free index
  { Index tmp; swap(ix, tmp); }

  // ---------------- per-protein candidate selection (both endpoints) ----------------
  {
    vector<CandRec> cr;
    {
      size_t tot = 0;
      for (auto& v : tl_cands) tot += v.size();
      cr.reserve(tot);
      for (auto& v : tl_cands) {
        cr.insert(cr.end(), v.begin(), v.end());
        vector<CandRec>().swap(v);
      }
    }
    const size_t E = cr.size();
    vector<u64> ns(N + 1, 0);
    for (size_t k = 0; k < E; k++) { ns[cr[k].q + 1]++; ns[cr[k].t + 1]++; }
    for (size_t i = 0; i < N; i++) ns[i + 1] += ns[i];
    vector<u32> inc(ns[N]);
    {
      vector<u64> cur(ns.begin(), ns.end() - 1);
      for (size_t k = 0; k < E; k++) { inc[cur[cr[k].q]++] = (u32)k; inc[cur[cr[k].t]++] = (u32)k; }
    }
    vector<uint8_t> selA(E, 0), selB(E, 0);  // selected by the q endpoint / by the t endpoint
    pfor(N, 256, [&](int, size_t b, size_t e) {
      struct It { u32 spc; int rank; u32 other; u32 idx; };
      vector<It> v, v2;
      for (size_t x = b; x < e; x++) {
        v.clear();
        for (u64 k = ns[x]; k < ns[x + 1]; k++) {
          const CandRec& c = cr[inc[k]];
          u32 other = c.q == (u32)x ? c.t : c.q;
          v.push_back({db.sp[other], c.rank, other, inc[k]});
        }
        sort(v.begin(), v.end(), [](const It& a, const It& c) {
          if (a.spc != c.spc) return a.spc < c.spc;
          if (a.rank != c.rank) return a.rank > c.rank;
          return a.other < c.other;
        });
        v2.clear();
        for (size_t a = 0; a < v.size();) {
          size_t c = a;
          while (c < v.size() && v[c].spc == v[a].spc) c++;
          size_t keep = min<size_t>(c - a, (size_t)P.kper);
          for (size_t k = a; k < a + keep; k++) v2.push_back(v[k]);
          a = c;
        }
        if ((int)v2.size() > P.ktotal) {
          sort(v2.begin(), v2.end(), [](const It& a, const It& c) {
            if (a.rank != c.rank) return a.rank > c.rank;
            return a.other < c.other;
          });
          v2.resize(P.ktotal);
        }
        for (auto& it : v2) {
          if (cr[it.idx].q == (u32)x) selA[it.idx] = 1; else selB[it.idx] = 1;
        }
      }
    });
    size_t nsel = 0;
    for (size_t k = 0; k < E; k++)
      if (selA[k] | selB[k]) { tl_pairs[0].push_back({cr[k].q, cr[k].t, cr[k].dlo, cr[k].dhi}); nsel++; }
    logmsg("candidates: %zu stored, %zu selected", E, nsel);
  }

  // ---------------- unique pairs (counting sort by a) ----------------
  vector<u64> pstart(N + 1, 0);
  vector<PairRec> pairs;
  {
    size_t tot = 0;
    for (auto& v : tl_pairs) {
      tot += v.size();
      for (auto& r : v) pstart[r.a + 1]++;
    }
    for (size_t i = 0; i < N; i++) pstart[i + 1] += pstart[i];
    pairs.resize(tot);
    vector<u64> cur(pstart.begin(), pstart.end() - 1);
    for (auto& v : tl_pairs) {
      for (auto& r : v) pairs[cur[r.a]++] = r;
      vector<PairRec>().swap(v);
    }
    // sort each group by b and merge duplicates in place
    vector<u64> newcnt(N, 0);
    pfor(N, 256, [&](int, size_t b, size_t e) {
      for (size_t a = b; a < e; a++) {
        PairRec* p0 = pairs.data() + pstart[a];
        PairRec* p1 = pairs.data() + pstart[a + 1];
        sort(p0, p1, [](const PairRec& x, const PairRec& y) { return x.b < y.b; });
        size_t m = 0;
        for (PairRec* p = p0; p < p1; p++) {
          if (m && p0[m - 1].b == p->b) {
            p0[m - 1].dlo = min(p0[m - 1].dlo, p->dlo);
            p0[m - 1].dhi = max(p0[m - 1].dhi, p->dhi);
          } else p0[m++] = *p;
        }
        newcnt[a] = m;
      }
    });
    // compact
    size_t w = 0;
    vector<u64> ns(N + 1, 0);
    for (size_t a = 0; a < N; a++) {
      ns[a] = w;
      size_t s = pstart[a];
      for (size_t k = 0; k < newcnt[a]; k++) pairs[w++] = pairs[s + k];
    }
    ns[N] = w;
    pairs.resize(w);
    pstart.swap(ns);
    logmsg("candidate pairs: %zu raw, %zu unique", tot, w);
  }

  // ---------------- gapped alignment ----------------
  vector<float> pscore(pairs.size(), 0.f);  // bit score, 0 = rejected
  {
    const double lambda = 0.267, lnK = log(0.041);
    double nbar = (double)N / max(1, G);
    double ebits = log2(nbar / P.evalue);
    vector<AlignWS> wss(NT);
    atomic<u64> cells(0);
    pfor(N, 32, [&](int tid, size_t b, size_t e) {
      AlignWS& ws = wss[tid];
      u64 lc = 0;
      for (size_t a = b; a < e; a++) {
        if (pstart[a] == pstart[a + 1]) continue;
        const uint8_t* sa = db.S.data() + db.off[a];
        int la = (int)db.len[a];
        build_profile(sa, la, ws);
        for (u64 k = pstart[a]; k < pstart[a + 1]; k++) {
          const PairRec& pr = pairs[k];
          const uint8_t* sb = db.S.data() + db.off[pr.b];
          int lb = (int)db.len[pr.b];
          // diag = pos_b - pos_a in [dlo,dhi]  =>  e = pos_a - pos_b in [-dhi,-dlo]
          int raw = banded_sw(sb, lb, -pr.dhi, -pr.dlo, ws);
          lc += (u64)lb * (u64)(pr.dhi - pr.dlo + 1);
          double bits = (lambda * raw - lnK) / M_LN2;
          double need = log2((double)la * (double)lb) + ebits;
          if (bits >= need) pscore[k] = (float)bits;
        }
      }
      cells += lc;
    });
    logmsg("alignment done: ~%.2f G cells", (double)cells.load() / 1e9);
  }

  // ---------------- symmetric hit lists ----------------
  vector<u64> hstart(N + 1, 0);
  vector<Edge> hits;
  {
    for (size_t a = 0; a < N; a++)
      for (u64 k = pstart[a]; k < pstart[a + 1]; k++)
        if (pscore[k] > 0) { hstart[a + 1]++; hstart[pairs[k].b + 1]++; }
    for (size_t i = 0; i < N; i++) hstart[i + 1] += hstart[i];
    hits.resize(hstart[N]);
    vector<u64> cur(hstart.begin(), hstart.end() - 1);
    for (size_t a = 0; a < N; a++)
      for (u64 k = pstart[a]; k < pstart[a + 1]; k++)
        if (pscore[k] > 0) {
          hits[cur[a]++] = {pairs[k].b, pscore[k]};
          hits[cur[pairs[k].b]++] = {(u32)a, pscore[k]};
        }
    vector<PairRec>().swap(pairs);
    vector<float>().swap(pscore);
    logmsg("significant hits (directed): %zu", hits.size());
  }

  // ---------------- normalisation ----------------
  // global slope of log10(score) vs log10(Lq*Lt) from the top hits per length bin,
  // then per genome-pair intercept from an upper quantile of residuals.
  double slope = 0, icpt = 0;
  {
    struct XY { float x, y; };
    vector<XY> pts;
    pts.reserve(hits.size() / 2 + 1);
    for (size_t q = 0; q < N; q++)
      for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
        if (hits[k].t > q)
          pts.push_back({(float)log10((double)db.len[q] * (double)db.len[hits[k].t]), (float)log10(hits[k].s)});
    size_t n = pts.size();
    if (n >= 200) {
      sort(pts.begin(), pts.end(), [](const XY& a, const XY& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
      size_t binsz = max<size_t>(20, min<size_t>(1000, n / 20));
      double sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
      vector<float> ys;
      for (size_t a = 0; a + binsz / 2 < n; a += binsz) {
        size_t b = min(n, a + binsz);
        ys.clear();
        double mx = 0;
        for (size_t k = a; k < b; k++) { ys.push_back(pts[k].y); mx += pts[k].x; }
        mx /= (double)(b - a);
        size_t top = max<size_t>(1, (b - a) / 20);
        nth_element(ys.begin(), ys.end() - top, ys.end());
        double my = 0;
        for (size_t k = ys.size() - top; k < ys.size(); k++) my += ys[k];
        my /= (double)top;
        sx += mx; sy += my; sxx += mx * mx; sxy += mx * my; m += 1;
      }
      double den = m * sxx - sx * sx;
      if (m >= 3 && den > 1e-9) {
        slope = (m * sxy - sx * sy) / den;
        icpt = (sy - slope * sx) / m;
      }
    }
    if (slope <= 0 || slope > 1.0) {
      slope = envd("OG_SLOPE_DEF", 0.45);
      icpt = 0;
    }
    slope = envd("OG_SLOPE", slope);
    logmsg("length model: slope=%.3f icpt=%.3f (n=%zu)", slope, icpt, n);
  }
  // per genome-pair intercepts via histograms of residuals
  vector<float> pairb;
  bool use_pair = (u64)G * (u64)G * 128ULL * 4ULL <= (2ULL << 30) && envd("OG_PAIRNORM", 1) > 0;
  const int HB = 128;
  const double RLO = -3.0, RHI = 2.0;
  double qtl = envd("OG_QTL", 0.95);
  {
    auto resid = [&](size_t q, const Edge& e) {
      return log10((double)e.s) - slope * log10((double)db.len[q] * (double)db.len[e.t]);
    };
    auto quant = [&](const u32* h, u64 tot, double qq) {
      double target = qq * (double)tot, acc = 0;
      for (int b = 0; b < HB; b++) {
        if (acc + h[b] >= target && h[b] > 0) {
          double frac = (target - acc) / h[b];
          return RLO + (RHI - RLO) * (b + frac) / HB;
        }
        acc += h[b];
      }
      return RHI;
    };
    vector<u32> gh(HB, 0);
    u64 gtot = 0;
    vector<u32> hist;
    if (use_pair) hist.assign((size_t)G * G * HB, 0);
    for (size_t q = 0; q < N; q++)
      for (u64 k = hstart[q]; k < hstart[q + 1]; k++) {
        u32 t = hits[k].t;
        if (t < q) continue;
        double r = resid(q, hits[k]);
        int b = (int)((r - RLO) / (RHI - RLO) * HB);
        b = max(0, min(HB - 1, b));
        u32 A = db.sp[q], B = db.sp[t];
        if (A > B) swap(A, B);
        if (use_pair) hist[((size_t)A * G + B) * HB + b]++;
        if (A != B) { gh[b]++; gtot++; }
      }
    double gq = gtot ? quant(gh.data(), gtot, qtl) : 0.0;
    pairb.assign((size_t)G * G, (float)gq);
    int minn = (int)envd("OG_PAIRMIN", 40);
    if (use_pair) {
      for (int A = 0; A < G; A++)
        for (int B = A; B < G; B++) {
          const u32* h = hist.data() + ((size_t)A * G + B) * HB;
          u64 tot = 0;
          for (int b = 0; b < HB; b++) tot += h[b];
          if (tot >= (u64)minn) {
            float v = (float)quant(h, tot, qtl);
            pairb[(size_t)A * G + B] = v;
            pairb[(size_t)B * G + A] = v;
          }
        }
      // within-genome pairs with too few hits: use the closest other genome
      for (int A = 0; A < G; A++) {
        const u32* h = hist.data() + ((size_t)A * G + A) * HB;
        u64 tot = 0;
        for (int b = 0; b < HB; b++) tot += h[b];
        float mx = -1e9f;
        for (int B = 0; B < G; B++)
          if (B != A) mx = max(mx, pairb[(size_t)A * G + B]);
        if (mx < -1e8f) mx = (float)gq;
        int selfmode = (int)envd("OG_SELFMODE", 1);
        if (tot < (u64)minn || selfmode == 1) pairb[(size_t)A * G + A] = max(mx, selfmode == 2 ? pairb[(size_t)A * G + A] : mx);
        if (selfmode == 2) pairb[(size_t)A * G + A] = max(mx, pairb[(size_t)A * G + A]);
      }
    }
    // rewrite hit scores as normalised scores
    pfor(N, 1024, [&](int, size_t b, size_t e) {
      for (size_t q = b; q < e; q++)
        for (u64 k = hstart[q]; k < hstart[q + 1]; k++) {
          double r = resid(q, hits[k]);
          double bb = pairb[(size_t)db.sp[q] * G + db.sp[hits[k].t]];
          hits[k].s = (float)pow(10.0, r - bb);
        }
    });
    logmsg("normalised (pairwise=%d, global q=%.3f)", (int)use_pair, gq);
    if (getenv("OG_VERBOSE") && G <= 30) {
      for (int A = 0; A < G; A++) {
        fprintf(stderr, "  pairb[%2d]:", A);
        for (int B = 0; B < G; B++) fprintf(stderr, " %5.2f", pow(10.0, pairb[(size_t)A * G + B] - gq));
        fputc('\n', stderr);
      }
    }
  }

  // ---------------- reciprocal best hits and edge selection ----------------
  // per gene: best normalised score per other genome (sorted by genome)
  vector<u64> bstart(N + 1, 0);
  vector<pair<u32, float>> bestsp;
  {
    vector<u32> cnt(N, 0);
    pfor(N, 1024, [&](int, size_t b, size_t e) {
      vector<u32> sps;
      for (size_t q = b; q < e; q++) {
        sps.clear();
        for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
          if (db.sp[hits[k].t] != db.sp[q]) sps.push_back(db.sp[hits[k].t]);
        sort(sps.begin(), sps.end());
        cnt[q] = (u32)(unique(sps.begin(), sps.end()) - sps.begin());
      }
    });
    for (size_t i = 0; i < N; i++) bstart[i + 1] = bstart[i] + cnt[i];
    bestsp.resize(bstart[N]);
    pfor(N, 1024, [&](int, size_t b, size_t e) {
      vector<pair<u32, float>> v;
      for (size_t q = b; q < e; q++) {
        v.clear();
        for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
          if (db.sp[hits[k].t] != db.sp[q]) v.push_back({db.sp[hits[k].t], hits[k].s});
        sort(v.begin(), v.end(), [](const pair<u32, float>& x, const pair<u32, float>& y) {
          return x.first < y.first || (x.first == y.first && x.second > y.second);
        });
        u64 w = bstart[q];
        for (size_t k = 0; k < v.size(); k++)
          if (k == 0 || v[k].first != v[k - 1].first) bestsp[w++] = v[k];
      }
    });
  }
  auto best_in = [&](size_t q, u32 spc) -> float {
    const pair<u32, float>* lo = bestsp.data() + bstart[q];
    const pair<u32, float>* hi = bestsp.data() + bstart[q + 1];
    const pair<u32, float>* it = lower_bound(lo, hi, spc, [](const pair<u32, float>& x, u32 s) { return x.first < s; });
    if (it != hi && it->first == spc) return it->second;
    return -1.f;
  };
  const float RTOL = (float)envd("OG_RBTOL", 1e-4);
  const double thr_fac = envd("OG_THRFAC", 1.0);
  const double rho = envd("OG_RHO", 0.5);
  vector<float> thr(N, 1e30f);
  auto is_rbh = [&](size_t q, const Edge& h) -> bool {
    u32 t = h.t;
    if (db.sp[t] == db.sp[q]) return false;
    if (h.s < best_in(q, db.sp[t]) * (1 - RTOL)) return false;
    if (h.s < best_in(t, db.sp[q]) * (1 - RTOL)) return false;
    return true;
  };
  pfor(N, 1024, [&](int, size_t b, size_t e) {
    vector<float> rs;
    for (size_t q = b; q < e; q++) {
      rs.clear();
      for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
        if (is_rbh(q, hits[k])) rs.push_back(hits[k].s);
      if (rs.empty()) continue;
      sort(rs.begin(), rs.end());
      float mn = rs[0];
      float med = rs[rs.size() / 2];
      thr[q] = (float)(max((double)mn, rho * med) * thr_fac);
    }
  });
  auto keep_edge = [&](size_t q, const Edge& h) -> bool {
    return h.s >= thr[q] || h.s >= thr[h.t] || is_rbh(q, h);
  };
  if (getenv("OG_DUMP")) {
    FILE* fd = fopen(getenv("OG_DUMP"), "w");
    for (size_t q = 0; q < N; q++) {
      fprintf(fd, "T\t%s\t%g\n", db.ids[q].c_str(), thr[q]);
      for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
        fprintf(fd, "H\t%s\t%s\t%g\n", db.ids[q].c_str(), db.ids[hits[k].t].c_str(), hits[k].s);
    }
    fclose(fd);
  }
  // edges: keep (q,t) if s >= thr[q] or s >= thr[t]
  vector<u64> estart(N + 1, 0);
  vector<Edge> edges;
  {
    vector<u32> cnt(N, 0);
    pfor(N, 1024, [&](int, size_t b, size_t e) {
      for (size_t q = b; q < e; q++) {
        u32 c = 0;
        for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
          if (keep_edge(q, hits[k])) c++;
        cnt[q] = c;
      }
    });
    for (size_t i = 0; i < N; i++) estart[i + 1] = estart[i] + cnt[i];
    edges.resize(estart[N]);
    pfor(N, 1024, [&](int, size_t b, size_t e) {
      for (size_t q = b; q < e; q++) {
        u64 w = estart[q];
        for (u64 k = hstart[q]; k < hstart[q + 1]; k++)
          if (keep_edge(q, hits[k])) edges[w++] = hits[k];
        sort(edges.begin() + estart[q], edges.begin() + w, [](const Edge& x, const Edge& y) { return x.t < y.t; });
      }
    });
    logmsg("graph edges (directed): %zu", edges.size());
  }

  // ---------------- Markov clustering ----------------
  typedef vector<pair<u32, float>> Col;
  vector<Col> M(N), M2(N);
  pfor(N, 1024, [&](int, size_t b, size_t e) {
    for (size_t j = b; j < e; j++) {
      if (estart[j] == estart[j + 1]) continue;
      Col& c = M[j];
      float mx = 0;
      double sum = 0;
      bool selfdone = false;
      for (u64 k = estart[j]; k < estart[j + 1]; k++) mx = max(mx, edges[k].s);
      for (u64 k = estart[j]; k < estart[j + 1]; k++) {
        if (!selfdone && edges[k].t > j) { c.push_back({(u32)j, mx}); sum += mx; selfdone = true; }
        c.push_back({edges[k].t, edges[k].s});
        sum += edges[k].s;
      }
      if (!selfdone) { c.push_back({(u32)j, mx}); sum += mx; }
      for (auto& x : c) x.second = (float)(x.second / sum);
    }
  });
  vector<Edge>().swap(edges);
  {
    vector<vector<float>> accs(NT);
    vector<vector<u32>> touched(NT);
    for (int t = 0; t < NT; t++) accs[t].assign(N, 0.f);
    const double infl = P.infl;
    const size_t K = (size_t)P.mcl_k;
    const float prune = (float)P.mcl_prune;
    vector<double> tchaos(NT);
    for (int iter = 0; iter < 100; iter++) {
      fill(tchaos.begin(), tchaos.end(), 0.0);
      pfor(N, 256, [&](int tid, size_t b, size_t e) {
        vector<float>& acc = accs[tid];
        vector<u32>& tch = touched[tid];
        Col tmp;
        for (size_t j = b; j < e; j++) {
          const Col& c = M[j];
          Col& o = M2[j];
          o.clear();
          if (c.empty()) continue;
          tch.clear();
          for (auto& kv : c) {
            const Col& ck = M[kv.first];
            float v = kv.second;
            for (auto& iw : ck) {
              if (acc[iw.first] == 0.f) tch.push_back(iw.first);
              acc[iw.first] += v * iw.second;
            }
          }
          tmp.clear();
          for (u32 i : tch) {
            float v = acc[i];
            acc[i] = 0.f;
            if (v >= prune) tmp.push_back({i, v});
          }
          if (tmp.empty()) {  // keep the largest entry at least
            tmp.push_back({(u32)j, 1.f});
          }
          if (tmp.size() > K) {
            nth_element(tmp.begin(), tmp.begin() + K, tmp.end(), [](const pair<u32, float>& x, const pair<u32, float>& y) {
              return x.second > y.second || (x.second == y.second && x.first < y.first);
            });
            tmp.resize(K);
          }
          double sum = 0;
          for (auto& x : tmp) {
            x.second = (float)pow((double)x.second, infl);
            sum += x.second;
          }
          double mx = 0, ssq = 0;
          for (auto& x : tmp) {
            x.second = (float)(x.second / sum);
            mx = max(mx, (double)x.second);
            ssq += (double)x.second * x.second;
          }
          tchaos[tid] = max(tchaos[tid], mx - ssq);
          sort(tmp.begin(), tmp.end());
          o.assign(tmp.begin(), tmp.end());
        }
      });
      M.swap(M2);
      double chaos = 0;
      for (double c : tchaos) chaos = max(chaos, c);
      if (iter % 5 == 0 || chaos < 1e-3) logmsg("mcl iter %d chaos %.5f", iter, chaos);
      if (chaos < 1e-3) break;
    }
  }
  UF uf(N);
  for (size_t j = 0; j < N; j++)
    for (auto& x : M[j])
      if (x.second > 1e-3f) uf.unite((u32)j, x.first);

  // ---------------- attach lineage-restricted clusters ----------------
  // A cluster B that has no member in several genomes, while the best hits of its
  // members in those genomes consistently fall into one other cluster A, is most
  // parsimoniously a post-root duplicate (in-paralog clade), a fragment or an
  // orthogroup piece split off by the clustering; it is attached to A.
  if (envd("OG_MERGE", 1) > 0 && G >= 3) {
    const int need = (int)envd("OG_MNEED", max(2.0, ceil(envd("OG_MFRAC", 0.2) * G)));
    const double msupport = envd("OG_MSUPPORT", 0.6);
    const double mfloor = envd("OG_MFLOOR", 0.1);
    const double mrel = envd("OG_MREL", 0.3);
    // average-linkage genome tree from the genome-pair score levels; clade[v] = sorted leaf list
    vector<vector<u32>> clade;
    vector<int> parent;
    bool have_tree = false;
    if (use_pair && G <= 1500 && envd("OG_MTREE", 1) > 0) {
      int tot = 2 * G - 1;
      clade.assign(tot, {});
      parent.assign(tot, -1);
      vector<double> D((size_t)tot * tot, 0.0);
      vector<int> act;
      for (int i = 0; i < G; i++) {
        clade[i] = {(u32)i};
        act.push_back(i);
        for (int j = 0; j < G; j++) D[(size_t)i * tot + j] = -(double)pairb[(size_t)i * G + j];
      }
      int nxt = G;
      while (act.size() > 1) {
        double bd = 1e300; size_t bi = 0, bj = 1;
        for (size_t x = 0; x < act.size(); x++)
          for (size_t y = x + 1; y < act.size(); y++) {
            double d = D[(size_t)act[x] * tot + act[y]];
            if (d < bd) { bd = d; bi = x; bj = y; }
          }
        int a = act[bi], b = act[bj], v = nxt++;
        double na = (double)clade[a].size(), nb2 = (double)clade[b].size();
        for (int o : act) {
          if (o == a || o == b) continue;
          double d = (na * D[(size_t)a * tot + o] + nb2 * D[(size_t)b * tot + o]) / (na + nb2);
          D[(size_t)v * tot + o] = d;
          D[(size_t)o * tot + v] = d;
        }
        clade[v].resize(clade[a].size() + clade[b].size());
        merge(clade[a].begin(), clade[a].end(), clade[b].begin(), clade[b].end(), clade[v].begin());
        parent[a] = v; parent[b] = v;
        act.erase(act.begin() + bj);
        act.erase(act.begin() + bi);
        act.push_back(v);
      }
      have_tree = true;
    }
    for (int round = 0; round < 3; round++) {
      vector<u32> cid(N);
      for (size_t i = 0; i < N; i++) cid[i] = uf.find((u32)i);
      vector<u32> order(N);
      iota(order.begin(), order.end(), 0u);
      stable_sort(order.begin(), order.end(), [&](u32 x, u32 y) { return cid[x] < cid[y]; });
      vector<size_t> cstart;
      for (size_t i = 0; i < N; i++)
        if (i == 0 || cid[order[i]] != cid[order[i - 1]]) cstart.push_back(i);
      size_t NC = cstart.size();
      cstart.push_back(N);
      // mean finite threshold per cluster (indexed by root id)
      vector<float> cthr(N, 0.f);
      {
        for (size_t c = 0; c < NC; c++) {
          double sum = 0; int n = 0;
          for (size_t k = cstart[c]; k < cstart[c + 1]; k++)
            if (thr[order[k]] < 1e29f) { sum += thr[order[k]]; n++; }
          cthr[cid[order[cstart[c]]]] = n ? (float)(sum / n) : 0.f;
        }
      }
      vector<u32> target(NC, 0xFFFFFFFFu);
      pfor(NC, 256, [&](int, size_t cb, size_t ce) {
        vector<u32> sB;
        struct Vote { u32 c, y; float s; };
        vector<Vote> votes;
        struct BH { u32 y; float s; u32 t; };
        vector<BH> bh;
        for (size_t c = cb; c < ce; c++) {
          sB.clear();
          for (size_t k = cstart[c]; k < cstart[c + 1]; k++) sB.push_back(db.sp[order[k]]);
          sort(sB.begin(), sB.end());
          sB.erase(unique(sB.begin(), sB.end()), sB.end());
          if ((int)sB.size() + need > G) continue;
          if (have_tree && sB.size() > 1) {
            // widen the genome set to the smallest tree clade containing it
            int v = (int)sB[0];
            while (v >= 0 && !includes(clade[v].begin(), clade[v].end(), sB.begin(), sB.end())) v = parent[v];
            if (v < 0) continue;
            if ((int)clade[v].size() + need > G) continue;
            sB = clade[v];
          }
          votes.clear();
          for (size_t k = cstart[c]; k < cstart[c + 1]; k++) {
            u32 b = order[k];
            bh.clear();
            for (u64 h = hstart[b]; h < hstart[b + 1]; h++) {
              u32 y = db.sp[hits[h].t];
              if (binary_search(sB.begin(), sB.end(), y)) continue;
              bh.push_back({y, hits[h].s, hits[h].t});
            }
            sort(bh.begin(), bh.end(), [](const BH& x, const BH& y) {
              if (x.y != y.y) return x.y < y.y;
              if (x.s != y.s) return x.s > y.s;
              return x.t < y.t;
            });
            for (size_t i = 0; i < bh.size(); i++)
              if (i == 0 || bh[i].y != bh[i - 1].y) votes.push_back({cid[bh[i].t], bh[i].y, bh[i].s});
          }
          if (votes.empty()) continue;
          sort(votes.begin(), votes.end(), [](const Vote& x, const Vote& y) {
            if (x.c != y.c) return x.c < y.c;
            return x.y < y.y;
          });
          double bestsum = -1; u32 bestc = 0; int bestn = 0, besty = 0;
          for (size_t a = 0; a < votes.size();) {
            size_t b2 = a; double sum = 0; int ny = 0;
            while (b2 < votes.size() && votes[b2].c == votes[a].c) {
              sum += votes[b2].s;
              if (b2 == a || votes[b2].y != votes[b2 - 1].y) ny++;
              b2++;
            }
            if (sum > bestsum) { bestsum = sum; bestc = votes[a].c; bestn = (int)(b2 - a); besty = ny; }
            a = b2;
          }
          if (besty < need) continue;
          if ((double)bestn < msupport * (double)votes.size()) continue;
          double mean = bestsum / bestn;
          if (mean < mfloor) continue;
          if (mean < mrel * cthr[bestc]) continue;
          target[c] = bestc;
        }
      });
      size_t nm = 0;
      for (size_t c = 0; c < NC; c++)
        if (target[c] != 0xFFFFFFFFu) { uf.unite(cid[order[cstart[c]]], target[c]); nm++; }
      logmsg("merge round %d: %zu clusters attached", round, nm);
      if (nm == 0) break;
    }
  }
  vector<Edge>().swap(hits);

  // ---------------- output ----------------
  {
    vector<u32> gid(N, 0xFFFFFFFFu);
    u32 ng = 0;
    FILE* fo = fopen(argv[2], "w");
    if (!fo) {
      fprintf(stderr, "cannot write %s\n", argv[2]);
      return 1;
    }
    vector<char> obuf(1 << 20);
    setvbuf(fo, obuf.data(), _IOFBF, obuf.size());
    for (size_t i = 0; i < N; i++) {
      u32 r = uf.find((u32)i);
      if (gid[r] == 0xFFFFFFFFu) gid[r] = ng++;
      fprintf(fo, "OG%07u\t%s\n", gid[r], db.ids[i].c_str());
    }
    fclose(fo);
    logmsg("wrote %u groups for %zu proteins", ng, N);
  }
  return 0;
}
