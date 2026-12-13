/* Larger-system simulators .
 * asep_window: discrete-time ASEP on a ring of L sites (any L <= 4096), N particles; each attempt picks a particle
 *   uniformly and moves it right with probability p (left otherwise) if the target is empty. After every `every`
 *   attempts the occupancy pattern of sites 0..w-1 is recorded as an integer in [0, 2^w). net = net hops.
 * ising_glauber4: heat-bath Glauber dynamics on L x L (periodic); random-site updates, one sweep = L*L updates;
 *   start: random (start=0) or all up (start=1); records left/right half magnetizations every `every` sweeps. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static uint64_t sm(uint64_t *s) { uint64_t z = (*s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static double unif(uint64_t *s) { return (sm(s) >> 11) * (1.0 / 9007199254740992.0); }

void asep_window(int L, int N, double p, long T, long every, int w, uint64_t seed, uint8_t *out, long *net) {
    uint8_t *occ = calloc(L, 1); int *pos = malloc(N * sizeof(int));
    /* uniform random initial configuration with N particles (stationary law of the ring) */
    for (int i = 0; i < L; ++i) pos[0] = 0;
    int placed = 0;
    while (placed < N) { int i = (int)(unif(&seed) * L); if (i >= L) i = L - 1; if (!occ[i]) { occ[i] = 1; pos[placed++] = i; } }
    long hop = 0;
    for (long t = 0; t < T; ++t) {
        for (long e = 0; e < every; ++e) {
            int k = (int)(unif(&seed) * N); if (k >= N) k = N - 1;
            int dir = unif(&seed) < p ? 1 : -1;
            int to = (pos[k] + dir + L) % L;
            if (!occ[to]) { occ[pos[k]] = 0; occ[to] = 1; pos[k] = to; hop += dir; }
        }
        int sym = 0; for (int i = 0; i < w; ++i) sym |= occ[i] << i;
        out[t] = (uint8_t)sym;
    }
    *net = hop; free(occ); free(pos);
}

void ising_glauber4(int L, double beta, long burn, long T, int every, int start, uint64_t seed, double *out) {
    int n = L * L; int8_t *s = malloc(n);
    for (int i = 0; i < n; ++i) s[i] = start ? 1 : (unif(&seed) < 0.5 ? 1 : -1);
    double pr[5]; for (int h = -4; h <= 4; h += 2) pr[(h + 4) / 2] = 1.0 / (1.0 + exp(-2.0 * beta * h));
    long total = burn + T * (long)every, rec = 0;
    for (long sweep = 0; sweep < total; ++sweep) {
        for (int u = 0; u < n; ++u) {
            int i = (int)(unif(&seed) * n); if (i >= n) i = n - 1;
            int r = i / L, c = i % L;
            int h = s[((r + 1) % L) * L + c] + s[((r - 1 + L) % L) * L + c] + s[r * L + (c + 1) % L] + s[r * L + (c - 1 + L) % L];
            s[i] = unif(&seed) < pr[(h + 4) / 2] ? 1 : -1;
        }
        if (sweep >= burn && (sweep - burn) % every == 0 && rec < T) {
            double a = 0, b = 0;
            for (int r = 0; r < L; ++r) for (int c = 0; c < L; ++c) { if (c < L / 2) a += s[r * L + c]; else b += s[r * L + c]; }
            out[2 * rec] = a; out[2 * rec + 1] = b; ++rec;
        }
    }
    free(s);
}
