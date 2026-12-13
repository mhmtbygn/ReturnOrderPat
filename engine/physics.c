/* Physical simulators for ReturnOrderPat.  All use SplitMix64 + xoshiro-style uniform doubles.
 * asep_ring: discrete-time partially asymmetric exclusion on a ring of L sites with N particles.
 * ising_glauber: 2D kinetic Ising model, heat-bath (Glauber) single-spin updates, periodic boundaries.
 * brownian_tilted: overdamped Langevin particle in V(x) = V0 cos(2 pi x) with constant force F.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t sm(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (sm(s) >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(uint64_t *s) {
    double u1 = unif(s), u2 = unif(s);
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* occ: initial occupancy (L), out: T configurations as occupancy bitmasks; hops: net clockwise hops */
void asep_ring(int L, const uint8_t *occ0, double p, long T, uint64_t seed, uint32_t *out, long *net) {
    uint8_t occ[64];
    memcpy(occ, occ0, L);
    int pos[64], N = 0;
    for (int i = 0; i < L; ++i) if (occ[i]) pos[N++] = i;
    long hop = 0;
    for (long t = 0; t < T; ++t) {
        int k = (int)(unif(&seed) * N);
        if (k >= N) k = N - 1;
        int dir = unif(&seed) < p ? 1 : -1;
        int to = (pos[k] + dir + L) % L;
        if (!occ[to]) { occ[pos[k]] = 0; occ[to] = 1; pos[k] = to; hop += dir; }
        uint32_t mask = 0;
        for (int i = 0; i < L; ++i) if (occ[i]) mask |= 1u << i;
        out[t] = mask;
    }
    *net = hop;
}

/* spins in {-1,+1}, L x L; records T samples every `every` sweeps after `burn` sweeps.
 * out: (T, 2) magnetization of left and right halves (sums of spins). */
void ising_glauber(int L, double beta, long burn, long T, int every, uint64_t seed, double *out) {
    int n = L * L;
    int8_t *s = malloc(n);
    for (int i = 0; i < n; ++i) s[i] = unif(&seed) < 0.5 ? 1 : -1;
    double pr[5];
    for (int h = -4; h <= 4; h += 2) pr[(h + 4) / 2] = 1.0 / (1.0 + exp(-2.0 * beta * h)); /* P(s=+1 | local field h) */
    long total = burn + T * (long)every;
    long rec = 0;
    for (long sweep = 0; sweep < total; ++sweep) {
        for (int u = 0; u < n; ++u) {
            int i = (int)(unif(&seed) * n);
            if (i >= n) i = n - 1;
            int r = i / L, c = i % L;
            int h = s[((r + 1) % L) * L + c] + s[((r - 1 + L) % L) * L + c] + s[r * L + (c + 1) % L] + s[r * L + (c - 1 + L) % L];
            s[i] = unif(&seed) < pr[(h + 4) / 2] ? 1 : -1;
        }
        if (sweep >= burn && (sweep - burn) % every == 0 && rec < T) {
            double a = 0, b = 0;
            for (int r = 0; r < L; ++r)
                for (int c = 0; c < L; ++c) { if (c < L / 2) a += s[r * L + c]; else b += s[r * L + c]; }
            out[2 * rec] = a; out[2 * rec + 1] = b; ++rec;
        }
    }
    free(s);
}

/* x' = -V'(x) + F + sqrt(2 Temp) xi ;  V = V0 cos(2 pi x) ; records x every `every` steps after `burn` steps */
void brownian_tilted(double V0, double F, double Temp, double dt, long burn, long T, int every, uint64_t seed, double *out) {
    double x = unif(&seed);
    double sq = sqrt(2.0 * Temp * dt);
    long total = burn + T * (long)every;
    long rec = 0;
    for (long k = 0; k < total; ++k) {
        double force = 2.0 * 3.141592653589793 * V0 * sin(6.283185307179586 * x) + F;
        x += force * dt + sq * gauss(&seed);
        if (k >= burn && (k - burn) % every == 0 && rec < T) out[rec++] = x;
    }
}
