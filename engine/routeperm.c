/* Route-level permutation engine for ReturnOrderPat.
 * Input: departure and arrival marks of m complete routes (values in [0,K)).
 * For the observed order (row 0) and B uniform route permutations (rows 1..B) it writes,
 * for every unordered pair i<j (P = K(K-1)/2, lexicographic), four signed counts:
 *   D+_ij, D-_ij (all-pairs, departure and arrival words) and J+_ij, J-_ij (adjacent).
 * out has (B+1) x 4P doubles: [D+ (P) | D- (P) | J+ (P) | J- (P)].
 * RNG: SplitMix64 with rejection sampling, Fisher-Yates shuffle (same generator as returnorder.c).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
static size_t bounded(uint64_t *s, uint64_t bound) {
    const uint64_t limit = (-bound) % bound;
    uint64_t r;
    do { r = sm64(s); } while (r < limit);
    return (size_t)(r % bound);
}

static void counts(const uint8_t *e, size_t m, int K, const int *pidx, double *D, double *J) {
    /* D[p] for pair (i<j) = #(i before j) - #(j before i); J[p] adjacent analogue */
    int cnt[64] = {0};
    static double Dfull[64 * 64];
    static int Jfull[64 * 64];
    memset(Dfull, 0, sizeof(double) * K * K);
    memset(Jfull, 0, sizeof(int) * K * K);
    for (size_t t = 0; t < m; ++t) {
        int v = e[t];
        for (int i = 0; i < K; ++i) Dfull[i * K + v] += cnt[i];
        ++cnt[v];
        if (t) ++Jfull[e[t - 1] * K + v];
    }
    for (int i = 0; i < K; ++i)
        for (int j = i + 1; j < K; ++j) {
            int p = pidx[i * K + j];
            D[p] = Dfull[i * K + j] - Dfull[j * K + i];
            J[p] = (double)Jfull[i * K + j] - Jfull[j * K + i];
        }
}

void route_perm(const uint8_t *dep, const uint8_t *arr, size_t m, int K,
                unsigned B, uint64_t seed, double *out) {
    int P = K * (K - 1) / 2;
    int *pidx = malloc(sizeof(int) * K * K);
    int p = 0;
    for (int i = 0; i < K; ++i)
        for (int j = i + 1; j < K; ++j) pidx[i * K + j] = p++;
    size_t *idx = malloc(sizeof(size_t) * (m ? m : 1));
    uint8_t *d = malloc(m ? m : 1), *a = malloc(m ? m : 1);
    for (unsigned b = 0; b <= B; ++b) {
        for (size_t t = 0; t < m; ++t) idx[t] = t;
        if (b > 0)
            for (size_t t = m; t > 1; --t) {
                size_t j = bounded(&seed, t);
                size_t s = idx[t - 1]; idx[t - 1] = idx[j]; idx[j] = s;
            }
        for (size_t t = 0; t < m; ++t) { d[t] = dep[idx[t]]; a[t] = arr[idx[t]]; }
        double *row = out + (size_t)b * 4 * P;
        counts(d, m, K, pidx, row, row + 2 * P);
        counts(a, m, K, pidx, row + P, row + 3 * P);
    }
    free(pidx); free(idx); free(d); free(a);
}
