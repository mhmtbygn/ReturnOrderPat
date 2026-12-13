/* ReturnOrderPat extension statistics.
 *
 * The original core (returnorder.c) is included verbatim so that route
 * extraction, statistics and the SplitMix64 shuffle are the same code that
 * produced the original results.  Nothing in returnorder.c is modified.
 */
#include "returnorder.c"
#include <math.h>

/* Observed T_all and T_adj for an explicit anchor. */
void rox_stat(const uint8_t *x, size_t n, unsigned k, unsigned a, double *out) {
    uint8_t left[n], right[n];
    size_t m = marks(x, n, a, left, right);
    summary(left, right, m, k, NULL, NULL, NULL, out);
}

/* Signed pair sums D_ij = D+_ij + D-_ij (full k*k matrix, antisymmetric). */
static void pair_sums(const uint8_t *left, const uint8_t *right, size_t m, unsigned k,
                      double *dsum) {
    int cl[MAX_K] = {0}, cr[MAX_K] = {0};
    double dl[MAX_K*MAX_K] = {0}, dr[MAX_K*MAX_K] = {0};
    int ll[MAX_K*MAX_K] = {0}, lr[MAX_K*MAX_K] = {0};
    accumulate(left, m, k, cl, dl, ll);
    accumulate(right, m, k, cr, dr, lr);
    for (unsigned i = 0; i < k; ++i)
        for (unsigned j = 0; j < k; ++j)
            dsum[i*k+j] = (dl[i*k+j]-dl[j*k+i]) + (dr[i*k+j]-dr[j*k+i]);
}

static double zstat(const double *dsum, unsigned k, const double *center, const double *weight) {
    double t = 0;
    for (unsigned i = 0; i < k; ++i)
        for (unsigned j = i+1; j < k; ++j) {
            const double w = weight[i*k+j];
            if (w > 0) {
                const double d = dsum[i*k+j]-center[i*k+j];
                t += w*d*d;
            }
        }
    return t;
}

/* Same permutation stream as rop_test (identical seed consumption), plus the
 * analytic-moment statistic T_Z = sum_{i<j} weight_ij (D_ij - center_ij)^2.
 * out[0..8] reproduce rop_test exactly; out[9] observed T_Z, out[10] p_Z,
 * out[11] Monte Carlo mean of T_Z, out[12] Monte Carlo variance of T_Z. */
void rox_test_full(const uint8_t *x, size_t n, unsigned k, unsigned a,
                   int order, unsigned draws, uint64_t seed,
                   const double *center, const double *weight, double *out) {
    size_t where[n], indices[n];
    uint8_t left[n], right[n], tmp[n];
    double dsum[MAX_K*MAX_K];
    size_t m = marks(x, n, a, left, right);
    double observed[3];
    summary(left, right, m, k, NULL, NULL, NULL, observed);
    pair_sums(left, right, m, k, dsum);
    observed[2] = zstat(dsum, k, center, weight);
    size_t n_cuts = cuts(x, n, a, order, where);
    unsigned ge[3] = {0};
    double mean[3] = {0}, m2[3] = {0};
    for (unsigned p = 0; p < draws; ++p) {
        if (n_cuts >= 2) shuffle(indices, n_cuts-1, &seed);
        permute_blocks(x, n, where, n_cuts, indices, tmp);
        m = marks(tmp, n, a, left, right);
        double value[3];
        summary(left, right, m, k, NULL, NULL, NULL, value);
        pair_sums(left, right, m, k, dsum);
        value[2] = zstat(dsum, k, center, weight);
        for (int j = 0; j < 3; ++j) {
            ge[j] += value[j] >= observed[j];
            const double delta = value[j] - mean[j];
            mean[j] += delta/(p+1.0);
            m2[j] += delta*(value[j]-mean[j]);
        }
    }
    for (int j = 0; j < 2; ++j) {
        out[4*j] = observed[j];
        out[4*j+1] = (ge[j]+1.0)/(draws+1.0);
        out[4*j+2] = mean[j];
        out[4*j+3] = m2[j]/draws;
    }
    out[8] = n_cuts ? n_cuts-1 : 0;
    out[9] = observed[2];
    out[10] = (ge[2]+1.0)/(draws+1.0);
    out[11] = mean[2];
    out[12] = m2[2]/draws;
}

/* Per-pair two-sided route-order permutation test for |D+_ij + D-_ij|.
 * dep/arr are the departure/arrival marks of the m complete routes in time
 * order. Each draw applies a uniform random permutation to the routes (the
 * pairing of the two marks of a route is kept). ge[i*k+j] counts draws with
 * |D_perm| >= |D_obs|; dobs receives the observed D matrix. */
void rox_pair_perm(const uint8_t *dep, const uint8_t *arr, size_t m, unsigned k,
                   unsigned draws, uint64_t seed, double *dobs, double *ge) {
    size_t indices[m > 0 ? m : 1];
    uint8_t pl[m > 0 ? m : 1], pr[m > 0 ? m : 1];
    double d[MAX_K*MAX_K];
    pair_sums(dep, arr, m, k, dobs);
    for (unsigned i = 0; i < k*k; ++i) ge[i] = 0;
    for (unsigned p = 0; p < draws; ++p) {
        if (m >= 2) shuffle(indices, m, &seed);
        else for (size_t u = 0; u < m; ++u) indices[u] = u;
        for (size_t u = 0; u < m; ++u) { pl[u] = dep[indices[u]]; pr[u] = arr[indices[u]]; }
        pair_sums(pl, pr, m, k, d);
        for (unsigned i = 0; i < k*k; ++i)
            ge[i] += fabs(d[i]) >= fabs(dobs[i]) - 1e-9;
    }
}
