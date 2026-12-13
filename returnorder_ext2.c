/* Extension: local-motif (L-gram) statistic under the SAME block-permutation
 * stream as rop_test.  returnorder_ext.c (and through it the unmodified returnorder.c)
 * is included verbatim; nothing in either file is changed. */
#include "returnorder_ext.c"
#include <stdlib.h>

static void lgram_hist(const uint8_t *x, size_t n, unsigned k, unsigned L, double *h) {
    size_t cells = 1;
    for (unsigned i = 0; i < L; ++i) cells *= k;
    for (size_t c = 0; c < cells; ++c) h[c] = 0;
    if (n < L) return;
    for (size_t t = 0; t + L <= n; ++t) {
        size_t id = 0;
        for (unsigned i = 0; i < L; ++i) id = id*k + x[t+i];
        h[id] += 1;
    }
}

/* out[0..4]: T_all, p_all, T_adj, p_adj, blocks (identical to rop_test for the same seed);
 * then for each requested L: chi2_obs, p, cells with positive mean.
 * chi2_b = sum_c (h_bc - mu_c)^2 / mu_c with mu the mean over the B+1 histograms
 * (observed + permutations), which keeps the B+1 statistics exchangeable under the null. */
int rox_motif_test(const uint8_t *x, size_t n, unsigned k, unsigned a, int order,
                   unsigned draws, uint64_t seed, unsigned nL, const unsigned *Ls, double *out) {
    size_t where[n], indices[n];
    uint8_t left[n], right[n], tmp[n];
    double *H[8];
    size_t cells[8];
    if (nL > 8) return -1;
    for (unsigned l = 0; l < nL; ++l) {
        cells[l] = 1;
        for (unsigned i = 0; i < Ls[l]; ++i) cells[l] *= k;
        H[l] = (double *)malloc(sizeof(double)*cells[l]*(draws+1));
        if (!H[l]) return -2;
        lgram_hist(x, n, k, Ls[l], H[l]);
    }
    size_t m = marks(x, n, a, left, right);
    double observed[2];
    summary(left, right, m, k, NULL, NULL, NULL, observed);
    size_t n_cuts = cuts(x, n, a, order, where);
    unsigned ge[2] = {0};
    for (unsigned p = 0; p < draws; ++p) {
        if (n_cuts >= 2) shuffle(indices, n_cuts-1, &seed);
        permute_blocks(x, n, where, n_cuts, indices, tmp);
        m = marks(tmp, n, a, left, right);
        double value[2];
        summary(left, right, m, k, NULL, NULL, NULL, value);
        for (int j = 0; j < 2; ++j) ge[j] += value[j] >= observed[j];
        for (unsigned l = 0; l < nL; ++l) lgram_hist(tmp, n, k, Ls[l], H[l] + cells[l]*(p+1));
    }
    out[0] = observed[0]; out[1] = (ge[0]+1.0)/(draws+1.0);
    out[2] = observed[1]; out[3] = (ge[1]+1.0)/(draws+1.0);
    out[4] = n_cuts ? n_cuts-1 : 0;
    for (unsigned l = 0; l < nL; ++l) {
        double *mu = (double *)calloc(cells[l], sizeof(double));
        for (unsigned b = 0; b <= draws; ++b)
            for (size_t c = 0; c < cells[l]; ++c) mu[c] += H[l][cells[l]*b + c];
        size_t used = 0;
        for (size_t c = 0; c < cells[l]; ++c) { mu[c] /= (draws+1.0); used += mu[c] > 0; }
        double chi0 = 0; unsigned g = 0;
        for (unsigned b = 0; b <= draws; ++b) {
            double chi = 0;
            for (size_t c = 0; c < cells[l]; ++c)
                if (mu[c] > 0) { double d = H[l][cells[l]*b + c] - mu[c]; chi += d*d/mu[c]; }
            if (b == 0) chi0 = chi; else g += chi >= chi0;
        }
        out[5 + 3*l] = chi0; out[6 + 3*l] = (g+1.0)/(draws+1.0); out[7 + 3*l] = (double)used;
        free(mu); free(H[l]);
    }
    return 0;
}
