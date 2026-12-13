/* ReturnOrderPat core. Symbols are integers in [0, k); k <= 32. */
#include <stdint.h>
#include <string.h>
#include <stddef.h>

#define MAX_K 32

/* x is a complete observation. marks[0] and marks[1] hold departure/arrival. */
static size_t marks(const uint8_t *x, size_t n, unsigned a, uint8_t *left, uint8_t *right) {
    size_t m = 0, last = n;
    left[0] = right[0] = 0;
    for (size_t t = 0; t < n; ++t) {
        if (x[t] != a) continue;
        if (last < n && t - last > 1) {
            left[m] = x[last + 1];
            right[m++] = x[t - 1];
        }
        last = t;
    }
    return m;
}

static void accumulate(const uint8_t *x, size_t m, unsigned k,
                       int *count, double *d, int *lag) {
    for (size_t t = 0; t < m; ++t) {
        unsigned v = x[t];
        for (unsigned i = 0; i < k; ++i) d[i*k+v] += count[i];
        ++count[v];
        if (t) ++lag[x[t-1]*k+v];
    }
}

static void summary(const uint8_t *left, const uint8_t *right, size_t m, unsigned k,
                      double *score, double *support, double *lagscore, double *stat) {
    int cl[MAX_K] = {0}, cr[MAX_K] = {0};
    double dl[MAX_K*MAX_K] = {0}, dr[MAX_K*MAX_K] = {0};
    int ll[MAX_K*MAX_K] = {0}, lr[MAX_K*MAX_K] = {0};
    accumulate(left, m, k, cl, dl, ll);
    accumulate(right, m, k, cr, dr, lr);
    stat[0] = stat[1] = 0;
    for (unsigned i = 0; i < k; ++i) {
        for (unsigned j = i+1; j < k; ++j) {
            unsigned a = i*k+j, b = j*k+i;
            double hl = (double)cl[i]*cl[j], hr = (double)cr[i]*cr[j];
            double l = dl[a]-dl[b], r = dr[a]-dr[b];
            double adjacent = (double)ll[a]-ll[b]+lr[a]-lr[b];
            if (hl+hr) stat[0] += (l+r)*(l+r)/(2*(hl+hr));
            if (m > 1) stat[1] += adjacent*adjacent/(2*(m-1));
            if (!score) continue;
            score[a] = ((hl ? l/hl : 0) + (hr ? r/hr : 0))/2;
            score[b] = -score[a];
            support[a] = support[b] = hl+hr;
            lagscore[a] = m > 1 ? adjacent/(2*(m-1)) : 0;
            lagscore[b] = -lagscore[a];
        }
    }
}

void rop_features(const uint8_t *x, size_t n, unsigned k,
                  double *score, double *support, double *lagscore) {
    uint8_t left[n], right[n];
    for (unsigned a = 0; a < k; ++a) {
        const size_t offset = (size_t)a*k*k;
        size_t m = marks(x, n, a, left, right);
        double stat[2];
        summary(left, right, m, k, score+offset, support+offset, lagscore+offset, stat);
    }
}

/* SplitMix64 plus rejection gives an unbiased bounded integer before shuffling. */
static uint64_t random64(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static size_t bounded(uint64_t *s, uint64_t bound) {
    const uint64_t limit = (-bound) % bound;
    uint64_t r;
    do { r = random64(s); } while (r < limit);
    return r % bound;
}

static void shuffle(size_t *indices, size_t n, uint64_t *seed) {
    for (size_t p = 0; p < n; ++p) indices[p] = p;
    for (size_t p = n; p > 1; --p) {
        const size_t j = bounded(seed, p);
        const size_t saved = indices[p-1];
        indices[p-1] = indices[j];
        indices[j] = saved;
    }
}

static size_t cuts(const uint8_t *x, size_t n, unsigned a, int order, size_t *where) {
    size_t count = 0;
    for (size_t t = order-1; t < n; ++t) {
        if (x[t] == a && (order == 1 || x[t-1] == a)) where[count++] = t;
    }
    return count;
}

static void permute_blocks(const uint8_t *x, size_t n, const size_t *where,
                           size_t n_cuts, const size_t *indices, uint8_t *out) {
    if (n_cuts < 2) {
        memcpy(out, x, n);
        return;
    }
    size_t cursor = where[0]+1;
    memcpy(out, x, cursor);
    for (size_t p = 0; p+1 < n_cuts; ++p) {
        size_t j = indices[p], count = where[j+1]-where[j];
        memcpy(out+cursor, x+where[j]+1, count);
        cursor += count;
    }
    memcpy(out+cursor, x+cursor, n-cursor);
}

void rop_surrogate(const uint8_t *x, size_t n, unsigned a, int order,
                   uint64_t seed, uint8_t *out) {
    size_t where[n], indices[n];
    size_t n_cuts = cuts(x, n, a, order, where);
    if (n_cuts >= 2) shuffle(indices, n_cuts-1, &seed);
    permute_blocks(x, n, where, n_cuts, indices, out);
}

void rop_test(const uint8_t *x, size_t n, unsigned k, unsigned a,
              int order, unsigned draws, uint64_t seed, double *out) {
    size_t where[n], indices[n];
    uint8_t left[n], right[n], tmp[n];
    size_t m = marks(x, n, a, left, right);
    double observed[2];
    summary(left, right, m, k, NULL, NULL, NULL, observed);
    size_t n_cuts = cuts(x, n, a, order, where);
    unsigned ge[2] = {0};
    double mean[2] = {0}, m2[2] = {0};
    for (unsigned p = 0; p < draws; ++p) {
        if (n_cuts >= 2) shuffle(indices, n_cuts-1, &seed);
        permute_blocks(x, n, where, n_cuts, indices, tmp);
        m = marks(tmp, n, a, left, right);
        double value[2];
        summary(left, right, m, k, NULL, NULL, NULL, value);
        for (int j = 0; j < 2; ++j) {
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
}
