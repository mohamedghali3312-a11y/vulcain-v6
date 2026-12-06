/*
 * vulcain_v6.c — VULCAIN v6.1 Unified C99 + OpenMP Hybrid Engine
 *
 * Stage 1: O(1)-Memory Discrete Anvil (L1 Wheel V4=2310, Proth Certification, Montgomery NTT)
 * Stage 2: 106-bit Error-Free Transformations (TwoSum / TwoProd / Double-Double)
 * Stage 3: OpenMP Parallel Aberth-Ehrlich + 106-bit Polish & IEEE-754 Certified Disks (<fenv.h>)
 *
 * Author: Mohamed Ghali (ORCID: 0009-0006-3364-5341) | HAL: hal-05860758
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <fenv.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#pragma STDC FENV_ACCESS ON

#define V4 2310u
#define WHEEL_SIZE 480u
#define W_5_12 131710070791ULL

static uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

void build_l1_wheel_c99(uint16_t residues[WHEEL_SIZE], uint8_t in_wheel[V4]) {
    for (uint32_t i = 0; i < V4; ++i) in_wheel[i] = 0;
    uint32_t count = 0;
    for (uint32_t r = 1; r < V4 / 2; r += 2) {
        if (gcd64(r, V4) == 1ULL) {
            residues[count] = (uint16_t)r;
            residues[WHEEL_SIZE - 1 - count] = (uint16_t)(V4 - r);
            in_wheel[r] = 1;
            in_wheel[V4 - r] = 1;
            ++count;
        }
    }
}

static inline uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * b) % m);
}

static uint64_t powmod64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1ULL;
    base %= mod;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mulmod64(res, base, mod);
        base = mulmod64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

int certify_proth_prime(uint64_t P, uint32_t two_adicity, uint64_t K, uint64_t *out_omega) {
    if (two_adicity >= 63 || (1ULL << two_adicity) <= K) return 0;
    uint64_t half_exp = (P - 1ULL) >> 1;
    for (uint64_t a = 2; a < 64; ++a) {
        if (powmod64(a, half_exp, P) == P - 1ULL) {
            if (out_omega) *out_omega = powmod64(a, (P - 1ULL) >> two_adicity, P);
            return 1;
        }
    }
    return 0;
}

int isolate_ntt_moduli_c99(uint32_t two_adicity, uint32_t num_moduli, uint64_t *out_q, uint64_t *out_omega) {
    if (two_adicity < 3 || two_adicity >= 62) return 0;
    uint16_t residues[WHEEL_SIZE];
    uint8_t in_wheel[V4];
    build_l1_wheel_c99(residues, in_wheel);

    uint32_t found = 0;
    uint64_t limit = 1ULL << two_adicity;
    uint64_t K = (1ULL << (two_adicity - 2)) + 1ULL;
    while (found < num_moduli && K < limit) {
        uint64_t q = (K << two_adicity) + 1ULL;
        if (in_wheel[q % V4] && gcd64(q, W_5_12) == 1ULL) {
            uint64_t omega = 0;
            if (certify_proth_prime(q, two_adicity, K, &omega)) {
                out_q[found] = q;
                out_omega[found] = omega;
                ++found;
            }
        }
        ++K;
    }
    return (int)found;
}

typedef struct {
    uint64_t q;
    uint64_t q_inv;
    uint64_t r2;
} MontCtx;

static MontCtx mont_init(uint64_t q) {
    MontCtx ctx;
    ctx.q = q;
    uint64_t inv = q;
    for (int i = 0; i < 6; ++i) inv *= 2ULL - q * inv;
    ctx.q_inv = ~inv + 1ULL;
    __uint128_t r = ((__uint128_t)1 << 64) % q;
    ctx.r2 = (uint64_t)((r * r) % q);
    return ctx;
}

static inline uint64_t mont_reduce(const MontCtx *ctx, __uint128_t t) {
    uint64_t m = (uint64_t)t * ctx->q_inv;
    uint64_t u = (uint64_t)((t + (__uint128_t)m * ctx->q) >> 64);
    return (u >= ctx->q) ? (u - ctx->q) : u;
}

static inline uint64_t mont_mul(const MontCtx *ctx, uint64_t a, uint64_t b) {
    return mont_reduce(ctx, (__uint128_t)a * b);
}

void ntt_montgomery_c99(uint64_t *vec, uint32_t n, uint64_t q, uint64_t root) {
    MontCtx ctx = mont_init(q);
    for (uint32_t i = 0; i < n; ++i) vec[i] = mont_mul(&ctx, vec[i], ctx.r2);

    uint32_t j = 0;
    for (uint32_t i = 1; i < n; ++i) {
        uint32_t bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) { uint64_t tmp = vec[i]; vec[i] = vec[j]; vec[j] = tmp; }
    }

    uint64_t one_m = mont_mul(&ctx, 1ULL, ctx.r2);
    for (uint32_t len = 2; len <= n; len <<= 1) {
        uint64_t w_len = mont_mul(&ctx, powmod64(root, n / len, q), ctx.r2);
        for (uint32_t i = 0; i < n; i += len) {
            uint64_t w = one_m;
            for (uint32_t k = 0; k < len / 2; ++k) {
                uint64_t u = vec[i + k];
                uint64_t v = mont_mul(&ctx, vec[i + k + len / 2], w);
                vec[i + k] = (u + v >= q) ? (u + v - q) : (u + v);
                vec[i + k + len / 2] = (u >= v) ? (u - v) : (u + q - v);
                w = mont_mul(&ctx, w, w_len);
            }
        }
    }

    for (uint32_t i = 0; i < n; ++i) vec[i] = mont_reduce(&ctx, vec[i]);
}

void ntt_cyclic_mul_c99(const uint64_t *a, const uint64_t *b, uint64_t *out, uint32_t n, uint64_t q, uint64_t omega) {
    uint64_t *fa = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *fb = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    if (!fa || !fb) { free(fa); free(fb); return; }
    for (uint32_t i = 0; i < n; ++i) { fa[i] = a[i] % q; fb[i] = b[i] % q; }

    ntt_montgomery_c99(fa, n, q, omega);
    ntt_montgomery_c99(fb, n, q, omega);
    for (uint32_t i = 0; i < n; ++i) out[i] = mulmod64(fa[i], fb[i], q);

    uint64_t inv_omega = powmod64(omega, q - 2ULL, q);
    uint64_t inv_n = powmod64(n, q - 2ULL, q);
    ntt_montgomery_c99(out, n, q, inv_omega);
    for (uint32_t i = 0; i < n; ++i) out[i] = mulmod64(out[i], inv_n, q);

    free(fa); free(fb);
}
typedef struct { double lo; double hi; } Interval;
typedef struct { Interval re; Interval im; } CInterval;

static inline Interval iv_make(double lo, double hi) { Interval r = { lo, hi }; return r; }

static inline Interval iv_add(Interval a, Interval b) {
    Interval r;
    fesetround(FE_DOWNWARD); r.lo = a.lo + b.lo;
    fesetround(FE_UPWARD);   r.hi = a.hi + b.hi;
    fesetround(FE_TONEAREST);
    return r;
}

static inline Interval iv_sub(Interval a, Interval b) {
    Interval r;
    fesetround(FE_DOWNWARD); r.lo = a.lo - b.hi;
    fesetround(FE_UPWARD);   r.hi = a.hi - b.lo;
    fesetround(FE_TONEAREST);
    return r;
}

static inline Interval iv_mul(Interval a, Interval b) {
    double p_lo[4], p_hi[4];
    fesetround(FE_DOWNWARD);
    p_lo[0] = a.lo * b.lo; p_lo[1] = a.lo * b.hi;
    p_lo[2] = a.hi * b.lo; p_lo[3] = a.hi * b.hi;
    fesetround(FE_UPWARD);
    p_hi[0] = a.lo * b.lo; p_hi[1] = a.lo * b.hi;
    p_hi[2] = a.hi * b.lo; p_hi[3] = a.hi * b.hi;
    fesetround(FE_TONEAREST);
    double lo = p_lo[0], hi = p_hi[0];
    for (int i = 1; i < 4; ++i) {
        if (p_lo[i] < lo) lo = p_lo[i];
        if (p_hi[i] > hi) hi = p_hi[i];
    }
    return iv_make(lo, hi);
}

static inline double iv_abs_max(Interval a) {
    double al = fabs(a.lo), ah = fabs(a.hi);
    return (al > ah) ? al : ah;
}

static inline double iv_abs_min(Interval a) {
    if (a.lo <= 0.0 && a.hi >= 0.0) return 0.0;
    double al = fabs(a.lo), ah = fabs(a.hi);
    return (al < ah) ? al : ah;
}

static inline CInterval civ_add(CInterval a, CInterval b) {
    CInterval r = { iv_add(a.re, b.re), iv_add(a.im, b.im) };
    return r;
}

static inline CInterval civ_mul(CInterval a, CInterval b) {
    CInterval r;
    r.re = iv_sub(iv_mul(a.re, b.re), iv_mul(a.im, b.im));
    r.im = iv_add(iv_mul(a.re, b.im), iv_mul(a.im, b.re));
    return r;
}

static inline double civ_abs_hi(CInterval z) {
    double rx = iv_abs_max(z.re), ix = iv_abs_max(z.im);
    fesetround(FE_UPWARD);
    double res = nextafter(hypot(rx, ix), INFINITY);
    fesetround(FE_TONEAREST);
    return res;
}

static inline double civ_abs_lo(CInterval z) {
    double rn = iv_abs_min(z.re), in = iv_abs_min(z.im);
    fesetround(FE_DOWNWARD);
    double res = nextafter(sqrt(rn * rn + in * in), -INFINITY);
    fesetround(FE_TONEAREST);
    return (res > 0.0) ? res : 0.0;
}

static inline void two_sum(double a, double b, double *x, double *y) {
    *x = a + b;
    double z = *x - a;
    *y = (a - (*x - z)) + (b - z);
}

static inline void two_prod(double a, double b, double *x, double *y) {
    *x = a * b;
    const double c = 134217729.0;
    double ac = c * a, a_hi = ac - (ac - a), a_lo = a - a_hi;
    double bc = c * b, b_hi = bc - (bc - b), b_lo = b - b_hi;
    *y = a_lo * b_lo - (((*x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo);
}

static inline void dd_add(double ah, double al, double bh, double bl, double *rh, double *rl) {
    double s1, s2, t1, t2;
    two_sum(ah, bh, &s1, &s2);
    two_sum(al, bl, &t1, &t2);
    s2 += t1;
    two_sum(s1, s2, &s1, &s2);
    two_sum(s1, s2 + t2, rh, rl);
}

static inline void dd_mul(double ah, double al, double bh, double bl, double *rh, double *rl) {
    double p1, p2;
    two_prod(ah, bh, &p1, &p2);
    two_sum(p1, p2 + ah * bl + al * bh, rh, rl);
}

void poly_mod_quad_eft(const double *P, int deg, double S, double P_val, double *rem1, double *rem0) {
    double r1 = 0.0, e1 = 0.0, r0 = 0.0, e0 = 0.0;
    for (int i = 0; i <= deg; ++i) {
        double t = r1, et = e1, p1, ep1, s1, es1, es2, p0, ep0;
        two_prod(-S, t, &p1, &ep1);
        two_sum(r0, p1, &s1, &es1);
        two_sum(s1, P[i], &r1, &es2);
        e1 = (e0 + ep1 + es1 + es2) - S * et;
        two_prod(-P_val, t, &p0, &ep0);
        r0 = p0;
        e0 = ep0 - P_val * et;
    }
    double dummy;
    two_sum(r1, e1, rem1, &dummy);
    two_sum(r0, e0, rem0, &dummy);
}

void polish_aberth_dd106(const double *P_in, int deg, double *z_re, double *z_im, int passes) {
    double *P = (double *)malloc((size_t)(deg + 1) * sizeof(double));
    if (!P) return;
    for (int k = 0; k <= deg; ++k) P[k] = P_in[k] / P_in[0];

    double *dre = (double *)malloc((size_t)deg * sizeof(double));
    double *dim = (double *)malloc((size_t)deg * sizeof(double));
    if (!dre || !dim) { free(P); free(dre); free(dim); return; }

    for (int p = 0; p < passes; ++p) {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < deg; ++j) {
            double zrh = z_re[j], zrl = 0.0, zih = z_im[j], zil = 0.0;
            double prh = P[0], prl = 0.0, pih = 0.0, pil = 0.0;
            double dprh = 0.0, dprl = 0.0, dpih = 0.0, dpil = 0.0;

            for (int k = 1; k <= deg; ++k) {
                double a_h, a_l, b_h, b_l, c_h, c_l, d_h, d_l;
                dd_mul(dprh, dprl, zrh, zrl, &a_h, &a_l);
                dd_mul(dpih, dpil, zih, zil, &b_h, &b_l);
                dd_add(a_h, a_l, -b_h, -b_l, &c_h, &c_l);
                dd_add(c_h, c_l, prh, prl, &c_h, &c_l);

                dd_mul(dprh, dprl, zih, zil, &a_h, &a_l);
                dd_mul(dpih, dpil, zrh, zrl, &b_h, &b_l);
                dd_add(a_h, a_l, b_h, b_l, &d_h, &d_l);
                dd_add(d_h, d_l, pih, pil, &d_h, &d_l);
                dprh = c_h; dprl = c_l; dpih = d_h; dpil = d_l;

                dd_mul(prh, prl, zrh, zrl, &a_h, &a_l);
                dd_mul(pih, pil, zih, zil, &b_h, &b_l);
                dd_add(a_h, a_l, -b_h, -b_l, &c_h, &c_l);
                dd_add(c_h, c_l, P[k], 0.0, &c_h, &c_l);

                dd_mul(prh, prl, zih, zil, &a_h, &a_l);
                dd_mul(pih, pil, zrh, zrl, &b_h, &b_l);
                dd_add(a_h, a_l, b_h, b_l, &d_h, &d_l);
                prh = c_h; prl = c_l; pih = d_h; pil = d_l;
            }

            double pr = prh + prl, pi_v = pih + pil;
            double dpr = dprh + dprl, dpi = dpih + dpil;
            double dp2 = dpr * dpr + dpi * dpi;
            if (dp2 < 1e-60) { dre[j] = 0.0; dim[j] = 0.0; continue; }

            double wr = (pr * dpr + pi_v * dpi) / dp2;
            double wi = (pi_v * dpr - pr * dpi) / dp2;

            double sr = 0.0, si = 0.0;
            for (int k = 0; k < deg; ++k) {
                if (k == j) continue;
                double dr = z_re[j] - z_re[k], di = z_im[j] - z_im[k];
                double d2 = dr * dr + di * di;
                if (d2 > 1e-60) { sr += dr / d2; si -= di / d2; }
            }
            double den_r = 1.0 - (wr * sr - wi * si);
            double den_i = -(wr * si + wi * sr);
            double den2 = den_r * den_r + den_i * den_i;
            if (den2 > 1e-60) {
                dre[j] = (wr * den_r + wi * den_i) / den2;
                dim[j] = (wi * den_r - wr * den_i) / den2;
            } else {
                dre[j] = wr; dim[j] = wi;
            }
        }
        for (int j = 0; j < deg; ++j) { z_re[j] -= dre[j]; z_im[j] -= dim[j]; }
    }
    free(P); free(dre); free(dim);
}

int solve_aberth_c99(const double *P_in, int deg, double *out_re, double *out_im, int max_iter, double tol) {
    if (deg <= 0 || fabs(P_in[0]) < 1e-300) return -1;
    double *P = (double *)malloc((size_t)(deg + 1) * sizeof(double));
    if (!P) return -1;
    for (int k = 0; k <= deg; ++k) P[k] = P_in[k] / P_in[0];

    double rho = 1.0;
    if (fabs(P[deg]) > 0.0) {
        rho = pow(fabs(P[deg]), 1.0 / (double)deg);
        if (!isfinite(rho) || rho <= 0.0) rho = 1.0;
    }
    double rho_pow = 1.0;
    for (int k = 0; k <= deg; ++k) { P[k] /= rho_pow; rho_pow *= rho; }

    const double pi2 = 6.28318530717958647692;
    for (int j = 0; j < deg; ++j) {
        double r = 0.85 + 0.3 * ((double)((j * 7) % 11) / 11.0);
        double theta = pi2 * ((double)j + 0.137) / (double)deg;
        out_re[j] = r * cos(theta);
        out_im[j] = r * sin(theta);
    }

    double *step_re = (double *)malloc((size_t)deg * sizeof(double));
    double *step_im = (double *)malloc((size_t)deg * sizeof(double));
    if (!step_re || !step_im) { free(P); free(step_re); free(step_im); return -1; }

    int iter = 0;
    for (iter = 0; iter < max_iter; ++iter) {
        double max_step = 0.0;
        #pragma omp parallel for reduction(max:max_step) schedule(static)
        for (int j = 0; j < deg; ++j) {
            double zr = out_re[j], zi = out_im[j];
            double pr = P[0], pi_v = 0.0, dpr = 0.0, dpi = 0.0;
            for (int k = 1; k <= deg; ++k) {
                double ndpr = dpr * zr - dpi * zi + pr;
                double ndpi = dpr * zi + dpi * zr + pi_v;
                dpr = ndpr; dpi = ndpi;
                double npr = pr * zr - pi_v * zi + P[k];
                double npi = pr * zi + pi_v * zr;
                pr = npr; pi_v = npi;
            }
            double dp_norm2 = dpr * dpr + dpi * dpi;
            if (dp_norm2 < 1e-60) {
                step_re[j] = 1e-7 * cos((double)(j + iter));
                step_im[j] = 1e-7 * sin((double)(j + iter));
                continue;
            }
            double wr = (pr * dpr + pi_v * dpi) / dp_norm2;
            double wi = (pi_v * dpr - pr * dpi) / dp_norm2;

            double sr = 0.0, si = 0.0;
            for (int k = 0; k < deg; ++k) {
                if (k == j) continue;
                double dr = zr - out_re[k], di = zi - out_im[k];
                double d2 = dr * dr + di * di;
                if (d2 > 1e-60) { sr += dr / d2; si -= di / d2; }
            }
            double denom_r = 1.0 - (wr * sr - wi * si);
            double denom_i = -(wr * si + wi * sr);
            double den_norm2 = denom_r * denom_r + denom_i * denom_i;
            if (den_norm2 < 1e-60) {
                step_re[j] = wr; step_im[j] = wi;
            } else {
                step_re[j] = (wr * denom_r + wi * denom_i) / den_norm2;
                step_im[j] = (wi * denom_r - wr * denom_i) / den_norm2;
            }
