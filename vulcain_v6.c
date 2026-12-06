#include <stdio.h>
#include <math.h>
#include <fenv.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "vulcain_stage1.h"

#pragma STDC FENV_ACCESS ON

typedef struct { double lo; double hi; } Interval;
typedef struct { Interval re; Interval im; } CInterval;

static inline Interval iv_make(double lo, double hi) { Interval r = { lo, hi }; return r; }
static inline Interval iv_add(Interval a, Interval b) {
    Interval r; fesetround(FE_DOWNWARD); r.lo = a.lo + b.lo; fesetround(FE_UPWARD); r.hi = a.hi + b.hi; fesetround(FE_TONEAREST); return r;
}
static inline Interval iv_sub(Interval a, Interval b) {
    Interval r; fesetround(FE_DOWNWARD); r.lo = a.lo - b.hi; fesetround(FE_UPWARD); r.hi = a.hi - b.lo; fesetround(FE_TONEAREST); return r;
}
static inline Interval iv_mul(Interval a, Interval b) {
    double p_lo[4], p_hi[4];
    fesetround(FE_DOWNWARD); p_lo[0] = a.lo * b.lo; p_lo[1] = a.lo * b.hi; p_lo[2] = a.hi * b.lo; p_lo[3] = a.hi * b.hi;
    fesetround(FE_UPWARD);   p_hi[0] = a.lo * b.lo; p_hi[1] = a.lo * b.hi; p_hi[2] = a.hi * b.lo; p_hi[3] = a.hi * b.hi;
    fesetround(FE_TONEAREST);
    double lo = p_lo[0], hi = p_hi[0];
    for (int i = 1; i < 4; ++i) { if (p_lo[i] < lo) lo = p_lo[i]; if (p_hi[i] > hi) hi = p_hi[i]; }
    return iv_make(lo, hi);
}
static inline double iv_abs_max(Interval a) { return (fabs(a.lo) > fabs(a.hi)) ? fabs(a.lo) : fabs(a.hi); }
static inline double iv_abs_min(Interval a) {
    if (a.lo <= 0.0 && a.hi >= 0.0) return 0.0;
    return (fabs(a.lo) < fabs(a.hi)) ? fabs(a.lo) : fabs(a.hi);
}
static inline CInterval civ_add(CInterval a, CInterval b) { CInterval r = { iv_add(a.re, b.re), iv_add(a.im, b.im) }; return r; }
static inline CInterval civ_mul(CInterval a, CInterval b) {
    CInterval r = { iv_sub(iv_mul(a.re, b.re), iv_mul(a.im, b.im)), iv_add(iv_mul(a.re, b.im), iv_mul(a.im, b.re)) };
    return r;
}
static inline double civ_abs_hi(CInterval z) {
    double rx = iv_abs_max(z.re), ix = iv_abs_max(z.im);
    fesetround(FE_UPWARD); double res = nextafter(hypot(rx, ix), INFINITY); fesetround(FE_TONEAREST); return res;
}
static inline double civ_abs_lo(CInterval z) {
    double rn = iv_abs_min(z.re), in = iv_abs_min(z.im);
    fesetround(FE_DOWNWARD); double res = nextafter(sqrt(rn * rn + in * in), -INFINITY); fesetround(FE_TONEAREST);
    return (res > 0.0) ? res : 0.0;
}

static inline void two_sum(double a, double b, double *x, double *y) {
    *x = a + b; double z = *x - a; *y = (a - (*x - z)) + (b - z);
}
static inline void two_prod(double a, double b, double *x, double *y) {
    *x = a * b; const double c = 134217729.0;
    double ac = c * a, a_hi = ac - (ac - a), a_lo = a - a_hi;
    double bc = c * b, b_hi = bc - (bc - b), b_lo = b - b_hi;
    *y = a_lo * b_lo - (((*x - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo);
}
static inline void dd_add(double ah, double al, double bh, double bl, double *rh, double *rl) {
    double s1, s2, t1, t2; two_sum(ah, bh, &s1, &s2); two_sum(al, bl, &t1, &t2);
    s2 += t1; two_sum(s1, s2, &s1, &s2); two_sum(s1, s2 + t2, rh, rl);
}
static inline void dd_mul(double ah, double al, double bh, double bl, double *rh, double *rl) {
    double p1, p2; two_prod(ah, bh, &p1, &p2); two_sum(p1, p2 + ah * bl + al * bh, rh, rl);
}

void polish_aberth_dd106(const double *P_in, int deg, double *z_re, double *z_im, int passes) {
    double *P = (double *)malloc((size_t)(deg + 1) * sizeof(double));
    double *dre = (double *)malloc((size_t)deg * sizeof(double)), *dim = (double *)malloc((size_t)deg * sizeof(double));
    if (!P || !dre || !dim) { free(P); free(dre); free(dim); return; }
    for (int k = 0; k <= deg; ++k) P[k] = P_in[k] / P_in[0];
    for (int p = 0; p < passes; ++p) {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < deg; ++j) {
            double zrh = z_re[j], zrl = 0.0, zih = z_im[j], zil = 0.0;
            double prh = P[0], prl = 0.0, pih = 0.0, pil = 0.0, dprh = 0.0, dprl = 0.0, dpih = 0.0, dpil = 0.0;
            for (int k = 1; k <= deg; ++k) {
                double a_h, a_l, b_h, b_l, c_h, c_l, d_h, d_l;
                dd_mul(dprh, dprl, zrh, zrl, &a_h, &a_l); dd_mul(dpih, dpil, zih, zil, &b_h, &b_l);
                dd_add(a_h, a_l, -b_h, -b_l, &c_h, &c_l); dd_add(c_h, c_l, prh, prl, &c_h, &c_l);
                dd_mul(dprh, dprl, zih, zil, &a_h, &a_l); dd_mul(dpih, dpil, zrh, zrl, &b_h, &b_l);
                dd_add(a_h, a_l, b_h, b_l, &d_h, &d_l); dd_add(d_h, d_l, pih, pil, &d_h, &d_l);
                dprh = c_h; dprl = c_l; dpih = d_h; dpil = d_l;
                dd_mul(prh, prl, zrh, zrl, &a_h, &a_l); dd_mul(pih, pil, zih, zil, &b_h, &b_l);
                dd_add(a_h, a_l, -b_h, -b_l, &c_h, &c_l); dd_add(c_h, c_l, P[k], 0.0, &c_h, &c_l);
                dd_mul(prh, prl, zih, zil, &a_h, &a_l); dd_mul(pih, pil, zrh, zrl, &b_h, &b_l);
                dd_add(a_h, a_l, b_h, b_l, &d_h, &d_l);
                prh = c_h; prl = c_l; pih = d_h; pil = d_l;
            }
            double pr = prh + prl, pi_v = pih + pil, dpr = dprh + dprl, dpi = dpih + dpil;
            double dp2 = dpr * dpr + dpi * dpi;
            if (dp2 < 1e-60) { dre[j] = 0.0; dim[j] = 0.0; continue; }
            double wr = (pr * dpr + pi_v * dpi) / dp2, wi = (pi_v * dpr - pr * dpi) / dp2;
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < deg; ++k) {
                if (k == j) continue;
                double dr = z_re[j] - z_re[k], di = z_im[j] - z_im[k], d2 = dr * dr + di * di;
                if (d2 > 1e-60) { sr += dr / d2; si -= di / d2; }
            }
            double den_r = 1.0 - (wr * sr - wi * si), den_i = -(wr * si + wi * sr), den2 = den_r * den_r + den_i * den_i;
            dre[j] = (den2 > 1e-60) ? (wr * den_r + wi * den_i) / den2 : wr;
            dim[j] = (den2 > 1e-60) ? (wi * den_r - wr * den_i) / den2 : wi;
        }
        for (int j = 0; j < deg; ++j) { z_re[j] -= dre[j]; z_im[j] -= dim[j]; }
    }
    free(P); free(dre); free(dim);
}
int solve_aberth_c99(const double *P_in, int deg, double *out_re, double *out_im, int max_iter, double tol) {
    if (deg <= 0 || fabs(P_in[0]) < 1e-300) return -1;
    double *P = (double *)malloc((size_t)(deg + 1) * sizeof(double));
    double *step_re = (double *)malloc((size_t)deg * sizeof(double)), *step_im = (double *)malloc((size_t)deg * sizeof(double));
    if (!P || !step_re || !step_im) { free(P); free(step_re); free(step_im); return -1; }
    for (int k = 0; k <= deg; ++k) P[k] = P_in[k] / P_in[0];
    double rho = (fabs(P[deg]) > 0.0) ? pow(fabs(P[deg]), 1.0 / (double)deg) : 1.0;
    if (!isfinite(rho) || rho <= 0.0) rho = 1.0;
    double rho_pow = 1.0;
    for (int k = 0; k <= deg; ++k) { P[k] /= rho_pow; rho_pow *= rho; }
    for (int j = 0; j < deg; ++j) {
        double r = 0.85 + 0.3 * ((double)((j * 7) % 11) / 11.0), theta = 6.28318530717958647692 * ((double)j + 0.137) / (double)deg;
        out_re[j] = r * cos(theta); out_im[j] = r * sin(theta);
    }
    int iter = 0;
    for (iter = 0; iter < max_iter; ++iter) {
        double max_step = 0.0;
        #pragma omp parallel for reduction(max:max_step) schedule(static)
        for (int j = 0; j < deg; ++j) {
            double zr = out_re[j], zi = out_im[j], pr = P[0], pi_v = 0.0, dpr = 0.0, dpi = 0.0;
            for (int k = 1; k <= deg; ++k) {
                double ndpr = dpr * zr - dpi * zi + pr, ndpi = dpr * zi + dpi * zr + pi_v; dpr = ndpr; dpi = ndpi;
                double npr = pr * zr - pi_v * zi + P[k], npi = pr * zi + pi_v * zr; pr = npr; pi_v = npi;
            }
            double dp2 = dpr * dpr + dpi * dpi;
            if (dp2 < 1e-60) { step_re[j] = 1e-7 * cos((double)(j + iter)); step_im[j] = 1e-7 * sin((double)(j + iter)); continue; }
            double wr = (pr * dpr + pi_v * dpi) / dp2, wi = (pi_v * dpr - pr * dpi) / dp2, sr = 0.0, si = 0.0;
            for (int k = 0; k < deg; ++k) {
                if (k == j) continue;
                double dr = zr - out_re[k], di = zi - out_im[k], d2 = dr * dr + di * di;
                if (d2 > 1e-60) { sr += dr / d2; si -= di / d2; }
            }
            double den_r = 1.0 - (wr * sr - wi * si), den_i = -(wr * si + wi * sr), den2 = den_r * den_r + den_i * den_i;
            step_re[j] = (den2 > 1e-60) ? (wr * den_r + wi * den_i) / den2 : wr;
            step_im[j] = (den2 > 1e-60) ? (wi * den_r - wr * den_i) / den2 : wi;
            double st = hypot(step_re[j], step_im[j]);
            if (st > max_step) max_step = st;
        }
        for (int j = 0; j < deg; ++j) { out_re[j] -= step_re[j]; out_im[j] -= step_im[j]; }
        if (max_step < tol) { ++iter; break; }
    }
    for (int j = 0; j < deg; ++j) { out_re[j] *= rho; out_im[j] *= rho; }
    polish_aberth_dd106(P_in, deg, out_re, out_im, 4);
    free(P); free(step_re); free(step_im);
    return iter;
}

int certify_root_disks(const double *P, int deg, const double *z_re, const double *z_im, double *out_radii) {
    int all_disjoint = 1;
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < deg; ++j) {
        double zrh = z_re[j], zrl = 0.0, zih = z_im[j], zil = 0.0;
        double prh = P[0], prl = 0.0, pih = 0.0, pil = 0.0, dprh = 0.0, dprl = 0.0, dpih = 0.0, dpil = 0.0;
        double z_abs = hypot(zrh, zih), cond_p = fabs(P[0]), cond_dp = 0.0;
        for (int k = 1; k <= deg; ++k) {
            double a_h, a_l, b_h, b_l, c_h, c_l, d_h, d_l;
            dd_mul(dprh, dprl, zrh, zrl, &a_h, &a_l); dd_mul(dpih, dpil, zih, zil, &b_h, &b_l);
            dd_add(a_h, a_l, -b_h, -b_l, &c_h, &c_l); dd_add(c_h, c_l, prh, prl, &c_h, &c_l);
            dd_mul(dprh, dprl, zih, zil, &a_h, &a_l); dd_mul(dpih, dpil, zrh, zrl, &b_h, &b_l);
            dd_add(a_h, a_l, b_h, b_l, &d_h, &d_l); dd_add(d_h, d_l, pih, pil, &d_h, &d_l);
            dprh = c_h; dprl = c_l; dpih = d_h; dpil = d_l;
            dd_mul(prh, prl, zrh, zrl, &a_h, &a_l); dd_mul(pih, pil, zih, zil, &b_h, &b_l);
            dd_add(a_h, a_l, -b_h, -b_l, &c_h, &c_l); dd_add(c_h, c_l, P[k], 0.0, &c_h, &c_l);
            dd_mul(prh, prl, zih, zil, &a_h, &a_l); dd_mul(pih, pil, zrh, zrl, &b_h, &b_l);
            dd_add(a_h, a_l, b_h, b_l, &d_h, &d_l);
            prh = c_h; prl = c_l; pih = d_h; pil = d_l;
            fesetround(FE_UPWARD);
            cond_dp = nextafter(cond_dp * z_abs + cond_p, INFINITY);
            cond_p = nextafter(cond_p * z_abs + fabs(P[k]), INFINITY);
            fesetround(FE_TONEAREST);
        }
        double dd_eps = 4.0 * (double)(deg + 1) * 1.232595164407831e-32 + 2.0 * 1.1102230246251565e-16 * hypot(prh + prl, pih + pil);
        fesetround(FE_UPWARD);
        double p_hi = nextafter(hypot(prh + prl, pih + pil) + dd_eps * cond_p, INFINITY);
        fesetround(FE_DOWNWARD);
        double dp_lo = nextafter(hypot(dprh + dprl, dpih + dpil) - dd_eps * cond_dp, -INFINITY);
        fesetround(FE_UPWARD);
        out_radii[j] = (dp_lo <= 0.0) ? INFINITY : nextafter(((double)deg * p_hi) / dp_lo, INFINITY);
        fesetround(FE_TONEAREST);
    }
    for (int i = 0; i < deg; ++i) {
        if (!isfinite(out_radii[i])) { all_disjoint = 0; continue; }
        for (int j = i + 1; j < deg; ++j) {
            if (!isfinite(out_radii[j])) { all_disjoint = 0; continue; }
            fesetround(FE_DOWNWARD); double dist_lo = hypot(z_re[i] - z_re[j], z_im[i] - z_im[j]);
            fesetround(FE_UPWARD); double sum_r = out_radii[i] + out_radii[j];
            fesetround(FE_TONEAREST);
            if (dist_lo <= sum_r) all_disjoint = 0;
        }
    }
    return all_disjoint;
}

double certify_cluster_rouche_c99(const double *P, int deg, double c_re, double c_im, double R, int M) {
    if (deg <= 0 || R <= 0.0 || M < 16) return 0.0;
    double min_p_arc_lo = INFINITY, half_arc = (3.14159265358979323846 * R) / (double)M;
    for (int m = 0; m < M; ++m) {
        double theta = 6.28318530717958647692 * (double)m / (double)M;
        CInterval z = { iv_make(c_re + R * cos(theta), c_re + R * cos(theta)), iv_make(c_im + R * sin(theta), c_im + R * sin(theta)) };
        CInterval p = { iv_make(P[0], P[0]), iv_make(0.0, 0.0) }, dp = { iv_make(0.0, 0.0), iv_make(0.0, 0.0) };
        for (int k = 1; k <= deg; ++k) {
            dp = civ_add(civ_mul(dp, z), p);
            CInterval ck = { iv_make(P[k], P[k]), iv_make(0.0, 0.0) };
            p = civ_add(civ_mul(p, z), ck);
        }
        double p_lo = civ_abs_lo(p), dp_hi = civ_abs_hi(dp);
        fesetround(FE_DOWNWARD); double margin = p_lo - nextafter(half_arc * dp_hi, INFINITY); fesetround(FE_TONEAREST);
        if (margin < min_p_arc_lo) min_p_arc_lo = margin;
    }
    return (min_p_arc_lo > 0.0) ? min_p_arc_lo : 0.0;
}

int main(void) {
    uint64_t q[2], omega[2];
    int n_found = isolate_ntt_moduli_c99(16, 2, q, omega);
    uint64_t omega8 = powmod64(omega[0], 1ULL << (16 - 3), q[0]);
    uint64_t a[8] = { 1, 2, 3, 0, 0, 0, 0, 0 }, b[8] = { 4, 5, 6, 0, 0, 0, 0, 0 }, c[8] = { 0 };
    ntt_cyclic_mul_c99(a, b, c, 8, q[0], omega8);
    const int n = 16; double P[17] = { 1.0 };
    for (int k = 1; k <= n; ++k) {
        double r = -1.0 + 2.0 * (double)(k - 1) / (double)(n - 1);
        for (int j = k; j >= 1; --j) P[j] -= r * P[j - 1];
    }
    double z_re[16], z_im[16], radii[16];
    int iters = solve_aberth_c99(P, n, z_re, z_im, 500, 1e-14);
    int certified = certify_root_disks(P, n, z_re, z_im, radii);
    printf("VULCAIN v6.3 | Proth q0=%llu NTT=[%llu,%llu,%llu] | Iters=%d Certified=%d\n",
           (unsigned long long)q[0], (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2], iters, certified);
    return (n_found == 2 && c[0] == 4 && c[1] == 13 && c[2] == 28 && certified == 1) ? 0 : 1;
}
