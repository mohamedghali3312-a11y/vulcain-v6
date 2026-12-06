#ifndef VULCAIN_STAGE1_H
#define VULCAIN_STAGE1_H

#include <stdint.h>
#include <stdlib.h>

#define V4 2310u
#define WHEEL_SIZE 480u
#define W_5_12 131710070791ULL

static uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b != 0ULL) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

void build_l1_wheel_c99(uint16_t residues[WHEEL_SIZE], uint8_t in_wheel[V4]) {
    for (uint32_t i = 0; i < V4; ++i) in_wheel[i] = 0;
    uint32_t count = 0;
    for (uint32_t r = 1; r < V4 / 2; r += 2) {
        if (gcd64(r, V4) == 1ULL) {
            residues[count] = (uint16_t)r;
            residues[WHEEL_SIZE - 1 - count] = (uint16_t)(V4 - r);
            in_wheel[r] = 1; in_wheel[V4 - r] = 1;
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
                out_q[found] = q; out_omega[found] = omega; ++found;
            }
        }
        ++K;
    }
    return (int)found;
}

typedef struct { uint64_t q; uint64_t q_inv; uint64_t r2; } MontCtx;

static MontCtx mont_init(uint64_t q) {
    MontCtx ctx; ctx.q = q;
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
                uint64_t u = vec[i + k], v = mont_mul(&ctx, vec[i + k + len / 2], w);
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
    uint64_t inv_omega = powmod64(omega, q - 2ULL, q), inv_n = powmod64(n, q - 2ULL, q);
    ntt_montgomery_c99(out, n, q, inv_omega);
    for (uint32_t i = 0; i < n; ++i) out[i] = mulmod64(out[i], inv_n, q);
    free(fa); free(fb);
}
/* Garner 128-bit Chinese Remainder Theorem (CRT) for two Proth moduli q0, q1 */
static inline __int128 garner_crt_128(uint64_t r0, uint64_t r1, uint64_t q0, uint64_t q1) {
    uint64_t inv_q0_mod_q1 = powmod64(q0 % q1, q1 - 2ULL, q1);
    uint64_t diff = (r1 >= (r0 % q1)) ? (r1 - (r0 % q1)) : (r1 + q1 - (r0 % q1));
    uint64_t u = mulmod64(diff, inv_q0_mod_q1, q1);
    __uint128_t M = (__uint128_t)q0 * (__uint128_t)q1;
    __uint128_t x = (__uint128_t)r0 + (__uint128_t)u * (__uint128_t)q0;
    return (x > M / 2) ? ((__int128)x - (__int128)M) : (__int128)x;
}

/* Exact Euclidean Polynomial GCD mod q (for square-free deflation) */
int poly_gcd_mod_c99(const uint64_t *A, int degA, const uint64_t *B, int degB, uint64_t q, uint64_t *out_G) {
    uint64_t *a = (uint64_t *)malloc((size_t)(degA + 1) * sizeof(uint64_t));
    uint64_t *b = (uint64_t *)malloc((size_t)(degB + 1) * sizeof(uint64_t));
    if (!a || !b) { free(a); free(b); return -1; }
    for (int i = 0; i <= degA; ++i) a[i] = A[i] % q;
    for (int i = 0; i <= degB; ++i) b[i] = B[i] % q;
    int da = degA, db = degB;
    while (da >= 0 && a[da] == 0) --da;
    while (db >= 0 && b[db] == 0) --db;

    while (db >= 0) {
        uint64_t inv_lead = powmod64(b[db], q - 2ULL, q);
        while (da >= db) {
            uint64_t factor = mulmod64(a[da], inv_lead, q);
            int shift = da - db;
            for (int i = 0; i <= db; ++i) {
                uint64_t sub = mulmod64(factor, b[i], q);
                a[i + shift] = (a[i + shift] >= sub) ? (a[i + shift] - sub) : (a[i + shift] + q - sub);
            }
            while (da >= 0 && a[da] == 0) --da;
        }
        uint64_t *tmp = a; a = b; b = tmp;
        int dt = da; da = db; db = dt;
    }

    if (da < 0) { free(a); free(b); return -1; }
    uint64_t inv_monic = powmod64(a[da], q - 2ULL, q);
    for (int i = 0; i <= da; ++i) out_G[i] = mulmod64(a[i], inv_monic, q);
    free(a); free(b);
    return da;
}
/* Exact Modular Sylvester Resultant Res_y(P(x,y), Q(x,y)) mod q via Interpolation
 * P_coeffs and Q_coeffs are flattened as [deg_y+1][deg_x+1] (row i = coeff of y^i in x descending/ascending). */
static uint64_t det_mod_q(uint64_t *M, int n, uint64_t q) {
    uint64_t det = 1ULL;
    for (int i = 0; i < n; ++i) {
        int pivot = i;
        while (pivot < n && M[pivot * n + i] == 0ULL) ++pivot;
        if (pivot == n) return 0ULL;
        if (pivot != i) {
            for (int j = i; j < n; ++j) {
                uint64_t tmp = M[i * n + j]; M[i * n + j] = M[pivot * n + j]; M[pivot * n + j] = tmp;
            }
            det = (det == 0ULL) ? 0ULL : (q - det);
        }
        uint64_t piv_val = M[i * n + i];
        det = mulmod64(det, piv_val, q);
        uint64_t inv_piv = powmod64(piv_val, q - 2ULL, q);
        for (int r = i + 1; r < n; ++r) {
            uint64_t factor = mulmod64(M[r * n + i], inv_piv, q);
            if (factor == 0ULL) continue;
            for (int c = i; c < n; ++c) {
                uint64_t sub = mulmod64(factor, M[i * n + c], q);
                M[r * n + c] = (M[r * n + c] >= sub) ? (M[r * n + c] - sub) : (M[r * n + c] + q - sub);
            }
        }
    }
    return det;
}

uint64_t eval_sylvester_at_x_mod_q(const uint64_t *P, int dyP, int dxP, const uint64_t *Q, int dyQ, int dxQ, uint64_t x_val, uint64_t q) {
    int dim = dyP + dyQ;
    uint64_t *S = (uint64_t *)calloc((size_t)(dim * dim), sizeof(uint64_t));
    if (!S) return 0ULL;
    for (int row = 0; row < dyQ; ++row) {
        for (int i = 0; i <= dyP; ++i) {
            uint64_t val = 0ULL;
            for (int j = dxP; j >= 0; --j) val = (mulmod64(val, x_val, q) + P[i * (dxP + 1) + j]) % q;
            S[row * dim + (row + (dyP - i))] = val;
        }
    }
    for (int row = 0; row < dyP; ++row) {
        for (int i = 0; i <= dyQ; ++i) {
            uint64_t val = 0ULL;
            for (int j = dxQ; j >= 0; --j) val = (mulmod64(val, x_val, q) + Q[i * (dxQ + 1) + j]) % q;
            S[(dyQ + row) * dim + (row + (dyQ - i))] = val;
        }
    }
    uint64_t res = det_mod_q(S, dim, q);
    free(S);
    return res;
}

#endif
