import math
import time
import numpy as np
from vulcain_v6 import isolate_proth_moduli_c99, ntt_mul_c99, solve_and_certify_v6


def _py_ntt_cyclic_mul(a, b, q, omega):
    n = len(a)

    def _ntt(vec, root):
        res = list(vec)
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                res[i], res[j] = res[j], res[i]
        length = 2
        while length <= n:
            w_len = pow(root, n // length, q)
            for i in range(0, n, length):
                w = 1
                for k in range(length // 2):
                    u, v = res[i + k], (res[i + k + length // 2] * w) % q
                    res[i + k] = (u + v) % q
                    res[i + k + length // 2] = (u - v) % q
                    w = (w * w_len) % q
            length <<= 1
        return res

    fa, fb = _ntt(a, omega), _ntt(b, omega)
    fc = [(fa[i] * fb[i]) % q for i in range(n)]
    inv_n = pow(n, q - 2, q)
    inv_omega = pow(omega, q - 2, q)
    return [(x * inv_n) % q for x in _ntt(fc, inv_omega)]


def run_vulcain_benchmarks():
    print("=== 1. STAGE 1 (O(1) L1 WHEEL + MONTGOMERY NTT) : v5.1 Python vs v6.0 C99 ===")
    t0 = time.perf_counter()
    moduli = isolate_proth_moduli_c99(two_adicity=16, num_moduli=2)
    t_iso = (time.perf_counter() - t0) * 1000.0
    q0, w0 = moduli[0]
    print(f"Certified Proth Primes (2^16*K+1): {[m[0] for m in moduli]} isolated in {t_iso:.3f} ms\n")

    print(f"{'NTT Size N':<12} | {'v5.1 Python (ms)':<18} | {'v6.0 C99 Mont (ms)':<20} | {'Speedup':<10}")
    print("-" * 68)
    for size in (64, 256, 512, 1024):
        omega_n = pow(w0, (1 << 16) // size, q0)
        a = [i % q0 for i in range(size)]
        b = [(2 * i + 1) % q0 for i in range(size)]
        repeats = 40

        ntt_mul_c99(a, b, q0, omega_n)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _py_ntt_cyclic_mul(a, b, q0, omega_n)
        t_py = (time.perf_counter() - t0) * 1000.0 / repeats

        t0 = time.perf_counter()
        for _ in range(repeats):
            ntt_mul_c99(a, b, q0, omega_n)
        t_c = (time.perf_counter() - t0) * 1000.0 / repeats

        print(f"{size:<12} | {t_py:<18.4f} | {t_c:<20.4f} | {t_py / max(t_c, 1e-9):>7.1f}x")

    print("\n=== 2. STAGE 3 (OPENMP ABERTH-EHRLICH + IEEE-754 INCLUSION DISKS) ===")
    for deg in (32, 64, 128):
        angles = np.linspace(0.06, np.pi - 0.06, deg // 2)
        z_true = np.concatenate([np.exp(1j * angles), np.exp(-1j * angles)])
        coeffs = np.poly(z_true).real
        t0 = time.perf_counter()
        res = solve_and_certify_v6(coeffs, max_iter=600, tol=1e-14)
        dt = (time.perf_counter() - t0) * 1000.0
        assert res["all_disks_disjoint"], f"Certification failed for degree {deg}"
        print(f"Degree n={deg:<4} | Time: {dt:>6.2f} ms | Disjoint Disks: {res['all_disks_disjoint']} | Max Radius: {res['max_disk_radius']:.3e}")


if __name__ == "__main__":
    run_vulcain_benchmarks()
    from vulcain_v6 import solve_hybrid_certified
    # Polynôme entier de degré 10 avec multiplicité 6 : (x - 1)^6 * (x^2 + 1)^2
    p_mult = np.polymul(np.poly([1.0] * 6), np.poly([1j, -1j, 1j, -1j])).real.round().astype(int)
    res_hyb = solve_hybrid_certified(p_mult)
    assert res_hyb["all_disks_disjoint"] and res_hyb["square_free_degree"] == 3
    print(f"\n=== 3. CLOSED SYMBOLIC-NUMERIC BRIDGE (STAGE 1 C99 GCD+CRT -> STAGE 3) ===")
    print(f"Input Degree: 10 (Mult. 6) -> Square-Free Deg: {res_hyb['square_free_degree']} | Disjoint: {res_hyb['all_disks_disjoint']} | Max Radius: {res_hyb['max_disk_radius']:.3e}")
