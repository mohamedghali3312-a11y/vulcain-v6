import time
import numpy as np
from vulcain_v6 import (
    isolate_proth_moduli_c99,
    ntt_mul_c99,
    solve_and_certify_v6,
    solve_hybrid_certified,
    certify_cluster_rouche,
    solve_2d_system_certified,
)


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
    print("=== 1. STAGE 1 (O(1) L1 WHEEL + MONTGOMERY NTT) : v5.1 Python vs v6.4 C99 ===")
    t0 = time.perf_counter()
    moduli = isolate_proth_moduli_c99(two_adicity=16, num_moduli=2)
    t_iso = (time.perf_counter() - t0) * 1000.0
    q0, w0 = moduli[0]
    print(f"Certified Proth Primes (2^16*K+1): {[m[0] for m in moduli]} isolated in {t_iso:.3f} ms\n")

    print(f"{'NTT Size N':<12} | {'v5.1 Python (ms)':<18} | {'v6.4 C99 Mont (ms)':<20} | {'Speedup':<10}")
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

    print("\n=== 2. STAGE 3 (OPENMP + DD106 INTERVALS) : DEGREES 32 TO 256 ===")
    for deg in (32, 64, 128, 256):
        coeffs = np.zeros(deg + 1, dtype=np.float64)
        coeffs[0] = 1.0
        coeffs[deg // 2] = 0.25
        coeffs[deg] = -1.0
        t0 = time.perf_counter()
        res = solve_and_certify_v6(coeffs, max_iter=800, tol=1e-14)
        dt = (time.perf_counter() - t0) * 1000.0
        assert res["all_disks_disjoint"], f"Certification failed for degree {deg}"
        print(f"Degree n={deg:<4} | Time: {dt:>6.2f} ms | Disjoint Disks: {res['all_disks_disjoint']} | Max Radius: {res['max_disk_radius']:.3e}")

    print("\n=== 3. CLOSED SYMBOLIC-NUMERIC BRIDGE, ROUCHE & 2D SYSTEM RESULTANT ===")
    p_mult = np.polymul(np.poly([1.0] * 6), np.poly([1j, -1j, 1j, -1j])).real.round().astype(int)
    res_hyb = solve_hybrid_certified(p_mult)
    assert res_hyb["all_disks_disjoint"] and res_hyb["square_free_degree"] == 3
    print(f"Multiplicity 6 Deflation -> SF Deg: {res_hyb['square_free_degree']} | Disjoint: {res_hyb['all_disks_disjoint']} | Max Radius: {res_hyb['max_disk_radius']:.3e}")

    p_cluster = np.array([1.0, -4.0, 6.0, -4.0, 1.0 + 1e-10])
    res_cl = certify_cluster_rouche(p_cluster, center=1.0, radius=0.05, num_arcs=128)
    assert res_cl["certified_cluster"] and res_cl["multiplicity"] == 4
    print(f"Rouche Cluster (x-1)^4+1e-10 -> Multiplicity: {res_cl['multiplicity']} | Boundary Margin Lo: {res_cl['boundary_margin_lo']:.3e}")

    P_xy = [[-1, 0, 1], [0, 0, 0], [1, 0, 0]]
    Q_xy = [[0, 0, -1], [1, 0, 0]]
    res_2d = solve_2d_system_certified(P_xy, Q_xy)
    assert res_2d["all_disks_disjoint"] and res_2d["resultant_coeffs"] == [1, 0, 1, 0, -1]
    print(f"2D System Resultant (Circle/Parabola) -> Res(x): {res_2d['resultant_coeffs']} | Disjoint: {res_2d['all_disks_disjoint']} | Max Radius: {res_2d['max_disk_radius']:.3e}")


if __name__ == "__main__":
    run_vulcain_benchmarks()
    from vulcain_v6 import certify_unit_disk_stability
    p_stable = np.zeros(17, dtype=np.float64)
    p_stable[0] = 1.0; p_stable[8] = -0.25; p_stable[16] = 0.0625
    res_stab = certify_unit_disk_stability(p_stable)
    assert res_stab["schur_stable"]
    print(f"Unit-Disk Schur Stability (deg 16) -> Stable: {res_stab['schur_stable']} | Max |z|+r: {res_stab['max_modulus_upper']:.6f} | Circle Margin: {res_stab['unit_circle_margin_lo']:.3e}")
