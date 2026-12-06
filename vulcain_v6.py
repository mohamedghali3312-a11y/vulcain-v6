import ctypes
import os
import subprocess
import numpy as np


def _load_vulcain_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(here, "libvulcainv6.so")
    c_path = os.path.join(here, "vulcain_v6.c")
    if not os.path.exists(so_path):
        subprocess.run(
            ["gcc", "-O3", "-std=c99", "-fopenmp", "-frounding-math", "-fPIC", "-shared", c_path, "-o", so_path, "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(so_path)
    u64_ptr = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS")
    f64_ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")

    lib.isolate_ntt_moduli_c99.argtypes = [ctypes.c_uint32, ctypes.c_uint32, u64_ptr, u64_ptr]
    lib.isolate_ntt_moduli_c99.restype = ctypes.c_int

    lib.ntt_cyclic_mul_c99.argtypes = [u64_ptr, u64_ptr, u64_ptr, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
    lib.ntt_cyclic_mul_c99.restype = None

    lib.poly_gcd_mod_c99.argtypes = [u64_ptr, ctypes.c_int, u64_ptr, ctypes.c_int, ctypes.c_uint64, u64_ptr]
    lib.poly_gcd_mod_c99.restype = ctypes.c_int

    lib.solve_aberth_c99.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, ctypes.c_int, ctypes.c_double]
    lib.solve_aberth_c99.restype = ctypes.c_int

    lib.certify_root_disks.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, f64_ptr]
    lib.certify_root_disks.restype = ctypes.c_int
    lib.certify_cluster_rouche_c99.argtypes = [f64_ptr, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
    lib.certify_cluster_rouche_c99.restype = ctypes.c_double

    return lib


_LIB = _load_vulcain_lib()


def isolate_proth_moduli_c99(two_adicity=16, num_moduli=2):
    q_arr = np.zeros(num_moduli, dtype=np.uint64)
    w_arr = np.zeros(num_moduli, dtype=np.uint64)
    found = _LIB.isolate_ntt_moduli_c99(int(two_adicity), int(num_moduli), q_arr, w_arr)
    return [(int(q_arr[i]), int(w_arr[i])) for i in range(found)]


def ntt_mul_c99(a, b, q, omega):
    n = len(a)
    a_u = np.ascontiguousarray(a, dtype=np.uint64)
    b_u = np.ascontiguousarray(b, dtype=np.uint64)
    out = np.zeros(n, dtype=np.uint64)
    _LIB.ntt_cyclic_mul_c99(a_u, b_u, out, int(n), int(q), int(omega))
    return out


def exact_square_free_part_c99(int_coeffs):
    """Pont Étage 1 -> Étage 3 : extrait exactement la partie sans facteur carré via C99 GCD + CRT."""
    # Note : int_coeffs est en ordre décroissant [a_n, ..., a_0]; C99 attend l'ordre croissant [a_0, ..., a_n]
    p_asc = [int(c) for c in reversed(int_coeffs)]
    deg_p = len(p_asc) - 1
    dp_asc = [i * p_asc[i] for i in range(1, deg_p + 1)]
    deg_dp = len(dp_asc) - 1

    moduli = isolate_proth_moduli_c99(two_adicity=16, num_moduli=2)
    q0, q1 = moduli[0][0], moduli[1][0]

    def _gcd_mod(q):
        a_u = np.array([c % q for c in p_asc], dtype=np.uint64)
        b_u = np.array([c % q for c in dp_asc], dtype=np.uint64)
        g_u = np.zeros(deg_p + 1, dtype=np.uint64)
        dg = int(_LIB.poly_gcd_mod_c99(a_u, deg_p, b_u, deg_dp, int(q), g_u))
        return [int(g_u[i]) for i in range(dg + 1)]

    g0, g1 = _gcd_mod(q0), _gcd_mod(q1)
    dg = min(len(g0), len(g1)) - 1
    if dg <= 0:
        return np.asarray(int_coeffs, dtype=np.float64)

    # Reconstruction CRT symétrique modulo q0 * q1
    M = q0 * q1
    inv_q0_q1 = pow(q0 % q1, q1 - 2, q1)
    g_crt_asc = []
    for i in range(dg + 1):
        u = ((g1[i] - g0[i]) * inv_q0_q1) % q1
        val = g0[i] + u * q0
        if val > M // 2:
            val -= M
        g_crt_asc.append(val)

    g_desc = np.array(list(reversed(g_crt_asc)), dtype=np.float64)
    sf_desc, _ = np.polydiv(np.asarray(int_coeffs, dtype=np.float64), g_desc)
    return np.round(sf_desc / sf_desc[0])


def solve_and_certify_v6(P_coeffs, max_iter=800, tol=1e-14):
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    P_norm = np.ascontiguousarray(P_orig / P_orig[0], dtype=np.float64)
    deg = len(P_norm) - 1
    z_re = np.zeros(deg, dtype=np.float64)
    z_im = np.zeros(deg, dtype=np.float64)
    radii = np.zeros(deg, dtype=np.float64)
    iters = int(_LIB.solve_aberth_c99(P_norm, deg, z_re, z_im, int(max_iter), float(tol)))
    disjoint = bool(_LIB.certify_root_disks(P_norm, deg, z_re, z_im, radii))
    return {
        "roots": z_re + 1j * z_im,
        "max_disk_radius": float(np.max(radii)),
        "all_disks_disjoint": disjoint,
        "iterations": iters,
    }


def solve_hybrid_certified(int_coeffs):
    """Résout et certifie un polynôme entier même avec hautes multiplicités via le pont Étage 1 -> Étage 3."""
    sf = exact_square_free_part_c99(int_coeffs)
    res = solve_and_certify_v6(sf)
    res["square_free_degree"] = len(sf) - 1
    return res
    def certify_cluster_rouche(P_coeffs, center, radius, num_arcs=128):
    """Certifie par le théorème de Rouché (IEEE-754) que le disque D(center, radius) contient un cluster isolé."""
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    P_norm = np.ascontiguousarray(P_orig / P_orig[0], dtype=np.float64)
    c = complex(center)
    margin = float(_LIB.certify_cluster_rouche_c99(P_norm, len(P_norm) - 1, c.real, c.imag, float(radius), int(num_arcs)))
    roots = solve_and_certify_v6(P_norm)["roots"]
    count = int(np.sum(np.abs(roots - c) < radius))
    return {"certified_cluster": margin > 0.0, "multiplicity": count, "boundary_margin_lo": margin}

