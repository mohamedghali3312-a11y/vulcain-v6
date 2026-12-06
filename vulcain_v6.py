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

    lib.eval_sylvester_at_x_mod_q.argtypes = [
        u64_ptr, ctypes.c_int, ctypes.c_int, u64_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64
    ]
    lib.eval_sylvester_at_x_mod_q.restype = ctypes.c_uint64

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


def _crt_reconstruct_2mod(r0_list, r1_list, q0, q1):
    M = q0 * q1
    inv_q0_q1 = pow(q0 % q1, q1 - 2, q1)
    out = []
    for a0, a1 in zip(r0_list, r1_list):
        u = ((a1 - a0) * inv_q0_q1) % q1
        val = a0 + u * q0
        if val > M // 2:
            val -= M
        out.append(val)
    return out


def exact_square_free_part_c99(int_coeffs):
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
    g_crt_asc = _crt_reconstruct_2mod(g0[: dg + 1], g1[: dg + 1], q0, q1)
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
    return {"roots": z_re + 1j * z_im, "max_disk_radius": float(np.max(radii)), "all_disks_disjoint": disjoint, "iterations": iters}


def solve_hybrid_certified(int_coeffs):
    sf = exact_square_free_part_c99(int_coeffs)
    res = solve_and_certify_v6(sf)
    res["square_free_degree"] = len(sf) - 1
    return res


def certify_cluster_rouche(P_coeffs, center, radius, num_arcs=128):
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    P_norm = np.ascontiguousarray(P_orig / P_orig[0], dtype=np.float64)
    c = complex(center)
    margin = float(_LIB.certify_cluster_rouche_c99(P_norm, len(P_norm) - 1, c.real, c.imag, float(radius), int(num_arcs)))
    roots = solve_and_certify_v6(P_norm)["roots"]
    count = int(np.sum(np.abs(roots - c) < radius))
    return {"certified_cluster": margin > 0.0, "multiplicity": count, "boundary_margin_lo": margin}


def solve_2d_system_certified(P_xy, Q_xy):
    # P_xy[i][j] = coeff de y^i * x^j (ordre croissant en y et x)
    P_arr = np.asarray(P_xy, dtype=np.int64)
    Q_arr = np.asarray(Q_xy, dtype=np.int64)
    dyP, dxP = P_arr.shape[0] - 1, P_arr.shape[1] - 1
    dyQ, dxQ = Q_arr.shape[0] - 1, Q_arr.shape[1] - 1
    max_deg = dyP * dxQ + dyQ * dxP
    moduli = isolate_proth_moduli_c99(two_adicity=16, num_moduli=2)
    q0, q1 = moduli[0][0], moduli[1][0]

    def _interp_resultant(q):
        p_flat = np.ascontiguousarray(P_arr.ravel() % q, dtype=np.uint64)
        q_flat = np.ascontiguousarray(Q_arr.ravel() % q, dtype=np.uint64)
        xs = list(range(1, max_deg + 2))
        ys = [int(_LIB.eval_sylvester_at_x_mod_q(p_flat, dyP, dxP, q_flat, dyQ, dxQ, x, q)) for x in xs]
        coeffs_asc = [0] * (max_deg + 1)
        for i in range(max_deg + 1):
            basis = [1]
            denom = 1
            for j in range(max_deg + 1):
                if i == j:
                    continue
                denom = (denom * (xs[i] - xs[j])) % q
                nxt = [0] * (len(basis) + 1)
                for k, c in enumerate(basis):
                    nxt[k] = (nxt[k] - c * xs[j]) % q
                    nxt[k + 1] = (nxt[k + 1] + c) % q
                basis = nxt
            scale = (ys[i] * pow(denom, q - 2, q)) % q
            for k, c in enumerate(basis):
                coeffs_asc[k] = (coeffs_asc[k] + c * scale) % q
        return coeffs_asc

    r_crt_asc = _crt_reconstruct_2mod(_interp_resultant(q0), _interp_resultant(q1), q0, q1)
    while len(r_crt_asc) > 1 and r_crt_asc[-1] == 0:
        r_crt_asc.pop()
    res_desc = list(reversed(r_crt_asc))
    cert = solve_hybrid_certified(res_desc)
    cert["resultant_coeffs"] = res_desc
    return cert
    def certify_unit_disk_stability(P_coeffs):
    """Axe 3 : Certifie la stabilité asymptotique (toutes les racines dans |z| < 1) via disques DD106 + Rouché."""
    res = solve_and_certify_v6(P_coeffs)
    roots = res["roots"]
    # Vérifie que la frontière |z| = 1 est libre de zéros par Rouché (M=256 arcs)
    boundary_margin = certify_cluster_rouche(P_coeffs, center=0.0, radius=1.0, num_arcs=256)["boundary_margin_lo"]
    max_modulus_upper = float(np.max(np.abs(roots)) + res["max_disk_radius"])
    is_schur_stable = bool(res["all_disks_disjoint"] and boundary_margin > 0.0 and max_modulus_upper < 1.0)
    return {
        "schur_stable": is_schur_stable,
        "max_modulus_upper": max_modulus_upper,
        "unit_circle_margin_lo": boundary_margin,
        "max_disk_radius": res["max_disk_radius"],
    }

