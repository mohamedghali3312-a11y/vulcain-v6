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

    lib.solve_aberth_c99.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, ctypes.c_int, ctypes.c_double]
    lib.solve_aberth_c99.restype = ctypes.c_int

    lib.certify_root_disks.argtypes = [f64_ptr, ctypes.c_int, f64_ptr, f64_ptr, f64_ptr]
    lib.certify_root_disks.restype = ctypes.c_int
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
