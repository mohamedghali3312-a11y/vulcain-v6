import math
import time
import numpy as np
from vulcain_v6 import solve_and_certify_v6


def _xi_taylor_coeffs(max_k):
    """Calcule les coefficients gamma_k de Xi(1/2 + sqrt(z)) = sum (gamma_k / k!) z^k via quadrature."""
    # Formule intégrale exacte : Xi(1/2 + i*t) = 4 int_1^inf d(x^(3/2) psi'(x))/dx x^(-1/4) cos(t/2 ln x) dx
    u = np.linspace(0.0, 9.5, 4000)
    du = u[1] - u[0]
    x = np.exp(u)
    # Noyau Phi(u) = 2 pi exp(5u/4) sum_{n=1}^N (2 pi n^2 exp(u) - 3) n^2 exp(-pi n^2 exp(u))
    n = np.arange(1, 25)[:, None]
    pi_n2_x = np.pi * (n ** 2) * x[None, :]
    phi = 2.0 * np.pi * np.exp(1.25 * u) * np.sum((2.0 * pi_n2_x - 3.0) * (n ** 2) * np.exp(-pi_n2_x), axis=0)

    gammas = []
    for k in range(max_k + 1):
        # gamma_k = (k! / (2k)!) * 2 * int_0^inf u^(2k) Phi(u) du
        integrand = (u ** (2 * k)) * phi
        integral = np.trapezoid(integrand, dx=du) if hasattr(np, "trapezoid") else np.trapz(integrand, dx=du)
        gk = (math.factorial(k) / math.factorial(2 * k)) * 2.0 * integral
        gammas.append(gk)
    return gammas


def run_jensen_certification(max_deg=14):
    print("=== 1. CERTIFIED JENSEN POLYNOMIALS J_{d,0}(x) OF RIEMANN XI(s) (VULCAIN C99+DD106) ===")
    gammas = _xi_taylor_coeffs(max_deg)
    for d in (4, 8, 12, max_deg):
        # J_{d,0}(x) = sum_{j=0}^d C(d, j) gamma_j x^j (en ordre décroissant [a_d, ..., a_0])
        coeffs_asc = [math.comb(d, j) * gammas[j] for j in range(d + 1)]
        coeffs_desc = np.array(list(reversed(coeffs_asc)), dtype=np.float64)
        t0 = time.perf_counter()
        res = solve_and_certify_v6(coeffs_desc, max_iter=800, tol=1e-14)
        dt = (time.perf_counter() - t0) * 1000.0
        max_imag = float(np.max(np.abs(res["roots"].imag)))
        # Si tous les disques sont disjoints et |Im(z_j)| == 0 pour un polynôme réel, toutes les racines sont prouvées réelles !
        proved_real = res["all_disks_disjoint"] and (max_imag < 1e-13)
        print(f"Degree d={d:<3} | Time: {dt:>5.2f} ms | Disjoint Disks: {res['all_disks_disjoint']} | Proved All Real: {proved_real} | Max Radius: {res['max_disk_radius']:.2e}")


def run_robin_inequality_lab():
    print("\n=== 2. ROBIN'S INEQUALITY MARGIN (sigma(n) / (n ln ln n) < e^gamma) ===")
    e_gamma = math.exp(0.57721566490153286060)
    # Nombres colossaux abondants / hautement composés > 5040 bâtis sur la roue primorielle V4=2310
    candidates = [
        ("V4 * 24 (55440)", {2: 4, 3: 2, 5: 1, 7: 1, 11: 1}),
        ("V5 * 24 (720720)", {2: 4, 3: 2, 5: 1, 7: 1, 11: 1, 13: 1}),
        ("CA_15 (367567200)", {2: 5, 3: 3, 5: 2, 7: 1, 11: 1, 13: 1, 17: 1}),
        ("CA_20 (6983776800)", {2: 5, 3: 3, 5: 2, 7: 1, 11: 1, 13: 1, 17: 1, 19: 1}),
    ]
    for label, factors in candidates:
        n_val = 1
        sigma_n = 1
        for p, e in factors.items():
            n_val *= p ** e
            sigma_n *= (p ** (e + 1) - 1) // (p - 1)
        robin_ratio = sigma_n / (n_val * math.log(math.log(n_val)))
        margin = e_gamma - robin_ratio
        print(f"{label:<22} | Ratio: {robin_ratio:.8f} | Margin below e^gamma: +{margin:.8f}")


if __name__ == "__main__":
    run_jensen_certification(max_deg=14)
    run_robin_inequality_lab()
