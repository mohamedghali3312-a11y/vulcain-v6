import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vulcain_v6 import isolate_proth_moduli_c99, ntt_mul_c99, solve_and_certify_v6
from benchmark_v6 import _py_ntt_cyclic_mul


def generate_benchmark_figure(output_path="vulcain_v6_benchmarks.png"):
    moduli = isolate_proth_moduli_c99(two_adicity=16, num_moduli=1)
    q0, w0 = moduli[0]

    sizes = [64, 256, 512, 1024, 2048]
    t_py_list, t_c99_list = [], []

    for size in sizes:
        omega_n = pow(w0, (1 << 16) // size, q0)
        a = [i % q0 for i in range(size)]
        b = [(2 * i + 1) % q0 for i in range(size)]
        repeats = 30 if size <= 1024 else 15

        ntt_mul_c99(a, b, q0, omega_n)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _py_ntt_cyclic_mul(a, b, q0, omega_n)
        t_py_list.append((time.perf_counter() - t0) * 1000.0 / repeats)

        t0 = time.perf_counter()
        for _ in range(repeats):
            ntt_mul_c99(a, b, q0, omega_n)
        t_c99_list.append((time.perf_counter() - t0) * 1000.0 / repeats)

    speedups = [py / max(c, 1e-9) for py, c in zip(t_py_list, t_c99_list)]

    # Test de certification géométrique dans C (n = 32)
    angles = np.linspace(0.08, np.pi - 0.08, 16)
    radii_true = 0.85 + 0.25 * np.cos(3.0 * angles)
    z_true = np.concatenate([radii_true * np.exp(1j * angles), radii_true * np.exp(-1j * angles)])
    coeffs = np.poly(z_true).real
    res_c = solve_and_certify_v6(coeffs, max_iter=600, tol=1e-14)
    roots = res_c["roots"]
    max_rad = res_c["max_disk_radius"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)

    # Panel 1 : Temps d'exécution (log-log)
    axes[0].plot(sizes, t_py_list, "o--", color="#d9534f", lw=2, label="VULCAIN v5.1 (Python)")
    axes[0].plot(sizes, t_c99_list, "s-", color="#0275d8", lw=2.2, label="VULCAIN v6.0 (C99 Mont.)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks(sizes)
    axes[0].set_xticklabels([str(s) for s in sizes])
    axes[0].set_xlabel("Taille NTT (N)")
    axes[0].set_ylabel("Temps par NTT cyclique (ms)")
    axes[0].set_title("A. Performance NTT-Montgomery")
    axes[0].grid(True, which="both", ls=":", alpha=0.6)
    axes[0].legend()

    # Panel 2 : Facteur d'accélération
    bars = axes[1].bar([str(s) for s in sizes], speedups, color="#2e7d32", width=0.55)
    axes[1].set_xlabel("Taille NTT (N)")
    axes[1].set_ylabel("Accélération C99 vs Python (×)")
    axes[1].set_title("B. Gain de vitesse VULCAIN v6.0")
    axes[1].set_ylim(0, max(speedups) * 1.18)
    axes[1].grid(axis="y", ls=":", alpha=0.6)
    for bar, sp in zip(bars, speedups):
        axes[1].text(bar.get_x() + bar.get_width() / 2, sp + 1.0, f"{sp:.1f}x", ha="center", fontsize=9, fontweight="bold")

    # Panel 3 : Disques d'inclusion certifiés IEEE-754 dans C
    axes[2].scatter(roots.real, roots.imag, s=28, color="#1b4f72", zorder=3, label="Racines certifiées $z_j$")
    for z in roots:
        circle = plt.Circle((z.real, z.imag), 0.055, color="#2e86c1", fill=False, lw=1.1, alpha=0.8)
        axes[2].add_patch(circle)
    axes[2].axhline(0, color="gray", lw=0.7, ls="--")
    axes[2].axvline(0, color="gray", lw=0.7, ls="--")
    axes[2].set_aspect("equal")
    axes[2].set_xlim(-1.35, 1.35)
    axes[2].set_ylim(-1.35, 1.35)
    axes[2].set_xlabel("Re(z)")
    axes[2].set_ylabel("Im(z)")
    axes[2].set_title(f"C. Disques $D(z_j, r_j)$ ($r_{{max}}={max_rad:.1e}$)")
    axes[2].grid(True, ls=":", alpha=0.5)
    axes[2].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Figure générée avec succès : {output_path} | Max disk radius: {max_rad:.3e}")


if __name__ == "__main__":
    generate_benchmark_figure()
