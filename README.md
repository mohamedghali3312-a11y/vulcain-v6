# `VULCAIN v6.2`: Closed Symbolic-Numeric C99 + OpenMP Engine for O(1)-Memory Exact Algebra & Certified Polynomial Factorization

[![VULCAIN v6.0 C99+OpenMP CI](https://github.com)](https://github.com)

**Author:** Mohamed Ghali — Independent Researcher (Lormont, France)  
**ORCID:** [`0009-0006-3364-5341`](https://orcid.org) | **HAL Reference:** [`hal-05860758`](https://hal.science)

## Architecture Overview

`VULCAIN v6.2` is a self-contained, LAPACK-free hybrid engine written in **C99 with OpenMP parallelization** and **hardware-directed IEEE-754 interval arithmetic** (`<fenv.h>`). It closes the loop between exact discrete modular algebra (`vulcain_stage1.h`) and certified numerical analysis (`vulcain_v6.c`):

1. **Stage 1 — O(1)-Memory Discrete Anvil (`vulcain_stage1.h`):** Isolates deterministic Proth prime moduli \(q = 2^n K + 1\) (\(2^n > K\)) using the L1-cached primorial wheel V₄ = 2310 (φ(V₄) = 480 residues = 960 bytes) with mirror symmetry and secondary filter \(W_{5..12} = 131\,710\,070\,791\). Executes division-free **64-bit Montgomery NTT**, exact Euclidean polynomial \(\gcd(P, P') \bmod q\), and **128-bit Garner CRT** reconstruction.
2. **Stage 2 — 106-bit Error-Free Transformations & Double-Double Polish:** Implements Knuth–Dekker `TwoSum` / `TwoProd` and a 4-pass **106-bit Double-Double complex Newton–Aberth polish** (`polish_aberth_dd106`).
3. **Stage 3 — OpenMP Parallel Solver & Three-Regime IEEE-754 Certification:**
   * **Simple / Well-Separated Roots:** Disjoint Smith–Aberth inclusion disks \(D(z_j, r_j)\) certified via `FE_DOWNWARD` / `FE_UPWARD` directed rounding and `nextafter` ulp guards.
   * **Exact High-Multiplicity Clusters:** Closed symbolic-numeric bridge (`Stage 1 C99 GCD + CRT -> Stage 3`) reducing P(x) to its exact square-free part before numerical certification.
   * **Perturbed Quasi-Multiple Clusters:** Boundary arc-variation certification via **Rouché's Theorem** (`certify_cluster_rouche_c99`) in IEEE-754 complex interval arithmetic.

## Benchmark Results: `VULCAIN v5.1` (Python) vs. `VULCAIN v6.2` (C99 + OpenMP)

![VULCAIN v6.0 Benchmarks & Certified Inclusion Disks](vulcain_v6_benchmarks.png)

Measured on Ubuntu Linux (`gcc -O3 -std=c99 -fopenmp -frounding-math`, Python 3.11):

### 1. Stage 1: L1 Wheel Prime Isolation & Division-Free Montgomery NTT
* **Proth Prime Isolation (2¹⁶ K + 1):** `[1073872897, 1074266113]` certified in **0.075 ms** (O(1) stack memory).

| NTT Size N | `VULCAIN v5.1` Python (ms) | `VULCAIN v6.2` C99 Montgomery (ms) | Speedup |
| :---: | :---: | :---: | :---: |
| 64 | 0.2304 | 0.0166 | **13.9×** |
| 256 | 1.0990 | 0.0358 | **30.7×** |
| 512 | 2.0310 | 0.0790 | **25.7×** |
| 1024 | 4.4863 | 0.1145 | **39.2×** |

### 2. Stage 3: OpenMP + 106-bit Double-Double Polish & Certified Inclusion Disks

| Polynomial Degree n | Execution Time (ms) | All Disks Disjoint | Max Certified Radius \(r_j\) |
| :---: | :---: | :---: | :---: |
| 32 | 0.44 | `True` | `6.412e-15` |
| 64 | 0.88 | `True` | `6.757e-15` |
| 128 | 20.42 | `True` | `3.603e-03` |

### 3. Closed Symbolic-Numeric Bridge (`Stage 1 C99 GCD + CRT -> Stage 3`)
* **Input Polynomial:** (x - 1)⁶ (x² + 1)² (Degree 10, Multiplicity 6) \(\longrightarrow\) Exact Square-Free Degree **3**, `All Disks Disjoint = True`, Max Certified Radius **1.482 × 10⁻³²³** (IEEE-754 subnormal precision).

## Compilation & Quick Start

```bash
# Compile native C99 + OpenMP engine & shared library
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC vulcain_v6.c -o vulcain_v6 -lm
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC -shared vulcain_v6.c -o libvulcainv6.so -lm

# Run Python ctypes bridge, benchmarks & plot generation
python benchmark_v6.py
python plot_benchmarks.py
```

```python
import numpy as np
from vulcain_v6 import solve_hybrid_certified, certify_cluster_rouche

# 1. Exact square-free deflation (C99 GCD + CRT) + certified inclusion disks
p_mult = np.polymul(np.poly([1.0] * 6), np.poly([1j, -1j, 1j, -1j])).real.round().astype(int)
res = solve_hybrid_certified(p_mult)
print("Square-free deg:", res["square_free_degree"], "| Max radius:", res["max_disk_radius"])

# 2. Rouché's theorem cluster certification for perturbed multiplicity-4 cluster
p_cluster = np.array([1.0, -4.0, 6.0, -4.0, 1.0 + 1e-10])
cl = certify_cluster_rouche(p_cluster, center=1.0, radius=0.05)
print("Cluster multiplicity:", cl["multiplicity"], "| Boundary margin:", cl["boundary_margin_lo"])
```

## AI Transparency Statement

In accordance with open-science reproducibility standards, the author discloses the use of a generative assistant (Google Gemini) for C99 code structuring, OpenMP pragmas, CI/CD workflow configuration, and documentation formatting; all mathematical formulations, architectural designs, and numerical validations were conceived and verified by the author.
