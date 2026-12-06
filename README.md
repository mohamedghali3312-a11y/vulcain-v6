# `VULCAIN v6.0`: Unified C99 + OpenMP Hybrid Engine for O(1)-Memory Exact Algebra & Certified Polynomial Factorization

[![VULCAIN v6.0 C99+OpenMP CI](https://github.com)](https://github.com)

**Author:** Mohamed Ghali — Independent Researcher (Lormont, France)  
**ORCID:** [`0009-0006-3364-5341`](https://orcid.org) | **HAL Reference:** [`hal-05860758`](https://hal.science)

## Overview

`VULCAIN v6.0` is a self-contained, LAPACK-free hybrid engine written in **C99 with OpenMP parallelization** and **hardware-directed IEEE-754 interval arithmetic** (`<fenv.h>`). It unifies the three computational stages introduced in `VULCAIN v5.1` (`hal-05860758`) into a single native C99 shared library (`libvulcainv6.so`) with Python `ctypes` bindings:

1. **Stage 1 — O(1)-Memory Discrete Anvil (`vulcain_v6.c`):** Isolates deterministic Proth prime moduli \(q = 2^n K + 1\) (\(2^n > K\)) using the L1-cached primorial wheel V₄ = 2310 (φ(V₄) = 480 residues = 960 bytes) with mirror symmetry and secondary filter \(W_{5..12} = 131\,710\,070\,791\), executing division-free **64-bit Montgomery Number Theoretic Transforms (NTT)**.
2. **Stage 2 — 106-bit Error-Free Transformations (EFT):** Implements Knuth–Dekker `TwoSum` and Veltkamp-split `TwoProd` for compensated quadratic polynomial remainder evaluation.
3. **Stage 3 — OpenMP Parallel Aberth–Ehrlich & Certified Inclusion Disks:** Computes all n complex root updates in parallel across CPU cores (`#pragma omp parallel for`) with Bini geometric scaling, then certifies pairwise-disjoint Smith–Aberth inclusion disks \(D(z_j, r_j)\) via `FE_DOWNWARD` / `FE_UPWARD` directed rounding and `nextafter` ulp guards.

## Benchmark Results: `VULCAIN v5.1` (Python) vs. `VULCAIN v6.0` (C99 + OpenMP)

![VULCAIN v6.0 Benchmarks & Certified Inclusion Disks](vulcain_v6_benchmarks.png)

Measured on Ubuntu Linux (`gcc -O3 -std=c99 -fopenmp -frounding-math`, Python 3.11):

### Stage 1: L1 Wheel Prime Isolation & Division-Free Montgomery NTT
* **Proth Prime Isolation (2¹⁶ K + 1):** `[1073872897, 1074266113]` certified in **0.123 ms** (O(1) stack memory).

| NTT Size N | `VULCAIN v5.1` Python (ms) | `VULCAIN v6.0` C99 Montgomery (ms) | Speedup |
| :---: | :---: | :---: | :---: |
| 64 | 0.4243 | 0.0304 | **14.0×** |
| 256 | 1.4212 | 0.0452 | **31.5×** |
| 512 | 3.1597 | 0.0796 | **39.7×** |
| 1024 | 7.1806 | 0.1534 | **46.8×** |

### Stage 3: OpenMP Parallel Root-Finding & IEEE-754 Certified Inclusion Disks

| Polynomial Degree n | Execution Time (ms) | All Disks Disjoint | Max Certified Radius \(r_j\) |
| :---: | :---: | :---: | :---: |
| 32 | 1.52 | `True` | `6.443e-15` |
| 64 | 4.64 | `True` | `6.509e-15` |
| 128 | 39.56 | `True` | `3.819e-03` |

## Compilation & Quick Start

```bash
# Compile native C99 + OpenMP binary and shared library
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC vulcain_v6.c -o vulcain_v6 -lm
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC -shared vulcain_v6.c -o libvulcainv6.so -lm

# Run Python ctypes bridge, benchmarks & plot generation
python benchmark_v6.py
python plot_benchmarks.py
```

### Python Usage

```python
from vulcain_v6 import isolate_proth_moduli_c99, ntt_mul_c99, solve_and_certify_v6

# 1. Isolate certified Proth NTT primes in O(1) L1 memory
moduli = isolate_proth_moduli_c99(two_adicity=16, num_moduli=2)
q0, omega0 = moduli[0]

# 2. Solve and certify complex inclusion disks D(z_j, r_j)
res = solve_and_certify_v6([1.0, 0.0, -3.0, 2.0])
print("Disjoint disks:", res["all_disks_disjoint"], "| Max radius:", res["max_disk_radius"])
```

## AI Transparency Statement

In accordance with open-science reproducibility standards, the author discloses the use of a generative assistant (Google Gemini) for C99 code structuring, OpenMP pragmas, CI/CD workflow configuration, and documentation formatting; all mathematical formulations, architectural designs, and numerical validations were conceived and verified by the author.
