# `VULCAIN v6.5`: Closed Symbolic-Numeric C99 + OpenMP Engine for O(1)-Memory Exact Algebra & Certified Polynomial Factorization

[![VULCAIN v6.0 C99+OpenMP CI](https://github.com)](https://github.com)

**Author:** Mohamed Ghali — Independent Researcher (Lormont, France)  
**ORCID:** [`0009-0006-3364-5341`](https://orcid.org) | **HAL Reference:** [`hal-05860758`](https://hal.science)

## Overview

`VULCAIN v6.5` is a self-contained, LAPACK-free hybrid engine written in **C99 with OpenMP parallelization**, **106-bit Double-Double Error-Free Transformations (EFT)**, and **hardware-directed IEEE-754 interval arithmetic** (`<fenv.h>`). It closes the loop between exact discrete modular algebra (`vulcain_stage1.h`) and certified numerical analysis (`vulcain_v6.c`):

1. **Stage 1 — O(1)-Memory Discrete Anvil (`vulcain_stage1.h`):** Isolates deterministic Proth prime moduli $q = 2^n K + 1$ ($2^n > K$) using the L1-cached primorial wheel $V_4 = 2310$ ($\varphi(V_4) = 480$ residues $= 960\text{ bytes}$) with mirror symmetry and secondary filter $W_{5..12} = 131\,710\,070\,791$. Executes division-free **64-bit Montgomery NTT**, exact Euclidean polynomial $\gcd(P, P') \bmod q$, **modular Sylvester determinants**, and **128-bit Garner CRT** reconstruction.
2. **Stage 2 — 106-bit Error-Free Transformations & Double-Double Polish:** Implements Knuth–Dekker `TwoSum` / `TwoProd` and a 4-pass **106-bit Double-Double complex Newton–Aberth polish** (`polish_aberth_dd106`).
3. **Stage 3 — OpenMP Solver & Multi-Regime IEEE-754 Certification:**
   * **Double-Double Inclusion Disks ($n \le 256$):** Pairwise-disjoint Smith–Aberth disks $D(z_j, r_j)$ certified via 106-bit Horner evaluation and `<fenv.h>` directed rounding.
   * **High-Multiplicity Deflation:** Closed symbolic-numeric bridge (`Stage 1 C99 GCD + CRT -> Stage 3`) reducing $P(x)$ to its exact square-free part before numerical certification.
   * **Perturbed Quasi-Multiple Clusters:** Boundary arc-variation certification via **Rouché's Theorem** (`certify_cluster_rouche_c99`).
   * **2D Polynomial Systems & Schur Stability:** Bivariate resultant elimination (`solve_2d_system_certified`) and asymptotic unit-disk stability certification (`certify_unit_disk_stability`).

## Verified Benchmark Results (`VULCAIN v5.1` Python vs. `VULCAIN v6.5` C99 + OpenMP)

![VULCAIN v6.5 Benchmarks & Certified Inclusion Disks](vulcain_v6_benchmarks.png)

### 1. Stage 1: L1 Wheel Prime Isolation & Division-Free Montgomery NTT
* **Proth Prime Isolation ($2^{16} K + 1$):** `[1073872897, 1074266113]` certified in **0.098 ms** ($O(1)$ stack memory).

| NTT Size $N$ | `VULCAIN v5.1` Python (ms) | `VULCAIN v6.5` C99 Montgomery (ms) | Speedup |
| :---: | :---: | :---: | :---: |
| 64 | 0.4265 | 0.0267 | **16.0×** |
| 256 | 1.4288 | 0.0478 | **29.9×** |
| 512 | 2.8237 | 0.0800 | **35.3×** |
| 1024 | 6.3942 | 0.1575 | **40.6×** |

### 2. Stage 3: OpenMP + 106-bit Double-Double Intervals ($n = 32 \dots 256$)

| Polynomial Degree $n$ | Execution Time (ms) | All Disks Disjoint | Max Certified Radius $r_j$ |
| :---: | :---: | :---: | :---: |
| 32 | 0.68 | `True` | `2.033e-15` |
| 64 | 0.80 | `True` | `3.645e-15` |
| 128 | 2.97 | `True` | `6.438e-15` |
| 256 | 11.96 | `True` | `1.895e-14` |

### 3. Closed Symbolic-Numeric Bridge, Rouché, 2D Resultant & Schur Stability

| Benchmark Regime | Test Case | Certified Outcome |
| :--- | :--- | :--- |
| **Multiplicity-6 Deflation** | $(x-1)^6 (x^2+1)^2$ ($\deg 10$) | Exact SF $\deg 3$, Disjoint `True`, $r_{\max} = 1.183 \times 10^{-30}$ |
| **Rouché Cluster Certificate** | $(x-1)^4 + 10^{-10}$ in $D(1, 0.05)$ | Multiplicity **4**, Boundary Margin Lo $= 5.636 \times 10^{-6}$ |
| **2D System Resultant** | $x^2+y^2-1=0,\; y-x^2=0$ | Exact $\mathrm{Res}_y = x^4+x^2-1$, Disjoint `True`, $r_{\max} = 7.929 \times 10^{-17}$ |
| **Unit-Disk Schur Stability** | $z^{16} - 0.25 z^8 + 0.0625$ | `Stable: True`, $\max(|z|+r) = 0.840896 < 1$, Margin $= 0.6406$ |

## Compilation & Quick Start

```bash
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC vulcain_v6.c -o vulcain_v6 -lm
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC -shared vulcain_v6.c -o libvulcainv6.so -lm
python benchmark_v6.py
```

## AI Transparency Statement

In accordance with open-science reproducibility standards, the author discloses the use of a generative assistant (Google Gemini) for C99 code structuring, OpenMP pragmas, CI/CD workflow configuration, and documentation formatting; all mathematical formulations, architectural designs, and numerical validations were conceived and verified by the author.
