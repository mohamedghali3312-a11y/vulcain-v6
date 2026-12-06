# `VULCAIN v6.4`: Closed Symbolic-Numeric C99 + OpenMP Engine for O(1)-Memory Exact Algebra and 106-Bit Certified Polynomial Factorization

[![VULCAIN v6.4 C99+OpenMP & LaTeX CI](https://github.com)](https://github.com)
[![DOI](https://zenodo.org)](https://doi.org)

**Author:** Mohamed Ghali — Independent Researcher (Lormont, France)  
**ORCID:** [`0009-0006-3364-5341`](https://orcid.org) | **HAL Preprint:** [`hal-05860758`](https://hal.science) | **Zenodo Archive:** [`10.5281/zenodo.24902714`](https://doi.org)

## Architecture Overview

`VULCAIN v6.4` is a self-contained, dependency-free (no LAPACK, GMP, MPFR, or FLINT) hybrid computational engine implemented in **standard C99 with OpenMP parallelization** and **hardware-directed IEEE-754 interval arithmetic** (`<fenv.h>`). It closes the loop between exact discrete modular algebra (`vulcain_stage1.h`) and certified floating-point root isolation (`vulcain_v6.c`):

1. **Stage 1 — O(1)-Memory Discrete Anvil (`vulcain_stage1.h`):** Isolates deterministic Proth primes $q = 2^n K + 1$ ($2^n > K$) in **$0.068\text{ ms}$** using the L1-cache-resident primorial wheel $V_4 = 2310$ ($\varphi(V_4) = 480$ coprime residues in $960\text{ bytes}$ via mirror symmetry) and secondary guard $\gcd(q, W_{5..12}) = 1$. Executes division-free **64-bit Montgomery NTT**, exact Euclidean modular $\gcd(P, P') \bmod q$, and **128-bit Garner CRT** square-free deflation.
2. **Stage 2 — 106-Bit Error-Free Transformations & Double-Double Polish:** Implements Knuth–Dekker `TwoSum` / `TwoProd` and a 4-pass **106-bit Double-Double complex Newton–Aberth polish** (`polish_aberth_dd106`).
3. **Stage 3 — OpenMP Parallel Solver & Three-Regime IEEE-754 Certification:**
   * **Simple / Deflated Roots:** Pairwise-disjoint Smith–Aberth inclusion disks $D(z_j, r_j)$ evaluated in 106-bit Double-Double intervals with `FE_DOWNWARD` / `FE_UPWARD` directed rounding and `nextafter` ulp guards.
   * **Perturbed Quasi-Multiple Clusters:** Boundary arc-variation certification via **Rouché's Theorem** (`certify_cluster_rouche_c99`) in IEEE-754 complex interval arithmetic.
   * **2D Polynomial Systems, Schur Stability & Analytic Number Theory:** Sylvester resultant projection for bivariate systems, unit-disk Schur stability bounds, and experimental hyperbolicity certification of Jensen polynomials for the Riemann $\xi$-function (`riemann_lab.py`).

## Benchmark Results: `VULCAIN v5.1` (Python) vs. `VULCAIN v6.4` (C99 + OpenMP)

![VULCAIN v6.4 Benchmarks & Certified Inclusion Disks](vulcain_v6_benchmarks.png)

Measured on Ubuntu Linux (`gcc -O3 -std=c99 -fopenmp -frounding-math`, Python 3.11):

### 1. Stage 1: L1 Wheel Prime Isolation & Division-Free Montgomery NTT
* **Proth Prime Isolation ($2^{16}K + 1$):** `[1073872897, 1074266113]` certified in **0.068 ms** ($O(1)$ stack memory).

| NTT Size $N$ | `VULCAIN v5.1` Python (ms) | `VULCAIN v6.4` C99 Montgomery (ms) | Speedup |
| :---: | :---: | :---: | :---: |
| 64 | 0.2949 | 0.0214 | **13.8×** |
| 256 | 1.2572 | 0.0389 | **32.4×** |
| 512 | 2.4855 | 0.0665 | **37.4×** |
| 1024 | 5.7552 | 0.1284 | **44.8×** |

### 2. Stage 3: OpenMP + 106-Bit Double-Double Interval Certification

| Polynomial Degree $n$ | Execution Time (ms) | All Disks Disjoint | Max Certified Radius $r_j$ |
| :---: | :---: | :---: | :---: |
| 32 | 0.56 | `True` | `2.033e-15` |
| 64 | 0.79 | `True` | `3.645e-15` |
| 128 | 2.99 | `True` | `6.438e-15` |
| 256 | 12.14 | `True` | `1.895e-14` |

### 3. Closed Symbolic-Numeric Bridge, Rouché Clusters, 2D Systems & Riemann Lab
* **High-Multiplicity Deflation (`Stage 1 C99 GCD + CRT -> Stage 3`):** $(x - 1)^6 (x^2 + 1)^2$ ($\deg = 10$, multiplicity $6$) $\longrightarrow$ exact square-free degree **3**, certified disjoint with $r_{\max} = \mathbf{1.183 \times 10^{-30}}$.
* **Rouché Cluster Certificate:** $(x - 1)^4 + 10^{-10}$ $\longrightarrow$ multiplicity **4** certified inside $D(1, 0.05)$ with boundary margin $\mathbf{5.636 \times 10^{-6}}$.
* **2D Polynomial System & Schur Stability:** Circle-parabola resultant $x^4 + x^2 - 1$ certified disjoint ($r_{\max} = \mathbf{7.929 \times 10^{-17}}$); degree-16 discrete-time Schur stability certified with $\max_j(|z_j| + r_j) = \mathbf{0.840896 < 1}$.
* **Jensen Polynomials of $\xi(s)$ & Robin's Inequality (`riemann_lab.py`):** All roots of $J_{d,0}(x)$ certified simple and purely real for $d \in \{4, 8, 12, 14\}$ in **1.25–1.61 ms**; Robin's inequality $\sigma(n)/(n\ln\ln n) < e^\gamma$ verified up to $6\,983\,776\,800$ (margin **+0.04689600**).

## Compilation & Quick Start

```bash
# Compile native C99 + OpenMP engine & shared library
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC vulcain_v6.c -o vulcain_v6 -lm
gcc -O3 -std=c99 -Wall -Wextra -fopenmp -frounding-math -fPIC -shared vulcain_v6.c -o libvulcainv6.so -lm

# Run native self-test, Python benchmarks, plots & Riemann lab
./vulcain_v6
python benchmark_v6.py
python plot_benchmarks.py
python riemann_lab.py
```

## Citation

```bibtex
@software{ghali_vulcain_2026,
  author       = {Ghali, Mohamed},
  title        = {{VULCAIN v6.4: Closed Symbolic-Numeric C99 + OpenMP Engine for O(1)-Memory Exact Algebra and 106-Bit Certified Polynomial Factorization}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24902714},
  url          = {https://doi.org}
}
```

## AI Transparency Statement

In accordance with open-science reproducibility standards, the author discloses the use of a generative AI assistant (Google Gemini) for C99 code structuring, OpenMP pragmas, CI/CD workflow configuration, and LaTeX/Markdown formatting; all mathematical formulations, architectural designs, and numerical validations were conceived and verified by the author.
