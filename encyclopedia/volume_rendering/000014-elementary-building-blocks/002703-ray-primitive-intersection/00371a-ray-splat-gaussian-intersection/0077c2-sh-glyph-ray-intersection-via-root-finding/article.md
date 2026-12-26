# SH Glyph Ray Intersection via Root Finding

Also called: Ray Tracing Spherical Harmonics Glyphs Intersection, Ray tracing Spherical Harmonics Glyphs method, Ray-Glyph Intersection Test via Polynomial Root Finding, SH glyph intersection test

## Overview
This method provides an efficient and accurate way to render Spherical Harmonics (SH) glyphs by computing all intersections between an arbitrary ray and an SH glyph [S1]. It constructs a polynomial whose roots correspond to ray-glyph intersections, avoiding the inaccuracies and high computational cost of ray marching [S1]. Unlike prior work [vPP*11] which requires precomputation per camera position and only supports primary rays natively, this method computes all intersections for arbitrary rays (including secondary rays for shadows) without precomputation [S1]. Compared to ray marching methods [vPP*11, PPv*09] whose accuracy depends on the number of steps, this method is more accurate and flexible because it finds all intersections exactly via root finding [S1].

## How it works
**Inputs:**
*   SH coefficients $\mathbf{b} \in \mathbb{R}^{k+2}$ of degree $k \in \mathbb{N}$ (only even bands $0, 2, \dots, k$ are used) [S1].
*   Ray origin $\mathbf{o} \in \mathbb{R}^3$ (relative to the glyph center) [S1].
*   Normalized ray direction $\mathbf{d} \in \mathbb{S}^2$ [S1].

**Outputs:**
*   Ray parameters $t$ for all ray-glyph intersections [S1].

**Data Structures:**
*   The SH basis functions are interpreted as trivariate homogeneous polynomials in Cartesian variables $x, y, z$ [S1].
*   Monomials are grouped by degree. For degree $k$, the monomials are all combinations of $x^a y^b z^c$ where $a+b+c=k$ [S1].
*   The resulting polynomial for intersection has degree $2k+2$ [S1].

**Steps:**

1.  **Compute auxiliary vector $\mathbf{e}$:**
    $$ \mathbf{e} := \frac{\mathbf{o} - (\mathbf{d}^\top \mathbf{o}) \mathbf{d}}{\|\mathbf{o} - (\mathbf{d}^\top \mathbf{o}) \mathbf{d}\|} $$
    This vector is orthogonal to $\mathbf{d}$ and lies in the plane spanned by $\mathbf{o}$ and $\mathbf{d}$ [S1].

2.  **Compute sample points on the unit circle:**
    For $l \in \{0, \dots, k\}$:
    $$ u_l := \cos\left(l \frac{\pi}{k+1}\right), \quad v_l := \sin\left(l \frac{\pi}{k+1}\right) $$
    These points sample the unit circle in the plane defined by $\mathbf{d}$ and $\mathbf{e}$ [S1].

3.  **Compute polynomial coefficients $g_i$:**
    Define the Vandermonde-like matrix $V \in \mathbb{R}^{(k+1) \times (k+1)}$ with entries:
    $$ V_{l,i} := u_l^i v_l^{k-i} \quad \text{for } l, i \in \{0, \dots, k\} $$
    Evaluate the SH basis functions $\mathbf{Y}$ at the points $u_l \mathbf{d} + v_l \mathbf{e}$:
    $$ \mathbf{y}_l := \mathbf{Y}(u_l \mathbf{d} + v_l \mathbf{e}) $$
    Compute the coefficients $g_i$ for $i \in \{0, \dots, k\}$ by solving the linear system:
    $$ (g_0, \dots, g_k)^\top := V^{-1} (\mathbf{b}^\top \mathbf{y}_0, \dots, \mathbf{b}^\top \mathbf{y}_k)^\top $$
    This step solves for the coefficients that represent the SH glyph values along the sampled circle in the transformed coordinate system [S1].

4.  **Compute upper bound $g_{\max}$:**
    $$ g_{\max} := \sum_{i=0}^k |g_i| \sqrt{\frac{i(k-i)^{k-i}}{k^k}} $$
    This bound estimates the maximum value of the polynomial $g(u,v)$ on the unit circle [S1].

5.  **Early exit check:**
    If $|g_{\max}| < |\mathbf{e}^\top \mathbf{o}|$, return no intersections [S1].

6.  **Compute upper bound $u_{\max}$:**
    $$ u_{\max} := \sqrt{\frac{g_{\max}^2}{(\mathbf{e}^\top \mathbf{o})^2} - 1} $$
    This defines the interval $[-u_{\max}, u_{\max}]$ within which real roots for the intersection parameter $u$ must lie [S1].

7.  **Compute intermediate coefficients $s_j$:**
    Compute $s_0, \dots, s_{2k} \in \mathbb{R}$ using Eq. 8 from the source [S1]. (Note: The explicit formula for Eq. 8 is not provided in the source text, but it is referenced as part of the coefficient computation process).

8.  **Compute final polynomial coefficients $f_i$:**
    Compute $f_0, \dots, f_{2k+2} \in \mathbb{R}$ using Eq. 9 from the source [S1]. (Note: The explicit formula for Eq. 9 is not provided in the source text, but it is referenced as part of the coefficient computation process).

9.  **Find roots:**
    Compute all roots $u_0, \dots, u_{n-1}$ of the polynomial $P(u) = \sum_{i=0}^{2k+2} f_i u^i$ that lie within the interval $[-u_{\max}, u_{\max}]$ [S1]. The source references an iterative solver [Yuk22] for this step [S1].

10. **Compute ray parameters:**
    For each root $u_l$:
    $$ t_l := u_l (\mathbf{e}^\top \mathbf{o}) - (\mathbf{d}^\top \mathbf{o}) $$
    These $t_l$ values are the distances along the ray to the intersection points [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sh_glyph_intersection(b, o, d, k):
    # Inputs: b (SH coefficients, size k+2), o (ray origin, size 3), d (ray direction, size 3), k (max band)
    # Output: list of ray parameters t for all intersections

    # 1. Compute auxiliary vector e
    dot_do = d[0]*o[0] + d[1]*o[1] + d[2]*o[2]
    e_vec = [o[0] - dot_do*d[0], o[1] - dot_do*d[1], o[2] - dot_do*d[2]]
    norm_e = math.sqrt(e_vec[0]**2 + e_vec[1]**2 + e_vec[2]**2)
    if norm_e < 1e-12:
        return [] # Degenerate case: ray origin on line through center [G]
    e = [e_vec[0]/norm_e, e_vec[1]/norm_e, e_vec[2]/norm_e]

    # 2. Compute sample points on unit circle
    u_l = [math.cos(l * math.pi / (k + 1)) for l in range(k + 1)]
    v_l = [math.sin(l * math.pi / (k + 1)) for l in range(k + 1)]

    # 3. Compute polynomial coefficients g_i
    # Construct Vandermonde-like matrix V: V[l][i] = u_l[l]^i * v_l[l]^(k-i)
    V = [[u_l[l]**i * v_l[l]**(k-i) for i in range(k+1)] for l in range(k+1)]
    # Evaluate SH basis Y at points u_l*d + v_l*e
    Y_vals = []
    for l in range(k+1):
        px = u_l[l]*d[0] + v_l[l]*e[0]
        py = u_l[l]*d[1] + v_l[l]*e[1]
        pz = u_l[l]*d[2] + v_l[l]*e[2]
        # Standard homogeneous SH polynomial evaluation [G]
        Y_vals.append(eval_sh_homogeneous(b, px, py, pz, k))
    # Solve V * g = Y_vals for g using Gaussian elimination [G]
    g = solve_linear_system(V, Y_vals)

    # 4. Compute upper bound g_max
    g_max = 0.0
    for i in range(k+1):
        if i == 0:
            term = 0.0
        else:
            base = k - i
            term = i * (base**base) / (k**k) if k > 0 else 0.0
        g_max += abs(g[i]) * math.sqrt(term)

    # 5. Early exit check
    e_dot_o = e[0]*o[0] + e[1]*o[1] + e[2]*o[2]
    if abs(g_max) < abs(e_dot_o):
        return []

    # 6. Compute upper bound u_max
    u_max = math.sqrt((g_max**2 / (e_dot_o**2)) - 1)

    # 7 & 8. Compute coefficients s_j and f_i
    # The source references Eq. 8 and Eq. 9 but does not provide the explicit formulas [S1]
    # s = compute_s(g, k)
    # f = compute_f(s, k)
    f = [0.0] * (2*k + 3) # Degree 2k+2 polynomial coefficients

    # 9. Find roots
    # Compute all roots u of sum_{i=0}^{2k+2} f_i * u^i in [-u_max, u_max]
    # The source references an iterative solver [Yuk22] for this step [S1]
    roots = find_roots_iterative(f, u_max)

    # 10. Compute ray parameters
    t_values = []
    for u_val in roots:
        t_l = u_val * e_dot_o - dot_do
        t_values.append(t_l)
    return t_values

def eval_sh_homogeneous(b, x, y, z, k):
    """Evaluates the linear combination of homogeneous SH basis polynomials [G]."""
    # Generates all monomials x^a y^b z^c with a+b+c <= k and returns dot product with b
    # Standard homogeneous polynomial evaluation for SH basis [G]
    val = 0.0
    idx = 0
    for a in range(k + 1):
        for b_idx in range(k + 1 - a):
            for c in range(k + 1 - a - b_idx):
                if a + b_idx + c <= k:
                    val += b[idx] * (x**a) * (y**b_idx) * (z**c)
                    idx += 1
    return val

def solve_linear_system(A, rhs):
    """Solves Ax = rhs using Gaussian elimination with partial pivoting [G]."""
    n = len(rhs)
    M = [A[i][:] + [rhs[i]] for i in range(n)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[pivot] = M[pivot], M[i]
        for j in range(i + 1, n):
            if M[i][i] == 0: continue
            factor = M[j][i] / M[i][i]
            for k in range(i, n + 1):
                M[j][k] -= factor * M[i][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = M[i][n]
        for j in range(i + 1, n):
            x[i] -= M[i][j] * x[j]
        if M[i][i] != 0:
            x[i] /= M[i][i]
    return x

def find_roots_iterative(f, u_max):
    """Finds real roots of polynomial f in [-u_max, u_max] using Newton-bisection [G]."""
    roots = []
    def poly(u):
        return sum(f[i] * (u ** i) for i in range(len(f)))
    def dpoly(u):
        return sum(i * f[i] * (u ** (i - 1)) for i in range(1, len(f)))
    
    # Scan intervals for sign changes and apply Newton-bisection
    steps = 1000
    for i in range(steps):
        u_left = -u_max + 2 * u_max * i / steps
        u_right = -u_max + 2 * u_max * (i + 1) / steps
        if poly(u_left) * poly(u_right) <= 0:
            a, b = u_left, u_right
            for _ in range(90): # max_iterations [S1]
                mid = (a + b) / 2
                f_mid = poly(mid)
                if abs(f_mid) < 2e-4 * u_max: # epsilon [S1]
                    roots.append(mid)
                    break
                if f_mid * poly(a) < 0:
                    b = mid
                else:
                    a = mid
    return roots
```

**Parameters:**
*   $k$: The maximum SH band index used for truncation. The method supports truncation up to band $k=10$ [S1]. Odd bands are omitted due to symmetry [S1]. Typical values in implementation are $k \le 8$ for stability, though $k \ge 10$ is supported with increased numerical issues [S1].
*   $\varepsilon$: Error tolerance for Newton bisection, set to $2 \cdot 10^{-4} u_{\max}$ [S1].
*   `max_iterations`: Maximum iterations for Newton bisection, set to 90 to prevent endless loops [S1].

**Edge Cases and Pitfalls:**
*   Numerical instability occurs for rays pointing directly at the glyph center with single-precision arithmetic and $k \le 8$, causing incorrect pixels near the center due to high multiplicity roots [S1]. This is handled by the iteration limit and tolerance, though artifacts may remain [S1].
*   For $k \ge 10$, numerical issues become more serious [S1].
*   The vector $\mathbf{e}$ is undefined if $\mathbf{o}$ is parallel to $\mathbf{d}$ (ray origin is on the ray line through the center) [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. The method involves solving a linear system of size $(k+1) \times (k+1)$ and finding roots of a polynomial of degree $2k+2$ [S1]. The root finding is done using an iterative solver [Yuk22] [S1]. The source notes that Laguerre's method (an alternative) is ~2.7 times slower due to complex arithmetic and computing more roots [S1].
*   **Memory Complexity:** Not given in the sources [S1]. Requires storage for SH coefficients, intermediate polynomial coefficients, and the Vandermonde matrix [S1]. The source describes the method as efficient [S1].
*   **Measured Performance:** The method renders large HARDI datasets in real time on a single GPU [S1]. It is faster than prior work [vPP*11] [S1].
*   **Strengths:** More accurate and flexible than ray marching [S1]. Computes all intersections for arbitrary rays without precomputation [S1]. Enables sophisticated shading and uncertainty visualization [S1].
*   **Limitations:** Numerical instability for rays pointing directly at the glyph center [S1]. Increased numerical issues for $k \ge 10$ [S1].
*   **When to use:** When high accuracy is required for SH glyph rendering, especially for secondary rays (shadows) or when precomputation is not feasible [S1].
*   **When not to use:** When $k$ is very large ($\ge 10$) and single-precision arithmetic is used, due to numerical instability [S1]. When extreme performance is needed and lower accuracy is acceptable, ray marching might be simpler [S1].

## Background
*   **Origin:** The method was presented in "Ray Tracing Spherical Harmonics Glyphs" [S1].
*   **History:** Prior work used ray marching [vPP*11, PPv*09] which required many samples for accuracy and did not support secondary rays natively [S1]. This method improves upon that by using polynomial root finding [S1].
*   **Usage:** Used for visualizing high angular resolution diffusion imaging (HARDI) data [S1]. Enables volume rendering for uncertainty visualization and soft shadows [S1].

## Sources
[S1] Ray Tracing Spherical Harmonics Glyphs, https://doi.org/10.2312/vmv.20231223, fetched 2026-11-02
