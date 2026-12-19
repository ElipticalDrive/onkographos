# Monte Carlo Integration

Also called: MCRT Estimation, Monte Carlo Estimation, Monte Carlo Estimation for Shading Integrals, Progressive MCRT Estimation, Uniform Sampling Monte Carlo Integration

## Overview
Monte Carlo Integration estimates the value of a definite integral by approximating the expected value of a random variable using independent and identically distributed (I.I.D.) samples [S1, S4, unofficial]. In the context of the [Path Integral Framework](873-path-integral-framework.md), it serves as the numerical engine for solving light transport equations that lack closed-form analytical solutions [S3, S4, unofficial]. It is distinguished from deterministic quadrature methods by its convergence rate of $O(1/\sqrt{N})$, which is independent of the integral's dimensionality [S4, unofficial]. Unlike frame-based Direct Volume Rendering (DVR), Monte Carlo methods in this context often render progressively, allowing convergence metrics to drive performance evaluation [S2].

## How it works
**Inputs:**
*   $f(x)$: The integrand function representing the contribution of a path or sample (e.g., radiance, scattering contribution) [S4, unofficial].
*   $p(x)$: The probability density function (PDF) used to sample the domain [S4, unofficial].
*   $N$: The number of samples to draw [S4, unofficial].
*   Domain: The integration domain, typically normalized to $[0, 1]$ or a specific geometric region [S1, unofficial].

**Outputs:**
*   $F_N$: The estimated value of the integral $I$ [S4, unofficial].

**Data Structures:**
*   No persistent data structures are required for the basic estimator [G]. The algorithm maintains a running sum of the weighted samples [G].

**Steps:**
1.  Initialize the estimator sum $S = 0$ [G].
2.  For $i$ from 1 to $N$:
    a. Draw a random sample $X_i$ from the domain according to the PDF $p(x)$. If uniform sampling is used, $X_i \sim \mathcal{U}[0, 1]$ with $p_{\mathcal{U}}(u) = 1$ for $0 \leq u \le 1$ [S1, unofficial].
    b. Evaluate the integrand $f(X_i)$ at the sample point [S4, unofficial].
    c. Compute the weighted contribution $w_i = \frac{f(X_i)}{p(X_i)}$ [S4, unofficial].
    d. Add $w_i$ to the sum: $S \leftarrow S + w_i$ [G].
3.  Compute the final estimate: $F_N = \frac{1}{N} S$ [S4, unofficial].

**Formulas:**
The integral $I$ is defined as the expected value of the function $g(x) = \frac{f(x)}{p(x)}$ [S4, unofficial]:
$$ I = \int f(x) dx = E \left[ \frac{f(x)}{p(x)} \right] = \int \frac{f(x)}{p(x)} p(x) dx $$

The Monte Carlo estimator $F_N$ is:
$$ F_N = \frac{1}{N} \sum_{i=1}^{N} \frac{f(X_i)}{p(X_i)} $$

For uniform sampling on $[0, 1]$ where $p(u)=1$, this simplifies to:
$$ I \approx \frac{1}{N} \sum_{i=1}^{N} f(u_i) $$

**Convergence:**
The estimator converges to the true integral value as $N \rightarrow \infty$ by the Law of Large Numbers [S1, unofficial]:
$$ \lim_{N \rightarrow \infty} \frac{1}{N} \sum_{i=1}^{N} \frac{f(X_i)}{p(X_i)} = \mathbb{E} \left[ \frac{f(X)}{p(X)} \right] = I $$

The rate of convergence is $O(1/\sqrt{N})$ regardless of the dimension of the integral or the smoothness of the function [S4, unofficial].

**Parameters:**
*   $N$: Number of samples. The estimator $F_N$ is a random variable whose values depend on $N$ [S4, unofficial].
*   $p(x)$: The sampling distribution [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero PDF:** If $p(X_i) = 0$ for any sample $X_i$ where $f(X_i) \neq 0$, the estimator is undefined [S4, unofficial].
*   **Variance:** High variance leads to noisy estimates, especially for small $N$. This is particularly noticeable in the initial iterations of progressive rendering [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def monte_carlo_integration(f, pdf, sample_generator, N):
    """Estimates the integral of f(x) using Monte Carlo integration."""
    total_sum = 0.0
    for _ in range(N):
        x = sample_generator()
        f_val = f(x)
        p_val = pdf(x)
        if p_val == 0:
            continue
        total_sum += f_val / p_val
    return total_sum / N

def ProjectedArea(B, omega):
    """Estimates the projected area of the intersection of an ellipsoid B and a cube Q."""
    M = B.matrix
    c = B.center
    Q = B.cube
    N = 16
    
    # Compute orthonormal basis from omega
    if abs(omega[0]) < 0.9:
        omega_x = normalize(cross(omega, [1, 0, 0]))
    else:
        omega_x = normalize(cross(omega, [0, 1, 0]))
    omega_y = cross(omega_x, omega)
    Omega = (omega_x, omega_y, omega)
    
    # Transform M^-1 to the basis: M_omega_inv = Omega^T M^-1 Omega
    M_inv = matrix_inverse_3x3(M)
    Omega_T = matrix_transpose(Omega)
    M_omega_inv = matrix_multiply(matrix_multiply(Omega_T, M_inv), Omega)
    
    # Get upper left 2x2 block
    M_omega_xy_inv = [[M_omega_inv[0][0], M_omega_inv[0][1]], 
                      [M_omega_inv[1][0], M_omega_inv[1][1]]]
    
    # Cholesky decomposition: M_omega_xy_inv = L L^T
    L = [[0.0, 0.0], [0.0, 0.0]]
    L[0][0] = math.sqrt(M_omega_xy_inv[0][0])
    L[1][0] = M_omega_xy_inv[1][0] / L[0][0]
    L[1][1] = math.sqrt(M_omega_xy_inv[1][1] - L[1][0]**2)
    
    m = 0
    for _ in range(N):
        # Sample point on unit disk
        while True:
            x = 2.0 * random.random() - 1.0
            y = 2.0 * random.random() - 1.0
            if x*x + y*y <= 1.0:
                break
        
        # Lift to unit upper hemisphere
        p = (x, y, 1.0 - math.sqrt(x*x + y*y))
        
        # Warp to visible ellipsoid surface: p <- Lp
        p = (L[0][0]*p[0] + L[0][1]*p[1], L[1][0]*p[0] + L[1][1]*p[1], 0.0)
        
        # Transform to world space: p <- Omega p + c
        p = (Omega[0][0]*p[0] + Omega[0][1]*p[1] + Omega[0][2]*0.0 + c[0],
             Omega[1][0]*p[0] + Omega[1][1]*p[1] + Omega[1][2]*0.0 + c[1],
             Omega[2][0]*p[0] + Omega[2][1]*p[1] + Omega[2][2]*0.0 + c[2])
        
        # Cast line l through p in direction omega and test intersection with Q
        if cast_line_intersect_cube(p, omega, Q):
            m += 1
            
    # Return estimated area
    det_block = M_omega_xy_inv[0][0]*M_omega_xy_inv[1][1] - M_omega_xy_inv[0][1]*M_omega_xy_inv[1][0]
    return m * math.pi * det_block / N

# Helper operations (standard math/vector)
def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l)
def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def matrix_transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]
def matrix_multiply(A, B):
    C = [[0.0]*len(B[0]) for _ in range(len(A))]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(B)):
                C[i][j] += A[i][k]*B[k][j]
    return C
def matrix_inverse_3x3(M):
    inv_det = 1.0/(M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    return [[(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
            [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
            [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]]
def cast_line_intersect_cube(origin, direction, cube):
    inv_dir = (1.0/direction[0], 1.0/direction[1], 1.0/direction[2])
    t1 = (cube.min[0]-origin[0])*inv_dir[0]; t2 = (cube.max[0]-origin[0])*inv_dir[0]
    tmin = min(t1,t2); tmax = max(t1,t2)
    t1 = (cube.min[1]-origin[1])*inv_dir[1]; t2 = (cube.max[1]-origin[1])*inv_dir[1]
    tmin = max(tmin, min(t1,t2)); tmax = min(tmax, max(t1,t2))
    t1 = (cube.min[2]-origin[2])*inv_dir[2]; t2 = (cube.max[2]-origin[2])*inv_dir[2]
    tmin = max(tmin, min(t1,t2)); tmax = min(tmax, max(t1,t2))
    return tmax >= max(tmin, 0.0)
```

## Subtopics

### [Monte Carlo Estimator of Edge Integrals](10285-monte-carlo-estimator-of-edge-integrals.md)
This method estimates the edge integrals arising from discontinuities in radiance across boundary curves in participating media. It differs from standard Monte Carlo Integration by requiring the tracing of additional side paths to compute radiance differences across these boundaries.

### [Residual Color Estimation Scheme](10577-residual-color-estimation-scheme.md)
The Residual Color Estimation Scheme is a Monte Carlo integration technique designed to reduce estimation bias in Fourier coefficient calculation caused by nonuniform sampling. It sets itself apart from standard Monte Carlo Integration by explicitly subtracting the estimated direct current (DC) component from the signal before integration, and from the Monte Carlo Estimator of Edge Integrals by focusing on spectral coefficient bias rather than edge integral estimation.

### Monte Carlo Estimation of Derivatives
This variant applies Monte Carlo integration to estimate derivatives in path integrals, specifically for differentiable rendering of translucent objects [S5]. It uses statistically independent estimates to define loss functions for optimization [S5].
*   **Formula for BSSRDF (Path length 3):** $\langle I_3 \rangle = \frac{1}{N} \sum_{i=1}^N \frac{\hat{f}(p_0 p_1 p_2 p_3)}{p(y_1)p(y_2)}$ [S5].
*   **Formula for BRDF (Path length 2):** $\langle I_2 \rangle = \frac{1}{N} \sum_{i=1}^N \frac{\hat{f}(p_0 p_1 p_2)}{p(y_1)}$ [S5].

### Truncated Ellipsoid Primitive Projected Area Estimation
An efficient Monte Carlo estimator to calculate the projected area of the intersection of a cube and an ellipsoid [S6, unofficial]. It differs from general integration by focusing on geometric intersection testing via sampling on the ellipsoid surface [S6, unofficial].
*   **Steps:** Uniformly sample points on the visible ellipsoid by sampling on a unit disk, lifting to the upper hemisphere, warping via Cholesky decomposition of the inverse ellipsoid matrix block, and transforming to world space [S6, unofficial]. For each sample, cast a line in direction $\omega$ and test for intersection with the cube [S6, unofficial].
*   **Parameters:** Fixed sample budget $N = 16$ [S6, unofficial].
*   **Pitfalls:** Early-exit optimization: if the ellipsoid is fully contained by the cube or vice versa, the intersection test can be skipped [S6, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Time Complexity: $O(N)$, where $N$ is the number of samples [S4, unofficial].
*   Memory Complexity: $O(1)$ for the basic estimator, as it only requires storing the running sum [G].

**Measured Performance:**
*   Convergence is rapid; 10% Normalized Root Mean Squared (NRMS) error is reached in a fraction of a second for typical datasets [S2].
*   The method renders progressively, making convergence a good performance metric for interactive volume rendering [S2].

**Strengths and Limitations:**
*   **Strengths:** Dimension-independent convergence rate $O(1/\sqrt{N})$ [S4, unofficial]. Simplicity of implementation [S4, unofficial]. Handles complex, high-dimensional integrals (like light transport) that are intractable for deterministic methods [S4, unofficial]. Progressive rendering capability allows for interactive feedback [S2].
*   **Limitations:** Slow convergence rate compared to deterministic methods for low-dimensional, smooth integrals [S4, unofficial]. High variance can lead to noisy images, especially with low sample counts [S2]. Requires careful handling of PDFs to avoid bias or undefined behavior [S4, unofficial].

**When to Use:**
*   Use for high-dimensional integrals in light transport simulation where analytical solutions are unavailable [S4, unofficial].
*   Use when progressive rendering and interactive feedback are required [S2].

**When Not to Use:**
*   Use deterministic methods for low-dimensional, smooth integrals where faster convergence is needed [S4, unofficial].
*   Avoid if strict real-time performance with very low sample counts is required without noise reduction techniques [S2].

## Background
Monte Carlo integration was introduced to computer graphics by Cook, Porter, and Carpenter (1984) and Kajiya (1986) for solving shading integrals numerically [S3, unofficial]. It has since become a foundational technique in rendering, including volume rendering [S3, unofficial]. The method exploits the similarity between deterministic integrals and the expectation of random variables [S1, unofficial]. In the context of the Path Integral Framework, it provides the numerical basis for combining photon density estimation and Monte Carlo path integration [Parent].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
[S2] Exposure Render: An Interactive Photo-Realistic Volume Rendering Framework, https://doi.org/10.1371/journal.pone.0038586, fetched 2026-10-26
[S3] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S4] PDF A null-scattering path integral formulation of light transport, https://steven.schuerstedt.com/wp-content/uploads/2020/10/schuerstedt.pdf, fetched 2026-10-29 (unofficial)
[S5] Reconstructing Translucent Objects using Differentiable Rendering, https://doi.org/10.1145/3528233.3530714, fetched 2026-11-03
[S6] Efficient Scene Appearance Aggregation for Level-of-Detail Rendering, https://core.ac.uk/works/391729893, fetched 2026-11-01 (unofficial)
