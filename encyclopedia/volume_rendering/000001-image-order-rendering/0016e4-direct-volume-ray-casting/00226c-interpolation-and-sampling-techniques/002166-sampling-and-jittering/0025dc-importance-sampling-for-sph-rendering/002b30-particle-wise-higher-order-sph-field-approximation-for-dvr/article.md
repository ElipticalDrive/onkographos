# Particle-Wise Higher-Order SPH Field Approximation for DVR

Also called: Higher-order SPH field approximation, Particle-Wise Higher-Order SPH Field Approximation, Piecewise polynomial SPH approximation

## Overview
This method approximates Smoothed Particle Hydrodynamics (SPH) scalar fields along viewing rays using piecewise polynomial functions of higher order, addressing the challenge of rendering SPH data which has highly varying spatial resolution [S1]. It sets itself apart from linear or constant approximations by minimizing the $L^2$ distance between the approximation and the exact particle kernel contribution for each particle individually, allowing the representation resolution to adapt to the data resolution [S1]. Unlike sibling methods that focus on sampling strategies or entropy-based selection, this technique focuses on the mathematical fidelity of the field representation along the ray [S1, 3626-importance-sampling-for-sph-rendering.md, 3638-stochastic-volume-rendering-of-multi-phase-sph-data.md].

## How it works
### Inputs and Outputs
**Inputs:**
*   SPH particle dataset: positions $\chi$, mass $\mu$, target field value $\alpha$, density $\rho$, smoothing radius $\zeta$ [S1].
*   Viewing rays defined by base point $b$ and unit direction vector $v$ [S1].
*   Approximation parameters: maximum polynomial degree $D$ and number of non-trivial pieces $K$ [S1].
*   SPH kernel function $w(r)$ (typically cubic B-spline) [S1].

**Outputs:**
*   Rendered image with scalar field values [S1].

### Data Structures
**1. Look-up Table (LUT) for Optimal Approximations:**
*   Precomputed for equidistant values of $\Lambda$ (normalized distance from particle to ray) [S1].
*   Stores localized difference coefficients $\hat{a}_{kd}$ for the optimal approximation of the unit particle contribution $B_\Lambda$ [S1].
*   Structure: Array indexed by $\Lambda$, containing sequences of knots $(t_k, \hat{a}_{k0}, \dots, \hat{a}_{kD})$ [S1].

**2. Ray Contribution List:**
*   For each ray, a list of contributions from particles [S1].
*   Each contribution is encoded as a sequence of knots: $(t_k, \hat{a}_{k0}, \dots, \hat{a}_{kD})$ [S1].
*   $t_k$: Ray parameter (knot position).
*   $\hat{a}_{kd}$: Localized difference coefficients representing the change in polynomial behavior at $t_k$ [S1].

### Numbered Steps
1.  **Precomputation:** For the chosen kernel, generate closed-form symbolic formulas for inner products $\langle A, B_\Lambda \rangle$ for variable knot positions $\theta_k$ and distance $\Lambda$ [S1]. For a range of equidistant $\Lambda$ values, perform non-linear optimization to find optimal knot positions $\theta_k$ that minimize $E_\Lambda$ [S1]. For each $\Lambda$ and its optimal knots, compute the orthogonal basis $\mathcal{A}$ and the optimal approximation $S_\Lambda$ [S1]. Encode $S_\Lambda$ as a sequence of knots $(t_k, \hat{a}_{k0}, \dots, \hat{a}_{kD})$ and store in LUT [S1].
2.  **Pass 1: Particle Approximation:** For each particle $i$ with parameters $\mu_i, \alpha_i, \rho_i, \zeta_i, \chi_i$: For each viewing ray $j$: Compute $t_{\chi, ij}$ (closest point parameter) and $\Lambda_{ij} = \frac{1}{\zeta_i} \|\chi_i - x_j(t_{\chi, ij})\|$ [S1]. If $\Lambda_{ij}$ is within kernel support: Retrieve precomputed localized difference coefficients $\hat{a}_{kd}$ from LUT for $\Lambda_{ij}$ [S1]. Scale and translate coefficients to match particle parameters and ray position [S1]. The contribution is $\frac{\mu_i\alpha_i}{\rho_i\zeta_i^3} B_{\Lambda_{ij}}\left(\frac{t - t_{\chi, ij}}{\zeta_i}\right)$ [S1]. The encoding in terms of knots $(t_k, \hat{a}_{kd})$ must be adjusted for scaling by $\zeta_i$ and translation by $t_{\chi, ij}$, and amplitude scaling by $\frac{\mu_i\alpha_i}{\rho_i\zeta_i^3}$ [S1]. Add the encoded contribution (knots and coefficients) to the ray's contribution list [S1].
3.  **Pass 2: Sorting:** For each ray, sort all contributions in its list by knot position $t_k$ in increasing order [S1].
4.  **Pass 3: Accumulation and Compositing:** For each ray: Initialize current polynomial coefficients $a_{kd} = 0$ for all $d$ [S1]. Iterate through sorted knots $(t_k, \hat{a}_{k0}, \dots, \hat{a}_{kD})$: Update coefficients for the current piece $k$ using the update rule [S1]: $a_{kd} = \hat{a}_{kd} + \sum_{j=d}^D \binom{j}{d} a_{(k-1)j} (t_k - t_{k-1})^{j-d}$ for $d = 0, \dots, D$, where $t_{-1}$ is the ray start or previous knot, and $a_{(k-1)j}$ are coefficients from the previous piece. Evaluate the polynomial $A_k(t) = \sum_{d=0}^D a_{kd} (t - t_k)^d$ at sample points within $[t_k, t_{k+1}]$ to get the field value [G]. Accumulate the field value along the ray for compositing using standard front-to-back DVR equations with the computed field value as the density/opacity source [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def norm(v):
    return math.sqrt(dot(v, v))

def comb(n, k):
    if k < 0 or k > n:
        return 0
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))

def closest_point_param(ray_origin, ray_dir, point):
    return dot([p - o for p, o in zip(point, ray_origin)], ray_dir)

def particle_wise_sph_dvr(particles, rays, lut, D, K, ray_start, ray_end):
    ray_knots = {ray.id: [] for ray in rays}
    
    # Pass 1: Particle Approximation
    for p in particles:
        for ray in rays:
            t_chi = closest_point_param(ray.origin, ray.dir, p.pos)
            ray_point_at_tchi = [ray.origin[i] + t_chi * ray.dir[i] for i in range(3)]
            dist_to_ray = norm([p - r for p, r in zip(p.pos, ray_point_at_tchi)])
            Lambda = dist_to_ray / p.zeta
            if Lambda < lut.max_lambda:
                knots, hat_a = lut.query(Lambda)
                for t_k, coeffs in zip(knots, hat_a):
                    scaled_t = p.zeta * t_k + t_chi
                    # Scale coefficients: amplitude * coeff / zeta^d
                    scaled_coeffs = [p.amplitude * c / (p.zeta ** d) for d, c in enumerate(coeffs)]
                    ray_knots[ray.id].append((scaled_t, scaled_coeffs))
                    
    # Pass 2: Sorting
    for ray_id in ray_knots:
        ray_knots[ray_id].sort(key=lambda x: x[0])
        
    # Pass 3: Accumulation and Compositing
    for ray in rays:
        a = [0.0] * (D + 1)
        prev_t = ray_start
        field_values = []
        
        for t_k, hat_a in ray_knots[ray.id]:
            # Update coefficients using the constant-complexity rule
            for d in range(D + 1):
                sum_val = 0.0
                for j in range(d, D + 1):
                    diff = t_k - prev_t
                    term = 1.0 if j == d else diff ** (j - d)
                    sum_val += comb(j, d) * a[j] * term
                a[d] = hat_a[d] + sum_val
                
            # Evaluate polynomial at the current sample point t_k
            # (In practice, sample at midpoint or use quadrature for DVR)
            val = a[0]  # At t=t_k, (t-t_k)^d is 0 for d>0
            field_values.append(val)
            
            prev_t = t_k
    return field_values
```

### Formulas
**SPH Kernel:**
The cubic B-spline kernel is used [S1]:
$$w(r) = \frac{1}{4\pi} \begin{cases} (2-r)^3 - 4(1-r)^3, & 0 \leq r < 1 \\ (2-r)^3, & 1 \leq r < 2 \\ 0, & 2 \leq r \end{cases}$$
where $r$ is the normalized distance [S1].

**Particle Contribution:**
A particle's contribution to a scalar field at position $x$ is [S1]:
$$\frac{\mu\alpha}{\rho\zeta^3} w\left(\frac{\|x - \chi\|}{\zeta}\right)$$

**Normalized Particle Contribution on a Ray:**
For a ray $x(t) = b + tv$, let $t_\chi$ be the parameter of the point on the ray closest to particle position $\chi$ [S1]. Let $\Lambda = \frac{1}{\zeta} \|\chi - x(t_\chi)\|$ [S1]. The normalized contribution (unit mass, density, field attribute, smoothing radius) is [S1]:
$$B_\Lambda(t) = w\left(\sqrt{\Lambda^2 + t^2}\right)$$
The actual contribution of a data particle is [S1]:
$$\frac{\mu\alpha}{\rho\zeta^3} B_\Lambda\left(\frac{t - t_\chi}{\zeta}\right)$$

**Polynomial Representation:**
A polynomial $A(t)$ of order $D$ is represented by coefficients $a_d$:
$$A(t) = \sum_{d=0}^D a_d t^d$$
Localized coefficients $a_d$ at $t_*$ are computed from standard coefficients $a_j$ as [S1]:
$$a_{d} = \sum_{j=d}^D \binom{j}{d} a_j t_*^{j-d}$$
Such that $A(t) = \sum_{d=0}^D a_{d} (t - t_*)^d$ [S1].

**Piecewise Polynomial Encoding:**
A continuous piecewise polynomial function is defined by knots $t_k$ and localized difference coefficients $\hat{a}_{kd}$ such that the difference between polynomials $A_k$ (right of $t_k$) and $A_{k-1}$ (left of $t_k$) is [S1]:
$$A_k(t) - A_{k-1}(t) = \sum_{d=0}^D \hat{a}_{kd} (t - t_k)^d$$
Summing piecewise polynomials reduces to sorting their joint knots [S1]. The localized coefficients $a_{kd}$ for piece $k$ are updated from piece $k-1$ using [S1]:
$$a_{kd} = \hat{a}_{kd} + \sum_{j=d}^D \binom{j}{d} a_{(k-1)j} (t_k - t_{k-1})^{j-d} \quad \text{for } d = 0, \dots, D$$

**Optimal Approximation:**
The goal is to minimize the $L^2$ distance error [S1]:
$$E_\Lambda(S) = \|S - B_\Lambda\|_2 = \left( \int_{\mathbb{R}} [S(t) - B_\Lambda(t)]^2 dt \right)^{\frac{1}{2}}$$
The space $\mathcal{S}$ consists of even, continuous, piecewise polynomial functions with compact support, maximal degree $D$, and $K$ non-trivial pieces [S1]. The dimension of $\mathcal{S}$ is $\lfloor \frac{KD}{2} \rfloor$ [S1].

**Basis Construction:**
1.  Define non-orthogonal basis $\tilde{\mathcal{A}} = \{\tilde{A}_{kd}\}$ where $\mathcal{J}$ is the set of pairs $(k, d)$ with $k \leq \lceil K/2 \rceil$ and $d \leq D$, excluding $(1, d)$ for uneven $d$ if $K$ is uneven [S1].
2.  Basis functions are [S1]:
    $$\tilde{A}_{kd}(t) = \begin{cases} 1 & \text{if } |t| \leq \theta_{k-1} \\ 1 - \left( \frac{|t| - \theta_{k-1}}{\theta_k - \theta_{k-1}} \right)^d & \text{if } \theta_{k-1} \leq |t| \leq \theta_k \\ 0 & \text{if } |t| \geq \theta_k \end{cases}$$
    where $\theta_0 = 0$ and $\theta_k$ are positive knot positions [S1].
3.  Convert to orthogonal basis $\mathcal{A}$ using Gram-Schmidt in lexicographical order [S1]:
    $$A_{k^*d^*} = \tilde{A}_{k^*d^*} - \sum_{\substack{(k,d) \in \mathcal{J} \\ k < k^* \vee (k = k \wedge d < d^*)}} \text{proj}_{A_{kd}}(\tilde{A}_{k^*d^*})$$
    where $\text{proj}_B(A) = \frac{\langle A, B \rangle}{\langle B, B \rangle} B$ and $\langle A, B \rangle = \int_{\mathbb{R}} A(t) B(t) dt$ [S1].

**Optimal Knot Positions:**
Find $\theta_1, \dots, \theta_{\lceil K/2 \rceil}$ by minimizing $E_\Lambda$ via non-linear optimization over $0 < \theta_1 < \dots < \theta_{\lceil K/2 \rceil}$ [S1]. The objective function $E_\Lambda$ is computed using closed-form symbolic formulas for inner products $\langle A, B_\Lambda \rangle$, generated once per kernel type using computer algebra systems [S1]. For $\Lambda$ close to the upper bound, multiple precision arithmetic (e.g., GNU MPFR) is required for stability [S1].
The optimal approximation $S_\Lambda$ for fixed knots is the orthogonal projection of $B_\Lambda$ onto $\mathcal{S}$ [S1]:
$$S_\Lambda = \sum_{A \in \mathcal{A}} \text{proj}_A(B_\Lambda)$$

### Parameters
*   $D$: Maximum polynomial degree (order of approximation) [S1].
*   $K$: Number of non-trivial polynomial pieces per particle [S1].

### Edge Cases and Pitfalls
*   **Continuity and Symmetry:** Approximation candidates must be continuous, even functions with compact support to match the target $B_\Lambda$ [S1].
*   **Numerical Stability:** For $\Lambda$ close to the upper bound of the kernel support, evaluation of symbolic formulae becomes unstable [S1]. Use multiple precision arithmetic (e.g., GNU MPFR) for precomputation [S1].
*   **Degenerate Input:** If $\zeta = 0$, the particle contribution is undefined [G]. Guard against zero smoothing radius [G].

## Operating characteristics
*   **Time Complexity:** The summation of piecewise polynomials reduces to a sorting task [S1]. The update rule for coefficients has constant complexity per piece, irrespective of the number of particles contributing [S1]. Precomputation is done offline [S1].
*   **Memory Complexity:** Requires storage for the LUT (size depends on $\Lambda$ resolution, $D$, $K$) and per-ray contribution lists [S1].
*   **Strengths:** Higher-order approximation provides better accuracy than linear/constant methods, adapting to data resolution [S1]. Efficient summation via sorting [S1].
*   **Limitations:** Precomputation is complex and requires computer algebra systems [S1]. Numerical instability for $\Lambda$ close to the upper bound [S1].
*   **When to use:** When high-fidelity rendering of SPH data is required, and precomputation time is acceptable [G].
*   **When not to use:** For real-time rendering with strict latency constraints where precomputation is not feasible, or for very low-resolution approximations where linear methods suffice [G].

## Background
The method is based on the paper "Particle-Wise Higher-Order SPH Field Approximation for DVR" [S1]. SPH was introduced by Gingold and Monaghan (1977) and Lucy (1977) [S1]. Direct Volume Rendering (DVR) has a long-standing tradition (Drebin et al., 1988) [S1]. The cubic B-spline kernel is referenced from Rosswog (2009) [S1].

## Sources
[S1] Particle-Wise Higher-Order SPH Field Approximation for DVR, https://arxiv.org/abs/2401.02896v1, fetched 2026-10-26
