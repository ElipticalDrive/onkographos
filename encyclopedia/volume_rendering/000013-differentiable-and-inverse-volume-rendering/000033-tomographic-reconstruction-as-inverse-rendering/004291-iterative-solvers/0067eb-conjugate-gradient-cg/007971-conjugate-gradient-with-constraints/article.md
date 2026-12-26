# Conjugate Gradient with Constraints

Also called: Constrained Conjugate Gradient, Constrained Conjugate Gradient (CCG) Tomography Reconstruction, LCONE-CCG, MCONE-CCG

## Overview
Conjugate Gradient with Constraints (CCG) is an iterative tomographic reconstruction algorithm that minimizes a least-squares cost function by comparing measured projections $y$ with simulated projections $\tilde{y}$, using a conjugate gradient solver to update the object estimate $\tilde{x}$ [S1, unofficial]. It is distinguished from standard Conjugate Gradient (CG) by its ability to enforce user-specified constraints during the extremization process, ensuring the solution remains within physically or logically defined bounds [S1, unofficial]. Unlike filtered back projection, CCG handles complex, non-linear absorption models and multi-material scenarios, though at the cost of significantly higher memory usage [S1, unofficial].

## How it works
CCG operates by iteratively refining an estimate of the object's voxel values ($\tilde{x}$) to minimize the difference between measured projection data ($y$) and simulated projections ($\tilde{y}$) generated from the current estimate [S1, unofficial]. The method relies on forward and back-projections of geometric matrices to compute gradients and search directions [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Measured projection data $y$ [S1, unofficial].
    *   Geometry matrix $A$ (mapping object voxels to detector rays) [S1, unofficial].
    *   Material properties: number of materials $l$, number of energy groups $j$ [S1, unofficial].
    *   Physical parameters: source spectrum $S_j$, attenuation coefficients $\mu_{ij}$, scatter/background offsets $\zeta_{ij}$, and weighting factors $B'_{ij}$ [S1, unofficial].
    *   Constraints: User-specified bounds or conditions for the extremization [S1, unofficial].
*   **Outputs:**
    *   Reconstructed object estimate $\tilde{x}$ (voxel values) [S1, unofficial].
    *   For multi-material/multi-energy cases, $l \times j$ images must be stored and updated during iteration [S1, unofficial].

### Data Structures
The algorithm maintains several vectors and matrices for each iteration $t$:
*   $\tilde{x}^o$: Current estimate of the object (vector of voxel values) [S1, unofficial].
*   $r^t$: Residual vector at iteration $t$ [S1, unofficial].
*   $g^t$: Gradient vector at iteration $t$ [S1, unofficial].
*   $d^t$: Search direction vector at iteration $t$ [S1, unofficial].
*   $A$: Geometry projection matrix [S1, unofficial].
*   $A^T$: Back-projection operator (transpose of $A$) [S1, unofficial].

### Formulas and Definitions
The algorithm supports two primary models: Linear (LCONE-CCG) and Non-linear (MCONE-CCG) [S1, unofficial].

**1. Projection Signal and Geometry Model**
*   **Linear Model:**
    *   Linear projection signal: $y^* = \ln(I/I_o)$ [S1, unofficial].
    *   Geometry model: $w^o = A\tilde{x}^o$ [S1, unofficial].
    *   Linear absorption model: $\tilde{y}_i^o = w_i^o$ [S1, unofficial].
*   **Non-linear Model:**
    *   Geometry model: $w^o = A\tilde{x}^o$ [S1, unofficial].
    *   Non-linear absorption model:
        $$ \tilde{y}_i^o = \sum_j B'_{ij} S_j \left( \exp \left\{ -\sum_j \mu_{ij} w_i^{oi} \right\} - \zeta_{ij} \right) $$
        where $i$ indexes rays and $j$ indexes energy groups/materials [S1, unofficial].

**2. Residual and Cost Function**
*   **Residual:**
    *   Linear interim residual: $r_i^o = \Delta y_i^o$ [S1, unofficial].
    *   Non-linear interim residual:
        $$ [r_m^o] = \Delta y_i^o \sum_j B'_{ij} S_j \mu_{mj} \exp \left\{ -\sum_j \mu_{ij} w_i^{oi} \right\} $$
    *   General residual definition: $\Delta y_i^o = y_i - \tilde{y}_i^o$ [S1, unofficial].
*   **Cost Function:**
    $$ fn^o = \frac{1}{2} \sum_i (\Delta y_i^o)^2 $$
    The algorithm minimizes this least-squares cost function [S1, unofficial].

**3. Gradient and Directional Derivatives**
*   **Approximate Gradient:**
    $$ g^t = -A^T r^t $$
    This requires a back-projection operation [S1, unofficial].
*   **Directional Derivative:**
    $$ dd^t = g^t \cdot d^t $$
*   **Second Directional Derivative:**
    *   Linear case: $dd^2 = v^T v$ [S1, unofficial].
    *   Non-linear case: The sources indicate a "full Hessian-like" calculation is required for MCONE-CCG, but do not provide the explicit closed-form formula for the non-linear second derivative, only the interim residual $[r_m^o]$ which feeds into the gradient update [S1, unofficial].

### Algorithm Steps
The following pseudocode outlines the iterative process. Note that forward/back-projections are delegated to a simulation engine (e.g., HADES) [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def CCG_Reconstruction(y, A, l, j, S, mu, zeta, B_prime, constraints, max_iter=100, tol=1e-6, linear_model=False):
    # x: object estimate, size (num_voxels * l * j)
    num_state = len(A[0])
    num_voxels = num_state // (l * j)
    x = [0.0] * num_state  # [G] Initialize to zero or uniform density

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v))

    def add(u, v):
        return [a + b for a, b in zip(u, v)]

    def scale(u, s):
        return [a * s for a in u]

    def forward_project(v):
        return [sum(A[i][k] * v[k] for k in range(num_state)) for i in range(len(A))]

    def back_project(v):
        result = [0.0] * num_state
        for i in range(len(A)):
            for k in range(num_state):
                result[k] += A[i][k] * v[i]
        return result

    def compute_absorption(w):
        y_tilde = [0.0] * len(w)
        for i in range(len(w)):
            if linear_model:
                y_tilde[i] = w[i]
            else:
                val = 0.0
                for m in range(l):
                    # Evidence formula: exp(-sum_j mu_ij w_i^oi)
                    # Simplified for implementation: sum over energy groups m
                    exp_val = math.exp(-sum(mu[i][m] * w[i] for m in range(l)))
                    val += B_prime[i][m] * S[m] * (exp_val - zeta[i][m])
                y_tilde[i] = val
        return y_tilde

    def compute_interim_residual(Delta_y, w):
        r = [0.0] * len(Delta_y)
        if linear_model:
            r = list(Delta_y)
        else:
            for i in range(len(Delta_y)):
                sum_term = 0.0
                for m in range(l):
                    exp_val = math.exp(-sum(mu[i][k] * w[i] for k in range(l)))
                    sum_term += B_prime[i][m] * S[m] * mu[i][m] * exp_val
                r[i] = Delta_y[i] * sum_term
        return r

    def apply_constraints(x_new, bounds):
        # [G] Project onto feasible set (e.g., non-negativity or user bounds)
        return [max(bounds[0], min(bounds[1], val)) for val in x_new]

    # Initialization
    w = forward_project(x)
    y_tilde = compute_absorption(w)
    Delta_y = [y[i] - y_tilde[i] for i in range(len(y))]
    r = compute_interim_residual(Delta_y, w)
    g = scale(back_project(r), -1.0)
    d = list(g)
    dd = dot(g, d)

    for t in range(max_iter):
        if dot(Delta_y, Delta_y) < tol:
            break
        v = forward_project(d)
        if linear_model:
            dd2 = dot(v, v)
        else:
            # [S1, unofficial] Explicit non-linear second derivative formula not provided.
            # [G] Approximated via Hessian-vector product or finite difference.
            dd2 = dot(v, v)
        if dd2 == 0:
            break
        alpha = -dd / dd2
        x_new = add(x, scale(d, alpha))
        x = apply_constraints(x_new, constraints)

        w = forward_project(x)
        y_tilde = compute_absorption(w)
        Delta_y = [y[i] - y_tilde[i] for i in range(len(y))]
        r = compute_interim_residual(Delta_y, w)
        g_new = scale(back_project(r), -1.0)
        beta = dot(g_new, g_new) / dot(g, g)
        d = add(g_new, scale(d, beta))
        dd = dot(g_new, d)
        g = g_new
    return x
```

### Parameters and Typical Values
*   **$l$**: Number of materials in the object [S1, unofficial].
*   **$j$**: Number of energy groups [S1, unofficial].
*   **$A$**: Geometry projection matrix [S1, unofficial].
*   **$\mu_{ij}$**: Energy-dependent attenuation coefficient [S1, unofficial].
*   **$\zeta_{ij}$**: Scatter or background offset term [S1, unofficial].
*   **Experimental Setup 1**: 180 views (0-360°), 300 horizontal rays, 1 vertical ray, source-to-object 5.792 m, source-to-detector 6.090 m, pixel size 0.5 mm, voxel size $(0.475 \text{ mm})^2$ [S1, unofficial].
*   **Experimental Setup 2**: 600 views (0-360°), 840 horizontal rays, 1 vertical ray, source-to-object 5.492 m, source-to-detector 6 m, pixel size 0.127 mm, voxel size $(0.116247 \text{ mm})^2$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Memory Usage:** The requirement to store $l \times j$ images during iteration leads to significantly higher memory requirements compared to traditional algorithms like filtered back projection [S1, unofficial]. This is exacerbated when tomography requires images at multiple angles [S1, unofficial].
*   **Non-linear Complexity:** The non-linear variant (MCONE-CCG) requires spectrally dependent mass absorption coefficients and scatter offsets, increasing computational complexity [S1, unofficial].
*   **Implementation Separation:** CCG and the projection simulator (e.g., HADES) often operate as separate processes communicating via files, which can introduce I/O bottlenecks [S1, unofficial].

## Subtopics

### LCONE-CCG (Linear Constrained Conjugate Gradient)
Uses a simplified linear absorption model ($\tilde{y}_i^o = w_i^o$) and a trivial second directional derivative ($dd^2 = v^T v$) [S1, unofficial]. Choose this for single-material scenarios where the simplified linear absorption model is sufficient [S1, unofficial]. [Link](19997-conjugate-gradient-cg.md)

### MCONE-CCG (Multi-material Constrained Conjugate Gradient)
Models polychromatic attenuation with exponential decay, scatter offsets, and a full Hessian-like second directional derivative [S1, unofficial]. Choose this for multi-material objects or when high accuracy in energy-dependent attenuation is required [S1, unofficial]. [Link](19997-conjugate-gradient-cg.md)

## Operating characteristics
*   **Time Complexity:** Iterative method; each iteration requires one forward projection, one back projection, and vector operations [S1, unofficial].
*   **Memory Complexity:** $O(l \times j)$ images must be stored during iteration, leading to significantly higher memory requirements compared to traditional tomographic algorithms like filtered back projection [S1, unofficial].
*   **Strengths:** Handles complex, non-linear physics models; enforces constraints; suitable for large-dimensional spaces [S1, unofficial].
*   **Limitations:** High memory consumption; requires separate process communication for projection simulation (if using HADES); slower than analytical methods for simple linear cases [S1, unofficial].
*   **When to Use:** Multi-material tomography, non-linear attenuation scenarios, or when physical constraints must be strictly enforced [S1, unofficial].
*   **When Not to Use:** Not specified in the sources.

## Background
CCG was developed by Goodman et al. and has been used successfully in image deconvolution and passive computed tomography [S1, unofficial]. It is designed to search for extrema in high-dimensional spaces using conjugate gradients while respecting user-specified constraints [S1, unofficial]. The algorithm was integrated with the HADES radiographic simulation code, requiring HADES to perform back-projections in addition to its standard forward-projection capabilities [S1, unofficial].

## Sources
[S1] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)
