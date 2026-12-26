# IADDF Path Tracing

Also called: Backward Path Tracing with DDF, DDF rendering via backward path tracing, DDF-based path tracing, backward path tracer, PathTracePixelDDF

## Overview
IADDF Path Tracing is a Monte Carlo rendering method that solves the classical rendering equation using Intrinsic Appearance Models driven by Probabilistic Directed Distance Fields (PDDF) [S1]. It traces rays backwards from the eye to light sources, utilizing the DDF to find surface intersections and material/illumination fields to compute radiance [S1]. It sets itself apart from siblings like [Single Scattering Volume Rendering with Ray Marching](1532-single-scattering-volume-rendering-with-ray-marching.md) by treating geometry, appearance, and illumination as unified differentiable fields within a stochastic path tracing framework [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Pixel coordinate $u$, Camera $\Pi$ (containing camera position $C_p$ and ray direction) [S1].
*   **Models:**
    *   DDF: Distance function $d(\mathbf{p}, \mathbf{v})$ and sign function $\xi(\mathbf{p}, \mathbf{v})$ [S1].
    *   Appearance: BRDF field $f_B$ and bounce sampler $\Psi$ [S1].
    *   Illumination: Material emission field $ML$ and Environment Light field $EL$ [S1].
*   **Hyper-parameters:** Maximum bounces $n$, Number of Monte Carlo samples $m$ for the first bounce [S1].
*   **Output:** Pixel color $c$ at $u$ [S1].

**Data Structures:**
Geometry, appearance, and illumination are represented entirely by differentiable fields without explicit meshes or voxel grids [S1]. The algorithm stores only the field query interfaces and hyper-parameter values [S1].

**Steps:**
1.  **Camera Ray Initialization:** Get the oriented point $(\mathbf{p}, \mathbf{v})$ for pixel $u$ using camera $\Pi$ [S1]. Although $\mathbf{p}$ may initially be the camera position $C_p$, rendering proceeds by projecting $\mathbf{p}$ along the camera ray to the domain boundary $B$ of the PDDF and using that boundary point as $\mathbf{p}$ [S1].
2.  **Intersection Test:** Check for ray intersection with the scene using the DDF sign function $\xi(\mathbf{p}, \mathbf{v})$ [S1].
    *   If $\xi(\mathbf{p}, \mathbf{v}) < 0.5$, the ray misses local geometry [S1]. Return the environment light value $EL(\mathbf{v})$ [S1].
3.  **Surface Point Computation:** Compute the scene intersection point $\mathbf{q}$ by stepping along the ray:
    $$ \mathbf{q} = \mathbf{p} + d(\mathbf{p}, \mathbf{v})\mathbf{v} $$
    [S1]
4.  **Normal Computation:** Compute the surface normal $\mathbf{n}$ at $\mathbf{q}$ by normalizing the gradient of the distance field:
    $$ \mathbf{n} = \text{Unit}(\nabla_{\mathbf{p}} d(\mathbf{p}, \mathbf{v})) $$
    [S1]
5.  **Emission Query:** Define the outgoing direction $\omega_o$ as the negative view direction: $\omega_o = -\mathbf{v}$ [S1]. Query the material emission field $ML$ at $\mathbf{q}$ for direction $\omega_o$ to get emitted color $c_E$:
    $$ c_E = ML(\mathbf{q}, \omega_o) $$
    [S1]
6.  **First Bounce Sampling:** Iterate $k$ from $1$ to $m$ (the number of MC samples) [S1].
    *   Sample a light direction $\mathbf{v}_n^{(k)}$ from the BRDF sampling distribution $\Psi(\mathbf{q}, \omega_o \mid \mathbf{n})$ [S1].
    *   Define the new incoming direction $\omega_i^{(k)} = -\mathbf{v}_n^{(k)}$ [S1].
    *   Query the BRDF field $f_B$ at $\mathbf{q}$ for incoming direction $\omega_i^{(k)}$ and outgoing direction $\omega_o$ to get reflectance $B$:
        $$ B = f_B(\mathbf{q}, \omega_i^{(k)}, \omega_o) $$
        [S1]
    *   Recursively trace the ray from $\mathbf{q}$ in direction $\mathbf{v}_n^{(k)}$ for 1 bounce to get color $c_k$:
        $$ c_k = B \odot \text{Trace}(\mathbf{q}, \mathbf{v}_n^{(k)}, \ell=1) $$
        [S1]
    *   Compute the Monte Carlo weight $w_k$:
        $$ w_k = \Psi(\mathbf{v}_n^{(k)} \mid \mathbf{q}, \omega_o)^{-1} |\mathbf{n} \cdot \omega_i^{(k)}| $$
        [S1]
7.  **Final Color Accumulation:** Average the contributions and add emission:
    $$ c = c_E + \frac{1}{m} \sum_{k=1}^{m} w_k c_k $$
    [S1]
8.  **Return:** Return $c$ [S1].

**Recursive Trace Function:**
The `Trace(p, v, ℓ)` function handles subsequent bounces [S1].
1.  **Intersection Test:** If $\xi(\mathbf{p}, \mathbf{v}) < 0.5$, return $EL(\mathbf{v})$ [S1].
2.  **Bounce Limit:** If $\ell \ge n$, return $\vec{0}$ [S1].
3.  **Surface Point:** Compute $\mathbf{q} = \mathbf{p} + d(\mathbf{p}, \mathbf{v})\mathbf{v}$ [S1].
4.  **Normal:** Compute $\mathbf{n} = \text{Unit}(\nabla_{\mathbf{p}} d(\mathbf{p}, \mathbf{v}))$ [S1].
5.  **Outgoing Direction:** $\omega_o = -\mathbf{v}$ [S1].
6.  **Emission:** $c_E = ML(\mathbf{q}, \omega_o)$ [S1].
7.  **Sampling:** Sample $\mathbf{v}_n \sim \Psi(\mathbf{q}, \omega_o \mid \mathbf{n})$ [S1].
8.  **Incoming Direction:** $\omega_i = -\mathbf{v}_n$ [S1].
9.  **BRDF:** $B = f_B(\mathbf{q}, \omega_i, \omega_o)$ [S1].
10. **Recursive Call:** $c = B \odot \text{Trace}(\mathbf{q}, \mathbf{v}_n, \ell + 1)$ [S1].
11. **Return:** Return $c_E + \Psi(\mathbf{v}_n \mid \mathbf{q}, \omega_o)^{-1} |\mathbf{n} \cdot \omega_i| c$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(v):
    return math.sqrt(dot(v, v))

def vec_add(a, b):
    return [a[i] + b[i] for i in range(3)]

def vec_scale(s, v):
    return [s * v[i] for i in range(3)]

def vec_mul(a, b):
    return [a[i] * b[i] for i in range(3)]

def PathTracePixelDDF(u, Pi, DDF, Appearance, Illumination, n_max, m_samples):
    """
    u: Pixel coordinate
    Pi: Camera object with GetRay(u) -> (origin, direction)
    DDF: Object with methods d(p, v) and xi(p, v)
    Appearance: Object with methods fB(q, wi, wo) and sample_vn(q, wo, n) -> (vn, pdf)
    Illumination: Object with methods ML(q, wo) and EL(v)
    n_max: Maximum bounces
    m_samples: Number of MC samples for first bounce
    """
    # 1. Camera Ray Initialization
    origin, v = Pi.GetRay(u)
    # [G] Project origin along v to domain boundary B of PDDF
    p = origin  # Initialized to boundary point as per [S1]
    
    # 2. Intersection Test
    if DDF.xi(p, v) < 0.5:
        return Illumination.EL(v)
    
    # 3. Surface Point Computation
    dist = DDF.d(p, v)
    q = vec_add(p, vec_scale(dist, v))
    
    # 4. Normal Computation
    # [G] Computes ∇_p d(p, v) via standard differentiation or finite differences
    grad_d = DDF.gradient_d(p, v)
    n = vec_scale(1.0 / norm(grad_d), grad_d)
    
    # 5. Emission Query
    wo = vec_scale(-1.0, v)
    cE = Illumination.ML(q, wo)
    
    c_total = [0.0, 0.0, 0.0]
    
    # 6. First Bounce Sampling
    for k in range(m_samples):
        # Sample light direction
        vn, pdf_vn = Appearance.sample_vn(q, wo, n)
        
        # Incoming direction
        wi = vec_scale(-1.0, vn)
        
        # Query BRDF
        B = Appearance.fB(q, wi, wo)
        
        # Recursive Trace
        ck = vec_mul(B, Trace(q, vn, 1, DDF, Appearance, Illumination, n_max))
        
        # Weight
        dot_prod = abs(dot(n, wi))
        w_k = (1.0 / pdf_vn) * dot_prod
        
        c_total = vec_add(c_total, vec_scale(w_k, ck))
        
    c = vec_add(cE, vec_scale(1.0 / m_samples, c_total))
    return c

def Trace(p, v, l, DDF, Appearance, Illumination, n_max):
    # 1. Intersection Test
    if DDF.xi(p, v) < 0.5:
        return Illumination.EL(v)
    
    # 2. Bounce Limit
    if l >= n_max:
        return [0.0, 0.0, 0.0]
    
    # 3. Surface Point
    dist = DDF.d(p, v)
    q = vec_add(p, vec_scale(dist, v))
    
    # 4. Normal
    # [G] Computes ∇_p d(p, v) via standard differentiation or finite differences
    grad_d = DDF.gradient_d(p, v)
    n = vec_scale(1.0 / norm(grad_d), grad_d)
    
    # 5. Outgoing Direction
    wo = vec_scale(-1.0, v)
    
    # 6. Emission
    cE = Illumination.ML(q, wo)
    
    # 7. Sampling
    vn, pdf_vn = Appearance.sample_vn(q, wo, n)
    
    # 8. Incoming Direction
    wi = vec_scale(-1.0, vn)
    
    # 9. BRDF
    B = Appearance.fB(q, wi, wo)
    
    # 10. Recursive Call
    c_rec = vec_mul(B, Trace(q, vn, l + 1, DDF, Appearance, Illumination, n_max))
    
    # 11. Return
    dot_prod = abs(dot(n, wi))
    weight = (1.0 / pdf_vn) * dot_prod
    return vec_add(cE, vec_scale(weight, c_rec))
```

**Parameters:**
*   $n$: Maximum bounces. Hyper-parameter limiting recursion depth [S1].
*   $m$: Number of MC samples. Hyper-parameter for the number of Monte Carlo samples taken for the first bounce [S1].

**Edge Cases and Pitfalls:**
*   **Efficiency:** Only multiple Monte Carlo samples are used for the first bounce because contributions from subsequent bounces often fall off quickly [S1].
*   **Camera Ray Initialization:** The initial point $\mathbf{p}$ may be the camera position, but rendering proceeds by projecting $\mathbf{p}$ along the camera ray to the domain boundary $B$ of the PDDF and using that boundary point as $\mathbf{p}$ [S1].
*   **Sign Function Threshold:** The intersection test uses $\xi(\mathbf{p}, \mathbf{v}) < 0.5$ as the condition for "no intersection" or "miss" [S1].

## Operating characteristics
*   **Strengths:** Excellent generality in scene descriptions, relative simplicity of implementation, lack of statistical bias (zero error in expectation), and natural handling of reflections, shadows, and glowing objects [S1].
*   **Limitations:** Slow convergence depending on the algorithm and scene, leading to image noise [S1].

## Background
IADDF Path Tracing originates from the work on Probabilistic Directed Distance Fields (PDDF) for ray-based shape representations [S1]. It was introduced as a method to leverage differentiable fields for geometry, appearance, and illumination in a unified rendering framework [S1]. The term "backward" refers to rays starting from the camera and bouncing to a light source, which is the reverse of physical light propagation [S1].

## Sources
[S1] Probabilistic Directed Distance Fields for Ray-Based Shape Representations, https://doi.org/10.1109/tpami.2025.3594225, fetched 2026-10-29
