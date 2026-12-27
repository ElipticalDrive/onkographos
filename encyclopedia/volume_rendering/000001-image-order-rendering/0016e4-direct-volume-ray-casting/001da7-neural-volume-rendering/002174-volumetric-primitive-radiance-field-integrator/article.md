# Volumetric Primitive Radiance Field Integrator
## Overview
The Volumetric Primitive Radiance Field Integrator is a path-tracing method for rendering volumetric scenes represented by ellipsoidal primitives using Gaussian or Epanechnikov kernels for density and spherical harmonics for emission [S1, unofficial]. It differs from standard neural volume rendering methods like [NeRF Volumetric Rendering (Coarse/Fine Sampling)](979-nerf-volumetric-rendering-coarse-fine-sampling.md) by explicitly modeling the scene geometry as a collection of analytic ellipsoids rather than implicit neural fields, allowing for exact intersection tests [S1, unofficial]. It serves as the foundational integrator for the [Volumetric Primitive Tomography Integrator](2542-volumetric-primitive-tomography-integrator.md) and [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md), providing the core ray-primitive interaction and differentiable radiance accumulation logic [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A scene containing ellipsoidal primitives, each defined by a center, rotation matrix, scale, opacity, density kernel parameters, and spherical harmonic (SH) coefficients for emission [S1, unofficial]. A camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
*   **Output:** Accumulated radiance $\mathbf{L}$ (primal mode) or differential radiance $\delta \mathbf{L}$ (adjoint mode) [S1, unofficial].

**Data Structures:**
*   **Ellipsoid Primitive:**
    *   `center`: $\mathbf{c} \in \mathbb{R}^3$ (position).
    *   `rot`: $R \in \mathbb{R}^{3 \times 3}$ (rotation matrix).
    *   `scale`: $\mathbf{s} \in \mathbb{R}^3$ (axis lengths).
    *   `opacity`: $\alpha_{max} \in [0, 1]$ (maximum opacity at peak).
    *   `density_kernel`: Type ('gaussian' or 'epanechnikov') and parameters.
    *   `sh_coeffs`: Array of coefficients for spherical harmonics emission.
*   **Integrator State (per ray):**
    *   `L`: Radiance accumulator, initialized to 0.
    *   `δL`: Differential radiance accumulator, initialized to 0.
    *   `β`: Path throughput, initialized to 1.0.
    *   `depth`: Integer counter, initialized to 0.
    *   `active`: Boolean mask indicating valid rays.

**Parameters:**
*   `kernel_type`: String, either `'gaussian'` or `'epanechnikov'` [S1, unofficial].
*   `max_depth`: Integer. Maximum path depth. `-1` indicates no limit (mapped to `0xFFFFFFFF` internally) [S1, unofficial].
*   `rr_depth`: Integer. Minimum path depth before enabling Russian Roulette. `-1` indicates no limit (mapped to `0xFFFFFFFF`) [S1, unofficial].
*   `use_rr`: Boolean. Whether to use Russian Roulette. Derived from `rr_depth >= 0` and (`rr_depth < max_depth` or `max_depth == -1`) [S1, unofficial].
*   `srgb_primitives`: Boolean. If true, converts sRGB radiance to linear space at the end [S1, unofficial].

**Formulas:**
1.  **Ellipsoid Intersection:**
    Transform ray origin $\mathbf{o}$ and direction $\mathbf{d}$ into the ellipsoid's local coordinate system:
    $$ \mathbf{o}' = R^T (\mathbf{o} - \mathbf{c}) / \mathbf{s} $$
    $$ \mathbf{d}' = R^T \mathbf{d} / \mathbf{s} $$
    Solve quadratic equation $|\mathbf{o}' + t\mathbf{d}'|^2 = 1$ for $t$ [G]. The closest positive $t$ is the intersection distance [G].
2.  **Peak Location and Density:**
    The peak of the kernel along the ray occurs at:
    $$ t_{peak} = -\frac{\mathbf{o}' \cdot \mathbf{d}'}{|\mathbf{d}'|^2} $$
    The position at peak is $\mathbf{p}_{peak} = \mathbf{o} + t_{peak}\mathbf{d}$ [G].
    The density $\sigma$ is evaluated at $\mathbf{p}_{peak}$ based on the kernel type [G].
3.  **Transmission:**
    $$ T = 1.0 - \min(\alpha_{max} \cdot \sigma(\mathbf{p}_{peak}), 0.9999) $$
    The clamp at 0.9999 prevents numerical instability when $1.0 - 1.0$ is computed [S1, unofficial].
4.  **Spherical Harmonics Emission:**
    Evaluate SH basis functions $\mathbf{Y}(\mathbf{d})$ for the viewing direction $\mathbf{d}$ [G].
    Compute $sh\_degree = \sqrt{sh\_coeffs.shape[0] / 3 - 1}$ [S1, unofficial].
    $$ \mathbf{e} = \max(\mathbf{Y}(\mathbf{d}) \cdot \mathbf{sh\_coeffs} + 0.5, 0.0) $$
    The addition of 0.5 and clamping handles potential negative values from SH evaluation [S1, unofficial].
5.  **Local Contribution:**
    $$ \mathbf{L}_e = \beta \cdot (1.0 - T) \cdot \mathbf{e} $$
6.  **Indirect Radiance (Adjoint Mode):**
    $$ \mathbf{L}_{r\_ind} = \mathbf{L} \cdot \frac{T}{\text{detach}(T)} $$
7.  **Total Local Contribution:**
    $$ \mathbf{L}_o = \mathbf{L}_e + \mathbf{L}_{r\_ind} $$
    Finite values are selected: $\mathbf{L}_o = \text{select}(\text{active} \land \text{isfinite}(\mathbf{L}_o), \mathbf{L}_o, 0.0)$ [S1, unofficial].

**Algorithm Steps:**
1.  **Initialize:** Set `max_depth` to `0xFFFFFFFF` if `-1`. Set `rr_depth` to `0xFFFFFFFF` if `-1`. Determine `use_rr` if `rr_depth >= 0` and (`rr_depth < max_depth` or `max_depth == -1`) [S1, unofficial]. Initialize `L=0`, `δL=0`, `β=1.0`, `depth=0`, `active=True` [S1, unofficial].
2.  **Loop while active:**
    a.  **Intersect:** Perform ray intersection with the scene using `scene.ray_intersect` with flags `All | BackfaceCulling` [S1, unofficial]. Use coherent intersection for `depth == 0` [S1, unofficial].
    b.  **Filter:** Update `active` mask: `active &= si.is_valid() & (si.shape.shape_type() == Ellipsoids)` [S1, unofficial].
    c.  **Evaluate:** For active rays, compute `transmission` using `eval_transmission` and `emission` using `eval_sh_emission` [S1, unofficial].
    d.  **Clamp Emission:** Set `Le[~isfinite(Le)] = 0.0` [S1, unofficial].
    e.  **Accumulate Radiance:**
        *   If primal mode: `L[active] = L + Le` [S1, unofficial].
        *   If adjoint mode: `L[active] = L - Le` [S1, unofficial].
    f.  **Update Throughput:** `β[active] *= transmission` [S1, unofficial].
    g.  **Spawn New Ray:** Update ray origin to avoid self-intersection: `ray.o[active] = si.p + ray.d * 1e-4` [S1, unofficial].
    h.  **Compute Indirect (Adjoint):** If adjoint mode, compute `Lr_ind = L * transmission / detach(transmission)` [S1, unofficial].
    i.  **Compute Local Contribution:** `Lo = Le + Lr_ind` [S1, unofficial]. Select finite values: `Lo = select(active & isfinite(Lo), Lo, 0.0)` [S1, unofficial].
    j.  **Propagate Gradients:**
        *   If Backward: `backward_from(δL * Lo)` [S1, unofficial].
        *   If Forward: `δL += forward_to(Lo)` [S1, unofficial].
    k.  **Update State:** `active &= si.is_valid()`, `depth[active] += 1` [S1, unofficial].
    l.  **Kill Paths:** `β_max = max(β)`. `active &= (β_max > 0.01)` [S1, unofficial].
    m.  **Russian Roulette:** If `primal` and `use_rr`:
        *   `rr_prob = max(β_max, 0.1)`.
        *   `rr_active = (depth >= rr_depth) & (β_max < 0.1)` [S1, unofficial].
        *   `β[rr_active] *= 1.0 / rr_prob`.
        *   `rr_continue = sample() < rr_prob`.
        *   `active &= rr_continue`.
    n.  **Limit Depth:** `active &= depth < max_depth` [S1, unofficial].
3.  **Finalize:** If `srgb_primitives` is true, convert `L` to linear space [S1, unofficial]. Return `L` if primal, else `δL` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

# Standard vectorized operations assumed available or defined as follows:
def zeros_like(x): return np.zeros_like(x)
def ones_like(x): return np.ones_like(x)
def any(x): return np.any(x)
def isfinite(x): return np.isfinite(x)
def select(cond, x, y): return np.where(cond, x, y)
def detach(x): return x.copy() # Standard autodiff detach
def backward_from(x): pass # Standard autodiff backward pass
def forward_to(x): return x # Standard autodiff forward pass
def maximum(x, y): return np.maximum(x, y)
def uniform(shape): return np.random.uniform(size=shape)
def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def render_volprim_rf(scene, rays, max_depth=-1, rr_depth=-1, kernel_type='gaussian', srgb_primitives=True):
    # Initialize parameters
    if max_depth == -1: max_depth = 0xFFFFFFFF
    if rr_depth == -1: rr_depth = 0xFFFFFFFF
    use_rr = (rr_depth >= 0) and ((rr_depth < max_depth) or (max_depth == -1))
    
    # Initialize state
    L = zeros_like(rays.origin)
    dL = zeros_like(rays.origin)
    beta = ones_like(rays.origin)
    depth = zeros_like(rays.origin, dtype=int)
    active = ones_like(rays.origin, dtype=bool)
    
    while any(active):
        # Ray intersection
        si = scene.ray_intersect(rays, flags='All | BackfaceCulling', coherent=(depth == 0))
        
        # Filter for ellipsoids
        is_valid = si.is_valid()
        is_ellipsoid = (si.shape_type == 'Ellipsoids')
        active = active & is_valid & is_ellipsoid
        
        if not any(active):
            break
            
        # Evaluate transmission and emission
        transmission = eval_transmission(si, rays, kernel_type)
        emission = eval_sh_emission(si, rays.direction)
        
        # Clamp infinite emission values
        emission[~isfinite(emission)] = 0.0
        
        # Compute local contribution Le = beta * (1 - transmission) * emission
        Le = beta * (1.0 - transmission) * emission
        
        # Update radiance accumulator
        L[active] = L[active] + Le[active]
        
        # Update path throughput
        beta[active] = beta[active] * transmission[active]
        
        # Spawn new ray origin to avoid self-intersection
        rays.origin[active] = si.p[active] + rays.direction[active] * 1e-4
        
        # Compute indirect radiance for adjoint mode
        Lr_ind = L * transmission / detach(transmission)
        Lo = Le + Lr_ind
        Lo = select(active & isfinite(Lo), Lo, 0.0)
        
        # Propagate gradients (depends on active autodiff mode) [G]
        if is_grad_enabled():
            backward_from(dL * Lo)
        else:
            dL = dL + forward_to(Lo)
        
        # Update active mask and depth
        active = active & si.is_valid()
        depth[active] = depth[active] + 1
        
        # Kill paths with insignificant contribution
        beta_max = np.max(beta)
        active = active & (beta_max > 0.01)
        
        # Russian Roulette
        if use_rr:
            rr_prob = maximum(beta_max, 0.1)
            rr_active = (depth >= rr_depth) & (beta_max < 0.1)
            if any(rr_active):
                beta[rr_active] = beta[rr_active] / rr_prob
                rr_continue = uniform(rr_active.shape) < rr_prob [G]
                active = active & rr_continue
        
        # Limit recursion depth
        active = active & (depth < max_depth)
        
    # Convert to linear space if needed
    if srgb_primitives:
        L = srgb_to_linear(L)
        
    return L

def eval_transmission(si, rays, kernel_type):
    center = si.primitive.center
    rot = si.primitive.rot
    scale = si.primitive.scale
    opacity = si.primitive.opacity
    
    o_local = rot.T @ (rays.origin - center) / scale
    d_local = rot.T @ rays.direction / scale
    
    t_peak = -np.dot(o_local, d_local) / np.dot(d_local, d_local)
    p_peak = rays.origin + t_peak * rays.direction
    
    if kernel_type == 'gaussian':
        density = np.exp(-0.5 * np.dot(p_peak, p_peak))
    else:
        density = np.maximum(0.0, 1.0 - np.dot(p_peak, p_peak))
        
    transmission = 1.0 - np.minimum(opacity * density, 0.9999)
    return transmission

def eval_sh_emission(si, direction):
    sh_coeffs = si.primitive.sh_coeffs
    sh_degree = int(np.sqrt(sh_coeffs.shape[0] / 3 - 1))
    sh_basis = sh_eval(direction, sh_degree)
    emission = np.sum(sh_basis * sh_coeffs, axis=-1)
    return np.maximum(emission + 0.5, 0.0)

def sh_eval(direction, degree):
    # Standard spherical harmonics basis evaluation [G]
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    # Simplified basis for demonstration; full implementation requires standard SH tables [G]
    return np.stack([1.0, x, y, z], axis=-1) # Placeholder for full SH basis [G]
```
## Subtopics

### [Volumetric Primitive Tomography Integrator](2542-volumetric-primitive-tomography-integrator.md)
A simplified rendering method for volumetric primitives that accounts exclusively for absorption, ignoring scattering and emission. It is designed for tomography applications where the goal is to visualize density or attenuation rather than photometric appearance. Unlike its sibling [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md), which handles scattering media, this integrator treats the volume as a purely absorbing medium.

### [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md)
A path tracing method for rendering scattering and emissive media represented by mixtures of kernel-based volumetric primitives. It modifies standard volumetric path tracing by replacing medium interaction routines with primitive-specific transmittance evaluation, free-flight distance sampling, and albedo evaluation. It distinguishes itself from its sibling, the Volumetric Primitive Tomography Integrator, by supporting scattering and emissive media via multiple importance sampling with PDF balancing, whereas the tomography integrator integrates density with no scattering.

### [Epanechnikov Kernel Volumetric Primitive](4009-epanechnikov-kernel-volumetric-primitive.md)
A spatially bounded volumetric primitive used in neural volume rendering to model density fields with sharp edges and compact support. Unlike Gaussian primitives which have infinite support, the Epanechnikov kernel generates compact "shells" that enable more efficient acceleration structures and faster rendering, particularly for modeling sharp boundaries. It serves as a physically-based alternative to splatting methods, allowing integration into radiative transfer engines for scattering and emissive media. It builds on [Volumetric Primitive Radiance Field Integrator](2536-volumetric-primitive-radiance-field-integrator.md) and differs from [Volumetric Primitive Tomography Integrator](2542-volumetric-primitive-tomography-integrator.md), [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md), and [Primitive Volume Rendering](22721-primitive-volume-rendering.md) by using finite-support kernels for direct ray-casting.

### [Primitive Volume Rendering](22721-primitive-volume-rendering.md)
A physically-based volume rendering technique that represents a volumetric scene as a collection of localized volumetric primitives, each defined by a density kernel, weight, emission, and phase function. The method naturally decomposes into different frequency bands and is orientation-selective, maximizing rendering speed and compression without requiring new pyramid levels for level-of-detail (LOD). It builds on [Volumetric Primitive Radiance Field Integrator](2536-volumetric-primitive-radiance-field-integrator.md) and differs from [Volumetric Primitive Tomography Integrator](2542-volumetric-primitive-tomography-integrator.md), [Volumetric Primitive PRB Integrator](2543-volumetric-primitive-prb-integrator.md), and [Epanechnikov Kernel Volumetric Primitive](4009-epanechnikov-kernel-volumetric-primitive.md) by using explicit segment-based radiative transfer with orientation-selective Gabor fields.

## Operating characteristics
*   **Time Complexity:** Depends on the number of primitives intersected per ray and the path depth [G]. Each intersection requires solving a quadratic equation and evaluating SH coefficients [G].
*   **Memory Complexity:** Proportional to the number of primitives and the size of their SH coefficient arrays [G].
*   **Strengths:** Exact intersection tests for ellipsoids allow for efficient culling. Compact support kernels (Epanechnikov) can reduce the number of primitives to evaluate per ray [G]. Differentiable rendering enables gradient-based optimization of primitive parameters [S1, unofficial].
*   **Limitations:** Path tracing can be noisy for complex scenes with high dynamic range. Russian Roulette is required to manage path lengths [G].
*   **When to use:** When the scene can be accurately represented by a collection of ellipsoidal primitives and differentiable rendering is required [S1, unofficial].
*   **When not to use:** For scenes with complex, non-ellipsoidal geometry that cannot be well-approximated by primitives [S1, unofficial].

## Background
The Volumetric Primitive Radiance Field Integrator is part of the `volprim` library developed by Meta Platforms, Inc. [S1, unofficial]. It is designed to work with Mitsuba and Dr.Jit for differentiable rendering [S1, unofficial]. The method was introduced in the context of optimizing volumetric primitive assets for rendering, allowing for the optimization of primitive parameters (position, rotation, scale, opacity, emission) to match target images [S1, unofficial].

## Sources
[S1] facebookresearch/volumetric_primitives, https://github.com/facebookresearch/volumetric_primitives, fetched 2026-10-26 (unofficial)
