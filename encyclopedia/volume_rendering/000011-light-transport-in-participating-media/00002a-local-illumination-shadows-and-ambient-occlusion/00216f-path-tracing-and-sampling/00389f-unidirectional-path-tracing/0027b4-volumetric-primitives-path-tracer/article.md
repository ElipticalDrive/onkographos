# Volumetric-Primitives Path Tracer

Also called: Volumetric-Primitives Radiance Field (VPRF)

## Overview
A forward rendering method for scattering and emissive media that models the scene as a collection of 3D kernel-based volumetric primitives and uses ray tracing to compute light transport, supporting multiple scattering via Next-Event Estimation [S1, unofficial]. Unlike [Volumetric Path Tracing](1863-volumetric-path-tracing.md) which typically relies on voxel grids or implicit fields requiring numerical integration, VPPT provides closed-form analytical solutions for transmittance and free-flight sampling, eliminating Monte Carlo noise for single-scattering events and enabling efficient hardware-accelerated traversal [S1, unofficial]. It maintains 3D volumetric density and integrates physically, preserving reciprocity and avoiding the view-dependent ordering artifacts and popping seen in delta-function approximations like [3D Gaussian Splatting](https://nvlabs.github.io/3dgs/) [S1, unofficial].

## How it works
**Inputs:**
- A set of $N$ volumetric primitives $\{P_i\}_{i=1}^N$ [S1, unofficial].
- For each primitive $P_i$:
  - Spatial density distribution defined by a kernel function $K_i(\mathbf{x})$ (e.g., Gaussian or Epanechnikov) [S1, unofficial].
  - Optical cross-section $\sigma_i$ (peak optical depth scaling) [S1, unofficial].
  - Emission term $Q_i(\omega)$ [S1, unofficial].
  - Phase function $f_{p,i}(\omega' \to \omega)$ [S1, unofficial].
- Camera ray origin $\mathbf{x}_0$ and direction $\omega$ [S1, unofficial].
- Scene bounding volume hierarchy (BVH) built on primitive bounding volumes/shells [S1, unofficial].

**Outputs:**
- Radiance $L(\mathbf{x}_0, \omega)$ along the ray [S1, unofficial].

**Data Structures:**
- **Primitive List:** Array of $N$ primitives. Each primitive stores:
  - Kernel parameters (e.g., mean $\mathbf{c}_i$, covariance $\Sigma_i$ for Gaussian; center and radius for Epanechnikov) [G].
  - Scalar optical cross-section $\sigma_i$ [S1, unofficial].
  - Emission color/vector $Q_i$ [S1, unofficial].
  - Phase function $f_{p,i}$ [S1, unofficial].
  - Bounding volume (box or shell) for acceleration structure [S1, unofficial].
- **Segment List:** Ordered list of ray segments $S_k = [b_{t_{k,0}}, b_{t_{k,1}}]$ resulting from ray-primitive intersection tests [S1, unofficial]. Each segment stores:
  - Start parameter $b_{t_{k,0}}$ and end parameter $b_{t_{k,1}}$ along the ray [S1, unofficial].
  - List of primitive indices overlapping this segment [S1, unofficial].

**Steps:**

1.  **Scene Representation:**
    Define the total extinction coefficient $\mu_t(\mathbf{x})$ at any point $\mathbf{x}$ as the sum of contributions from all primitives:
    $$
    \mu_t(\mathbf{x}) = \sum_{i=1}^{N} \sigma_i K_i(\mathbf{x})
    $$
    where $K_i(\mathbf{x})$ is the normalized kernel function for primitive $i$ [S1, unofficial].

2.  **Ray-Primitive Intersection and Segmentation:**
    Use hardware-accelerated ray tracing (e.g., BVH on OptiX) to find all primitives intersecting the camera ray [S1, unofficial].
    - Collect all entry and exit points (parameters $t$) where the ray enters or leaves any primitive's bounding volume [S1, unofficial].
    - Sort these points to define an ordered sequence of segments $S_k = [b_{t_{k,0}}, b_{t_{k,1}}]$ [S1, unofficial].
    - For each segment $S_k$, identify the set of primitives $\mathcal{I}_k$ that overlap with this interval. Note that a segment may contain 0, 1, or multiple overlapping primitives [S1, unofficial].

3.  **Transmittance Calculation:**
    For each segment $S_k$, calculate the transmittance from the segment start $b_{t_{k,0}}$ to a point $t$ within the segment ($b_{t_{k,0}} \le t \le b_{t_{k,1}}$) [S1, unofficial].
    - Calculate the optical depth $\tau_i(\mathbf{x}_a, \mathbf{x}_b)$ for each primitive $i \in \mathcal{I}_k$ along the ray segment from parameter $a$ to $b$:
      $$
      \tau_i(\mathbf{x}_a, \mathbf{x}_b) = \sigma_i \int_{\max(a, t_{i,0})}^{\min(b, t_{i,1})} K_i(\mathbf{x}_{t'}) dt'
      $$
      where $t_{i,0}$ and $t_{i,1}$ are the ray parameters where the ray enters and exits the support of primitive $i$ [S1, unofficial].
    - The total transmittance for the segment is:
      $$
      T(\mathbf{x}_{b_{t_{k,0}}}, \mathbf{x}_t) = \exp \left( -\sum_{i \in \mathcal{I}_k} \tau_i(\mathbf{x}_{b_{t_{k,0}}}, \mathbf{x}_{\min(t, b_{t_{k,1}})}) \right)
      $$
    - **Closed-form Integration:**
      - For **Gaussian Kernels**, the integral $\int K_i(\mathbf{x}_{t'}) dt'$ can be computed analytically using the error function (erf) [S1, unofficial].
      - For **Epanechnikov Kernels**, which have finite support, the integral is also analytical (polynomial) within the support [S1, unofficial].

4.  **Free-Flight Distance Sampling:**
    Sample a scattering event distance $t$ along the ray proportional to the PDF $p(t) = \mu_t(\mathbf{x}_t)T(\mathbf{x}_0, \mathbf{x}_t)$ [S1, unofficial].
    - **Single Primitive Segment:** If a segment contains only one primitive, use analytical inversion of the cumulative distribution function (CDF) derived from the transmittance formula [S1, unofficial].
    - **Multiple Overlapping Primitives:** If a segment contains multiple primitives, the CDF may not have a simple closed-form inverse. Use numerical root-finding (e.g., Newton-Raphson or bisection) to invert the CDF, or use uniform sampling approximation if precision allows [S1, unofficial].
    - If no scattering event is sampled within the segment, proceed to the next segment [S1, unofficial].

5.  **Radiance Accumulation (Segment-wise):**
    Integrate radiance front-to-back over all segments $k=1 \dots M$:
    $$
    L(\mathbf{x}_0, \omega) = \sum_{k=1}^{M} T^{k-1}(\mathbf{x}_0, \mathbf{x}_t) L_k(\mathbf{x}_{b_{t_{k,0}}}, \omega)
    $$
    where $T^{k-1}$ is the cumulative transmittance from the camera to the start of segment $k$, and $L_k$ is the radiance contributed by segment $S_k$ [S1, unofficial].
    - $L_k$ includes:
      - **Emission:** Direct emission from primitives within the segment [S1, unofficial].
      - **Scattering:** Light scattered into the ray direction from other light paths [S1, unofficial].

6.  **Next-Event Estimation (NEE) for Multiple Scattering:**
    - When a scattering event is sampled at point $\mathbf{x}_s$ within a segment, use Next-Event Estimation to sample direct illumination from light sources [S1, unofficial].
    - Trace a shadow ray to the light source [G].
    - Compute the transmittance from $\mathbf{x}_s$ to the light using the same analytical segment-based transmittance logic [S1, unofficial].
    - Add the estimated radiance to the path contribution [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_kernel_integral(t_a, t_b, center, alpha):
    """Analytical integral of 1D Gaussian kernel K(t) = exp(-alpha * (t - center)^2)."""
    sqrt_alpha = math.sqrt(alpha)
    arg_b = sqrt_alpha * (t_b - center)
    arg_a = sqrt_alpha * (t_a - center)
    return (math.sqrt(math.pi) / (2.0 * sqrt_alpha)) * (math.erf(arg_b) - math.erf(arg_a))

def epanechnikov_kernel_integral(t_a, t_b, center, radius):
    """Analytical integral of Epanechnikov kernel K(t) = 0.75 * (1 - ((t-center)/radius)^2) for |t-center| <= radius."""
    t_min = max(t_a, center - radius)
    t_max = min(t_b, center + radius)
    if t_min >= t_max:
        return 0.0
    u_min = (t_min - center) / radius
    u_max = (t_max - center) / radius
    val = (u_max - u_max**3 / 3.0) - (u_min - u_min**3 / 3.0)
    return 0.75 * radius * val

def compute_optical_depth(primitive, t_a, t_b):
    """Compute optical depth tau_i for primitive i along ray segment [t_a, t_b]."""
    if primitive.kernel_type == 'gaussian':
        kernel_int = gaussian_kernel_integral(t_a, t_b, primitive.center, primitive.alpha)
    elif primitive.kernel_type == 'epanechnikov':
        kernel_int = epanechnikov_kernel_integral(t_a, t_b, primitive.center, primitive.radius)
    else:
        kernel_int = 0.0
    return primitive.sigma * kernel_int

def compute_segment_transmittance(primitive_list, t_start, t_end):
    """T = exp(-sum(tau_i)) for all primitives overlapping the segment."""
    total_tau = 0.0
    for p in primitive_list:
        total_tau += compute_optical_depth(p, t_start, t_end)
    return math.exp(-total_tau)

def sample_scatter_point(t_start, t_end, seg_primitives, T_cumulative, rng):
    """Sample t in [t_start, t_end] proportional to p(t) = mu_t(x(t)) * T(x_0, x(t)) using bisection."""
    def mu_t(t):
        m = 0.0
        for p in seg_primitives:
            if p.kernel_type == 'gaussian':
                m += p.sigma * math.exp(-p.alpha * (t - p.center)**2)
            elif p.kernel_type == 'epanechnikov':
                if abs(t - p.center) <= p.radius:
                    m += p.sigma * 0.75 * (1.0 - ((t - p.center)/p.radius)**2)
        return m

    def cumulative_pdf(t):
        tau = 0.0
        for p in seg_primitives:
            tau += compute_optical_depth(p, t_start, t)
        return T_cumulative * (1.0 - math.exp(-tau))

    target = rng.uniform(0.0, cumulative_pdf(t_end))
    t_low, t_high = t_start, t_end
    for _ in range(40):
        t_mid = (t_low + t_high) / 2.0
        if cumulative_pdf(t_mid) < target:
            t_low = t_mid
        else:
            t_high = t_mid
        if t_high - t_low < 1e-6:
            break
    return (t_low + t_high) / 2.0

def primitive_intersects_ray(p, ray_o, ray_d):
    """Standard AABB intersection returning (t_entry, t_exit) or (None, None). [G]"""
    inv_d = 1.0 / ray_d
    t1 = (p.box_min - ray_o) * inv_d
    t2 = (p.box_max - ray_o) * inv_d
    t_entry = max(min(t1), min(t2))
    t_exit = min(max(t1), max(t2))
    if t_entry > t_exit or t_exit < 0:
        return None, None
    return t_entry, t_exit

def trace_vppt(ray_o, ray_d, t_min, t_max, primitives, rng):
    """Main VPPT rendering function."""
    # 1. Intersection & Segmentation
    events = []
    prim_intersections = {}
    for p in primitives:
        t_entry, t_exit = primitive_intersects_ray(p, ray_o, ray_d)
        if t_entry is not None:
            prim_intersections[p] = (t_entry, t_exit)
            if t_exit > t_min and t_entry < t_max:
                events.append((max(t_entry, t_min), 1))
                events.append((min(t_exit, t_max), -1))
    events.sort(key=lambda x: x[0])

    sorted_t = []
    for t_val, _ in events:
        if not sorted_t or sorted_t[-1] != t_val:
            sorted_t.append(t_val)
    if not sorted_t:
        return 0.0

    segments = []
    for i in range(len(sorted_t) - 1):
        t_s, t_e = sorted_t[i], sorted_t[i+1]
        seg_prims = [p for p, (te, tx) in prim_intersections.items() if te < t_e and tx > t_s]
        segments.append((t_s, t_e, seg_prims))

    # 2. Radiance Accumulation
    total_L = 0.0
    T_cum = 1.0

    for t_start, t_end, seg_prims in segments:
        if t_start >= t_end or not seg_prims:
            continue

        # Sample scatter point for multiple scattering extension [S1, unofficial]
        t_s = sample_scatter_point(t_start, t_end, seg_prims, T_cum, rng)

        # Compute segment radiance L_k
        L_seg = 0.0
        for p in seg_prims:
            if p.kernel_type == 'gaussian':
                int_val = gaussian_kernel_integral(t_start, t_end, p.center, p.alpha)
            elif p.kernel_type == 'epanechnikov':
                int_val = epanechnikov_kernel_integral(t_start, t_end, p.center, p.radius)
            else:
                int_val = 0.0
            L_seg += p.emission * int_val

        # NEE scattering contribution [G]
        # Standard NEE: sample point on light, compute direction to t_s,
        # check visibility, compute transmittance T(t_s, light),
        # add L_light * f_p * cos / pi * T / pdf [G]

        total_L += T_cum * L_seg
        T_seg = compute_segment_transmittance(seg_prims, t_start, t_end)
        T_cum *= T_seg

        # Russian Roulette for path termination [G]
        # if T_cum < threshold: ...

    return total_L
```

**Parameters:**
- **Kernel Types:** Gaussian Kernel (infinite support, smooth, uses erf for transmittance) and Epanechnikov Kernel (finite support, sharper edges, more efficient acceleration structures) [S1, unofficial].
- **Optical Cross-Section ($\sigma_i$):** Controls the density/scattering strength of each primitive [S1, unofficial].
- **Emission ($Q_i$):** Color/intensity of light emitted by the primitive [S1, unofficial].
- **Phase Function ($f_{p,i}$):** Describes scattering directionality (e.g., Henyey-Greenstein) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Gaussian Infinite Support:** Gaussian kernels have infinite support, requiring clipping to a finite radius to avoid evaluating all primitives [S1, unofficial].
- **Overlapping Primitives:** Multiple overlapping primitives in a segment require summing optical depths. The transmittance calculation must correctly handle the sum of integrals, not the integral of sums, if kernels are not normalized to 1 in the same way [G].
- **Numerical Stability:** For very high optical depths, transmittance approaches 0. Use log-transmittance or clamp values to avoid underflow/overflow in exponentiation [G].
- **Degenerate Input:** Primitives with $\sigma_i = 0$ or zero volume should be ignored or handled as empty [G].

## Operating characteristics
- **Time Complexity:** Depends on the number of primitives $N$ and the number of intersections per ray. With BVH acceleration, intersection testing is $O(\log N)$ on average [G]. Transmittance calculation is $O(K)$ per segment where $K$ is the number of overlapping primitives [S1, unofficial]. NEE adds complexity proportional to the number of lights [G].
- **Memory Complexity:** $O(N)$ to store primitive parameters [G]. Significantly lower than voxel grids for high-resolution scenes [S1, unofficial].
- **Measured Performance:** Significantly faster than voxel-based methods due to analytical solutions and compact representation. Epanechnikov kernels offer faster rendering than Gaussian kernels due to finite support and simpler integration [S1, unofficial].
- **Scaling:** Scales well with the number of primitives. Level-of-Detail (LoD) can be implemented by adjusting the number of primitives [S1, unofficial].
- **Strengths:** Noise-free single-scattering results, efficient memory usage, physically based, supports multiple scattering via NEE, avoids popping artifacts [S1, unofficial].
- **Limitations:** Requires careful handling of overlapping primitives. Gaussian kernels require clipping [S1, unofficial].

## Background
Originated from the paper "Don’t Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media" by Meta (2025) [S1, unofficial]. The method addresses the limitations of voxel grids (high memory, noise) and 3D Gaussian Splatting (lack of physical scattering, ordering artifacts) by introducing kernel-based volumetric primitives with closed-form integration. It is used in forward and inverse rendering, tomography, and radiance field optimization [S1, unofficial].

## Sources
[S1] Don’t Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media (2025), https://qiita.com/matumu20/items/67b33681dc97ccbcc849, fetched 2026-10-27 (unofficial)
