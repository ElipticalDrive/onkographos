# Robust Iso-surface Rendering via Bisection and Newton Refinement

Also called: Bisection and Regula-Falsi Iso-surface Intersection, Iso-surface Volume Rendering, Isosurface Raycasting with Binary Search, Similarity Map Rendering, bisection trace with Newton refinement, isoray rendering pipeline

## Overview
This method renders volumetric similarity maps or implicit functions by finding the precise intersection of rays with an iso-surface defined by a threshold value, rather than calculating opacity at discrete sampling locations [S1][S2, unofficial]. It distinguishes itself from sibling methods by combining a guaranteed-convergence bisection phase with a fast-convergence Regula-Falsi (false position) phase, followed by optional Newton refinement to achieve sub-pixel accuracy [S2, S3, unofficial]. Unlike Marching Cubes, the iso-surface location is uniquely defined and independent of the viewing transform, avoiding ambiguity when multiple triangles lie in the same voxel cube [S2, unofficial].

## How it works
**Inputs:**
- Implicit function $f(\mathbf{p})$ returning value and optional gradient [S3, unofficial].
- Iso-value threshold $\tau$ [S1][S2, unofficial].
- Camera parameters (eye, target, field of view, projection type) [S3, unofficial].
- Bounding box of the volume $[\mathbf{lo}, \mathbf{hi}]$ [S3, unofficial].
- Parameters: `max_depth` (max ray length), `threshold` (early termination), `newton_iter` (default 3) [S3, unofficial].

**Outputs:**
- Hit positions $\mathbf{p}_{hit}$, hit parameters $t$, surface normals $\mathbf{n}$, and depth values per pixel [S3, unofficial].

**Data Structures:**
- **Ray:** Origin $\mathbf{o}$, direction $\mathbf{d}$ (normalized) [S3, unofficial].
- **AABB:** Axis-Aligned Bounding Box defined by $\mathbf{aabb\_lo}$ and $\mathbf{aabb\_hi}$, expanded by a margin (typically 1% of bounds size) [S3, unofficial].
- **TraceResult:** Contains `position` (N,3), `t` (N,), `hit` (bool mask), `normal` (N,3) [S3, unofficial].
- **Inclusion Function:** `GradientInclusion` or `AffineInclusion` used to bound function values during traversal [S3, unofficial].

**Steps:**

1.  **Camera and Ray Generation:**
    Compute camera parameters. For perspective projection, generate rays using field of view `fov_deg` (default 60.0). For parallel projection, generate rays using extent derived from `half_diag` [S3, unofficial].

2.  **Coarse Traversal (AABB Culling):**
    Define AABB bounds with a 1% margin:
    $$ \text{margin} = (\mathbf{hi} - \mathbf{lo}) \times 0.01 $$
    $$ \mathbf{aabb\_lo} = \mathbf{lo} - \text{margin} $$
    $$ \mathbf{aabb\_hi} = \mathbf{hi} + \text{margin} $$
    Perform ray-AABB intersection to get $t_{min}, t_{max}$ and a hit mask [S3, unofficial].

3.  **Interval Initialization (Unit Cell Sampling):**
    To ensure continuity and avoid missing details, sample data at the intersection points of rays with a unit cell consisting of eight voxels [S2, unofficial]. This reduces the initial re-sampling to a 2D function, which is more than twice as fast as 3D re-sampling for tri-linear interpolation [S2, unofficial].
    Identify an initial interval $[k_1, k_2]$ along the ray where the function values bracket the iso-value $\tau$ (i.e., $(f(k_1) - \tau)(f(k_2) - \tau) < 0$) [S2, unofficial]. The initial distance $k_2 - k_1$ must be chosen carefully: too small increases time; too large may miss details [S2, unofficial].

4.  **Bisection Phase:**
    Use bisection to narrow the interval $[k_1, k_2]$ to a smaller interval $[k_3, k_4]$ close to the root. Bisection guarantees convergence and avoids division operations, providing a speed advantage [S2, unofficial].
    $$ k_{mid} = \frac{k_1 + k_2}{2} $$
    Update $k_1$ or $k_2$ based on the sign of $f(k_{mid}) - \tau$ until the interval width is below a threshold suitable for Regula-Falsi [S2, unofficial].

5.  **Regula-Falsi Refinement:**
    Apply the Regula-Falsi method to converge rapidly to the intersection point $t_{hit}$ within the small interval $[k_3, k_4]$ [S2, unofficial].
    Calculate the interpolation factor $f$:
    $$ f = \frac{\tau - f(k_3)}{f(k_4) - f(k_3)} $$
    Calculate the new depth:
    $$ t_{new} = k_3 + (k_4 - k_3) \times f $$
    Update the interval endpoints $k_3, k_4$ to bracket the root and repeat until the distance between $k_3$ and $k_4$ is below the maximum allowed distance (accuracy trade-off) [S2, unofficial].

6.  **Newton Refinement (Optional):**
    Apply Newton's method to the found $t_{hit}$ for sub-pixel accuracy [S1][S3, unofficial].
    $$ t_{new} = t_{old} - \frac{g(t_{old})}{g'(t_{old})} $$
    where $g(t) = f(\mathbf{o} + t\mathbf{d}) - \tau$ and $g'(t) = \nabla f(\mathbf{p}) \cdot \mathbf{d}$ [S1][S3, unofficial]. Repeat for `newton_iter` (default 3) steps [S3, unofficial].

7.  **Gradient Calculation:**
    Calculate true surface gradients at the final hit location for shading [S2, unofficial].
    If the function provides an analytic gradient, use it. Otherwise, compute normals via centered difference:
    $$ \mathbf{n} = \frac{\mathbf{grad}}{\max(\|\mathbf{grad}\|, 10^{-12})} $$
    where $\mathbf{grad}$ is computed using 6 evaluations per point with step $h=10^{-5}$ [S3, unofficial]. Clamp norms to $10^{-12}$ to prevent division by zero [S3, unofficial].

8.  **Shading and Compositing:**
    Shade the point using the Phong shading model (or Lambertian) with a shadow ray towards the light source [S1][S3, unofficial].
    Blend the surface color onto the output buffer using forward compositing [S1].
    Continue raycasting until an early ray termination threshold is reached or `max_depth` is exceeded [S1][S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def robust_iso_surface_render(f, bounds, camera_params, tau, max_depth=100.0, newton_iter=3):
    """
    Render iso-surface using bisection and Newton refinement.
    
    Args:
        f: Implicit function f(pos) -> (val, grad_or_None)
        bounds: (lo, hi) tuple of (3,) arrays
        camera_params: dict with 'eye', 'target', 'fov_deg', 'projection'
        tau: iso-value threshold
        max_depth: maximum ray length
        newton_iter: number of Newton refinement steps
        
    Returns:
        result: TraceResult object with position, t, hit, normal
    """
    # 1. Camera Setup
    if camera_params['projection'] == 'perspective':
        rays_o, rays_d = generate_rays(camera_params['eye'], camera_params['target'], 
                                       camera_params['fov_deg'], 'perspective')
    else:
        half_diag = np.linalg.norm(bounds[1] - bounds[0]) / 2
        rays_o, rays_d = generate_rays(camera_params['eye'], camera_params['target'], 
                                       half_diag * 1.1, 'parallel')
        
    # 2. AABB Culling
    margin = (bounds[1] - bounds[0]) * 0.01
    aabb_lo = bounds[0] - margin
    aabb_hi = bounds[1] + margin
    t_min, t_max, hit_mask = ray_aabb_intersect(rays_o, rays_d, aabb_lo, aabb_hi)
    
    # Filter rays that don't hit AABB
    valid_rays = hit_mask & (t_min < max_depth)
    rays_o = rays_o[valid_rays]
    rays_d = rays_d[valid_rays]
    t_min = t_min[valid_rays]
    t_max = t_max[valid_rays]
    
    # 3. Coarse Search & Bisection/Regula-Falsi
    # Note: In practice, this is done per-ray or in batches. 
    # Here we outline the logic for a single ray.
    
    results_positions = []
    results_t = []
    results_hit = []
    results_normal = []
    
    for i in range(len(rays_o)):
        o = rays_o[i]
        d = rays_d[i]
        
        # Find initial bracketing interval [k1, k2]
        # Strategy: Sample at unit cell intersections or step through volume
        # until sign change is found.
        k1, k2 = find_bracketing_interval(o, d, f, tau, bounds, max_depth)
        
        if k1 is None:
            results_hit.append(False)
            continue
            
        # Bisection to narrow interval
        k3, k4 = bisection_narrow(k1, k2, f, tau, tolerance=1e-3)
        
        # Regula-Falsi for fast convergence
        t_hit = regula_falsi(k3, k4, f, tau, tolerance=1e-5)
        
        # Newton Refinement
        p_hit = o + t_hit * d
        for _ in range(newton_iter):
            val, grad = f(p_hit)
            if grad is None:
                break
            g = val - tau
            g_prime = np.dot(grad, d)
            if abs(g_prime) < 1e-12:
                break
            t_hit = t_hit - g / g_prime
            p_hit = o + t_hit * d
            
        # Calculate Normal
        val, grad = f(p_hit)
        if grad is not None:
            norms = np.linalg.norm(grad)
            if norms > 1e-12:
                normal = grad / norms
            else:
                normal = centered_difference_normals(f, np.array([p_hit]))[0]
        else:
            normal = centered_difference_normals(f, np.array([p_hit]))[0]
            
        results_positions.append(p_hit)
        results_t.append(t_hit)
        results_hit.append(True)
        results_normal.append(normal)
        
    # Construct result object
    if results_hit:
        return TraceResult(
            position=np.array(results_positions),
            t=np.array(results_t),
            hit=np.array(results_hit),
            normal=np.array(results_normal)
        )
    else:
        return TraceResult(
            position=np.empty((0, 3)),
            t=np.empty((0,)),
            hit=np.array([], dtype=bool),
            normal=np.empty((0, 3))
        )

def find_bracketing_interval(o, d, f, tau, bounds, max_depth):
    """Find k1, k2 such that f(o+k1*d) and f(o+k2*d) bracket tau."""
    # Simplified: Step through volume or use hierarchical culling
    # For this example, we assume a coarse step finds the entry
    # In real implementation, use the acceleration structure from parent article
    k1 = 0.0
    k2 = 0.1 # Initial small step
    val1 = f(o + k1 * d)[0] - tau
    val2 = f(o + k2 * d)[0] - tau
    
    # Expand interval until sign change
    while val1 * val2 > 0 and k2 < max_depth:
        k1 = k2
        k2 = k2 * 2 # Exponential search
        val1 = val2
        val2 = f(o + k2 * d)[0] - tau
        
    if k2 >= max_depth:
        return None, None
    return k1, k2

def bisection_narrow(k1, k2, f, tau, tolerance):
    """Narrow interval using bisection."""
    while (k2 - k1) > tolerance:
        mid = (k1 + k2) / 2
        val_mid = f(o + mid * d)[0] - tau # Note: o, d assumed available in scope or passed
        val1 = f(o + k1 * d)[0] - tau
        if val1 * val_mid < 0:
            k2 = mid
        else:
            k1 = mid
    return k1, k2

def regula_falsi(k1, k2, f, tau, tolerance):
    """Refine using Regula-Falsi."""
    while (k2 - k1) > tolerance:
        val1 = f(o + k1 * d)[0] - tau
        val2 = f(o + k2 * d)[0] - tau
        # f = (tau - val1_at_k1) / (val2_at_k2 - val1_at_k1)
        # depth = k1 + (k2 - k1) * f
        # Rearranging: t_new = (k1*val2 - k2*val1) / (val2 - val1)
        t_new = (k1 * val2 - k2 * val1) / (val2 - val1)
        
        val_new = f(o + t_new * d)[0] - tau
        if val1 * val_new < 0:
            k2 = t_new
        else:
            k1 = t_new
    return (k1 + k2) / 2
```

## Subtopics

### [Newton Refinement](1346-newton-refinement.md)
Newton Refinement is an optional post-processing step applied after the bisection phase of robust iso-surface rendering to achieve sub-pixel hit-point accuracy. It improves the precision of the intersection point $t$ found by the bisection tracer by iteratively applying Newton's method using directional derivatives. Unlike the bisection method, which guarantees convergence within a bounded interval but may leave a residual error proportional to the voxel size or iteration limit, Newton Refinement converges quadratically near the root, reducing the error significantly with few iterations.

## Operating characteristics
- **Time Complexity:** The bisection phase is $O(\log(1/\epsilon))$ where $\epsilon$ is the target interval width. Regula-Falsi converges superlinearly, often requiring fewer iterations than bisection once the interval is small. Newton refinement adds $O(1)$ iterations with quadratic convergence.
- **Memory Complexity:** $O(N)$ for storing ray and hit data, where $N$ is the number of pixels.
- **Performance:** Processing time for post-processing (bilateral solver) is 0.4 seconds for a $256^3$ volume and 5.3 seconds for a $512^3$ volume on an Intel i7-8700K [S1]. Sampling at unit cell boundaries is more than twice as fast as 3D re-sampling for tri-linear interpolation [S2, unofficial].
- **Strengths:** Guarantees convergence (bisection), fast convergence (Regula-Falsi), sub-pixel accuracy (Newton), unique surface definition independent of view [S1][S2, unofficial].
- **Limitations:** Requires continuous function evaluation; discontinuous derivatives at voxel boundaries can cause issues for iterative search if not handled by unit cell sampling [S2, unofficial].

## Background
The method originates from the need to visualize volumetric similarity maps for segmentation-based transfer function design [S1]. It was developed to provide interactive annotation interfaces where low-resolution maps are displayed initially, switching to high-resolution after post-processing [S1]. The technique is detailed in "Iso-Surface Volume Rendering: speed and accuracy for medical applications" [S2, unofficial] and implemented in the `iso-surface-rendering` library [S3, unofficial].

## Sources
[S1] Leveraging Self-Supervised Vision Transformers for Segmentation-Based Transfer Function Design., https://doi.org/10.1109/tvcg.2024.3401755, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
