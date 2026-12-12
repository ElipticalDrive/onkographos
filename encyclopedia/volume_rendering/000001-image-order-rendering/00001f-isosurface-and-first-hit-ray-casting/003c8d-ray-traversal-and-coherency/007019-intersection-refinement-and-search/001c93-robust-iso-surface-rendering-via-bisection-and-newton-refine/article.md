# Robust Iso-surface Rendering via Bisection and Newton Refinement

Also called: Bisection and Regula-Falsi Iso-surface Intersection, Iso-surface Volume Rendering, Isosurface Raycasting with Binary Search, Similarity Map Rendering, bisection trace with Newton refinement, isoray rendering pipeline

## Overview
This method renders volumetric similarity maps or implicit functions by computing the precise intersection of rays with an iso-surface, rather than accumulating opacity along a ray [S1][S2, unofficial]. It solves the problem of discretization error and missed details inherent in fixed-step ray marching by combining a robust coarse search with high-precision refinement [S2, unofficial]. Unlike Marching Cubes, which can produce ambiguous geometry when multiple triangles occupy a voxel, this method defines the iso-surface location uniquely and independently of the viewing transform [S2, unofficial]. It is distinguished from sibling methods by its specific hybrid refinement strategy: using bisection to guarantee convergence to a small interval, followed optionally by Newton refinement for quadratic convergence [S1][S3, unofficial].

## How it works
The method operates in two main phases: coarse traversal to bracket the intersection, and iterative refinement to pinpoint the hit location [G].

### Inputs and Outputs
*   **Inputs:**
    *   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [S3, unofficial].
    *   Implicit function $f(\mathbf{p})$ returning value and optionally gradient [S3, unofficial].
    *   Iso-value $\tau$ (threshold) [S1][S2, unofficial].
    *   Bounding box bounds $[\mathbf{lo}, \mathbf{hi}]$ [S3, unofficial].
    *   Parameters: `max_depth` (max ray length), `threshold` (early termination), `newton_iter` (default 3) [S3, unofficial].
*   **Outputs:**
    *   Hit position $\mathbf{p}_{hit}$, depth $t_{hit}$, surface normal $\mathbf{n}$, and shading color [S3, unofficial].

### Data Structures
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S3, unofficial].
*   **Implicit Function:** An object or callable $f(\mathbf{p})$ that evaluates the scalar field. It may return a tuple `(value, gradient)` or just `value` [S3, unofficial].
*   **TraceResult:** Stores `position`, `t` (depth), `normal`, and `hit` (boolean mask) [S3, unofficial].
*   **Inclusion Function:** Used for robust bracketing (e.g., `GradientInclusion` or `AffineInclusion`) to bound the root within an interval [S3, unofficial].

### Steps

1.  **Camera and Ray Generation:**
    Compute camera parameters (eye, target, half_diag) from scene bounds [S3, unofficial]. Generate rays for each pixel. For perspective projection, use field of view `fov_deg` (default 60.0) [S3, unofficial]. For parallel projection, use extent `half_diag * 1.1` [S3, unofficial].

2.  **Bounding Box Intersection:**
    Define an Axis-Aligned Bounding Box (AABB) for the volume with a margin (default 1% of bounds size: `margin = (hi - lo) * 0.01`) [S3, unofficial]. Perform ray-AABB intersection to obtain entry $t_{min}$ and exit $t_{max}$ [S3, unofficial]. If no intersection, skip the ray.

3.  **Lipschitz Estimation (Optional but Recommended for Robustness):**
    Estimate the Lipschitz constant $L$ of $f$ over the bounds. If `lipschitz='auto'`, sample $n_{samples}$ (default 10,000) random points in the AABB. Compute gradient norms using analytic gradients if available, otherwise centered differences with step $h=10^{-5}$ [S3, unofficial]. Return $L = \max(\|\nabla f\|) \times \text{safety}$ (default safety 1.5) [S3, unofficial]. Create an inclusion function (e.g., `GradientInclusion`) using $L$ [S3, unofficial].

4.  **Coarse Traversal (Bisection Trace):**
    Use a bisection-based tracer to find an interval $[t_a, t_b]$ containing the root. The tracer evaluates $g(t) = f(\mathbf{o} + t\mathbf{d}) - \tau$ at interval endpoints and iteratively halves the interval until the width is below a precision threshold or `max_depth` is reached [S2, S3, unofficial].
    *   Start with $t_a = t_{min}$, $t_b = t_{max}$.
    *   Iteratively subdivide the interval. If $g(t_{mid})$ has the same sign as $g(t_a)$, set $t_a = t_{mid}$; otherwise set $t_b = t_{mid}$.
    *   Stop when the interval width $t_b - t_a$ is below a precision threshold or `max_depth` is reached [S3, unofficial].
    *   *Note:* Bisection steps avoid division operations, providing a speed advantage over regula-falsi for coarse bracketing [S2, unofficial].

5.  **Refinement (Newton or Regula-Falsi):**
    *   **Option A: Newton Refinement [S3, unofficial]:** Apply Newton's method to the function $g(t) = f(\mathbf{o} + t\mathbf{d}) - \tau$.
        $$ t_{new} = t_{old} - \frac{g(t_{old})}{g'(t_{old})} $$
        where $g'(t) = \nabla f(\mathbf{p}) \cdot \mathbf{d}$ is the directional derivative [S1]. Iterate `newton_iter` times (default 3) [S3, unofficial]. This converges quadratically near the root [S1].
    *   **Option B: Regula-Falsi [S2, unofficial]:** If Newton is not used, or as a fallback, use the false position method. Calculate the intersection of the line connecting $(t_a, f_a)$ and $(t_b, f_b)$ with the iso-value $\tau$:
        $$ f = \frac{\tau - f(\mathbf{o} + t_a \mathbf{d})}{f(\mathbf{o} + t_b \mathbf{d}) - f(\mathbf{o} + t_a \mathbf{d})} $$
        $$ t_{hit} = t_a + f (t_b - t_a) $$
        Update $t_a$ or $t_b$ based on the sign of $g(t_{hit})$ [S2, unofficial].
    *   *Pitfall:* Root finding in intervals containing piece-wise polynomials with discontinuous derivatives (e.g., at voxel boundaries with tri-linear interpolation) can be problematic for iterative search [S2, unofficial]. Sampling at unit cell boundaries (intersection of ray with voxel planes) ensures the function is continuous on the interval [S2, unofficial].

6.  **Hit Point and Normal Computation:**
    Compute $\mathbf{p}_{hit} = \mathbf{o} + t_{hit} \mathbf{d}$ [G].
    Compute the surface normal $\mathbf{n}$.
    *   If $f$ provides analytic gradients, use $\nabla f(\mathbf{p}_{hit})$ [S3, unofficial].
    *   Otherwise, use centered differences:
        $$ \mathbf{n} = \text{normalize}\left( \frac{f(\mathbf{p}_{hit} + h\mathbf{e}_i) - f(\mathbf{p}_{hit} - h\mathbf{e}_i)}{2h} \right)_{i=x,y,z} $$
        Clamp the norm to a minimum of $10^{-12}$ to prevent division by zero [S3, unofficial].

7.  **Shading:**
    Shade $\mathbf{p}_{hit}$ using the Phong or Lambertian model [S1][S3, unofficial].
    *   Compute diffuse lighting: $C_{diff} = \max(0, \mathbf{n} \cdot \mathbf{l}) C_{surf}$ [S3, unofficial].
    *   Cast a shadow ray towards the light source [S1].
    *   Blend the surface color onto the output buffer using forward compositing [S1].

8.  **Early Termination:**
    If the accumulated opacity (or similarity value) exceeds a threshold, terminate the ray early [S1][S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def robust_iso_surface_render(
    origins, directions, f, tau, bounds,
    max_depth=100.0, newton_iter=3, fov_deg=60.0,
    projection='perspective', lipschitz='auto', safety=1.5
):
    """
    Render iso-surface using bisection and Newton refinement.
    
    Args:
        origins: (N, 3) ray origins.
        directions: (N, 3) normalized ray directions.
        f: ImplicitFunction callable f(pos) -> (val, grad|None).
        tau: Iso-value threshold.
        bounds: (lo, hi) tuple of (3,) arrays.
        max_depth: Maximum ray length.
        newton_iter: Number of Newton refinement iterations.
        fov_deg: Field of view for perspective camera.
        projection: 'perspective' or 'parallel'.
        lipschitz: 'auto' or float.
        safety: Multiplier for Lipschitz estimation.
        
    Returns:
        dict with keys: position, t, normal, hit, color.
    """
    lo, hi = bounds
    margin = (hi - lo) * 0.01
    aabb_lo = lo - margin
    aabb_hi = hi + margin
    
    # 1. Ray-AABB Intersection
    t_min, t_max, hit_mask = ray_aabb_intersect(origins, directions, aabb_lo, aabb_hi)
    
    # 2. Lipschitz Estimation
    if lipschitz == 'auto':
        L = estimate_lipschitz(f, bounds, safety=safety)
    else:
        L = lipschitz
        
    # 3. Bisection Trace (Coarse)
    t_a, t_b, valid_mask = bisect_trace(
        origins, directions, f, tau, t_min, t_max, 
        max_depth, L
    )
    
    # 4. Newton Refinement
    t_hit = np.full_like(t_a, np.inf)
    normals = np.zeros_like(origins)
    
    refine_mask = hit_mask & valid_mask
    
    if np.any(refine_mask):
        t_curr = t_a[refine_mask]
        p_curr = origins[refine_mask] + t_curr[:, None] * directions[refine_mask]
        
        for _ in range(newton_iter):
            val, grad = f(p_curr)
            g = val - tau
            g_prime = np.sum(grad * directions[refine_mask], axis=1)
            # Guard against zero derivative
            g_prime = np.maximum(np.abs(g_prime), 1e-12) * np.sign(g_prime)
            
            t_new = t_curr - g / g_prime
            # Clamp to bisection interval for stability
            t_new = np.clip(t_new, t_a[refine_mask], t_b[refine_mask])
            
            t_curr = t_new
            p_curr = origins[refine_mask] + t_curr[:, None] * directions[refine_mask]
            
        t_hit[refine_mask] = t_curr
        val, grad = f(p_curr)
        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        normals[refine_mask] = grad / norms
        
    # 5. Shading & Output
    colors = shade_lambertian(normals, hit_mask & valid_mask, origins, directions)
    
    return {
        'position': origins + t_hit[:, None] * directions,
        't': t_hit,
        'normal': normals,
        'hit': hit_mask & valid_mask,
        'color': colors
    }

def ray_aabb_intersect(origins, directions, aabb_lo, aabb_hi):
    """Compute ray-AABB intersection. Returns t_min, t_max, hit_mask."""
    t1 = (aabb_lo - origins) / directions
    t2 = (aabb_hi - origins) / directions
    t_enter = np.maximum(t1, t2)
    t_exit = np.minimum(t1, t2)
    t_min = np.max(t_enter, axis=1)
    t_max = np.min(t_exit, axis=1)
    hit_mask = t_min <= t_max
    return t_min, t_max, hit_mask

def bisect_trace(origins, directions, f, tau, t_min, t_max, max_depth, L):
    """Bisection tracer to bracket the root."""
    t_a = t_min.copy()
    t_b = t_max.copy()
    valid_mask = np.zeros(len(t_min), dtype=bool)
    
    # Evaluate endpoints
    p_a = origins + t_a[:, None] * directions
    p_b = origins + t_b[:, None] * directions
    val_a, _ = f(p_a)
    val_b, _ = f(p_b)
    
    # Check if root is bracketed
    valid_mask = (val_a - tau) * (val_b - tau) <= 0
    
    # Clamp to max_depth
    t_b = np.minimum(t_b, max_depth)
    
    for _ in range(32): # Max iterations for bisection
        t_mid = (t_a + t_b) / 2.0
        p_mid = origins + t_mid[:, None] * directions
        val_mid, _ = f(p_mid)
        
        inside = (val_mid - tau) * (val_a - tau) <= 0
        t_a[inside] = t_mid[inside]
        val_a[inside] = val_mid[inside]
        t_b[~inside] = t_mid[~inside]
        val_b[~inside] = val_mid[~inside]
        
        if np.all(t_b - t_a < 1e-6):
            break
            
    return t_a, t_b, valid_mask

def estimate_lipschitz(f, bounds, n_samples=10000, safety=1.5, h=1e-5):
    """Estimate Lipschitz constant via gradient sampling."""
    lo, hi = bounds
    rng = np.random.default_rng()
    pts = rng.uniform(lo, hi, (n_samples, 3))
    vals, grad = f(pts)
    
    if grad is not None:
        grad_norms = np.linalg.norm(grad, axis=1)
    else:
        # Centered differences
        offsets = np.array([[h,0,0],[-h,0,0],[0,h,0],[0,-h,0],[0,0,h],[0,0,-h]])
        all_pts = (pts[None,:,:] + offsets[:,None,:]).reshape(6*n_samples, 3)
        all_vals, _ = f(all_pts)
        v = all_vals.reshape(6, n_samples)
        gx = (v[0] - v[1]) / (2*h)
        gy = (v[2] - v[3]) / (2*h)
        gz = (v[4] - v[5]) / (2*h)
        grad_norms = np.sqrt(gx**2 + gy**2 + gz**2)
        
    return float(grad_norms.max() * safety)

def shade_lambertian(normals, hit_mask, origins, directions):
    """Simple Lambertian shading."""
    light_dir = np.array([1.0, 1.0, -1.0])
    diffuse = np.maximum(0.0, np.sum(normals * light_dir, axis=1))
    color = np.ones_like(normals) * diffuse[:, None]
    return np.where(hit_mask[:, None], color, np.zeros_like(color))
```

### Parameters and Typical Values
*   `newton_iter`: 3 [S3, unofficial].
*   `fov_deg`: 60.0 [S3, unofficial].
*   `margin`: 0.01 (1% of bounds) [S3, unofficial].
*   `safety`: 1.5 [S3, unofficial].
*   `n_samples`: 10,000 [S3, unofficial].
*   `h` (finite diff): $10^{-5}$ [S3, unofficial].
*   `max_symbols` (AffineInclusion): 8 [S3, unofficial].
*   `grad_clamp`: $10^{-6}$ [S3, unofficial].

### Edge Cases and Pitfalls
*   **Gradient Discontinuities:** Tri-linear interpolation creates a third-order polynomial within a voxel, causing discontinuous surface normal derivatives at voxel boundaries [S2, unofficial]. This makes iterative root finding (like Newton) unstable if the interval crosses a voxel boundary [S2, unofficial]. Sampling at unit cell boundaries (voxel planes) mitigates this [S2, unofficial].
*   **Zero Normals:** If the gradient norm is zero or near-zero, division by zero occurs. Clamp norms to $10^{-12}$ [S3, unofficial].
*   **Missing Details:** If the initial re-sampling distance is too large, small details may be missed. If too small, rendering time increases [S2, unofficial].
*   **Depth Map Division by Zero:** If $d_{max} = d_{min}$ during depth normalization, set range to 1.0 [S3, unofficial]. If no valid depths, fill with zeros [S3, unofficial].

## Subtopics

### [Newton Refinement](1346-newton-refinement.md)
An optional post-processing step applied after bisection to achieve sub-pixel accuracy using quadratic convergence. Choose when high precision is required and the function is smooth.

### [Regula-Falsi Refinement](1347-regula-falsi-refinement.md)
A linear convergence alternative to Newton, using the secant line. Choose when derivatives are unavailable or expensive, or when Newton is unstable.

## Operating characteristics
*   **Time Complexity:** Coarse bisection is $O(\log(1/\epsilon))$ where $\epsilon$ is the interval width. Newton refinement is $O(1)$ per iteration with quadratic convergence. Total time depends on the number of bisection steps and refinement iterations [S2, S3, unofficial].
*   **Memory Complexity:** $O(N)$ for storing ray states and results, where $N$ is the number of pixels. Lipschitz estimation requires $O(n_{samples})$ temporary memory [S3, unofficial].
*   **Performance:** Bisection is faster than regula-falsi for coarse steps due to no division operations [S2, unofficial]. Sampling at unit cell boundaries is >2x faster than 3D re-sampling for tri-linear interpolation [S2, unofficial].
*   **Strengths:** Robust convergence (bisection), high accuracy (Newton), unique surface definition independent of view [S1][S2, unofficial].
*   **Limitations:** Requires differentiable or gradient-accessible implicit functions. Slower than simple volume rendering if many rays miss or traverse long empty space [S2, unofficial]. Use when precise surface geometry is critical; avoid for real-time volume visualization where approximate opacity suffices.

## Background
The method originates from the need to visualize volumetric similarity maps in interactive annotation tools [S1]. It was developed to provide a unique, view-independent iso-surface definition, avoiding the ambiguities of Marching Cubes [S2, unofficial]. The combination of bisection for robustness and Newton for speed was introduced in the "isoray" library and related research [S3, unofficial]. The underlying principles of iso-surface volume rendering were explored in medical imaging applications [S2, unofficial].

## Sources
[S1] Leveraging Self-Supervised Vision Transformers for Segmentation-Based Transfer Function Design., https://doi.org/10.1109/tvcg.2024.3401755, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
