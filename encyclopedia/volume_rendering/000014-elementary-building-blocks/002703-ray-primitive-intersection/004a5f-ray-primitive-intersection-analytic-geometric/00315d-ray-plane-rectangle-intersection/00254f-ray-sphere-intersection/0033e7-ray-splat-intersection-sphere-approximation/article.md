# Ray-Splat Intersection (Sphere Approximation)
Also called: Approximate Sphere Splat Intersection, Splat Sphere Hit Test

## Overview
This method approximates a Gaussian splat's true ellipsoid with a sphere to perform a faster ray-splat intersection test [S1, unofficial]. It serves as a performance optimization when exact ellipsoid intersection is disabled, trading geometric fidelity for speed [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [G].
- Splat center $\mathbf{c}$ (world space) [S1, unofficial].
- Splat scale components $\mathbf{s} = (s_x, s_y, s_z)$ [S1, unofficial].
- Rendering mode flag indicating 2D or 3D splatting [S1, unofficial].
- Boolean flag `raycastAgainstTrueSplatEllipsoid` [S1, unofficial].

**Outputs:**
- Boolean indicating intersection.
- If intersected: hit distance $t$, hit position $\mathbf{p}$, and splat global index [S1, unofficial].

**Data Structures:**
- Splat attributes are typically stored in a flat array or buffer [G]. The relevant fields are `center` (vec3) and `scale` (vec3) [G].

**Steps:**
1. **Check Mode:** If `raycastAgainstTrueSplatEllipsoid` is true, this method is not used; the exact ellipsoid intersection method is invoked instead [S1, unofficial].
2. **Calculate Approximate Radius:** Compute the radius $r$ of the approximating sphere based on the splat's scale components and the current rendering mode [S1, unofficial]:
   - For 2D mode:
     $$ r = \frac{s_x + s_y}{2} $$
   - For 3D mode (`SplatRenderMode.ThreeD`):
     $$ r = \frac{s_x + s_y + s_z}{3} $$
3. **Ray-Sphere Intersection:** Perform a standard ray-sphere intersection test using the calculated radius $r$ and the splat center $\mathbf{c}$ [S1, unofficial].
   - Let $\mathbf{L} = \mathbf{c} - \mathbf{o}$ [G].
   - Calculate $t_{ca} = \mathbf{L} \cdot \mathbf{d}$ [G].
   - Calculate $d^2 = \mathbf{L} \cdot \mathbf{L} - t_{ca}^2$ [G].
   - If $d^2 > r^2$, there is no intersection [G].
   - Otherwise, calculate $t_{hc} = \sqrt{r^2 - d^2}$ [G].
   - The hit distance is $t = t_{ca} - t_{hc}$ (for the front face) [G]. If $t < 0$, the sphere is behind the ray origin [G].
4. **Record Hit:** If an intersection is found, record the hit point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ and the splat's global index [S1, unofficial].

**Pitfalls:**
- This method is less accurate than the true ellipsoid intersection because it ignores the anisotropy of the Gaussian splat [S1, unofficial]. It should only be used when performance is prioritized over geometric fidelity or when the splats are roughly isotropic [S1, unofficial].
- Precision issues may arise if the scale components vary significantly, leading to large discrepancies between the approximated sphere and the actual splat extent [S1, unofficial]. Floating-point errors in $d^2$ may cause false misses if not clamped to zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_splat_intersection_sphere_approx(ray_origin, ray_dir, splat_center, splat_scale, is_3d_mode, splat_index):
    """
    Performs ray-splat intersection using sphere approximation.
    
    Args:
        ray_origin: tuple(float, float, float), ray origin
        ray_dir: tuple(float, float, float), normalized ray direction
        splat_center: tuple(float, float, float), world space center of the splat
        splat_scale: tuple(float, float, float), scale components (sx, sy, sz)
        is_3d_mode: bool, True for 3D splatting, False for 2D
        splat_index: int, global index of the splat in the buffer
        
    Returns:
        tuple: (hit: bool, t: float, hit_point: tuple or None, index: int)
    """
    # Step 1: Calculate approximate radius
    sx, sy, sz = splat_scale
    if is_3d_mode:
        radius = (sx + sy + sz) / 3.0
    else:
        radius = (sx + sy) / 2.0
        
    # Step 2: Ray-sphere intersection
    Lx, Ly, Lz = splat_center[0] - ray_origin[0], splat_center[1] - ray_origin[1], splat_center[2] - ray_origin[2]
    Dx, Dy, Dz = ray_dir[0], ray_dir[1], ray_dir[2]
    
    t_ca = Lx * Dx + Ly * Dy + Lz * Dz
    d_sq = (Lx * Lx + Ly * Ly + Lz * Lz) - t_ca * t_ca
    
    # Guard against precision errors causing negative values under sqrt
    if d_sq < 0.0:
        d_sq = 0.0
        
    # Check if ray misses the sphere
    if d_sq > radius * radius:
        return (False, float('inf'), None, splat_index)
        
    # Calculate hit distance
    t_hc = (radius * radius - d_sq) ** 0.5
    t = t_ca - t_hc
    
    # Check if hit is behind the ray origin
    if t < 0.0:
        return (False, float('inf'), None, splat_index)
        
    # Calculate hit point
    hit_point = (ray_origin[0] + Dx * t, ray_origin[1] + Dy * t, ray_origin[2] + Dz * t)
    
    # Splat index is provided by the caller's iteration loop
    return (True, t, hit_point, splat_index)
```

## Subtopics

### [Fast Sphere Rendering via Ray-Sphere Test](9512-fast-sphere-rendering-via-ray-sphere-test.md)
A method to render spheres using only their radii and centers, avoiding polygon tessellation. It distinguishes itself from direct tessellation approaches by evaluating proxy-based ray casting techniques and adaptive vertex distribution methods. Choose it when rendering a rectangular region tightly fitting the perspective-projected sphere on screen.

## Operating characteristics
- **Time Complexity:** $O(1)$ per splat [G].
- **Memory Complexity:** $O(1)$ auxiliary space [G].
- **Performance:** Significantly faster than exact ellipsoid intersection because it avoids solving a quadratic equation derived from the inverse covariance matrix [S1, unofficial].
- **Strengths:** Simple to implement, computationally cheap, suitable for real-time rendering on GPUs where instruction count matters [G].
- **Limitations:** Geometrically inaccurate for highly anisotropic splats. May cause visual artifacts such as incorrect occlusion or missing splats that are actually visible but outside the approximated sphere [S1, unofficial].
- **When to use:** When rendering large numbers of splats and performance is critical, or when splats are expected to be roughly spherical [S1, unofficial].
- **When not to use:** When high geometric fidelity is required, or when splats are highly elongated [S1, unofficial].

## Background
This method is used in the context of Gaussian Splatting rendering, specifically in implementations like `GaussianSplats3D` [S1, unofficial]. It serves as a simplified alternative to the more accurate but computationally expensive ellipsoid-ray intersection [S1, unofficial]. The approach leverages the fact that for many practical purposes, a sphere can provide a reasonable approximation of a splat's extent, especially when the splat's scale components are similar [S1, unofficial].

## Sources
[S1] mkkellogg/GaussianSplats3D, https://github.com/mkkellogg/GaussianSplats3D, fetched 2026-10-27 (unofficial)
