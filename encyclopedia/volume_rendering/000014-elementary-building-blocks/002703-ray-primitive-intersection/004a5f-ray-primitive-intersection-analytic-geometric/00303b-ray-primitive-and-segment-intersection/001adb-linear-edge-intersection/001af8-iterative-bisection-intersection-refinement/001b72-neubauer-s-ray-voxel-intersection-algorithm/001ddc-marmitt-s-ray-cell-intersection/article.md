# Marmitt's Ray-Cell Intersection

Also called: Marmitt et al. 03 method, Marmitt et al. root finder, Marmitt Iso-Surface Ray Tracing

## Overview
Marmitt's Ray-Cell Intersection computes the intersection of a ray with an isosurface defined by trilinear interpolation within a 3D voxel cell [S1, unofficial][S2]. It solves for the first positive root of the cubic polynomial derived from the cell's corner values using an iterative bisection refinement strategy [S1, unofficial][S2]. It is distinguished from analytical cubic solvers (e.g., Schwarze’s method) by being slightly faster and yielding single-precision, numerically stable results [S1, unofficial][S2].

## How it works
**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S4].
*   Cell corner scalar values $v_{ijk}$ for $i,j,k \in \{0,1\}$ [S1, unofficial][S2].
*   Isosurface threshold $T$ [S4].
*   Ray parameter interval $[t_{prev}, t_{next}]$ representing the ray's overlap with the cell [S5, unofficial].

**Outputs:**
*   Boolean indicating intersection.
*   If true, the hit parameter $t_{hit}$ along the original ray [S4].

**Data Structures:**
*   The scalar field is sampled at the 8 corners of the cell [S1, unofficial][S2]. The implementation in [S4] uses the ordering $[v_{000}, v_{100}, v_{010}, v_{110}, v_{001}, v_{101}, v_{011}, v_{111}]$.

**Algorithm Steps:**

1.  **Preconditioning:**
    If $t_{next} \le t_{prev}$, return false [S4].
    To avoid numerical precision issues when the ray origin is near a cell boundary, re-center the local coordinate system at the midpoint of the ray's overlap with the cell [S4]. Let $\mathbf{p}_{cell}$ be this midpoint:
    $$ \mathbf{p}_{cell} = \mathbf{o} + \mathbf{d} \cdot \frac{t_{prev} + t_{next}}{2} $$
    Define the local ray direction $\mathbf{d}_{local} = \frac{\mathbf{d}}{\|\mathbf{d}\|}$ [S4].
    Calculate the local parameter bounds relative to $\mathbf{p}_{cell}$, scaled by the ray direction magnitude to maintain correct units:
    $$ t_{in} = -\frac{t_{next} - t_{prev}}{2} \|\mathbf{d}\| $$
    $$ t_{out} = \frac{t_{next} - t_{prev}}{2} \|\mathbf{d}\| $$

2.  **Polynomial Construction:**
    Construct the cubic polynomial $P(t)$ such that $P(t) = 0$ corresponds to the isosurface [S1, unofficial][S2]. The polynomial coefficients are derived from the trilinear interpolation of the corner values along the ray [S1, unofficial][S2].
    Let the ray in local cell coordinates be $\mathbf{r}(t) = \mathbf{p}_{cell} + t \cdot \mathbf{d}_{local}$ [S4].
    The trilinear interpolation of the scalar field $S(\mathbf{r})$ can be expressed as a cubic polynomial in $t$:
    $$ P(t) = A t^3 + B t^2 + C t + D $$
    The coefficients $A, B, C, D$ are computed from the 8 corner values $v_{ijk}$ and the geometry of the cell relative to $\mathbf{p}_{cell}$ [S1, unofficial][S2][S4]. The constant term is adjusted for the isovalue:
    $$ D' = D - T $$
    So, $P(t) = A t^3 + B t^2 + C t + D'$.

3.  **Boundary Evaluation:**
    Evaluate $P(t)$ at the local bounds: $f_{in} = P(t_{in})$ and $f_{out} = P(t_{out})$ [S4].

4.  **Iterative Bisection Refinement:**
    If $sign(f_{in}) \neq sign(f_{out})$, a root exists in $[t_{in}, t_{out}]$ [S4].
    Perform iterative bisection (linear interpolation refinement) to find the root [S2].
    Execute exactly 3 iterations of bisection for performance [S4]:
    $$ t_{mid} = \frac{t_{in} + t_{out}}{2} $$
    $$ f_{mid} = P(t_{mid}) $$
    If $sign(f_{mid}) == sign(f_{in})$, set $t_{in} = t_{mid}$ and $f_{in} = f_{mid}$ [S4].
    Else, set $t_{out} = t_{mid}$ and $f_{out} = f_{mid}$ [S4].
    [G] Standard bisection logic applies. The source [S4] mentions "3 iterations of linear interpolation (bisection)", implying a fixed-depth refinement for performance.

5.  **Result Mapping:**
    The refined local parameter is $t_{hit\_local} = \frac{t_{in} + t_{out}}{2}$ [S4].
    The hit position in world space is:
    $$ \mathbf{p}_{hit} = \mathbf{p}_{cell} + t_{hit\_local} \cdot \mathbf{d}_{local} $$
    The final ray parameter $t_{hit}$ is computed by projecting the hit position back onto the original ray:
    $$ t_{hit} = \frac{\|\mathbf{p}_{hit} - \mathbf{o}\|}{\|\mathbf{d}\|} $$
    [G] Since $\mathbf{d}_{local}$ is normalized and points in the direction of the ray, the distance calculation holds. The source [S4] uses `length(hit_p - ray_org) / length(ray_dir)`.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marmitt_ray_cell_intersection(ray_org, ray_dir, cell_corners, isovalue, t_prev, t_next):
    """
    ray_org: float3, ray origin
    ray_dir: float3, ray direction
    cell_corners: array<f32, 8>, corner values in order [v000, v100, v010, v110, v001, v101, v011, v111]
    isovalue: f32
    t_prev: f32, entry parameter
    t_next: f32, exit parameter
    Returns: (hit: bool, t_hit: f32)
    """
    if t_next <= t_prev:
        return (False, 0.0)

    # 1. Preconditioning: Center at midpoint
    t_mid = (t_prev + t_next) / 2.0
    cell_p = ray_org + ray_dir * t_mid
    d_len = length(ray_dir)
    d_local = ray_dir / d_len
    
    # Local bounds relative to midpoint, scaled by ray direction magnitude
    t_in = -(t_next - t_prev) * 0.5 * d_len
    t_out = (t_next - t_prev) * 0.5 * d_len

    # 2. Polynomial Construction
    # Compute coefficients A, B, C, D for P(t) = At^3 + Bt^2 + Ct + D
    poly = compute_trilinear_polynomial(cell_p, d_local, cell_corners)
    
    # Adjust constant term for isovalue
    poly.D -= isovalue

    # Helper to evaluate polynomial
    def eval_poly(t):
        return poly.A * t**3 + poly.B * t**2 + poly.C * t + poly.D

    f_in = eval_poly(t_in)
    f_out = eval_poly(t_out)

    # 3. Iterative Bisection Refinement
    if sign(f_in) != sign(f_out):
        # Perform fixed iterations of bisection
        for _ in range(3):
            t_mid_local = (t_in + t_out) / 2.0
            f_mid = eval_poly(t_mid_local)
            if sign(f_mid) == sign(f_in):
                t_in = t_mid_local
                f_in = f_mid
            else:
                t_out = t_mid_local
                f_out = f_mid
        
        t_hit_local = (t_in + t_out) / 2.0
        hit_p = cell_p + d_local * t_hit_local
        t_hit = length(hit_p - ray_org) / d_len
        return (True, t_hit)
    
    return (False, 0.0)

def compute_trilinear_polynomial(cell_p, d, corners):
    """
    Computes the cubic polynomial coefficients for the trilinear field
    along the ray passing through cell_p with direction d.
    Assumes a unit cell aligned with axes, with corner v000 at cell_p - 0.5.
    """
    # Cell origin (v000) relative to cell_p
    q = cell_p - (corners.origin + float3(0.5)) # Assuming unit cell, v000 is at cell_p - 0.5
    # Actually, cell_p is the midpoint of the cell in world space.
    # So v000 = cell_p - 0.5, v111 = cell_p + 0.5.
    # Local coordinates of ray at t=0:
    qx, qy, qz = cell_p.x - 0.5, cell_p.y - 0.5, cell_p.z - 0.5
    
    # Extract corner values
    v000, v100, v010, v110, v001, v101, v011, v111 = corners[0], corners[1], corners[2], corners[3], corners[4], corners[5], corners[6], corners[7]
    
    # Compute cubic coefficients analytically
    dx, dy, dz = d.x, d.y, d.z
    
    # Third degree coefficient
    A = -dx * dy * dz * (v000 - v100 - v010 + v110 - v001 + v101 + v011 - v111)
    
    # Second degree coefficient
    B = dx * dy * (v000 - v100 - v010 + v110) * (1.0 - qz) + \
        dx * dz * (v000 - v100 - v001 + v101) * (1.0 - qy) + \
        dy * dz * (v000 - v010 - v001 + v011) * (1.0 - qx) - \
        dx * dy * dz * (qz * (v000 - v100 - v010 + v110) + \
                        qy * (v000 - v100 - v001 + v101) + \
                        qx * (v000 - v010 - v001 + v011))
                        
    # First degree coefficient
    C = dx * (v000 - v100) * (1.0 - qy) * (1.0 - qz) + \
        dy * (v000 - v010) * (1.0 - qx) * (1.0 - qz) + \
        dz * (v000 - v001) * (1.0 - qx) * (1.0 - qy) - \
        dx * dy * (v000 - v100 - v010 + v110) * qz - \
        dx * dz * (v000 - v100 - v001 + v101) * qy - \
        dy * dz * (v000 - v010 - v001 + v011) * qx
        
    # Zero degree coefficient (value at t=0)
    D = trilinear_interpolate(qx, qy, qz, v000, v100, v010, v110, v001, v101, v011, v111)
    
    return struct(A=A, B=B, C=C, D=D)

def trilinear_interpolate(x, y, z, v000, v100, v010, v110, v001, v101, v011, v111):
    # Interpolate across x, then y, then z
    c00 = v000 * (1.0 - x) + v100 * x
    c01 = v001 * (1.0 - x) + v101 * x
    c10 = v010 * (1.0 - x) + v110 * x
    c11 = v011 * (1.0 - x) + v111 * x
    c0 = c00 * (1.0 - y) + c10 * y
    c1 = c01 * (1.0 - y) + c11 * y
    return c0 * (1.0 - z) + c1 * z
```

**Parameters:**
*   `isovalue`: The scalar threshold for the isosurface [S4].
*   `delta_step`: Step size for numerical gradient computation, typically 0.005 [S4].

**Edge Cases and Pitfalls:**
*   **Cell Boundaries:** Numerical issues arise when the ray origin is near the edge of a cell. The method mitigates this by setting the local cell position to the midpoint of the ray's overlap with the cell [S4].
*   **Gradient Artifacts:** When computing normals, clamping in the gradient computation can produce artifacts at cell boundaries. Reducing `delta_step` reduces these artifacts but may make the surface appear bumpier due to less smooth normals [S4].
*   **Sign Changes:** The algorithm relies on detecting sign changes [S1, unofficial][S2]. If the isovalue is exactly equal to a corner value or a critical point, special handling (e.g., epsilon comparison) is required [G].

## Operating characteristics
*   **Time Complexity:** The polynomial evaluation and bisection are constant time per cell, $O(1)$ [S4]. The bisection is fixed to a small number of iterations (e.g., 3) [S4].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray-cell intersection [G].
*   **Performance:** It is slightly faster than analytical cubic solvers like Schwarze’s method [S1, unofficial][S2].
*   **Precision:** Yields single-precision, numerically stable results [S1, unofficial][S2].
*   **Strengths:** Suitable for real-time rendering (e.g., WebGPU) [S4].
*   **Limitations:** Approximate due to fixed bisection iterations; may miss roots if the function is highly oscillatory within the cell (though trilinear interpolation is generally well-behaved) [G].

## Background
*   **Origin:** Proposed by Marmitt et al. in 2003/2004 [S1, unofficial][S2][S4]. The method is described in "Fast and Accurate Ray-Voxel Intersection Techniques for Iso-Surface Ray Tracing" [S4].
*   **History:** It is often compared to Parker et al.'s use of Schwarze’s cubic solver [S1, unofficial][S2].
*   **Usage:** Used in WebGPU implicit isosurface raycasters [S4].

## Sources
[S1] Ray tracing of signed distance function grids, https://www.jcgt.org/published/0011/03/06/paper-lowres.pdf, fetched 2026-10-25 (unofficial)
[S2] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://collections.lib.utah.edu/dl_files/1d/58/1d589a03a725c9d894a3866ad32f1386f0613f9d.pdf, fetched 2026-10-28
[S3] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S4] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://pdfs.semanticscholar.org/aef9/6e0dd17920d0c70cbf0dd43f494cab1c0bcc.pdf, fetched 2026-10-28
[S5] Twinklebear/webgpu-isosurface-raycaster, https://github.com/Twinklebear/webgpu-isosurface-raycaster, fetched 2026-10-29 (unofficial)
