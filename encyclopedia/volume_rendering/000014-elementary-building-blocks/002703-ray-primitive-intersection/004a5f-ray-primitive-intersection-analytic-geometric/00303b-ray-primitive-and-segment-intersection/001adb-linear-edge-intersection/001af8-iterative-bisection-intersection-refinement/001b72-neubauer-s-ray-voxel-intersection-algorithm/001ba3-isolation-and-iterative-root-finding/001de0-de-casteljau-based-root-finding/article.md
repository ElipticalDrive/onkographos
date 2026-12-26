# de Casteljau-based root finding

Also called: Root Finding: de Casteljau Subdivision (LR81), de Casteljau Subdivision

## Overview
A root finding algorithm for polynomials in Bernstein form that isolates roots by recursively subdividing the control polygon using the de Casteljau algorithm at the intersection with the zero axis [S1]. It solves the problem of efficiently computing the first intersection of a viewing ray with an isosurface defined by trivariate polynomials [S1]. It distinguishes itself from knot-insertion approaches by offering quadratic convergence with constant memory usage and no index operations, making it highly suitable for GPU architectures where diverging branches and memory growth are detrimental [S1].

## How it works
**Inputs and Outputs:**
- Input: A polynomial $P(t)$ of degree $n$ in Bernstein basis form, defined by control points $b_0, \dots, b_n$. The function to find roots for is $f(t) - c$, where $c$ is the isovalue [S1].
- Output: An approximation of the smallest root $t^* \in [0, 1]$ within a specified tolerance or after a fixed number of iterations [S1].

**Data Structures:**
- Control Polygon: An array of $n+1$ scalar values representing the Bernstein coefficients [G].
- No auxiliary index arrays or dynamic memory structures are required [S1].

**Steps:**
1. **Initialization:** Set the current control polygon $B = [b_0, \dots, b_n]$ and parameter interval $[t_{min}, t_{max}] = [0, 1]$ [G].
2. **Intersection Detection:** Compute the parameter $t_{cross}$ where the linear interpolant of the control polygon crosses the zero axis [G].
3. **Subdivision:** Apply the de Casteljau algorithm to split the control polygon at $t_{cross}$, producing left and right sub-polygons [S1].
4. **Selection:** Select the sub-polygon that contains the root (typically the left sub-polygon to maintain constant memory and avoid diverging branches) [G].
5. **Update:** Replace $B$ with the selected sub-polygon and adjust $[t_{min}, t_{max}]$ to the corresponding sub-interval [G].
6. **Iteration:** Repeat steps 2–5 for a fixed number of iterations [S1].

**Formulas:**
- De Casteljau subdivision at parameter $t$:
  $$ b_i^{(0)} = b_i $$
  $$ b_i^{(r)} = (1-t) b_i^{(r-1)} + t b_{i+1}^{(r-1)} \quad \text{for } r=1,\dots,n $$
  The left sub-polygon control points are $b_0^{(0)}, b_0^{(1)}, \dots, b_0^{(n)}$ [G].
- Intersection parameter $t_{cross}$:
  $$ t_{cross} = \frac{-b_i}{b_{i+1} - b_i} $$
  where $i$ is the index of the first control point pair with opposite signs or zero value [G].

**Parameters:**
- Number of iterations: 3 to 7, depending on the chosen interpolation type [S1].

**Edge Cases and Pitfalls:**
- **Diverging Branches:** The isolation step (determining which sub-polygon to keep) can cause diverging branches on GPU architectures, making it less suitable for CUDA if not preceded by a branchless isolation method [S1].
- **Precision:** The method relies on the numerical stability of the de Casteljau algorithm, which is well-conditioned for Bernstein forms [G].
- **Unisolated Roots:** The algorithm assumes the root is already isolated; otherwise, multiple sign changes may make interval selection ambiguous [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def de_casteljau_root_finding(bernstein_coeffs, num_iterations=5):
    n = len(bernstein_coeffs) - 1
    b = list(bernstein_coeffs)
    t_min, t_max = 0.0, 1.0
    
    for _ in range(num_iterations):
        # 1. Compute split parameter from zero crossing of control polygon
        t_local = 0.5
        for i in range(n):
            if b[i] * b[i+1] <= 0:
                denom = b[i+1] - b[i]
                t_local = -b[i] / denom if denom != 0 else 0.5
                break
        
        # 2. De Casteljau subdivision at t_local (in-place, extracts left sub-polygon)
        for r in range(1, n + 1):
            for i in range(n + 1 - r):
                b[i] = (1 - t_local) * b[i] + t_local * b[i+1]
        
        # 3. Update parameter interval to the left sub-interval
        t_max = t_min + t_local * (t_max - t_min)
            
    return (t_min + t_max) / 2.0
```

## Subtopics

### [Recursive Short-Stack Bézier Clipping](9504-recursive-short-stack-b-zier-clipping.md)
Recursive Short-Stack Bézier Clipping is a GPU-optimized algorithm for finding the intersection of a ray with a Bézier curve or surface parameterized as a curve in the clipping dimension. It solves the problem of efficiently locating roots of a polynomial function defined by Bézier control points while minimizing register usage and avoiding expensive convex hull intersection tests. It distinguishes itself from standard iterative Bézier Clipping by using a fixed-size stack to limit recursion depth and by aggressively splitting the control polygon when sign changes exceed two, thereby reducing the number of expensive geometric tests required.

### [Recursive Subdivision Ray-Frustum/Isosurface Intersection](24375-recursive-subdivision-ray-frustum-isosurface-intersection.md)
This method computes the complete set of parameter values $\mathcal{S}$ where a ray frustum intersects an isosurface defined by parametric patches, including both direct intersections (types 1 and 2) and silhouette intersections (type 3) where the ray misses the surface but the silhouette is visible within the pixel frustum. It distinguishes itself from standard ray tracing by detecting type 3 intersections, which are missed by standard ray-isosurface intersection methods and pixel subdivision sampling approaches. It builds on [de Casteljau-based root finding](1596-de-casteljau-based-root-finding.md) by using recursive subdivision to isolate roots and Newton-Raphson for refinement, while employing an Oriented Bounding Box (OBB) for efficient culling.

### Knot insertion root finding
A root finding algorithm based on knot insertion [S1]. It has linear convergence speed and linear complexity per step [S1]. It requires index operations, and the used memory grows with every iteration step, limiting the maximum number of iterations [S1]. For degree 9 (tri-cubic), it has an execution time of 1.0 (relative), MSE 0.034, and max err 0.85 [S1].

### Regula Falsi with De Casteljau
A root finding method using Regula Falsi combined with De Casteljau subdivision for root isolation [S1].

## Operating characteristics
- **Time Complexity:** Quadratic complexity per step due to the de Casteljau algorithm ($O(n^2)$ per iteration) [S1].
- **Convergence:** Quadratic convergence speed [S1].
- **Memory Usage:** Constant memory usage, independent of the number of iterations, and no index operations required [S1].
- **Performance:** For degree 9 (tri-cubic), it has an execution time of 0.076 (relative to worst result 1.0), MSE 0.003, and max err 0.66 [S1]. It is more than 10 times faster than the MR07 knot insertion algorithm [S1].
- **Strengths:** High speed on GPU architectures due to constant memory and lack of diverging branches in the core loop (compared to isolation-heavy methods) [S1].
- **Limitations:** Requires the root to be isolated; the isolation step itself can be poorly suited for CUDA due to diverging branches if not handled by a preceding isolation method [S1].
- **When to use:** When high performance is required on GPU and the root is already isolated or the method is used in conjunction with an isolation step [S1].
- **When not to use:** When memory is extremely constrained and $n$ is very large (though memory is constant, $O(n^2)$ ops per step might be costly for high degrees), or when the root is not isolated [G].

## Background
The method is based on the idea of subdividing the control polygon using the de Casteljau algorithm at the intersection of the control polygon with the zero axis [S1]. It is referred to as [LR81] in the literature [S1]. It was developed as an alternative to knot-insertion methods like [MR07] to overcome memory growth and index operation overheads [S1]. It is used in volume rendering for finding the first intersection of a viewing ray with an isosurface defined by trivariate polynomials [S1].

## Sources
[S1] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
