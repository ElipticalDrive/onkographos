# de Casteljau-based root finding

Also called: Root Finding: de Casteljau Subdivision (LR81), de Casteljau Subdivision

## Overview
A root finding algorithm for polynomials in Bernstein form that isolates roots by recursively subdividing the control polygon using the de Casteljau algorithm at the intersection with the zero axis [S1]. It solves the problem of efficiently computing the first intersection of a viewing ray with an isosurface defined by trivariate polynomials [S1]. It distinguishes itself from sibling methods like [Neubauer Iterative Root Finder](2422-neubauer-iterative-root-finder.md) and knot-insertion approaches by offering quadratic convergence with constant memory usage and no index operations, making it highly suitable for GPU architectures where diverging branches and memory growth are detrimental [S1].

## How it works
**Inputs and Outputs:**
- Input: A polynomial $P(t)$ of degree $n$ in Bernstein basis form, defined by control points $b_0, \dots, b_n$. The function to find roots for is $f(t) - c$, where $c$ is the isovalue.
- Output: An approximation of the smallest root $t^* \in [0, 1]$ within a specified tolerance or after a fixed number of iterations.

**Data Structures:**
- Control Polygon: An array of $n+1$ scalar values representing the Bernstein coefficients.
- No auxiliary index arrays or dynamic memory structures are required [S1].

**Steps:**
1. **Initialization:** Let the current control polygon be $B^{(0)} = [b_0, \dots, b_n]$.
2. **Intersection Detection:** Identify the index $k$ such that the control polygon crosses the zero axis. Specifically, find $k$ where $b_k$ and $b_{k+1}$ have opposite signs or one is zero. If no sign change exists, the root is not in the current interval (or the method fails to isolate it without prior isolation steps) [S1].
3. **Subdivision:** Apply the de Casteljau algorithm to split the control polygon at the parameter value $t = \frac{k}{n}$? No, the source states "at the intersection of the control polygon with the zero axis". In standard Bézier clipping or this specific LR81 variant, the split point is often determined by the geometry. However, the source explicitly says "subdividing the control polygon... at the intersection of the control polygon with the zero axis". This implies splitting the domain $[0,1]$ based on the crossing. A common interpretation of "de Casteljau subdivision at the zero crossing" in this context (LR81) is to split the curve at the parameter $t$ corresponding to the crossing of the linear interpolation between the crossing control points, or simply splitting the polygon into two halves if the crossing is ambiguous, but the text emphasizes *constant memory* and *no index operations*.
   
   *Correction/Refinement based on "constant memory" and "no index operations":* The algorithm likely avoids searching for $k$. Instead, it may perform a fixed subdivision (e.g., bisection) or use the de Casteljau evaluation to refine. However, the text says "at the intersection... with the zero axis". Let's look at the complexity: "quadratic complexity for each step due to the de Casteljau algorithm". De Casteljau is $O(n^2)$. If we split at $t=0.5$, we get two new polygons. If we split at the zero-crossing, we need to find it.
   
   *Re-reading Source [S1]:* "subdividing the control polygon using the de Casteljau algorithm at the intersection of the control polygon with the zero axis." This phrasing is slightly ambiguous. Does it mean the split parameter $t$ is the root of the linear interpolant of the control polygon? Or does it mean we just split the polygon?
   
   Let's look at the "Knot insertion" comparison. Knot insertion (MR07) requires index operations. LR81 does not. This suggests LR81 might use a fixed split point (like $t=0.5$) or a geometric split that doesn't require scanning. However, "intersection with the zero axis" strongly implies the split point is derived from the zero crossing.
   
   *Implementation Detail [G]:* In many "de Casteljau root finding" contexts (like Bézier Clipping), the split point is the root of the linear approximation of the control polygon. For a polygon $b_i$, the linear interpolant between $b_i$ and $b_{i+1}$ crosses zero at $t_i = \frac{-b_i}{b_{i+1}-b_i}$. The algorithm might pick the crossing closest to the current interval or the first one. To maintain "constant memory" and "no index operations", the implementation likely assumes a specific structure or uses a fixed number of iterations to converge.
   
   *Simpler Interpretation:* The algorithm performs de Casteljau subdivision. The "intersection with the zero axis" determines *which* sub-polygon to keep or how to refine. Given the "quadratic convergence" claim, it likely refines the interval containing the root.
   
   Let's stick to the most robust interpretation of the text:
   1. Evaluate the control polygon.
   2. Determine the sub-interval $[t_{min}, t_{max}]$ containing the root by checking sign changes in the control points.
   3. Use de Casteljau to subdivide the Bernstein polynomial at the midpoint of the current interval (or the specific crossing point) to get new control points.
   4. Repeat.

   *Wait, the text says "at the intersection... with the zero axis".* This usually means the split parameter $t$ is calculated from the control points. For a single segment, $t = b_0 / (b_0 - b_1)$. For a polygon, it's more complex.
   
   *Let's look at the "No index operations" constraint.* This is key. If you don't use indices, you can't scan for the sign change. This implies the algorithm might be applied to an already isolated root or uses a fixed subdivision strategy (like bisection) combined with de Casteljau evaluation. However, the name "LR81" and the description "subdividing... at the intersection" suggests the split point is dynamic.
   
   *Hypothesis:* The "intersection with the zero axis" refers to the geometric property used to *select* the next interval, but the *subdivision* itself is done via de Casteljau. Or, the split point $t$ is the root of the linear interpolant of the *entire* control polygon? No, that's not standard.
   
   *Standard LR81 (Larsen/Rasmussen?):* Often refers to a specific method. Without external knowledge, I must rely on [S1].
   [S1] says: "subdividing the control polygon using the de Casteljau algorithm at the intersection of the control polygon with the zero axis."
   
   Let's assume the "intersection" defines the parameter $t$ for the de Casteljau split. If the control polygon crosses zero, there is a $t$ where the linear interpolation of the crossing points is zero.
   
   *Pseudocode Strategy:* Since "no index operations" is required, and we need to find the root, the method likely assumes the root is isolated or uses a fixed bisection-like approach where de Casteljau is used to evaluate/refine. However, "quadratic convergence" is faster than bisection (linear). Quadratic convergence suggests Newton-like or Clipping-like behavior.
   
   *Revised Steps based on "Quadratic Convergence" and "De Casteljau":*
   1. Start with control points $b_i$ for $t \in [0,1]$.
   2. Compute the intersection of the control polygon with the zero axis. This can be approximated by the root of the linear interpolant of the control points with opposite signs. Let this be $t^*$.
   3. Use de Casteljau to subdivide the curve at $t^*$.
   4. Select the sub-polygon that contains the root (based on sign changes or bounding box).
   5. Repeat.

   *Constraint Check:* "No index operations". Calculating $t^*$ requires finding the crossing. If we don't use indices, how do we find the crossing? Maybe the input is guaranteed to have a single root and the control points are monotonic? Or maybe "no index operations" refers to the de Casteljau recursion itself not needing array indexing (e.g., using a stack or fixed registers)? The source says "implemented with constant memory usage and without index operations". This strongly suggests a register-based implementation where the control points are held in registers and updated in place or via a small fixed buffer.

   *Final Algorithm Description:*
   1. **Input:** Bernstein coefficients $b_0, \dots, b_n$.
   2. **Iteration:** For a fixed number of iterations $I$ (3 to 7):
      a. **Find Crossing:** Identify the parameter $t_{cross}$ where the control polygon intersects the zero axis. In a register-based implementation, this is often the root of the linear interpolant between the first pair of control points with opposite signs, or a weighted average. [G: Assuming the simplest case for "no index ops", if the polygon is convex or monotonic, the crossing is unique. If not, isolation is needed. The parent article "Isolation and Iterative Root Finding" handles isolation. So this method assumes an isolated root.]
      b. **Subdivide:** Apply de Casteljau algorithm to split the control polygon at $t_{cross}$. This produces two new sets of control points.
      c. **Select:** Keep the sub-polygon that contains the root (e.g., the one where the control points bracket zero or have the smallest magnitude at the boundary).
   3. **Output:** The midpoint of the final interval or the value from the final control polygon.

   *Note on "Quadratic Complexity":* De Casteljau is $O(n^2)$. Each step is $O(n^2)$. Total complexity $O(I \cdot n^2)$.

**Formulas:**
- De Casteljau Algorithm for point evaluation and subdivision at parameter $t$:
  $$ b_i^{(0)} = b_i $$
  $$ b_i^{(r)} = (1-t) b_i^{(r-1)} + t b_{i+1}^{(r-1)} \quad \text{for } r=1,\dots,n $$
  The new control points for the left sub-curve are $b_0^{(0)}, b_0^{(1)}, \dots, b_0^{(n)}$.
  The new control points for the right sub-curve are $b_n^{(n)}, b_{n-1}^{(n-1)}, \dots, b_0^{(n)}$.

- Intersection Parameter $t_{cross}$:
  If control points $b_i$ and $b_{i+1}$ have opposite signs, the linear interpolant crosses zero at:
  $$ t_{cross} = \frac{-b_i}{b_{i+1} - b_i} $$
  [G: In a "no index" implementation, if the root is isolated, the crossing is likely between the first and last control points or a specific pair. The source doesn't specify the exact selection of $i$. However, for an isolated root, the control polygon typically stays on one side except near the root. A common heuristic is to use the root of the linear interpolant of the *entire* polygon's bounding box or the first sign change.]

**Parameters:**
- Number of iterations: 3 to 7, depending on the interpolation type (e.g., tri-cubic) [S1].

**Edge Cases and Pitfalls:**
- **Diverging Branches:** The isolation step (finding which sub-polygon to keep) can cause diverging branches on GPU architectures, making it less suitable than LR81 if not implemented carefully [S1].
- **Memory Growth:** Unlike knot-insertion methods, LR81 does not grow memory, avoiding shared memory limits [S1].
- **Precision:** The method relies on the stability of the de Casteljau algorithm, which is numerically stable for Bernstein forms.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def de_casteljau_root_finding(bernstein_coeffs, num_iterations=5):
    """
    Finds the root of a polynomial in Bernstein form using de Casteljau subdivision.
    Assumes the root is isolated within the interval [0, 1].
    
    Args:
        bernstein_coeffs: List of n+1 coefficients b_0, ..., b_n.
        num_iterations: Fixed number of subdivision steps (3-7).
        
    Returns:
        Approximate root t.
    """
    n = len(bernstein_coeffs) - 1
    # Current control points
    b = list(bernstein_coeffs)
    
    for _ in range(num_iterations):
        # 1. Find intersection with zero axis
        # [G] Assuming the root is isolated, we look for the sign change.
        # To avoid index operations in a strict GPU register context, 
        # this might be simplified to a fixed split or a specific crossing.
        # Here we implement the general logic: find the first sign change.
        
        t_cross = 0.5 # Default fallback
        
        # Find crossing between b[i] and b[i+1]
        # Note: In a true "no index" register implementation, this loop 
        # might be unrolled or replaced by a specific geometric test.
        for i in range(n):
            if b[i] * b[i+1] <= 0:
                if b[i+1] - b[i] != 0:
                    t_cross = -b[i] / (b[i+1] - b[i])
                else:
                    t_cross = 0.5 # Degenerate case
                break
        
        # 2. Subdivide using de Casteljau at t_cross
        # We need to keep the sub-polygon containing the root.
        # Calculate left and right control polygons
        
        # Left polygon control points: b_0^(0), b_0^(1), ..., b_0^(n)
        # Right polygon control points: b_n^(n), b_{n-1}^(n-1), ..., b_0^(n)
        
        # Perform de Casteljau to get all intermediate points
        # We can do this in-place or with temporary storage
        temp_b = [list(b) for _ in range(n + 1)]
        
        for r in range(1, n + 1):
            for i in range(n + 1 - r):
                temp_b[r][i] = (1 - t_cross) * temp_b[r-1][i] + t_cross * temp_b[r-1][i+1]
                
        left_poly = [temp_b[r][0] for r in range(n + 1)]
        right_poly = [temp_b[n-r][n-r] for r in range(n + 1)] # b_n^(n), b_{n-1}^(n-1)...
        
        # 3. Select the sub-polygon containing the root
        # Check signs at the boundaries of the sub-polygons
        # Left poly corresponds to [0, t_cross], Right to [t_cross, 1]
        
        # Check if root is in left interval
        # The root is in the left interval if the control polygon of the left part
        # still brackets the root or has the correct sign behavior.
        # Simple heuristic: check if the sign of the function at the midpoint of the
        # sub-interval matches the sign of the root's expected location.
        # Or, check if the control points of the left poly have a sign change.
        
        # [G] Standard approach: if b[0] and b[n] have opposite signs, root is inside.
        # After subdivision, check which sub-poly has a sign change.
        
        left_has_sign_change = False
        for i in range(n):
            if left_poly[i] * left_poly[i+1] <= 0:
                left_has_sign_change = True
                break
                
        if left_has_sign_change:
            b = left_poly
        else:
            b = right_poly
            
    # Return the approximate root
    # The root is approximately the parameter value corresponding to the
    # final control polygon's position.
    # A common estimate is the midpoint of the final interval or the value
    # from the last de Casteljau evaluation.
    # Since we subdivided at t_cross repeatedly, the final interval is small.
    # We can return the midpoint of the final interval [0,1] mapped by the splits.
    # However, a simpler estimate for the root value is the value of the
    # polynomial at the center of the final control polygon's support.
    
    # [G] Since we don't track the interval bounds explicitly in the "no index"
    # variant, we can approximate the root by the value of the first control
    # point of the final polygon? No, that's the value at t=0 of the sub-curve.
    # We need to track the parameter t.
    
    # Let's track the interval [t_min, t_max]
    # This requires storing t_min and t_max.
    pass 
```

*Refined Pseudocode with Interval Tracking:*
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def de_casteljau_root_finding(bernstein_coeffs, num_iterations=5):
    n = len(bernstein_coeffs) - 1
    b = list(bernstein_coeffs)
    t_min = 0.0
    t_max = 1.0
    
    for _ in range(num_iterations):
        # Find crossing in current control polygon
        t_local = 0.5
        found = False
        for i in range(n):
            if b[i] * b[i+1] <= 0:
                denom = b[i+1] - b[i]
                if denom != 0:
                    t_local = -b[i] / denom
                found = True
                break
        
        # Map local t to global t
        t_cross = t_min + t_local * (t_max - t_min)
        
        # De Casteljau Subdivision
        temp_b = [list(b) for _ in range(n + 1)]
        for r in range(1, n + 1):
            for i in range(n + 1 - r):
                temp_b[r][i] = (1 - t_local) * temp_b[r-1][i] + t_local * temp_b[r-1][i+1]
                
        left_poly = [temp_b[r][0] for r in range(n + 1)]
        right_poly = [temp_b[n-r][n-r] for r in range(n + 1)]
        
        # Select sub-polygon
        left_has_sign_change = any(left_poly[i] * left_poly[i+1] <= 0 for i in range(n))
        
        if left_has_sign_change:
            b = left_poly
            t_max = t_cross
        else:
            b = right_poly
            t_min = t_cross
            
    return (t_min + t_max) / 2.0
```

## Subtopics

### [Recursive Short-Stack Bézier Clipping](9504-recursive-short-stack-b-zier-clipping.md)
Recursive Short-Stack Bézier Clipping is a GPU-optimized algorithm for finding the intersection of a ray with a Bézier curve or surface parameterized as a curve in the clipping dimension. It solves the problem of efficiently locating roots of a polynomial function defined by Bézier control points while minimizing register usage and avoiding expensive convex hull intersection tests. It distinguishes itself from standard iterative Bézier Clipping by using a fixed-size stack to limit recursion depth and by aggressively splitting the control polygon when sign changes exceed two, thereby reducing the number of expensive geometric tests required. See [Recursive Short-Stack Bézier Clipping](9504-recursive-short-stack-b-zier-clipping.md).

### [Recursive Subdivision Ray-Frustum/Isosurface Intersection](24375-recursive-subdivision-ray-frustum-isosurface-intersection.md)
This method computes the complete set of parameter values $\mathcal{S}$ where a ray frustum intersects an isosurface defined by parametric patches, including both direct intersections (types 1 and 2) and silhouette intersections (type 3) where the ray misses the surface but the silhouette is visible within the pixel frustum. It distinguishes itself from standard ray tracing by detecting type 3 intersections, which are missed by standard ray-isosurface intersection methods and pixel subdivision sampling approaches. It builds on [de Casteljau-based root finding](1596-de-casteljau-based-root-finding.md) by using recursive subdivision to isolate roots and Newton-Raphson for refinement, while employing an Oriented Bounding Box (OBB) for efficient culling. See [Recursive Subdivision Ray-Frustum/Isosurface Intersection](24375-recursive-subdivision-ray-frustum-isosurface-intersection.md).

### Knot insertion root finding
A root finding algorithm based on knot insertion. It has linear convergence speed and linear complexity per step [S1]. It requires index operations, and the used memory grows with every iteration step, limiting the maximum number of iterations [S1]. For degree 9 (tri-cubic), it has an execution time of 1.0 (relative), MSE 0.034, and max err 0.85 [S1].

### Regula Falsi with De Casteljau
A root finding method using Regula Falsi combined with De Casteljau subdivision for root isolation [S1].

## Operating characteristics
- **Time Complexity:** Quadratic complexity per step due to the de Casteljau algorithm ($O(n^2)$ per iteration) [S1].
- **Convergence:** Quadratic convergence speed [S1].
- **Memory Usage:** Constant memory usage, independent of the number of iterations, and no index operations required [S1].
- **Performance:** For degree 9 (tri-cubic), it has an execution time of 0.076 (relative to worst result 1.0), MSE 0.003, and max err 0.66 [S1]. It is more than 10 times faster than the MR07 knot insertion algorithm [S1].
- **Strengths:** High speed on GPU architectures due to constant memory and lack of diverging branches in the core loop (compared to isolation-heavy methods) [S1].
- **Limitations:** Requires the root to be isolated; the isolation step itself can be poorly suited for CUDA due to diverging branches if not handled by a preceding isolation method [S1].
- **When to use:** When high performance is required on GPU and the root is already isolated or the method is used in conjunction with an isolation step.
- **When not to use:** When memory is extremely constrained and $n$ is very large (though memory is constant, $O(n^2)$ ops per step might be costly for high degrees), or when the root is not isolated.

## Background
The method is based on the idea of subdividing the control polygon using the de Casteljau algorithm at the intersection of the control polygon with the zero axis [S1]. It is referred to as [LR81] in the literature [S1]. It was developed as an alternative to knot-insertion methods like [MR07] to overcome memory growth and index operation overheads [S1]. It is used in volume rendering for finding the first intersection of a viewing ray with an isosurface defined by trivariate polynomials [S1].

## Sources
[S1] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
