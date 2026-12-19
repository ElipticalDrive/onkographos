# Lipschitz Transformation Bounds

Also called: Distances to Transformed Objects, SDF Transformation with Lipschitz Bounds, Transformed implicit surfaces

## Overview
Lipschitz Transformation Bounds provide a method for computing accurate distance fields for implicitly defined surfaces after applying spatial transformations by adjusting the distance estimate using the Lipschitz constant of the inverse transformation [S1]. Unlike standard Euclidean ray marching which assumes the metric is preserved, this method compensates for the distortion introduced by non-isometric transforms, preventing ray tunneling and ensuring the distance function remains a valid lower bound [S1]. It sets itself apart from [Uniform Scaling of SDFs](2394-uniform-scaling-of-sdfs.md) by handling general non-uniform and non-linear deformations, and from [Spatial and nD transforms](3106-spatial-and-nd-transforms.md) by explicitly deriving and applying the Lipschitz bound to correct the distance value rather than just transforming the query point [S1].

## How it works
**Inputs and Outputs:**
- Input: A base Signed Distance Field (SDF) function $f(\mathbf{x})$, a spatial transformation $T(\mathbf{x})$, and a query point $\mathbf{x}$ in the transformed space [S1].
- Output: The corrected distance $d$ to the transformed implicit surface at $\mathbf{x}$ [S1].

**Data Structures:**
- The transformation $T$ is defined by its inverse $T^{-1}$, which maps the query point back to the object's local space [S1].
- The Lipschitz constant $L$ is a scalar value derived from the maximum norm of the Jacobian of $T^{-1}$ over the relevant domain [S1].

**Method Steps:**
1. **Define the Transformed Surface:** The transformed implicit surface is defined as the set of points where the base function evaluated at the inverse-transformed coordinates is zero [S1]:
   $$ f(T^{-1}(\mathbf{x})) = 0 \quad \text{(Eq. 44)} $$
2. **Compute Local Distance:** Evaluate the base SDF at the inverse-transformed point to get the uncorrected distance:
   $$ d_{local} = f(T^{-1}(\mathbf{x})) $$
3. **Determine Lipschitz Constant ($L$):** Calculate the Lipschitz constant of the inverse transformation $T^{-1}$ [S1]. The Lipschitz constant of the composition is no greater than the product of the component Lipschitz constants [S1]. The specific method for determining $L$ depends on the type of transformation:
   - **Isometry:** If $T$ is an isometry (rotation, translation, reflection), distances are preserved. The distance returned by the base SDF needs no adjustment [S1]:
     $$ d(T^{-1}(\mathbf{0})) = d(T^{-1}(\mathbf{x}) - T^{-1}(\mathbf{0})) \quad \text{(Eq. 45)} $$
     Here, the effective Lipschitz constant is 1 [S1].
   - **Uniform Scale:** If $T$ is a uniform scale by factor $s$, the inverse is a scale by $1/s$. The distance is scaled by $1/s$ [S1]:
     $$ d(s T^{-1}(\mathbf{0})) = \frac{1}{s} d(T^{-1}(\mathbf{x}) - T^{-1}(\mathbf{0})) \quad \text{(Eq. 47)} $$
     The Lipschitz constant of the inverse scale is $1/s$ [S1].
   - **Linear Deformation:** For a general linear transformation, the Lipschitz constant is found by the power method, which iteratively finds the largest eigenvalue of a matrix [S1, G].
   - **Taper:** For a taper deformation scaling two axes by a function $\alpha(z)$ of the third axis, the Lipschitz constant is determined by the tightest tapering [S1]:
     $$ Lip_{taper} = \min \frac{1}{\alpha(z)} \quad \text{(Eq. 49)} $$
     See [Lipschitz Bound Computation for Tapering Transformation](#lipchitz-bound-computation-for-tapering-transformation) for the exact Jacobian norm calculation.
   - **Twist:** For a twist deformation rotating two axes by a linear function $\theta(z)$ of the third axis, the transformation is not Lipschitz over unbounded domains [S1]. It must be constrained to a domain like a unit cylinder along the twisting axis [S1]. The Lipschitz constant is computed from the worst-case scenario within these bounds [S1]:
     $$ Lip_{twist} = \sqrt{4 + \frac{\theta^2}{4}} \quad \text{(Eq. 51)} $$
4. **Apply Bound Correction:** The final distance is the local distance divided by the Lipschitz constant $L$ of the inverse transformation [S1, S3]:
   $$ d_{corrected} = \frac{d_{local}}{L} $$
   If the base SDF is not 1-Lipschitz, it must first be normalized by its own bound $K$ (see [Lipschitz Normalization](#lipchitz-normalization)) before applying the transformation bound [S3].

**Parameters:**
- $s$: Uniform scale factor [S1].
- $\alpha(z)$: Tapering coefficient function along the vertical axis [S1].
- $\theta$: Twist angle parameter [S1].

**Edge Cases and Pitfalls:**
- **Unbounded Twist:** Twisting is not Lipschitz on unbounded domains because the distance between transformed points can grow arbitrarily large relative to the original distance [S1]. It must be constrained to a specific domain (e.g., a unit cylinder) to compute a valid bound [S1].
- **Precision:** The Lipschitz constant must be computed accurately. For tapering, interval analysis or exact derivative evaluation is recommended to avoid underestimating the bound, which would cause ray tunneling [S2].
- **Composition:** When multiple transformations are composed, the total Lipschitz constant is the product of the individual constants [S1]. Care must be taken to compute the bound of the inverse composition, which is not simply the inverse of the forward composition's bound [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_lipschitz_bound_transformation_distance(base_sdf, inverse_transform, query_point, transform_type, params):
    # Step 1: Transform query point to local space
    local_point = inverse_transform(query_point)
    
    # Step 2: Evaluate base SDF
    local_distance = base_sdf(local_point)
    
    # Step 3: Determine Lipschitz constant L of the inverse transformation
    if transform_type == 'isometry':
        L = 1.0
    elif transform_type == 'uniform_scale':
        L = 1.0 / params['scale']
    elif transform_type == 'taper':
        alpha_func = params['alpha_func']
        # Compute min(1/alpha(z)) over the domain
        min_alpha = min(alpha_func(params['domain'][0]), alpha_func(params['domain'][1]))
        if min_alpha == 0:
            raise ValueError("Taper function alpha(z) cannot be zero")
        L = 1.0 / min_alpha
    elif transform_type == 'twist':
        # Constrained to unit cylinder; worst-case bound
        L = math.sqrt(4 + (params['theta'] ** 2) / 4)
    else:
        # Generic linear deformation: compute largest eigenvalue of Jacobian of T_inv
        jacobian = compute_jacobian_inverse_transform(inverse_transform, local_point)
        L = compute_spectral_norm(jacobian)
        
    # Step 4: Apply correction
    corrected_distance = local_distance / L
    return corrected_distance

def compute_jacobian_inverse_transform(inverse_transform, point, eps=1e-6):
    """Computes the Jacobian matrix of the inverse transformation at a point using finite differences."""
    j = [[0.0]*3 for _ in range(3)]
    for i in range(3):
        p_plus = list(point)
        p_plus[i] += eps
        diff = inverse_transform(p_plus)
        ref = inverse_transform(point)
        for k in range(3):
            j[k][i] = (diff[k] - ref[k]) / eps
    return j

def compute_spectral_norm(matrix):
    """Computes the spectral norm (largest singular value) using the power method on M^T M."""
    M = matrix
    MTM = [[sum(M[k][i]*M[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    v = [1.0, 1.0, 1.0]
    for _ in range(100):
        v_new = [sum(MTM[i][j]*v[j] for j in range(3)) for i in range(3)]
        norm = math.sqrt(sum(x*x for x in v_new))
        v = [x/norm for x in v_new]
    eigenvalue = sum(v[i]*sum(MTM[i][j]*v[j] for j in range(3)) for i in range(3))
    return math.sqrt(max(0.0, eigenvalue))
```

## Subtopics

### [Warped-Space SDF Ray Marching](4726-warped-space-sdf-ray-marching.md)
Warped-Space SDF Ray Marching is a technique for rendering scenes with regularly spaced geometry (such as urban environments) by defining the scene in a sheared coordinate space ("road space") where buildings are axis-aligned, simplifying distance field computation. It differs from standard Euclidean ray marching by applying a safety factor to the computed distances to compensate for the non-Euclidean metric introduced by the spatial transformation, preventing the ray from tunneling through walls.

### [SDF Deformations](5879-sdf-deformations.md)
SDF Deformations apply a non-uniform spatial distortion to a Signed Distance Field by warping the coordinate space. This technique generates complex, organic, or mechanical deformations (such as twisted cables) from simple primitive SDFs without requiring explicit mesh topology. It is distinguished from [Warped-Space SDF Ray Marching](4726-warped-space-sdf-ray-marching.md) by its explicit handling of multiphase SDFs and the mathematical constraint of the Lipschitz constant to preserve distance accuracy.

### Lipschitz Bound Computation for Tapering Transformation
A method to compute the bound of the norm of the Jacobian for a tapering transformation to determine the Lipschitz bound [S2]. For a tapering transformation $\omega^{-1}(\mathbf{p}) = (\alpha(z)x, \alpha(z)y, z)$ where $\beta = \alpha'$, the Jacobian matrix is:
$$ \mathbf{J}_{\omega^{-1}} = \begin{pmatrix} \alpha & 0 & \beta \\ 0 & \alpha & 0 \\ \beta & 0 & 1 \end{pmatrix} $$
The Euclidean norm of the Jacobian is:
$$ \|\mathbf{J}_{\omega^-}\| = \frac{1}{\sqrt{2}}\sqrt{\alpha^2 + 2\beta^2 + 1 + (1 + \alpha)\sqrt{\alpha^2 - 2\alpha + 4\beta^2 + 1}} $$
For a given input interval, this norm can be obtained by developing the equation or by interval analysis [S2].

### Lipschitz Normalization
A preprocessing step that transforms any signed distance function $f$ into a lower-bound distance function satisfying the 1-Lipschitz condition by dividing it by a known Lipschitz bound $K$ [S3]. The formula is:
$$ f_{normalized} = \frac{f}{K} $$
where $K$ is the Lipschitz bound of the original field function $f$, ensuring $\|\nabla f\| \le 1$ everywhere [S3]. The value of $K$ depends on the primitive/operator and must be computed or known a priori [S3].

## Operating characteristics
- **Time Complexity:** The core computation involves evaluating the inverse transformation and the base SDF, which is $O(1)$ per query [S1]. Computing the Lipschitz constant may require additional operations (e.g., eigenvalue decomposition for linear transforms, or interval analysis for tapering), but these are typically precomputed or cached for uniform transformations [S1, S2].
- **Memory Complexity:** $O(1)$ for storing the Lipschitz constant [G]. No additional data structures are required beyond those for the base SDF [G].
- **Measured Performance:** Performance depends on the complexity of the base SDF and the transformation [G]. For simple primitives, the overhead of computing the Lipschitz bound is negligible [G].
- **Scaling:** The method scales well with scene complexity as it is a local operation [G].
- **Strengths:** Provides mathematically guaranteed lower bounds for distances, preventing ray tunneling in transformed spaces [S1]. Works with any transformation where the Lipschitz constant of the inverse can be computed [S1].
- **Limitations:** Requires the Lipschitz constant to be known or computable [S1]. For complex non-linear transformations, computing the bound can be difficult [S2]. Twisting requires domain constraints [S1].
- **When to Use:** When rendering scenes with scaled, rotated, or deformed SDF primitives where distance accuracy is critical [S1].
- **When Not to Use:** When the transformation is complex and the Lipschitz bound is difficult to compute or varies significantly across the domain, making a single bound too conservative [S2].

## Background
The concept of using Lipschitz constants to bound distances in transformed spaces originates from the foundational work on Sphere Tracing by John C. Hart et al. [S1]. The paper "Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces" (1992) introduced the use of Lipschitz bounds to ensure the safety of the sphere tracing algorithm when applied to transformed implicit surfaces [S1]. The specific formulas for isometries, uniform scales, tapers, and twists were derived in this context [S1]. Later work, such as "Segment Tracing Using Local Lipschitz Bounds" [S2], extended these ideas to local interval analysis for computing bounds [S2]. "Lipschitz Pruning: Hierarchical Simplification of Primitive‐Based SDFs" [S3] applies Lipschitz criteria to simplify SDF expressions in space-centric regions, contrasting with classical tree-based pruning that relies on bounding volumes [S3].

## Sources
[S1] Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S2] Segment Tracing Using Local Lipschitz Bounds, https://doi.org/10.1111/cgf.13951, fetched 2026-10-26
[S3] Lipschitz Pruning: Hierarchical Simplification of Primitive‐Based SDFs, https://doi.org/10.1111/cgf.70057, fetched 2026-10-26
