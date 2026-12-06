# Two-Step Surface Reconstruction Method

Also called: Improved signed marching cubes method, Signed Marching Cubes (SMC), Signed Marching Cubes with FMM, Two-Step Surface Reconstruction Method Using Signed Marching Cubes, Two-step reconstruction

## Overview
The Two-Step Surface Reconstruction Method is an acceleration technique for extracting isosurfaces from implicit functions, specifically designed to mitigate the computational bottleneck of evaluating all voxels in traditional Marching Cubes [S1]. It solves the problem of excessive calculation time by filtering out invalid voxels (those far from the isosurface) using a low-cost rough evaluation, then accurately evaluating only the valid boundary voxels [S1]. Unlike surface-following methods such as [Voxel Growing](11865-voxel-growing.md), it does not require seed voxels and guarantees the recovery of complete isosurfaces, including disconnected components [S1].

## How it works
The method combines Radial Basis Function (RBF) interpolation with the Fast Multipole Method (FMM) to evaluate the implicit function. It operates in two distinct evaluation phases: a coarse sign determination phase and a high-precision evaluation phase.

### Inputs and Outputs
*   **Inputs:**
    *   A set of $N$ interpolation points $\{x_1, ..., x_N\}$ with associated weights $\omega_i$ and signs (interior, exterior, or on-surface).
    *   Reconstruction parameters: Voxel size $S_c$, lower expansion order $p_0$, higher expansion order $p$.
*   **Outputs:**
    *   A triangular mesh representing the target isosurface.

### Data Structures
*   **Voxel Grid:** The reconstruction region is divided into a grid of voxels $C$. Each voxel is classified as:
    *   $C_{int}$: Interior voxels (sign is unambiguously negative).
    *   $C_{ext}$: Exterior voxels (sign is unambiguously positive).
    *   $C_{bou}$: Boundary voxels (sign is ambiguous or near zero).
*   **FMM Moments:** Pre-computed moments $\Psi_n(y)$ for the source points, allowing $O(1)$ evaluation per point after $O(N)$ setup [S1].

### Implicit Function Definition
The implicit function $s(x)$ is defined as [S1]:
$$ s(x) = \sum_{j=1}^{N} \omega_j \Phi(x, x_j) + p(x) $$
where $\Phi$ is the radial basis kernel (e.g., biharmonic or triharmonic spline) and $p(x)$ is a polynomial part (e.g., $p(x) = c_1 + c_2 x + c_3 y + c_4 z$) satisfying side conditions $\sum \omega_i = \sum \omega_i x_i = \sum \omega_i y_i = \sum \omega_i z_i = 0$ [S1].

### FMM Approximation
The kernel $\Phi(x, y)$ is approximated using a finite series of order $p$ [S1]:
$$ \Phi(x, y) = \sum_{n=1}^{p} \phi_n(x)\psi_n(y) + R_p(x, y) $$
The approximate function value $s_p(x)$ is computed as [S1]:
$$ s_p(x) = \sum_{n=1}^{p} \Psi_n(y)\phi_n(x) $$
where $\Psi_n(y) = \sum_{j=1}^{N} \omega_j \psi_n(y_j)$ are pre-computed moments. The evaluation error $\varepsilon_p$ is [S1]:
$$ \varepsilon_p = \sum_{j=1}^{N} \omega_j R_p(x, y_j) $$

### Algorithm Steps

1.  **Parameter Specification:**
    *   Determine the minimum bounding box of the sampling data with axis lengths $l_1, l_2, l_3$.
    *   Calculate reference length $l_0$ based on $l_2$ and $l_3$ [S1]:
        $$ l_0 = \begin{cases} 0.1 l_2 & \text{if } l_3 < 0.1 l_2 \\ 0.05 l_3 & \text{if } 0.1 l_2 \le l_3 \le 0.5 l_2 \\ 0.025 l_3 & \text{if } l_3 > 0.5 l_2 \end{cases} $$
    *   Select voxel size $S_c$ based on desired accuracy [S1]:
        $$ S_c = \begin{cases} 5 l_0 & \text{coarse} \\ l_0 & \text{general} \\ 0.3 l_0 & \text{fine} \end{cases} $$
    *   Select expansion orders: $p_0 \in [5, 8]$ for rough evaluation, $p \in [9, 12]$ for exact evaluation [S1].

2.  **Precompute FMM Expansions:**
    *   Compute moments $\Psi_n(y)$ for both orders $p_0$ and $p$ using the black-box FMM [S1].

3.  **Construct Implicit Function:**
    *   Solve the interpolation constraints to determine weights $\omega_i$ and polynomial coefficients [S1].

4.  **Grid Generation:**
    *   Define the reconstruction region using the minimum bounding box.
    *   Divide the region into voxels $C$ with size $S_c$ [S1].

5.  **Rough Evaluation (Step 1):**
    *   Traverse all voxels $C$.
    *   For each vertex of each voxel, compute the approximate function value $s_{p_0}(x)$ using order $p_0$ [S1].
    *   Determine the sign of the function value $f(x)$ using the error bound $\varepsilon_{p_0}$ [S1]:
        $$ f(x) = \begin{cases} > 0 & \text{if } s_{p_0}(x) > 0 \text{ and } s_{p_0}(x) - \varepsilon_{p_0} > 0 \\ < 0 & \text{if } s_{p_0}(x) < 0 \text{ and } s_{p_0}(x) + \varepsilon_{p_0} < 0 \\ \text{ambiguous} & \text{otherwise} \end{cases} $$
    *   Classify voxels:
        *   If all 8 vertices have unambiguous signs, classify the voxel as $C_{int}$ (if negative) or $C_{ext}$ (if positive) [S1].
        *   If any vertex has an ambiguous sign, classify the voxel as a potential boundary voxel $C_{bou}$ [S1].

6.  **Exact Evaluation (Step 2):**
    *   Traverse only the boundary voxels $C_{bou}$ [S1].
    *   For each vertex of these voxels, compute the accurate function value $s_p(x)$ using order $p$ [S1].

7.  **Marching Cubes:**
    *   Apply the standard Marching Cubes algorithm to each voxel in $C_{bou}$ using the accurate values $s_p(x)$ and a lookup table to determine intersection topologies [S1].

8.  **Mesh Assembly:**
    *   Unite the triangular facets from all boundary voxels to form the complete mesh [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_step_surface_reconstruction(interpolation_points, voxel_size_sc, p_low, p_high):
    """
    interpolation_points: List of (x, y, z, weight, sign)
    voxel_size_sc: Float, size of the voxel grid
    p_low: Integer, expansion order for rough evaluation
    p_high: Integer, expansion order for exact evaluation
    """
    # Step 1-2: Precompute FMM moments for both orders
    # Note: In practice, use a library like Scal-FMM. Here we assume a black-box function.
    moments_low = compute_fmm_moments(interpolation_points, p_low)
    moments_high = compute_fmm_moments(interpolation_points, p_high)
    
    # Step 3: Solve for weights (Implicit modeling)
    # This step depends on the specific RBF and polynomial constraints.
    weights = solve_interpolation_constraints(interpolation_points)
    
    # Step 4: Define Grid
    bounding_box = get_minimum_bounding_box(interpolation_points)
    voxel_grid = create_voxel_grid(bounding_box, voxel_size_sc)
    
    boundary_voxels = []
    
    # Step 5: Rough Evaluation
    for voxel in voxel_grid:
        vertices = voxel.get_vertices()
        vertex_signs = []
        is_boundary = False
        
        for v in vertices:
            # Evaluate with low order
            val_low = evaluate_fmm(v, moments_low, weights)
            err_low = compute_error_bound(v, moments_low, weights, p_low)
            
            # Determine sign
            if val_low > 0 and (val_low - err_low) > 0:
                vertex_signs.append(1) # Positive
            elif val_low < 0 and (val_low + err_low) < 0:
                vertex_signs.append(-1) # Negative
            else:
                vertex_signs.append(0) # Ambiguous
                is_boundary = True
        
        # If any vertex is ambiguous, the voxel is a boundary voxel
        if is_boundary:
            boundary_voxels.append(voxel)
            
    # Step 6: Exact Evaluation
    accurate_values = {}
    for voxel in boundary_voxels:
        vertices = voxel.get_vertices()
        for v in vertices:
            # Evaluate with high order
            val_high = evaluate_fmm(v, moments_high, weights)
            accurate_values[v] = val_high
            
    # Step 7-8: Marching Cubes and Assembly
    mesh = Mesh()
    for voxel in boundary_voxels:
        # Get accurate values for this voxel's vertices
        vertex_vals = [accurate_values[v] for v in voxel.get_vertices()]
        # Apply standard Marching Cubes lookup
        triangles = marching_cubes_lookup(vertex_vals)
        mesh.add_triangles(triangles)
        
    return mesh

def evaluate_fmm(point, moments, weights):
    """
    Evaluates the implicit function at a point using precomputed FMM moments.
    s_p(x) = sum_{n=1}^{p} Psi_n(y) * phi_n(x)
    """
    # This function implements the summation of the finite series expansion
    # phi_n(x) are basis functions dependent on the point x and order p
    result = 0.0
    for n in range(1, len(moments) + 1):
        result += moments[n-1] * compute_basis_function(point, n)
    return result

def compute_error_bound(point, moments, weights, p):
    """
    Computes the residual error epsilon_p.
    epsilon_p = sum_{j=1}^{N} omega_j * R_p(x, y_j)
    """
    # In a black-box FMM, this error is often provided or estimated.
    # For implementation, one might use a conservative bound or the library's error estimate.
    # Here we assume a function that returns the max residual for the given order.
    return get_fmm_residual_error(p)
```

### Parameters and Typical Values
*   **Voxel Size ($S_c$):** Determined by the reference length $l_0$ derived from the bounding box dimensions. Coarse: $5l_0$, General: $l_0$, Fine: $0.3l_0$ [S1].
*   **Lower Expansion Order ($p_0$):** 5 to 8 [S1].
*   **Higher Expansion Order ($p$):** 9 to 12 [S1].
*   **Evaluation Error ($\varepsilon_p$):** Used as a threshold. If $|s_{p_0}(x)| \le \varepsilon_{p_0}$, the sign is ambiguous [S1].

### Edge Cases and Pitfalls
*   **Ambiguous Sign:** If the rough evaluation $s_{p_0}(x)$ is close to zero such that $s_{p_0}(x) - \varepsilon_{p_0} \le 0$ (for positive check) or $s_{p_0}(x) + \varepsilon_{p_0} \ge 0$ (for negative check), the sign cannot be determined reliably. These voxels are treated as boundary voxels requiring exact evaluation [S1].
*   **Small Objects:** If the target object size is smaller than the specified reconstruction voxel size $S_c$, the object cannot be detected, leading to failure reconstruction. A smaller voxel size must be specified to recover undetected objects [S1].
*   **Sharp Features:** Like standard Marching Cubes, the method may fail to recover sharp geometry features of the target isosurface [S1].
*   **Non-Intersecting Objects:** The method may fail to detect objects that do not intersect with the voxels. This is handled by specifying a smaller voxel size [S1].

## Operating characteristics
*   **Time Complexity:** Traditional Marching Cubes requires $O(N)$ operations per point for direct RBF evaluation. FMM accelerates this to $O(N)$ total setup and $O(1)$ per point. The two-step method reduces total time by avoiding high-precision FMM (high $p$) for non-boundary voxels [S1].
*   **Memory Complexity:** Requires storage for FMM moments for two expansion orders and the voxel grid.
*   **Measured Performance:**
    *   For a model with $N=10,704$ points and $S_c=5$, the ratio of high-precision evaluations to total evaluations was 1.92% [S1].
    *   For a model with $N=6,999$ points and $S_c=2$, the ratio was 22.53% [S1].
    *   Efficiency improvement is more obvious with decreasing voxel size [S1].
*   **Strengths:**
    *   Does not depend on initial seed voxels, ensuring complete recovery of the isosurface even with multiple disconnected components [S1].
    *   Significantly reduces calculation for invalid voxels compared to traditional Marching Cubes [S1].
*   **Limitations:**
    *   Cannot recover sharp geometry features as well as other methods.
    *   Fails if objects are smaller than the voxel size.
    *   Requires careful tuning of $p_0$ and $p$ to balance speed and accuracy [S1].

## Background
The method was presented by J. Zhang and D. Zhong in *Applied Sciences* in 2022 [S1]. It builds upon the Signed Marching Cubes (SMC) concept and the Fast Multipole Method (FMM) for accelerating RBF evaluations. It addresses the limitations of surface-following methods (like Voxel Growing) which require seed voxels and may fail on disconnected parts, and traditional Marching Cubes which evaluates all voxels regardless of relevance [S1]. The implementation in the source paper used the Scal-FMM library for single point FMM and VTK for visualization [S1].

## Sources
[S1] A Two-Step Surface Reconstruction Method Using Signed Marching Cubes, https://doi.org/10.3390/app12041792, fetched 2026-10-27
