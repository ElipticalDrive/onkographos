# Two-Step Surface Reconstruction Method

Also called: Improved signed marching cubes method, Signed Marching Cubes (SMC), Signed Marching Cubes with FMM, Two-Step Surface Reconstruction Method Using Signed Marching Cubes, Two-step reconstruction

## Overview
The Two-Step Surface Reconstruction Method accelerates isosurface extraction from implicit functions by filtering non-boundary voxels using a low-cost rough evaluation before performing accurate evaluation only on potential boundary voxels [S1]. It solves the problem of excessive computation time in traditional Marching Cubes, which evaluates all voxels regardless of whether they intersect the target isosurface [S1]. Unlike surface-following methods that require seed voxels and may fail to recover disconnected components, this method guarantees complete isosurface recovery without seed dependencies [S1].

## How it works
The method operates on a structured 3D grid, building on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md). It assumes the implicit function $f(x)$ is defined via Radial Basis Function (RBF) interpolation, accelerated by the Fast Multipole Method (FMM) [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Set of interpolation points $\{x_1, \dots, x_N\}$ with associated weights $\omega_i$ and signs (interior, exterior, or on surface) [S1].
    *   Reconstruction parameters: Voxel size $S_c$, lower expansion order $p_0$, higher expansion order $p$ [S1].
    *   Specified evaluation error $\varepsilon_e$ [S1].
*   **Outputs:**
    *   A triangular mesh representing the target isosurface [S1].

### Data Structures
*   **Voxel Grid:** A 3D array representing the reconstruction region, divided into voxels $C$ based on the minimum bounding box of the sampling data [S1].
*   **Voxel Classification:** Each voxel is classified into one of three sets:
    *   $C_{int}$: Interior voxels (sign is unambiguously negative).
    *   $C_{ext}$: Exterior voxels (sign is unambiguously positive).
    *   $C_{bou}$: Boundary voxels (sign is ambiguous or value is near zero) [S1].
*   **Function Values:** For each vertex of a voxel in $C_{bou}$, the accurate function value $s_p(x)$ is stored [S1].

### Formulas
The implicit function $s(x)$ is defined as [S1]:
$$ s(x) = \sum_{j=1}^{N} \omega_j \Phi(x, x_j) + p(x) $$
where $\Phi$ is the radial basis kernel, and $p(x)$ is a polynomial part (e.g., $p(x) = c_1 + c_2 x + c_3 y + c_4 z$) [S1].

The FMM approximates the kernel $\Phi(x, y)$ using a finite series [S1]:
$$ \Phi(x, y) = \sum_{n=1}^{p} \phi_n(x)\psi_n(y) + R_p(x, y) $$
where $p$ is the expansion order and $R_p(x, y)$ is the residual [S1].

The approximate function value $s_p(x)$ is computed as [S1]:
$$ s_p(x) = \sum_{n=1}^{p} \Psi_n(y)\phi_n(x) $$
where $\Psi_n(y) = \sum_{j=1}^{N} \omega_j \psi_n(y_j)$ are pre-computed moments [S1].

The evaluation error $\varepsilon_p$ is defined as [S1]:
$$ \varepsilon_p = \sum_{j=1}^{N} \omega_j R_p(x, y_j) > 0 $$

The sign of the function value $f(x)$ is determined by [S1]:
$$ f(x) = \begin{cases} > 0, & \text{if } s_p(x) > 0 \text{ and } s_p(x) - \varepsilon_p > 0 \\ < 0, & \text{if } s_p(x) < 0 \text{ and } s_p(x) + \varepsilon_p < 0 \end{cases} $$

For exterior voxels where the accurate value $s_p(x) = \sigma > 0$, the optimized lower expansion order $p_0$ satisfies [S1]:
$$ \varepsilon_{p_0-1} > \sigma > \varepsilon_{p_0} > \varepsilon_e \quad \text{and} \quad s_{p_0}(x) - \varepsilon_{p_0} > 0 $$

For interior voxels where $s_p(x) = \sigma < 0$, the optimized $p_0$ satisfies [S1]:
$$ \varepsilon_{p_0-1} > |\sigma| > \varepsilon_{p_0} > \varepsilon_e \quad \text{and} \quad s_{p_0}(x) + \varepsilon_{p_0} < 0 $$

### Parameters
*   **Expansion Order ($p$):** The order of the finite series in FMM. Higher $p$ increases accuracy but consumes more time [S1].
    *   Recommended higher expansion order $p$: 9 to 12 [S1].
    *   Recommended lower expansion order $p_0$: 5 to 8 [S1].
*   **Voxel Size ($S_c$):** Determined by modeler requirements for precision. Three accuracy levels are defined based on a reference length $l_0$ [S1]:
    *   Coarse: $S_c = 5l_0$
    *   General: $S_c = l_0$
    *   Fine: $S_c = 0.3l_0$
*   **Reference Length ($l_0$):** Determined by the minimum bounding box of the sampling data with axis lengths $l_1, l_2, l_3$ (where $l_{10} < l_{20} < l_{30}$ are reference axes) [S1]:
    *   If $l_3 < 0.1 l_2$: $l_0 = 0.1 l_2$
    *   If $0.1 l_2 \le l_3 \le 0.5 l_2$: $l_0 = 0.05 l_3$
    *   If $l_3 > 0.5 l_2$: $l_0 = 0.025 l_3$
    *   The coefficients 0.1, 0.05, and 0.025 are determined by experience and manual adjustment [S1].

### Algorithm Steps
1.  **Specify Parameters:** Set voxel size $S_c$, lower expansion order $p_0$, and higher expansion order $p$ [S1].
2.  **Precompute Expansions:** Use the black-box FMM to precompute expansions of the radial basis kernel function [S1].
3.  **Construct Implicit Function:** Solve the interpolation equation from sampling data to obtain the implicit function $f(x)$ [S1].
4.  **Define Region:** Determine the reconstruction region using the minimum bounding box of the sampling data. Divide this region into voxels $C$ [S1].
5.  **Rough Evaluation:** Traverse all voxels $C$. Estimate the sign of each cube vertex using $s_{p_0}(x)$ with the lower expansion order $p_0$ via FMM [S1].
6.  **Screening:** Classify voxels based on the rough evaluation [S1]:
    *   If $s_{p_0}(x) - \varepsilon_{p_0} > 0$ for all vertices, the voxel is exterior ($C_{ext}$).
    *   If $s_{p_0}(x) + \varepsilon_{p_0} < 0$ for all vertices, the voxel is interior ($C_{int}$).
    *   Otherwise, the voxel is a boundary voxel ($C_{bou}$) [S1].
    *   Eliminate $C_{int}$ and $C_{ext}$ to obtain $C_{bou}$ [S1].
7.  **Exact Evaluation:** Traverse $C_{bou}$. Compute accurate function values using $s_p(x)$ with the higher expansion order $p$ via FMM [S1].
8.  **Triangulation:** Apply standard Marching Cubes to each boundary cube in $C_{bou}$ using the lookup table and the accurate function values to extract triangles [S1].
9.  **Output:** Unite the triangular facets to obtain the complete triangular mesh [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_step_surface_reconstruction(interpolation_points, weights, kernel_function, polynomial_part, 
                                    voxel_size, p_low, p_high, eval_error):
    """
    Implements the Two-Step Surface Reconstruction Method.
    
    Args:
        interpolation_points: List of 3D points {x_j}.
        weights: List of weight coefficients {omega_j}.
        kernel_function: Radial basis kernel Phi(x, y).
        polynomial_part: Polynomial function p(x).
        voxel_size: Size of the voxel grid cells.
        p_low: Lower expansion order for rough evaluation.
        p_high: Higher expansion order for exact evaluation.
        eval_error: Specified evaluation error epsilon_e.
        
    Returns:
        List of triangles forming the isosurface.
    """
    # Step 1 & 2: Precompute FMM expansions and moments
    # Using black-box FMM to accelerate RBF evaluation
    # Precompute moments Psi_n(y) for n in 1..p_high
    moments_high = precompute_fmm_moments(interpolation_points, weights, p_high)
    moments_low = precompute_fmm_moments(interpolation_points, weights, p_low)
    
    # Step 3: Construct implicit function (weights and polynomial coefficients are assumed solved)
    # f(x) is represented by the RBF interpolant s(x)
    
    # Step 4: Define reconstruction region
    bounding_box = get_minimum_bounding_box(interpolation_points)
    voxel_grid = create_voxel_grid(bounding_box, voxel_size)
    
    # Step 5 & 6: Rough Evaluation and Screening
    boundary_voxels = []
    
    for voxel in voxel_grid:
        vertices = voxel.get_vertices()
        is_boundary = False
        
        # Evaluate all 8 vertices with lower expansion order
        vertex_values_low = []
        for v in vertices:
            val = evaluate_rbf_fmm(v, moments_low, polynomial_part)
            vertex_values_low.append(val)
            
        # Check if voxel is definitely interior or exterior
        # Exterior: all vertices satisfy s_p0(x) - epsilon_p0 > 0
        is_exterior = all(val - get_error(p_low) > 0 for val in vertex_values_low)
        
        # Interior: all vertices satisfy s_p0(x) + epsilon_p0 < 0
        is_interior = all(val + get_error(p_low) < 0 for val in vertex_values_low)
        
        if not is_exterior and not is_interior:
            boundary_voxels.append(voxel)
            
    # Step 7: Exact Evaluation
    boundary_voxel_data = {}
    for voxel in boundary_voxels:
        vertices = voxel.get_vertices()
        vertex_values_high = []
        for v in vertices:
            # Evaluate with higher expansion order for accuracy
            val = evaluate_rbf_fmm(v, moments_high, polynomial_part)
            vertex_values_high.append(val)
        boundary_voxel_data[voxel] = vertex_values_high
        
    # Step 8: Marching Cubes Triangulation
    triangles = []
    for voxel, values in boundary_voxel_data.items():
        # Use standard Marching Cubes lookup table with the 8 accurate values
        case_index = get_marching_cubes_case_index(values)
        voxel_triangles = get_triangles_from_lookup(case_index, voxel, values)
        triangles.extend(voxel_triangles)
        
    return triangles

def evaluate_rbf_fmm(point, moments, polynomial_part):
    """
    Evaluates the RBF implicit function at a point using precomputed FMM moments.
    s_p(x) = sum(Psi_n(y) * phi_n(x)) + p(x)
    """
    # Sum over expansion orders n
    rbf_sum = 0
    for n in range(len(moments)):
        # phi_n(x) is the basis function component for order n
        phi_n_x = get_basis_function_component(point, n)
        rbf_sum += moments[n] * phi_n_x
        
    # Add polynomial part
    poly_val = polynomial_part(point)
    
    return rbf_sum + poly_val

def get_error(p):
    """
    Returns the evaluation error epsilon_p for expansion order p.
    In practice, this is computed based on the residual R_p.
    """
    # Not given in the sources. Typically derived from max residual tables or analytical bounds.
    # For implementation, a lookup table or approximation function based on p should be used.
    return 0.0 # Placeholder for actual error calculation
```

### Edge Cases and Pitfalls
*   **Ambiguous Sign:** If the rough evaluation $s_{p_0}(x)$ is close to zero such that $s_{p_0}(x) - \varepsilon_{p_0} \le 0$ (for positive check) or $s_{p_0}(x) + \varepsilon_{p_0} \ge 0$ (for negative check), the sign is ambiguous. These voxels are treated as boundary voxels requiring exact evaluation [S1].
*   **Small Objects:** If the target object size is smaller than the specified voxel size $S_c$, the object cannot be detected, leading to reconstruction failure. A smaller voxel size must be specified to recover undetected objects [S1].
*   **Sharp Features:** The method, like standard Marching Cubes, finds it difficult to recover sharp geometry features of the target isosurface [S1].
*   **Disconnected Components:** Unlike Voxel Growing, this method does not depend on seed voxels, ensuring complete recovery of disconnected components [S1].

## Operating characteristics
*   **Time Complexity:** Traditional Marching Cubes requires $O(N)$ operations per point for direct RBF evaluation [S1]. The two-step method reduces total time by avoiding high-precision FMM (high $p$) for non-boundary voxels [S1]. The number of evaluations with the higher expansion order is significantly smaller than with the lower order or traditional MC [S1].
*   **Memory Complexity:** Requires storage for the voxel grid and precomputed FMM moments. The number of boundary voxels is typically a small fraction of the total voxels [S1].
*   **Measured Performance:** For a model with $N=10,704$ points and $S_c=5$, the ratio of high-precision evaluations to total MC evaluations was 1.92% [S1]. For $N=6,999$ and $S_c=2$, the ratio was 22.53% [S1]. Efficiency improvements are more obvious with decreasing voxel size [S1].
*   **Strengths:** Reduces calculation for invalid voxels; does not require seed voxels; guarantees complete isosurface recovery; handles separated geometry parts robustly [S1].
*   **Limitations:** May fail to detect objects smaller than the voxel size; struggles with sharp geometry features; requires careful selection of expansion orders and voxel size [S1].
*   **When to Use:** When reconstructing implicit surfaces from scattered data (e.g., geological, medical, or mechanical CT scans) where efficiency is critical and the surface is not extremely sharp [S1].
*   **When Not to Use:** When the target objects are smaller than the feasible voxel size or when sharp geometric features are required [S1].

## Background
The method was presented by J. Zhang and D. Zhong in *Applied Sciences* 2022, 12, 1792 [S1]. It builds on the concept of Signed Marching Cubes (SMC) and the Fast Multipole Method (FMM) to accelerate RBF-based implicit surface evaluation [S1]. The implementation used the Scal-FMM library for single-point FMM and VTK for visualization [S1].

## Sources
[S1] A Two-Step Surface Reconstruction Method Using Signed Marching Cubes, https://doi.org/10.3390/app12041792, fetched 2026-10-27
