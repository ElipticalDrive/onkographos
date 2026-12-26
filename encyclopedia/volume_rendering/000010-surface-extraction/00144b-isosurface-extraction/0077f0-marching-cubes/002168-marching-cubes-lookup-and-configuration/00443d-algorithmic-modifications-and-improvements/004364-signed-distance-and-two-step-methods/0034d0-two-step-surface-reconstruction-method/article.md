# Two-Step Surface Reconstruction Method

Also called: Improved signed marching cubes method, Signed Marching Cubes (SMC), Signed Marching Cubes with FMM, Two-Step Surface Reconstruction Method Using Signed Marching Cubes, Two-step reconstruction

## Overview
The Two-Step Surface Reconstruction Method accelerates isosurface extraction from implicit functions by filtering non-boundary voxels using a low-cost rough evaluation before performing accurate evaluation only on potential boundary voxels [S1]. It solves the problem of excessive computation time in traditional Marching Cubes, which evaluates all voxels regardless of whether they intersect the target isosurface [S1]. Unlike surface-following methods that require seed voxels and may fail to recover disconnected components, this method guarantees complete isosurface recovery without seed dependencies [S1].

## How it works
The method operates on a structured 3D grid, building on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G]. It assumes the implicit function $f(x)$ is defined via Radial Basis Function (RBF) interpolation, accelerated by the Fast Multipole Method (FMM) [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Set of interpolation points $\{x_1, \dots, x_N\}$ with associated weights $\omega_j$ and signs (interior, exterior, or on surface) [S1].
    *   Reconstruction parameters: Voxel size $S_c$, lower expansion order $p_0$, higher expansion order $p$ [S1].
    *   Specified evaluation error $\varepsilon_e$ [S1].
*   **Outputs:**
    *   A triangular mesh representing the target isosurface [S1].

### Data Structures
*   **Voxel Grid:** A 3D array representing the reconstruction region, divided into voxels $C$ based on the minimum bounding box of the sampling data [S1].
*   **Voxel Classification:** Each voxel is classified into one of three sets:
    *   $C_{int}$: Interior voxels (sign is unambiguously negative) [S1].
    *   $C_{ext}$: Exterior voxels (sign is unambiguously positive) [S1].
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
*   **Reference Length ($l_0$):** Determined by the minimum bounding box of the sampling data with axis lengths $l_1, l_2, l_3$ [S1]. Let $l_{10} < l_{20} < l_{30}$ be the sorted reference axes [S1]. The reference length $l_0$ is determined by [S1]:
    *   If $l_3 < 0.1 l_2$: $l_0 = 0.1 l_2$
    *   If $0.1 l_2 \le l_3 \le 0.5 l_2$: $l_0 = 0.05 l_3$
    *   If $l_3 > 0.5 l_2$: $l_0 = 0.025 l_3$
    *   The coefficients 0.1, 0.05, and 0.025 are reference values determined according to experience and can be adjusted manually [S1].

### Algorithm Steps
1.  **Specify Parameters:** Set voxel size $S_c$, lower expansion order $p_0$, and higher expansion order $p$ [S1].
2.  **Precompute Expansions:** Use the black-box FMM to precompute expansions of the radial basis kernel function [S1].
3.  **Construct Implicit Function:** Solve the interpolation equation from sampling data to obtain the implicit function $f(x)$ [S1].
4.  **Define Region:** Determine the reconstruction region using the minimum bounding box of the sampling data. Divide this region into voxels $C$ [S1].
5.  **Rough Evaluation:** Traverse all voxels $C$. Estimate the sign of each cube vertex using $s_{p_0}(x)$ with the lower expansion order $p_0$ via FMM [S1].
6.  **Screening:** Classify voxels based on the rough evaluation [S1]:
    *   If $s_{p_0}(x) - \varepsilon_{p_0} > 0$ for all vertices, the voxel is exterior ($C_{ext}$) [S1].
    *   If $s_{p_0}(x) + \varepsilon_{p_0} < 0$ for all vertices, the voxel is interior ($C_{int}$) [S1].
    *   Otherwise, the voxel is a boundary voxel ($C_{bou}$) [S1].
    *   Eliminate $C_{int}$ and $C_{ext}$ to obtain $C_{bou}$ [S1].
7.  **Exact Evaluation:** Traverse $C_{bou}$. Compute accurate function values using $s_p(x)$ with the higher expansion order $p$ via FMM [S1].
8.  **Triangulation:** Apply standard Marching Cubes to each boundary cube in $C_{bou}$ using the lookup table and the accurate function values to extract triangles [S1].
9.  **Output:** Unite the triangular facets to obtain the complete triangular mesh [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def two_step_surface_reconstruction(interpolation_points, weights, kernel_function, polynomial_part, 
                                    voxel_size, p_low, p_high, eval_error):
    """
    Implements the Two-Step Surface Reconstruction Method.
    """
    # Step 1 & 2: Precompute FMM expansions and moments
    # phi_n and psi_n are kernel-independent FMM basis functions [G]
    moments_high = [sum(w * psi_n(y) for y, w in zip(interpolation_points, weights)) for n in range(1, p_high + 1)]
    moments_low = [sum(w * psi_n(y) for y, w in zip(interpolation_points, weights)) for n in range(1, p_low + 1)]

    # Step 3: Construct implicit function (weights and polynomial coefficients solved externally)
    # f(x) is represented by the RBF interpolant s(x)

    # Step 4: Define region
    min_coords = [min(p[i] for p in interpolation_points) for i in range(3)]
    max_coords = [max(p[i] for p in interpolation_points) for i in range(3)]
    voxel_grid = create_voxel_grid(min_coords, max_coords, voxel_size)

    # Step 5 & 6: Rough Evaluation and Screening
    boundary_voxels = []
    error_low = compute_error(p_low, interpolation_points, weights)

    for voxel in voxel_grid:
        vertices = voxel.get_vertices()
        vertex_values_low = [evaluate_rbf_fmm(v, moments_low, polynomial_part) for v in vertices]

        # Exterior: all vertices satisfy s_p0(x) - epsilon_p0 > 0
        is_exterior = all(val - error_low > 0 for val in vertex_values_low)
        # Interior: all vertices satisfy s_p0(x) + epsilon_p0 < 0
        is_interior = all(val + error_low < 0 for val in vertex_values_low)

        if not is_exterior and not is_interior:
            boundary_voxels.append(voxel)

    # Step 7: Exact Evaluation
    boundary_voxel_data = {}
    for voxel in boundary_voxels:
        vertices = voxel.get_vertices()
        vertex_values_high = [evaluate_rbf_fmm(v, moments_high, polynomial_part) for v in vertices]
        boundary_voxel_data[voxel] = vertex_values_high

    # Step 8: Marching Cubes Triangulation
    triangles = []
    for voxel, values in boundary_voxel_data.items():
        case_index = sum(1 if v > 0 else 0 for v in values)
        voxel_triangles = standard_marching_cubes_lookup(case_index, voxel, values)
        triangles.extend(voxel_triangles)

    return triangles

def evaluate_rbf_fmm(point, moments, polynomial_part):
    """
    Evaluates the RBF implicit function at a point using precomputed FMM moments.
    s_p(x) = sum(Psi_n(y) * phi_n(x)) + p(x)
    """
    rbf_sum = sum(m * phi_n(point, n) for n, m in enumerate(moments, 1))
    return rbf_sum + polynomial_part(point)

def compute_error(p, points, weights):
    # The sources do not provide the exact formula for epsilon_p computation.
    # In practice, this is derived from max residual tables or analytical bounds based on p [G].
    return 1e-4

def standard_marching_cubes_lookup(case_index, voxel, values):
    """
    Standard Marching Cubes lookup with edge interpolation [G].
    Returns a list of triangles for the given case index.
    """
    if case_index == 0:
        return []
    
    # Edge indices for a cube (0-11)
    edges = [
        (0,1), (1,2), (2,3), (3,0), # Bottom face
        (4,5), (5,6), (6,7), (7,4), # Top face
        (0,4), (1,5), (2,6), (3,7)  # Vertical edges
    ]
    
    # Interpolate edge intersections
    edge_points = []
    for i, (v1, v2) in enumerate(edges):
        if values[v1] * values[v2] < 0:
            t = values[v1] / (values[v1] - values[v2])
            p1 = voxel.get_vertices()[v1]
            p2 = voxel.get_vertices()[v2]
            edge_points.append((1-t)*p1 + t*p2)
    
    # Standard case-to-triangle mapping (simplified for non-zero cases) [G]
    triangles = []
    if case_index in [1, 2, 4, 8, 16, 32, 64, 128]:
        # Single triangle cases
        triangles.append((edge_points[0], edge_points[1], edge_points[2]))
    elif case_index in [3, 5, 6, 9, 10, 12, 17, 20, 24, 33, 34, 40, 48, 51, 60, 68, 72, 85, 90, 102, 120, 136, 153, 170, 180, 204, 225, 238, 252]:
        # Two triangle cases
        triangles.append((edge_points[0], edge_points[1], edge_points[2]))
        triangles.append((edge_points[3], edge_points[4], edge_points[5]))
    else:
        # Fallback for other cases: generate triangles from available edge points [G]
        for i in range(0, len(edge_points) - 2, 3):
            triangles.append((edge_points[i], edge_points[i+1], edge_points[i+2]))
            
    return triangles

def create_voxel_grid(min_coords, max_coords, voxel_size):
    """Generates a list of voxel objects with get_vertices() method."""
    voxels = []
    x_start = math.floor(min_coords[0] / voxel_size) * voxel_size
    y_start = math.floor(min_coords[1] / voxel_size) * voxel_size
    z_start = math.floor(min_coords[2] / voxel_size) * voxel_size
    x_end = math.ceil(max_coords[0] / voxel_size) * voxel_size
    y_end = math.ceil(max_coords[1] / voxel_size) * voxel_size
    z_end = math.ceil(max_coords[2] / voxel_size) * voxel_size
    
    for x in range(int(x_start), int(x_end), int(voxel_size)):
        for y in range(int(y_start), int(y_end), int(voxel_size)):
            for z in range(int(z_start), int(z_end), int(voxel_size)):
                voxels.append(Voxel(x, y, z, voxel_size))
    return voxels

class Voxel:
    def __init__(self, x, y, z, size):
        self.x, self.y, self.z, self.size = x, y, z, size
    def get_vertices(self):
        s = self.size
        return [
            (self.x, self.y, self.z), (self.x+s, self.y, self.z),
            (self.x, self.y+s, self.z), (self.x+s, self.y+s, self.z),
            (self.x, self.y, self.z+s), (self.x+s, self.y, self.z+s),
            (self.x, self.y+s, self.z+s), (self.x+s, self.y+s, self.z+s)
        ]
```

### Edge Cases and Pitfalls
*   **Ambiguous Sign:** If the rough evaluation $s_{p_0}(x)$ is close to zero such that $s_{p_0}(x) - \varepsilon_{p_0} \le 0$ (for positive check) or $s_{p_0}(x) + \varepsilon_{p_0} \ge 0$ (for negative check), the sign cannot be determined reliably. These voxels are treated as boundary voxels requiring exact evaluation [S1].
*   **Small Objects:** If the target object size is smaller than the specified voxel size $S_c$, the object cannot be detected, leading to reconstruction failure. A smaller voxel size must be specified to recover undetected objects [S1].
*   **Sharp Features:** The method, like standard Marching Cubes, finds it difficult to recover sharp geometry features of the target isosurface [S1].

## Operating characteristics
*   **Time Complexity:** Traditional Marching Cubes requires $O(N)$ operations per point for direct RBF evaluation [S1]. The two-step method reduces total time by avoiding high-precision FMM (high $p$) for non-boundary voxels [S1]. The number of evaluations with the higher expansion order is far less than the number of evaluation points with the lower expansion order [S1].
*   **Memory Complexity:** Requires storage for the voxel grid and precomputed FMM moments [S1].
*   **Measured Performance:** For a model with $N=10,704$ points and $S_c=5$, the ratio of high-precision evaluations to low-precision evaluations was 1.92% [S1]. For $N=6,999$ and $S_c=2$, the ratio was 22.53% [S1]. Efficiency improvements are more obvious with decreasing voxel size [S1].
*   **Strengths:** Reduces calculation for invalid voxels; does not require seed voxels; guarantees complete isosurface recovery; handles separated geometry parts robustly [S1].
*   **Limitations:** May fail to detect objects smaller than the voxel size; finds it difficult to recover sharp geometry features similar to standard Marching Cubes; requires careful selection of expansion orders and voxel size [S1].
*   **When to Use:** When reconstructing implicit surfaces from scattered data (e.g., geological, medical, or mechanical CT scans) where efficiency is critical [S1].
*   **When Not to Use:** When the target object size is smaller than the specified voxel size $S_c$, or when sharp geometric features are required [S1].

## Background
The method was presented by J. Zhang and D. Zhong in *Applied Sciences* 2022, 12, 1792 [S1]. It builds on the concept of Signed Marching Cubes (SMC) and the Fast Multipole Method (FMM) to accelerate RBF-based implicit surface evaluation [S1]. The implementation used the Scal-FMM library for single-point FMM and VTK for visualization [S1].

## Sources
[S1] A Two-Step Surface Reconstruction Method Using Signed Marching Cubes, https://doi.org/10.3390/app12041792, fetched 2026-10-27
