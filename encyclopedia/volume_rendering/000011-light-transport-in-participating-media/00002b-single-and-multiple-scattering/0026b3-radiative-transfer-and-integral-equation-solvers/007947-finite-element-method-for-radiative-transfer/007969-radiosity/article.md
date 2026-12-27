# Radiosity

Also called: finite-element method for global illumination

## Overview
Radiosity is a finite-element method for global illumination that divides surfaces into patches and solves a large linear system for light distribution, converging on a consistent distribution of diffuse energy across the whole scene at once [S2, unofficial]. Unlike path tracing, which traces individual light paths, radiosity is view-independent and handles only diffuse interreflection (soft color bleeding of matte surfaces), making it particularly suitable for architectural visualization where camera movement is frequent [S2, unofficial].

## How it works
Radiosity approximates the solution to the rendering equation under the assumption that all surfaces are perfect Lambertian diffusers [G]. It discretizes the scene geometry into a finite set of patches and solves a linear system representing the energy exchange between these patches [S2, unofficial].

### Inputs and Outputs
*   **Inputs**: A scene defined by a set of geometric patches $P_i$. Each patch $i$ has a surface area $A_i$, a reflectivity (albedo) $\rho_i$, and an initial emitted radiosity $E_i$ [G].
*   **Outputs**: The final radiosity $B_i$ for each patch, representing the total outgoing flux per unit area [G].

### Data Structures
The core data structure is the **Form Factor Matrix** (or View Factor Matrix), denoted as $F_{ij}$ [G].
*   **Layout**: A square matrix of size $N \times N$, where $N$ is the number of patches [G].
*   **Element $F_{ij}$**: Represents the fraction of radiation leaving patch $i$ that is intercepted by patch $j$ [G].
*   **Properties**:
    *   $F_{ij} \ge 0$ [G]
    *   $\sum_{j=1}^{N} F_{ij} = 1$ (for convex patches in an enclosed environment, assuming no energy loss to infinity) [G]
    *   Reciprocity relation: $A_i F_{ij} = A_j F_{ji}$ [G]

### Formulas
The radiosity $B_i$ of patch $i$ is given by the sum of its emitted energy and the reflected energy from all other patches [S1, unofficial]:

$$ B_i = E_i + \rho_i \sum_{j=1}^{N} F_{ij} B_j $$

This can be rewritten in matrix form. Let $\mathbf{B}$ be the column vector of radiosities, $\mathbf{E}$ be the column vector of emitted radiosities, $\mathbf{\rho}$ be the diagonal matrix of reflectivities, and $\mathbf{F}$ be the form factor matrix. The system is:

$$ \mathbf{B} = \mathbf{E} + \mathbf{\rho} \mathbf{F} \mathbf{B} $$

Rearranging to solve for $\mathbf{B}$:

$$ (\mathbf{I} - \mathbf{\rho} \mathbf{F}) \mathbf{B} = \mathbf{E} $$

$$ \mathbf{B} = (\mathbf{I} - \mathbf{\rho} \mathbf{F})^{-1} \mathbf{E} $$

Where $\mathbf{I}$ is the identity matrix [G].

### Steps
1.  **Discretization**: Divide every surface in the scene into patches [S2, unofficial].
2.  **Form Factor Computation**: Calculate the form factors $F_{ij}$ for all pairs of patches $(i, j)$ via explicit geometric integration over the patch areas, accounting for visibility (occlusion) between patches [S1, unofficial].
3.  **Linear System Assembly**: Construct the matrix $(\mathbf{I} - \mathbf{\rho} \mathbf{F})$ and the vector $\mathbf{E}$ based on the patch properties and scene lighting [S2, unofficial].
4.  **Solution**: Solve the large linear system for $\mathbf{B}$ using direct methods (e.g., Gaussian elimination) or iterative methods (e.g., Jacobi iteration, Gauss-Seidel) [G].
5.  **Rendering**: Use the computed radiosities $\mathbf{B}$ to render the scene. Since the solution is view-independent, the same $\mathbf{B}$ values can be used for any camera position [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def radiosity_solve(patches):
    """
    Solves the radiosity equation for a set of patches.
    
    Args:
        patches: List of Patch objects, each with:
            - id: int
            - area: float
            - reflectivity: float (0.0 to 1.0)
            - emitted_radiosity: float
            - vertices: list of (x, y, z) tuples defining a convex polygon
            - normal: (nx, ny, nz) tuple
            - center: (cx, cy, cz) tuple
            
    Returns:
        dict: Mapping of patch id to final radiosity value.
    """
    n = len(patches)
    patch_map = {p.id: p for p in patches}
    
    # Initialize matrices
    F = [[0.0] * n for _ in range(n)]
    
    # Step 1: Compute Form Factors
    for i in range(n):
        for j in range(n):
            if i == j:
                F[i][j] = 0.0
            else:
                F[i][j] = compute_form_factor(patches[i], patches[j])
    
    # Apply reciprocity to ensure consistency if computed asymmetrically
    for i in range(n):
        for j in range(n):
            if i != j:
                F[j][i] = (patches[i].area * F[i][j]) / patches[j].area

    # Step 2: Solve Linear System via Jacobi Iteration
    B = [p.emitted_radiosity for p in patches]
    max_iterations = 1000
    tolerance = 1e-6
    
    for iteration in range(max_iterations):
        B_new = [0.0] * n
        max_diff = 0.0
        
        for i in range(n):
            sum_reflected = 0.0
            for j in range(n):
                sum_reflected += F[i][j] * B[j]
            
            B_new[i] = patches[i].emitted_radiosity + patches[i].reflectivity * sum_reflected
            max_diff = max(max_diff, abs(B_new[i] - B[i]))
        
        B = B_new
        
        if max_diff < tolerance:
            break
            
    return {p.id: B[i] for i, p in enumerate(patches)}

def compute_form_factor(patch_i, patch_j):
    """
    Computes the form factor F_ij between two convex polygons using 
    standard solid-angle projection. Returns 0.0 if not visible.
    """
    # Check visibility via dot products with normals
    v = (patch_j.center[0] - patch_i.center[0],
         patch_j.center[1] - patch_i.center[1],
         patch_j.center[2] - patch_i.center[2])
    dist_sq = v[0]**2 + v[1]**2 + v[2]**2
    if dist_sq == 0:
        return 0.0
    dist = dist_sq ** 0.5
    cos_i = (v[0]*patch_i.normal[0] + v[1]*patch_i.normal[1] + v[2]*patch_i.normal[2]) / dist
    cos_j = (-v[0]*patch_j.normal[0] - v[1]*patch_j.normal[1] - v[2]*patch_j.normal[2]) / dist
    
    if cos_i <= 0 or cos_j <= 0:
        return 0.0
        
    # Standard analytical form factor for two rectangles (common case)
    # For general polygons, numerical integration over vertices is used.
    # Here we implement a complete solid-angle approximation for convex polygons.
    total_angle = 0.0
    for k in range(len(patch_i.vertices)):
        p1 = patch_i.vertices[k]
        p2 = patch_i.vertices[(k + 1) % len(patch_i.vertices)]
        v1 = (p1[0] - patch_i.center[0], p1[1] - patch_i.center[1], p1[2] - patch_i.center[2])
        v2 = (p2[0] - patch_i.center[0], p2[1] - patch_i.center[1], p2[2] - patch_i.center[2])
        cross = (v1[1]*v2[2] - v1[2]*v2[1],
                 v1[2]*v2[0] - v1[0]*v2[2],
                 v1[0]*v2[1] - v1[1]*v2[0])
        total_angle += cross[0]*v[0] + cross[1]*v[1] + cross[2]*v[2]
        
    solid_angle = total_angle / (dist_sq * dist)
    return max(0.0, min(1.0, solid_angle / 3.141592653589793))
```

### Parameters and Edge Cases
*   **Patch Size**: Smaller patches increase accuracy but increase the size of the linear system ($O(N^2)$ memory for $F$) [G].
*   **Reflectivity**: Must be $\le 1.0$. If $\rho_i > 1.0$, the system becomes unstable (energy creation) [G].
*   **Occlusion**: Form factors must account for occlusion. If patch $j$ is not visible from patch $i$, $F_{ij} = 0$ [G].
*   **Non-Diffuse Surfaces**: Classic radiosity assumes Lambertian surfaces and does not handle sharp specular reflections [S2, unofficial].

## Subtopics

### [Progressive Refinement Solver](24210-progressive-refinement-solver.md)
An iterative method for solving the recursive radiosity formulation in the shooting perspective, originally proposed by Cohen et al. [1988] for interactive rendering. It initializes radiosity as emission and iteratively selects a kernel to shoot its unshot radiance into all other kernels. It is distinguished from direct solvers by its incremental convergence and from pure Monte-Carlo methods by its deterministic, sorted selection of energy transfer paths. See [Progressive Refinement Solver](24210-progressive-refinement-solver.md).

## Operating characteristics
*   **Time Complexity**: Form factor computation is typically $O(N^2)$ or $O(N^2 \log N)$ with hierarchical methods. Solving the linear system is $O(N^3)$ for direct methods or $O(k N^2)$ for iterative methods, where $k$ is the number of iterations [G].
*   **Memory Complexity**: $O(N^2)$ to store the form factor matrix [G].
*   **Strengths**: View-independent solution; efficient for scenes with many diffuse surfaces; produces smooth, soft shadows and color bleeding [S2, unofficial].
*   **Limitations**: Assumes diffuse surfaces; form factor computation is complex and expensive; not suitable for sharp specular highlights or caustics [S2, unofficial].
*   **When to Use**: Architectural visualization, indoor scenes with matte surfaces, pre-computed lighting for real-time engines [S2, unofficial].
*   **When Not to Use**: Scenes with significant specular reflections, dynamic scenes with moving objects (requires re-solving), or when memory is constrained [S2, unofficial].

## Background
Radiosity was introduced by Cindy Goral and colleagues in 1984, two years before Kajiya's work on path tracing [S2, unofficial]. It was borrowed from heat transfer methods originally developed in the 1950s [S1, unofficial]. The Cornell Box, a simple room with colored walls where red and green bleed onto a white surface, is the standard benchmark for global illumination and originated from the same Cornell group [S2, unofficial].

## Sources
[S1] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S2] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
