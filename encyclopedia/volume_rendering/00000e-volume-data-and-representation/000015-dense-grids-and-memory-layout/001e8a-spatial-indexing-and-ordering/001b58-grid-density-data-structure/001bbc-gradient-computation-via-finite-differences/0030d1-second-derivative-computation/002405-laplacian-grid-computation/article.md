# Laplacian Grid Computation
Also called: Divergence of Gradient, Laplacian Field Transformation, Laplacian of Gaussian (LoG) Scale Detection, Normalized Laplacian Detection, Second Derivative Field

## Overview
Laplacian Grid Computation transforms a scalar volume field $f(\mathbf{x})$ into a new scalar field representing the Laplacian $\nabla^2 f$, which is the divergence of the gradient [S1]. This operation highlights boundaries and regions of rapid intensity change while suppressing homogeneous interiors where the gradient change is constant [S1]. It sets itself apart from sibling methods like [Mean Curvature Grid Computation](3126-mean-curvature-grid-computation.md) by computing the trace of the Hessian (sum of second derivatives) rather than the mean curvature, and from [Divergence Grid Computation](3151-divergence-grid-computation.md) by specifically targeting the scalar Laplacian of a single field rather than the divergence of a general vector field [G]. It serves as the foundational step for [Scale Field Computation](6538-scale-field-computation.md) and [GPU Laplacian Scale-Space Maxima Detection](5852-gpu-laplacian-scale-space-maxima-detection.md) [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A discrete scalar grid $f$ defined on a 3D lattice with voxel spacing $\Delta x$. The grid may be sparse or dense [G].
*   **Output:** A scalar grid $L$ of the same resolution and layout, where each active voxel contains the approximated Laplacian value [S2, unofficial].

**Data Structures:**
The implementation relies on the parent's grid tree structure [G]. For each active voxel at coordinate $\mathbf{c} = (c_x, c_y, c_z)$, the stencil accesses neighbors at $\mathbf{c} \pm \mathbf{e}_i$ for $i \in \{x, y, z\}$ [G].

**Formulas:**
The continuous Laplacian is defined as the divergence of the gradient [S1]:
$$ \nabla^2 f(x, y, z) = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2} + \frac{\partial^2 f}{\partial z^2} $$
In discrete index space, using a 6-point cross stencil, the second derivative along axis $i$ is approximated as:
$$ \frac{\partial^2 f}{\partial x_i^2} \approx f(\mathbf{c} + \mathbf{e}_i) - 2f(\mathbf{c}) + f(\mathbf{c} - \mathbf{e}_i) $$
Combining these, the discrete Laplacian $L(\mathbf{c})$ is:
$$ L(\mathbf{c}) = \frac{1}{\Delta x^2} \sum_{i \in \{x,y,z\}} \left[ f(\mathbf{c} + \mathbf{e}_i) + f(\mathbf{c} - \mathbf{e}_i) - 2f(\mathbf{c}) \right] $$
If the grid has non-uniform spacing $\Delta x_i$, the term $1/\Delta x^2$ is replaced by $1/\Delta x_i^2$ for each axis [G].

**Parameters:**
*   $\Delta x$: Physical voxel size. If not provided, assumed to be 1.0 in index units [G].
*   Boundary Condition: Zero-padding is the standard assumption, implying $f(\mathbf{x}) = 0$ outside the active domain [G].

**Steps:**
1.  Initialize a result storage structure (e.g., a dictionary or output grid) with background value 0 [G].
2.  Iterate over all active voxels $\mathbf{c}$ in the input grid [S2, unofficial].
3.  For each voxel $\mathbf{c}$, retrieve values $f(\mathbf{c})$ and its 6 immediate neighbors [G].
4.  Compute the sum of neighbors minus twice the center value [G].
5.  Scale the result by $1/\Delta x^2$ [G].
6.  Store the result in the output grid at $\mathbf{c}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_laplacian_grid(input_grid, voxel_size=1.0):
    """
    Computes the Laplacian grid using a 6-point finite difference stencil.
    
    Args:
        input_grid: An object supporting iteration over active voxels and 
                    lookup by coordinate. Must support: get_value(coord) and active_coords().
                    get_value(coord) returns 0.0 for inactive or out-of-bounds coordinates.
        voxel_size: Physical size of a voxel. Defaults to 1.0.
        
    Returns:
        output_grid: A dictionary mapping active coordinates to Laplacian values.
    """
    scale_factor = 1.0 / (voxel_size * voxel_size)
    output_grid = {}
    
    # Initialize output grid with background value 0
    for coord in input_grid.active_coords():
        output_grid[coord] = 0.0

    # Define the 6 neighbor offsets in index space
    offsets = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1)
    ]
    
    for coord in input_grid.active_coords():
        center_val = input_grid.get_value(coord)
        laplacian_sum = -2.0 * center_val
        
        for dx, dy, dz in offsets:
            neighbor_coord = (coord[0] + dx, coord[1] + dy, coord[2] + dz)
            neighbor_val = input_grid.get_value(neighbor_coord)
            laplacian_sum += neighbor_val
            
        output_grid[coord] = laplacian_sum * scale_factor
        
    return output_grid
```

**Edge Cases and Pitfalls:**
*   **Noise Sensitivity:** As a second derivative operator, the Laplacian amplifies high-frequency noise [G].
*   **Boundary Artifacts:** Zero-padding assumes the field vanishes outside the volume [G]. If the volume is embedded in a non-zero background, this introduces artificial boundaries [G].
*   **Merging Objects:** In scale-space contexts, linear diffusion can cause nearby objects to merge into a single blob before detection, leading to inaccurate scale maxima localization [S3, unofficial]. Nonlinear conductivity filters may be needed to prevent this [S3, unofficial].
*   **First Derivative Input:** Using the first derivative field as input to further differentiation is less appropriate for general cases because extrema are not clear boundary indicators and it fails to distinguish objects with similar intensities [S1].

## Subtopics

### [GPU Laplacian Scale-Space Maxima Detection](5852-gpu-laplacian-scale-space-maxima-detection.md)
Computes a scale field by detecting local maxima of the Laplacian response across a scale space. It merges scale-space computation and detection into a single pass, maintaining full spatial resolution unlike pyramid representations. Choose when GPU memory is limited and precise spatial localization of blobs is required.

### [Scale Field Computation](6538-scale-field-computation.md)
Estimates a 3D scalar field $S$ encoding local feature size using non-linear diffusion and scattered data interpolation. Choose when a continuous size abstraction is needed for size-based classification, avoiding the discretization errors of pyramid representations.

### [Scale Space Construction](8275-scale-space-construction.md)
Generates a continuous multi-scale representation by solving the linear diffusion equation. Choose when a continuous scale parameter $t$ is required for precise feature localization without subsampling artifacts.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of active voxels [G]. Each voxel requires a constant number of lookups (7 reads, 1 write) [G].
*   **Memory Complexity:** $O(N)$ for the output grid [G]. If computed in-place or with streaming, auxiliary memory is minimal [G].
*   **Performance:** On dense grids, this is highly cache-friendly and parallelizable [G]. On sparse grids, performance depends on the tree traversal efficiency [G]. The method is lightweight compared to full Hessian computation [G].
*   **Strengths:** Simple to implement; effectively highlights boundaries; forms the basis for blob detection and scale-space analysis [G].
*   **Limitations:** Highly sensitive to noise; requires pre-smoothing for noisy data; zero-padding boundary conditions can introduce artifacts [G].
*   **When to use:** Boundary extraction, blob detection initialization, and as a component in scale-space construction [G].
*   **When not to use:** When noise is high and smoothing is not feasible; when mean curvature (shape) rather than boundary strength is needed [G].

## Background
The Laplacian operator $\nabla^2 f$ is a fundamental concept in vector calculus, defined as the divergence of the gradient [S1]. In volume rendering and scientific visualization, it has been used for boundary-structure-aware transfer functions to classify objects based on their second derivative properties [S1]. The application of the Laplacian in scale-space for blob detection (Laplacian of Gaussian) was formalized in the context of computer vision and extended to 3D volumes for size-based exploration [S3, unofficial]. The method builds on [Second Derivative Computation](6353-second-derivative-computation.md) by specializing the stencil to the trace of the Hessian [G].

## Sources
[S1] Boundary-structure-aware transfer functions for volume classification, https://doi.org/10.1145/3139295.3139306, fetched 2026-10-31
[S2] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S3] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
