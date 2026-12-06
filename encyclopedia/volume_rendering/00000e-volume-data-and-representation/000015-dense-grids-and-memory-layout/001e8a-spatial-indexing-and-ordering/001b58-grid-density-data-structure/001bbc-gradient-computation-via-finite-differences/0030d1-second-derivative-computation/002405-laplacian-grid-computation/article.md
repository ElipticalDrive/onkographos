# Laplacian Grid Computation
Also called: Divergence of Gradient, Laplacian Field Transformation, Laplacian of Gaussian (LoG) Scale Detection, Normalized Laplacian Detection, Second Derivative Field

## Overview
Laplacian Grid Computation transforms a scalar field $f(x,y,z)$ into a new scalar field $\nabla^2 f$ by applying the Laplace operator, defined as the divergence of the gradient [S1]. This operation highlights boundaries and suppresses homogeneous interiors, as areas with constant gradient changes yield a constant divergence value, while boundaries are differentiated from noise [S1]. It sets itself apart from sibling methods like [Mean Curvature Grid Computation](3126-mean-curvature-grid-computation.md) by providing a pure second-derivative magnitude without directional normalization, and from [Divergence Grid Computation](3151-divergence-grid-computation.md) by operating on a scalar field's gradient rather than a vector field directly [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field grid $f$ defined on a 3D domain with voxel spacing $\Delta x$ [G].
*   **Output:** A scalar field grid $L$ where each voxel contains the Laplacian value $\nabla^2 f$ [S1].

**Data Structures:**
*   **Input Grid:** A dense or sparse grid storing scalar values $f(x,y,z)$ [G].
*   **Output Grid:** A grid of the same topology as the input, storing values $L(x,y,z)$ [G].
*   **Stencil:** A 6-point cross stencil in 3D index space [S2, unofficial].

**Formulas:**
The Laplacian is the sum of second partial derivatives [S1]:
$$ \nabla^2 f(x, y, z) = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2} + \frac{\partial^2 f}{\partial z^2} $$

In discrete index space with unit spacing ($\Delta x = 1$), the standard 6-point finite difference approximation is [G]:
$$ \nabla^2 f(x,y,z) \approx f(x+1,y,z) + f(x-1,y,z) + f(x,y+1,z) + f(x,y-1,z) + f(x,y,z+1) + f(x,y,z-1) - 6f(x,y,z) $$

If physical units are required, the result must be scaled by the voxel spacing squared [G]:
$$ \nabla^2 f_{\text{physical}} = \frac{\nabla^2 f_{\text{discrete}}}{\Delta x^2} $$

**Steps:**
1. Initialize a result grid with the same dimensions and background value (typically 0) as the input grid [S2, unofficial].
2. Iterate over all active voxels $(x,y,z)$ in the input grid [S2, unofficial].
3. For each voxel, retrieve the value $f(x,y,z)$ and its 6 immediate neighbors [S2, unofficial].
4. Apply the 6-point stencil formula to compute the discrete Laplacian [S2, unofficial].
5. Store the result in the corresponding position in the output grid [S2, unofficial].
6. (Optional) Scale the output by $1/\Delta x^2$ if physical units are needed [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_empty_grid_like(source_grid, background):
    """Creates a new grid with the same dimensions as source_grid, filled with background."""
    dims = source_grid['dimensions']
    return { (x, y, z): background for x in range(dims[0]) for y in range(dims[1]) for z in range(dims[2]) }

def compute_laplacian_grid(input_grid, voxel_spacing=1.0):
    """
    Computes the Laplacian grid using a 6-point finite difference stencil.
    
    Args:
        input_grid: A dict with keys 'dimensions' (tuple), 'active_voxels' (list of tuples), 
                    and 'data' (dict mapping (x,y,z) to scalar).
        voxel_spacing: The physical size of a voxel edge (default 1.0).
        
    Returns:
        output_grid: A new dict containing the Laplacian values.
    """
    output_grid = create_empty_grid_like(input_grid, 0.0)
    scale_factor = 1.0 / (voxel_spacing ** 2)
    active_voxels = input_grid['active_voxels']
    data = input_grid['data']

    for (x, y, z) in active_voxels:
        f_center = data.get((x, y, z), 0.0)
        # Boundary handling: return background value (0.0) for out-of-bounds coordinates
        f_xp1 = data.get((x + 1, y, z), 0.0)
        f_xm1 = data.get((x - 1, y, z), 0.0)
        f_yp1 = data.get((x, y + 1, z), 0.0)
        f_ym1 = data.get((x, y - 1, z), 0.0)
        f_zp1 = data.get((x, y, z + 1), 0.0)
        f_zm1 = data.get((x, y, z - 1), 0.0)

        laplacian_discrete = (f_xp1 + f_xm1 + f_yp1 + f_ym1 + f_zp1 + f_zm1 - 6.0 * f_center)
        laplacian_physical = laplacian_discrete * scale_factor
        output_grid['data'][(x, y, z)] = laplacian_physical

    return output_grid
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The stencil requires neighbors outside the active domain. Zero-padding (neighbors are background value 0) is a common assumption [G]. This can introduce artifacts at the volume boundaries [G].
*   **Homogeneous Regions:** In areas where the gradient is constant, $\nabla^2 f$ is zero, effectively suppressing homogeneous interiors [S1].
*   **Noise Sensitivity:** As a second derivative, the Laplacian amplifies high-frequency noise [G].
*   **Merging Objects:** Linear diffusion (implicit in the Laplacian scale-space) can cause nearby objects to merge into a single blob before detection, leading to inaccurate scale maxima localization [S3, unofficial]. Nonlinear conductivity filters may be needed to mitigate this [S3, unofficial].

## Subtopics

### [GPU Laplacian Scale-Space Maxima Detection](5852-gpu-laplacian-scale-space-maxima-detection.md)
Computes a scale field by detecting local maxima of the Laplacian response across a scale space, encoding derivative information in RGBA channels to avoid multiple passes. It sets itself apart by merging scale-space computation and detection into a single pass, maintaining full spatial resolution unlike pyramid representations. Choose it when full spatial resolution and GPU efficiency are required.

### [Scale Field Computation](6538-scale-field-computation.md)
Estimates a 3D scalar field $S$ encoding local feature size using non-linear diffusion and scattered data interpolation. It sets itself apart by avoiding the poor granularity of pyramid representations through continuous scale abstraction. Choose it when size-based classification requires precise localization.

### [Scale Space Construction](8275-scale-space-construction.md)
Generates a continuous multi-scale representation by solving the linear diffusion equation. It sets itself apart by providing a continuous scale parameter $t$ for precise feature localization without discretization errors. Choose it when continuous scale parameters are needed for feature detection.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of active voxels, as each voxel is processed once with a constant-time stencil application [G].
*   **Memory Complexity:** $O(N)$ for the output grid [G].
*   **Strengths:** Simple to implement; effectively highlights boundaries and suppresses homogeneous regions; foundational for scale-space analysis [S1][S3, unofficial].
*   **Limitations:** Linear diffusion can merge nearby features [S3, unofficial].
*   **When to use:** When boundary detection or feature size estimation (via scale-space) is required [S1][S3, unofficial].
*   **When not to use:** When noise is high and smoothing is not applied; when precise boundary localization at the volume edge is critical without padding artifacts [G].

## Background
The Laplacian operator is a fundamental concept in vector calculus, defined as the divergence of the gradient [S1]. In volume rendering, it is used for boundary-structure-aware transfer functions and size-based classification [S1][S3, unofficial]. The method of detecting blobs via normalized Laplacian maxima in a scale space was introduced in [S3, unofficial] as a technique for volume exploration, offering better localization than pyramid representations.

## Sources
[S1] Boundary-structure-aware transfer functions for volume classification, https://doi.org/10.1145/3139295.3139306, fetched 2026-10-31
[S2] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S3] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
