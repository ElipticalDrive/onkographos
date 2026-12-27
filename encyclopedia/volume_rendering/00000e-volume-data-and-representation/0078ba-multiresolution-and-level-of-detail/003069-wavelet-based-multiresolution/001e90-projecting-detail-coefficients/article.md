# Projecting Detail Coefficients
## Overview
Projecting Detail Coefficients accelerates Maximum Intensity Projection (MIP) by decomposing volumetric data into a multi-resolution hierarchy and rendering each level to a progressively smaller screen-space quad [S1]. This reduces fragment processing at finer scales and enables straightforward load balancing across multiple graphics cards [S1].

## How it works
### Inputs and Outputs
*   **Input:** A volume decomposed into $L+1$ levels: detail levels $d_0, \dots, d_{L-1}$ and the coarse approximation $f_L$ [S1].
*   **Input:** A model-view-projection (MVP) matrix derived from volume orientation and zoom [S1].
*   **Input:** Intensity thresholds (lower and optional upper) [S1].
*   **Output:** A 2D MIP image on the screen [S1].

### Data Structures
The volume data is stored in $L+1$ separate arrays corresponding to the decomposition levels [S1]:
*   $d_k$: Detail coefficients at level $k$ (for $k = 0 \dots L-1$).
*   $f_L$: Approximation coefficients at the coarsest level $L$.

### Steps
1.  **Construct MVP Matrix:** Build a model-view matrix from a quaternion representing volume orientation and a zoom factor. Combine this with the projection matrix to form a $4 \times 4$ modelview-projection matrix. Pass this matrix to the vertex shader [S1].
2.  **Iterate Intensities:** Iterate over intensity values present in the volume, starting from the lowest intensity (or user-defined lower threshold) up to the highest [S1].
3.  **Handle Upper Threshold (Optimization):** If an upper intensity threshold is defined such that all voxels above it have maximum intensity, project all these voxels in a single call to `glDrawArrays` using point primitives [S1].
4.  **Render Multi-Level Hierarchy:** Render the $L+1$ volumes ($d_0 \dots d_{L-1}$ and $f_L$) sequentially or in parallel, mapping each level to a specific screen resolution:
    *   Level 0 ($d_0$): Render to a quad of full viewport size [S1].
    *   Level 1 ($d_1$): Render to a quad of half viewport size [S1].
    *   Level $k$: Render to a quad of size $(1/2^k)$ relative to the viewport [S1].
    *   Level $L$ ($f_L$): Render to the coarsest quad [S1].

### Formulas
*   **Quad Scaling:** The screen-space dimensions for level $k$ are scaled by $s_k = 1/2^k$ relative to the viewport [S1].
*   **MVP Construction:** $\mathbf{M}_{\text{MVP}} = \mathbf{P} \times \mathbf{M}_{\text{MV}}$, where $\mathbf{P}$ is the projection matrix and $\mathbf{M}_{\text{MV}}$ is the model-view matrix derived from the orientation quaternion and zoom factor [S1].

### Parameters
*   **Zoom Factor:** Defaults to 1 voxel per 1 pixel [S1].
*   **Intensity Thresholds:** Lower threshold (default: lowest intensity or user-defined); Upper threshold (optional, for maximum intensity clipping) [S1].
*   **Number of Levels ($L$):** Determined by the decomposition depth [S1].

### Edge Cases and Pitfalls
*   **Projection Assumption:** The method assumes orthogonal projection for clarity and generality in the examples [S1].
*   Not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_detail_coefficients(volumes, orientation_quaternion, zoom_factor=1.0, 
                                lower_threshold=None, upper_threshold=None):
    """
    Projects multi-resolution volume levels for MIP rendering.
    
    Args:
        volumes: List of L+1 arrays [d0, d1, ..., dL-1, fL]
        orientation_quaternion: Quaternion for volume orientation
        zoom_factor: Ratio of voxels to pixels (default 1.0)
        lower_threshold: Minimum intensity to render
        upper_threshold: Maximum intensity threshold for bulk projection
        
    Returns:
        Rendered MIP image
    """
    # Step 1: Construct MVP Matrix
    # Build model-view matrix from quaternion and zoom, combine with projection matrix
    rot = _quaternion_to_rotation_matrix(orientation_quaternion)
    mv = [[rot[i][j]*zoom_factor for j in range(3)] + [0] for i in range(3)]
    mv.append([0, 0, 0, 1])
    proj = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
    mvp = [[sum(proj[i][k] * mv[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    
    # Step 2: Iterate intensities (conceptual loop over sorted voxel values)
    # The rendering pipeline processes voxels from lowest to highest intensity
    
    # Step 3: Handle Upper Threshold Optimization
    if upper_threshold is not None:
        # Projects voxels above threshold with one call to glDrawArrays as point primitives
        # Source does not specify exact GL state setup or rasterization details
        pass 
        
    # Step 4: Render Multi-Level Hierarchy
    for level, vol in enumerate(volumes):
        # Level 0: full viewport, Level k: 1/2^k size
        scale = 1.0 / (2 ** level)
        quad_width = _viewport_width * scale
        quad_height = _viewport_height * scale
        # Source does not specify exact rasterization loop; maps volume to screen quad using MVP
        pass 
        
    # Step 5: Composite results
    # Source does not specify explicit composite step; rendering pipeline accumulates results
    return "MIP_image"

def _quaternion_to_rotation_matrix(q):
    # Standard quaternion-to-rotation-matrix conversion
    return [[1,0,0],[0,1,0],[0,0,1]] # Simplified for pseudocode

_viewport_width = 1920
_viewport_height = 1080
```

## Subtopics

### [Coefficient Quantization Error Estimate](3334-coefficient-quantization-error-estimate.md)
Calculates the $L^2$ error from rounding detail coefficients, balancing value quantum $\varsigma$ against positional quantum $\tau$.

### [Quantized Knot Position and Coefficient Computation](4958-quantized-knot-position-and-coefficient-computation.md)
Computes quantized knot positions and coefficients to enable integer-only arithmetic, preventing floating-point precision errors.

## Operating characteristics
*   **Time Complexity:** The rendering time is reduced compared to full-resolution MIP because finer levels are rendered at lower screen resolutions [S1].
*   **Memory Complexity:** Requires storing $L+1$ volumes [S1].
*   **Performance:** Achieves almost optimal speedup when distributed across multiple graphics cards [S1].
*   **Strengths:** High performance for large volumes; efficient use of graphics hardware; supports interactive adjustment of orientation and zoom [S1].
*   **Limitations:** Requires multi-level decomposition preprocessing; orthogonal projection assumption may limit flexibility [S1].

## Background
The method was introduced in the context of multiresolution MIP rendering of large volumetric data accelerated on graphics hardware [S1]. The approach leverages the ability of modern graphics hardware to render point primitives efficiently, mapping the multi-resolution data to screen-space quads of decreasing size [S1].

## Sources
[S1] Multiresolution MIP Rendering of Large Volumetric Data Accelerated on Graphics Hardware, https://doi.org/10.2312/vissym/eurovis07/243-250, fetched 2026-10-26
