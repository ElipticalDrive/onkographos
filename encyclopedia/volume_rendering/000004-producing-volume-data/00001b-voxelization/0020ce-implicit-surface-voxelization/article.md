# Implicit Surface Voxelization
Also called: Iso-surface voxelization

## Overview
Implicit Surface Voxelization converts a continuous implicit surface definition into a discrete volumetric representation by rasterizing bounding rectangles and evaluating the implicit function in a pixel shader [S1, unofficial][S2, unofficial]. It differs from mesh-based voxelization methods [1013-voxelgrid-from-mesh-fill-method.md] by avoiding geometric intersection tests, instead relying on function evaluation at sample points, which allows it to handle arbitrarily complex surfaces provided the shader supports sufficient instruction length [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An implicit surface function, a Region of Interest (ROI) bounding box computed by the host application, and a target voxel grid resolution [S1, unofficial][S2, unofficial].
*   **Output:** A voxel grid (worksheet) where each voxel stores the implicit function evaluation result, classified later as binary or solid [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Render Target:** A 2D buffer acting as intermediate storage for rasterized pixels [S1, unofficial][S2, unofficial]. Each pixel corresponds to a specific 3D coordinate within the ROI [S1, unofficial][S2, unofficial].
*   **Worksheet:** A 3D array storing the final classification results for the voxel grid [S1, unofficial][S2, unofficial].

**Steps:**
1.  The host application computes the bounding box (ROI) of the target implicit surface [S1, unofficial][S2, unofficial].
2.  Generate a sequence of 2D rectangles embedded within the ROI [S1, unofficial][S2, unofficial].
3.  Rasterize each rectangle to the render target from front to back [S1, unofficial][S2, unofficial]. Each pixel in the render target represents a sampled point in 3D space [S1, unofficial][S2, unofficial].
4.  Use each pixel's 3D coordinates to evaluate the implicit surface function [S1, unofficial][S2, unofficial].
5.  If the evaluation result satisfies given conditions, output the pixel and transform it to the worksheet [S1, unofficial][S2, unofficial].
6.  For binary voxelization, extract the defined iso-surface from the worksheet [S1, unofficial][S2, unofficial]. For solid voxelization, find an interval that satisfies some inequation [S1, unofficial][S2, unofficial].

**Formulas:**
Not given in the sources. The classification depends on the specific implicit function's inequality, which varies by application [S1, unofficial][S2, unofficial].

**Parameters:**
*   **Instruction Slot Limit:** The method's capability is constrained by the maximum instruction length supported by the GPU shader program for complex implicit functions [S1, unofficial][S2, unofficial].
*   **Classification Threshold/Inequality:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Shader Complexity:** Very complex implicit surfaces may exceed the maximum instruction length supported by the GPU shader program [S1, unofficial][S2, unofficial].
*   **Bounding:** The method requires the surface to be easily bounded by rectangles within the ROI [S1, unofficial][S2, unofficial].
*   **Precision:** Floating-point precision in the implicit function evaluation can lead to gaps or artifacts in the surface representation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def implicit_surface_voxelization(implicit_func, roi_min, roi_max, resolution):
    """
    Voxelize an implicit surface using rasterization and shader evaluation.
    
    Args:
        implicit_func: Callable f(x, y, z) returning scalar value.
        roi_min: Tuple (min_x, min_y, min_z) of ROI bounds.
        roi_max: Tuple (max_x, max_y, max_z) of ROI bounds.
        resolution: Tuple (nx, ny, nz) defining voxel grid dimensions.
        
    Returns:
        worksheet: 3D list storing implicit function values for each voxel.
    """
    nx, ny, nz = resolution
    worksheet = [[[None] * nz for _ in range(ny)] for _ in range(nx)]
    render_target = [[None] * ny for _ in range(nx)]
    
    dx = (roi_max[0] - roi_min[0]) / nx
    dy = (roi_max[1] - roi_min[1]) / ny
    dz = (roi_max[2] - roi_min[2]) / nz

    # Step 2 & 3: Generate rectangles and rasterize front-to-back (sliced along Z)
    for k in range(nz):
        z = roi_min[2] + (k + 0.5) * dz
        for i in range(nx):
            for j in range(ny):
                x = roi_min[0] + (i + 0.5) * dx
                y = roi_min[1] + (j + 0.5) * dy
                render_target[i][j] = (x, y, z)
                
                # Step 4: Evaluate implicit surface
                val = implicit_func(x, y, z)
                
                # Step 5: If result satisfies given conditions, transform to worksheet
                # Exact binary/solid inequalities are not specified in the sources.
                worksheet[i][j][k] = val
                
    return worksheet
```

## Subtopics

### Analytical Implicit Voxelization
An approach to rendering general-form implicit surfaces by sampling an analytical implicit function into a regular grid via voxelization, followed by direct volume rendering [S3, unofficial]. It is chosen when subvoxel surface detail is critical, leveraging the strengths of isosurface rendering over direct volume rendering for detailed geometry [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Can handle very complex implicit surfaces provided the shader program supports enough long instruction slots [S1, unofficial][S2, unofficial].
*   **Limitations:** Performance degrades if the implicit function is computationally expensive or if the shader instruction limit is reached [S1, unofficial][S2, unofficial]. Not suitable for surfaces that cannot be easily bounded by rectangles in the ROI [S1, unofficial][S2, unofficial].

## Background
This method is described in the context of real-time voxelization for complex models, where the workload is distributed between CPU and GPU [S1, unofficial][S2, unofficial]. It is part of a broader set of techniques for voxelizing non-mesh surfaces, including parametric surfaces [S1, unofficial][S2, unofficial]. The approach of sampling analytical implicits for volume rendering is also discussed in the context of interactive ray tracing [S3, unofficial].

## Sources
[S1] Real-time Voxelization for Complex Models, https://wo1fsea.github.io/files/About_NavMesh/P2_Real-time_Voxelization_for_Complex_Models.pdf, fetched 2026-10-29 (unofficial)
[S2] Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
[S3] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
