# 2D Visualization from 3D Grid (Slow)

Also called: 2D Slice Compositing, Direct Volume Rendering (DVR), Slice Projection, Slice-Based Volume Rendering (Back-to-Front), matRad_rayTracing Function

## Overview
This method generates a 2D projection of a 3D scalar volume by compositing a series of 2D slices or marching rays through the data, applying a transfer function to sampled values, and accumulating the results into a 2D image [S3, unofficial][S4, unofficial]. It solves the problem of visualizing medical, scientific, or natural volumetric data (fluids, smoke, fire) without extracting explicit surface geometry [S3, unofficial]. It processes the volume along camera rays or slices and applies a log-transformed Gaussian mixture transfer function with a back-to-front compositing order [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ discretely sampled on a regular grid (e.g., CT cube) [S1][S3, unofficial]. Camera parameters defining the view direction, slice order, and step size $\Delta t$ [G]. Volume bounding box for ray/slice intersection [G].
*   **Output:** A 2D RGB image with dimensions matching the camera grid dimensions [S4, unofficial].

**Data Structures:**
*   **Volume Grid:** A 3D array of scalar values [S3, unofficial]. In matRad, accessed via linear voxel indices $V$ and rotation coordinates `rot_coordsV` [S1].
*   **Camera Grid / Slices:** A sequence of 2D planes or ray paths traversing the volume [S4, unofficial].
*   **Transfer Function:** A mapping from log-transformed scalar values to RGBA using Gaussian mixtures [S4, unofficial].

**Steps:**

1.  **Initialization:** Initialize the output image accumulator to zeros with shape matching the camera grid dimensions: `image = np.zeros((camera_grid.shape[1], camera_grid.shape[2], 3))` [S4, unofficial].
2.  **Slice/Ray Iteration:** Iterate through each slice or ray path in the camera grid: `for dataslice in camera_grid:` [S4, unofficial].
3.  **Logarithmic Transformation:** Apply a natural logarithm to the sampled slice data: $x = \ln(\text{dataslice})$ [S4, unofficial]. Guard against non-positive values by clamping to a small epsilon $\epsilon$ before logging to avoid `NaN` or `-inf` [G].
4.  **Classification (Transfer Function):** Map $x$ to color $(r, g, b)$ and opacity $a$ using the Gaussian mixture model [S4, unofficial]:
    $$
    \begin{aligned}
    r &= 1.0 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 0.1 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 0.1 \cdot e^{-\frac{(x + 3.0)^2}{0.5}} \\
    g &= 1.0 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 1.0 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 0.1 \cdot e^{-\frac{(x + 3.0)^2}{0.5}} \\
    b &= 0.1 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 0.1 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 1.0 \cdot e^{-\frac{(x + 3.0)^2}{0.5}} \\
    a &= 0.6 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 0.1 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 0.01 \cdot e^{-\frac{(x + 3.0)^2}{0.5}}
    \end{aligned}
    $$
    [S4, unofficial]
5.  **Compositing:** Composite the slice onto the accumulated image using the front-to-back over operator for each RGB channel: `image[:,:,0] = a*r + (1-a)*image[:,:,0]` (and similarly for channels 1 and 2) [S4, unofficial]. The compositing order depends on the slice traversal order; back-to-front traversal implements front-to-back compositing [S4, unofficial].
6.  **Clipping:** Clip the final image values to the range $[0.0, 1.0]$ [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def transfer_function_log_gaussian(x):
    """Applies the Gaussian mixture transfer function to log-transformed data [S4, unofficial]."""
    exp1 = np.exp(-((x - 9.0)**2) / 1.0)
    exp2 = np.exp(-((x - 3.0)**2) / 0.1)
    exp3 = np.exp(-((x + 3.0)**2) / 0.5)
    r = 1.0 * exp1 + 0.1 * exp2 + 0.1 * exp3
    g = 1.0 * exp1 + 1.0 * exp2 + 0.1 * exp3
    b = 0.1 * exp1 + 0.1 * exp2 + 1.0 * exp3
    a = 0.6 * exp1 + 0.1 * exp2 + 0.01 * exp3
    return r, g, b, a

def render_slice_composite(volume, camera_grid, epsilon=1e-6):
    """Renders a 2D image by compositing slices through a 3D volume [S4, unofficial]."""
    # Initialize output accumulator
    image = np.zeros((camera_grid.shape[1], camera_grid.shape[2], 3))
    
    # Iterate through slices/rays in camera grid
    for dataslice in camera_grid:
        # Logarithmic transformation with guard
        x = np.log(np.maximum(dataslice, epsilon))
        
        # Transfer function
        r, g, b, a = transfer_function_log_gaussian(x)
        
        # Front-to-back compositing (over operator)
        image[:,:,0] = a * r + (1.0 - a) * image[:,:,0]
        image[:,:,1] = a * g + (1.0 - a) * image[:,:,1]
        image[:,:,2] = a * b + (1.0 - a) * image[:,:,2]
        
    # Clip output
    image = np.clip(image, 0.0, 1.0)
    return image

def matrad_ray_tracing(stf_element, ct_cube, voxel_indices, rot_coords, lateral_cutoff=None):
    """Simplified representation of matRad ray tracing logic [S1].
    Computes radiological depth by projecting CT values along rays defined by stf_element.
    Iterates through voxels V, transforms coordinates to beam's eye view, and accumulates values.
    """
    # The exact internal loop structure is not documented in the public API [S1].
    pass
```

**Parameters:**
*   **Logarithm:** The input data is transformed using `np.log()` before classification [S4, unofficial].
*   **Rotation:** The view can be rotated by an angle $\theta = \frac{\pi}{2} \frac{i}{N_{angles}}$ around Y/Z axes using rotation matrices [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Logarithm Domain:** `np.log()` is undefined for values $\le 0$. If the volume contains zero or negative values, this will produce `NaN` or `-inf`, breaking the transfer function. A guard (e.g., `np.log(np.maximum(val, epsilon))`) is required for robustness [G].
*   **Compositing Order:** The loop marches through slices/rays in a specific order. If `camera_grid` is ordered from back to front relative to the viewer, this implements front-to-back compositing. If ordered front-to-back, it implements back-to-front. The code does not explicitly sort slices by depth, relying on the data structure order [S4, unofficial].
*   **Ray-Box Intersection:** For ray-based variants, degenerate rays (zero direction components) or rays parallel to box faces require careful handling of division by zero in slab intersection; clamping or epsilon addition is standard [G].

## Subtopics

### [Grid Visualization with Thresholding](1515-grid-visualization-with-thresholding.md)
Converts a 3D grid into a 3D scatter plot by filtering voxels based on opacity and gradient magnitude, rendering surviving cells as points. Used for sparse data inspection and noise removal.

### [3D Table Computation on GPU](2083-3d-table-computation-on-gpu.md)
Computes a 3D pre-integration table for volume rendering by rasterizing 2D slices on the GPU. Accelerates evaluation of the volume rendering equation for 8-bit scalar domains using pre-computed textures.

### [Rubbersheet Visualization](22751-rubbersheet-visualization.md)
Visualizes 2D grid data by elevating it into the third dimension (Z) proportional to scalar values, creating a relief map. Provides direct geometric deformation of the input grid.

## Operating characteristics
*   **Time Complexity:** $O(R \cdot S)$, where $R$ is the number of rays/slices and $S$ is the number of samples per ray/slice [G].
*   **Memory Complexity:** $O(V + P)$, where $V$ is the volume size and $P$ is the output pixel count [G].
*   **Strengths:** Simple implementation; no need for complex acceleration structures; suitable for 2D dose distributions or specific beam's eye view projections in radiotherapy (matRad) [S1].
*   **Limitations:** Computationally expensive for high-resolution volumes due to per-ray/slice sampling; lacks hardware acceleration optimizations [G].
*   **When to use:** Quick visualization of 2D projections, radiotherapy dose planning (matRad), or educational purposes where simplicity outweighs performance [S1][S3, unofficial].

## Background
The method originates from the matRad project, an open-source treatment planning system for particle therapy, specifically the `matRad_rayTracing` function which visualizes 2D dose distributions on CT data [S1]. It is also referenced in general volume visualization contexts as a basic slice-based compositing technique [S3, unofficial]. The specific transfer function using Gaussian mixtures on log-transformed data is documented in parallel volume rendering implementations [S4, unofficial].

## Sources
[S1] rayTracing — matRad 3.2.3 documentation, https://matrad.readthedocs.io/en/stable/api/raytracing.html, fetched 2026-10-25
[S2] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S3] PDF CS 519: Scientific Visualization - University of Illinois Urbana-Champaign, https://courses.grainger.illinois.edu/cs519/fa2017/Lecture%2012%20-%20Volume%20Visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] SREESUBBARAYUDU/Parallel_Volume_Rendering, https://github.com/SREESUBBARAYUDU/Parallel_Volume_Rendering, fetched 2026-10-27 (unofficial)
