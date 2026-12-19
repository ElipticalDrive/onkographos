# 2D Visualization from 3D Grid (Slow)

Also called: 2D Slice Compositing, Direct Volume Rendering (DVR), Slice Projection, Slice-Based Volume Rendering (Back-to-Front), matRad_rayTracing Function

## Overview
This method generates a 2D projection of a 3D scalar volume by marching rays through the data, applying a transfer function to sampled values, and compositing the results into a 2D image [S3, unofficial][S4, unofficial]. It solves the problem of visualizing medical, scientific, or natural volumetric data (fluids, smoke, fire) without extracting explicit surface geometry [S3, unofficial]. It builds on the shared direct volume ray casting principles by processing the volume along camera rays and using a specific log-transformed Gaussian mixture transfer function [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ discretely sampled on a regular grid (e.g., CT cube) [S1][S3, unofficial]. Camera parameters defining the origin $\mathbf{o}$, direction $\mathbf{d}$, and step size $\Delta t$ [G]. Volume bounding box for ray intersection [G].
*   **Output:** A 2D image (RGB) with dimensions matching the target view [S4, unofficial].

**Data Structures:**
*   **Volume Grid:** A 3D array of scalar values. In matRad, accessed via linear voxel indices $V$ and rotation coordinates `rot_coordsV` [S1].
*   **Camera Rays:** Defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and step size $\Delta t$ [G].
*   **Transfer Function:** A mapping from log-transformed scalar values to RGBA using Gaussian mixtures [S4, unofficial].

**Steps:**

1.  **Ray-Box Intersection:** For each pixel, compute the entry parameter $t_{near}$ and exit parameter $t_{far}$ where the ray $r(t) = \mathbf{o} + t\mathbf{d}$ intersects the volume bounding box [G]. If the ray misses the box, output black [G].
2.  **Ray Marching:** Iterate along the ray from $t_{near}$ to $t_{far}$ with step size $\Delta t$. At each step, compute the sample position $\mathbf{p}_i = \mathbf{o} + t_i \mathbf{d}$ [G].
3.  **Volume Sampling:** Retrieve the scalar value $V(\mathbf{p}_i)$ from the grid. Clamp coordinates to the grid bounds and use trilinear interpolation or nearest-neighbor lookup [G].
4.  **Logarithmic Transformation:** Apply a natural logarithm to the sampled value: $x = \ln(V(\mathbf{p}_i))$. Guard against non-positive values by clamping to a small epsilon $\epsilon$ before logging [G].
5.  **Classification (Transfer Function):** Map $x$ to color $(r, g, b)$ and opacity $a$ using the Gaussian mixture model [S4, unofficial]:
    $$
    \begin{aligned}
    r &= 1.0 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 0.1 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 0.1 \cdot e^{-\frac{(x + 3.0)^2}{0.5}} \\
    g &= 1.0 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 1.0 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 0.1 \cdot e^{-\frac{(x + 3.0)^2}{0.5}} \\
    b &= 0.1 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 0.1 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 1.0 \cdot e^{-\frac{(x + 3.0)^2}{0.5}} \\
    a &= 0.6 \cdot e^{-\frac{(x - 9.0)^2}{1.0}} + 0.1 \cdot e^{-\frac{(x - 3.0)^2}{0.1}} + 0.01 \cdot e^{-\frac{(x + 3.0)^2}{0.5}}
    \end{aligned}
    $$
    [S4, unofficial]
6.  **Compositing:** Composite each sample onto the accumulated image using front-to-back over compositing [S4, unofficial]. For accumulated color $\mathbf{C}_{acc}$ and opacity $\alpha_{acc}$, and new sample $\mathbf{c}_i, \alpha_i$:
    $$
    \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_i \cdot \alpha_i
    $$
    $$
    \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_i
    $$
    [S4, unofficial]
7.  **Clipping:** Clip the final accumulated color and opacity to $[0.0, 1.0]$ [S4, unofficial].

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

def ray_box_intersection(o, d, bounds_min, bounds_max):
    """Computes t_near and t_far for ray-box intersection [G]."""
    t_min = (bounds_min - o) / d
    t_max = (bounds_max - o) / d
    t1 = np.minimum(t_min, t_max)
    t2 = np.maximum(t_min, t_max)
    t_near = np.max(t1)
    t_far = np.min(t2)
    if t_near > t_far or t_far < 0:
        return None, None
    return t_near, t_far

def render_2d_from_3d_grid(volume, volume_bounds_min, volume_bounds_max, 
                           camera_origin, camera_direction, step_size):
    """Renders a 2D image by marching rays through a 3D volume [G][S4, unofficial]."""
    # Initialize output
    image = np.zeros((1, 1, 3)) # Placeholder for single pixel; loop over pixels in practice
    
    # Ray-box intersection
    t_near, t_far = ray_box_intersection(camera_origin, camera_direction, 
                                         volume_bounds_min, volume_bounds_max)
    if t_near is None:
        return np.zeros((1, 1, 3))
        
    # Initialize compositing state
    C_acc = np.array([0.0, 0.0, 0.0])
    alpha_acc = 0.0
    
    # Ray marching loop
    t = t_near
    while t <= t_far:
        # Sample position
        p = camera_origin + t * camera_direction
        
        # Clamp to volume bounds and sample
        p_clamped = np.clip(p, volume_bounds_min, volume_bounds_max)
        # Map to grid indices (assuming unit voxel size for simplicity)
        idx = np.floor(p_clamped).astype(int)
        idx = np.clip(idx, 0, np.array(volume.shape) - 1)
        val = volume[idx[0], idx[1], idx[2]]
        
        # Log transform with guard
        x = np.log(np.maximum(val, 1e-6))
        
        # Transfer function
        r, g, b, a = transfer_function_log_gaussian(x)
        c_i = np.array([r, g, b])
        
        # Front-to-back compositing
        C_acc = C_acc + (1.0 - alpha_acc) * c_i * a
        alpha_acc = alpha_acc + (1.0 - alpha_acc) * a
        
        t += step_size
        
    # Clip output
    C_acc = np.clip(C_acc, 0.0, 1.0)
    return np.array([[C_acc]])

def matrad_ray_tracing(stf_element, ct_cube, voxel_indices, rot_coords, lateral_cutoff=None):
    """Simplified representation of matRad ray tracing logic [S1].
    Computes radiological depth by projecting CT values along rays defined by stf_element.
    """
    # Core logic iterates through voxels V, transforms coordinates to beam's eye view,
    # and accumulates values. Exact internal loop structure is proprietary to matRad [S1].
    pass
```

**Parameters:**
*   **Logarithm:** The input data is transformed using `np.log()` before classification [S4, unofficial].
*   **Rotation:** The view can be rotated by an angle $\theta = \frac{\pi}{2} \frac{i}{N_{angles}}$ around Y/Z axes using rotation matrices [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Logarithm Domain:** `np.log()` is undefined for values $\le 0$. If the volume contains zero or negative values, this will produce `NaN` or `-inf`, breaking the transfer function. A guard (e.g., `np.log(np.maximum(val, epsilon))`) is required for robustness [G].
*   **Ray-Box Intersection:** Degenerate rays (zero direction components) or rays parallel to box faces require careful handling of division by zero in slab intersection; clamping or epsilon addition is standard [G].
*   **Compositing Order:** The loop marches from $t_{near}$ to $t_{far}$, implementing front-to-back compositing by default [G].

## Subtopics

### [Grid Visualization with Thresholding](1515-grid-visualization-with-thresholding.md)
Converts a 3D grid into a 3D scatter plot by filtering voxels based on opacity and gradient magnitude, rendering surviving cells as points. Used for sparse data inspection and noise removal.

### [3D Table Computation on GPU](2083-3d-table-computation-on-gpu.md)
Computes a 3D pre-integration table for volume rendering by rasterizing 2D slices on the GPU. Accelerates evaluation of the volume rendering equation for 8-bit scalar domains using pre-computed textures.

### [Rubbersheet Visualization](22751-rubbersheet-visualization.md)
Visualizes 2D grid data by elevating it into the third dimension (Z) proportional to scalar values, creating a relief map. Provides direct geometric deformation of the input grid.

## Operating characteristics
*   **Time Complexity:** $O(R \cdot S)$, where $R$ is the number of rays (pixels) and $S$ is the number of samples per ray [G].
*   **Memory Complexity:** $O(V + P)$, where $V$ is the volume size and $P$ is the output pixel count [G].
*   **Strengths:** Simple implementation; no need for complex acceleration structures; suitable for 2D dose distributions or specific beam's eye view projections in radiotherapy (matRad) [S1].
*   **Limitations:** Computationally expensive for high-resolution volumes due to per-ray sampling; lacks hardware acceleration optimizations [G].
*   **When to use:** Quick visualization of 2D projections, radiotherapy dose planning (matRad), or educational purposes where simplicity outweighs performance [S1][S3, unofficial].

## Background
The method originates from the matRad project, an open-source treatment planning system for particle therapy, specifically the `matRad_rayTracing` function which visualizes 2D dose distributions on CT data [S1]. It is also referenced in general volume visualization contexts as a basic slice-based compositing technique [S3, unofficial]. The specific transfer function using Gaussian mixtures on log-transformed data appears in educational or prototype implementations of parallel volume rendering [S4, unofficial].

## Sources
[S1] rayTracing — matRad 3.2.3 documentation, https://matrad.readthedocs.io/en/stable/api/raytracing.html, fetched 2026-10-25
[S2] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S3] PDF CS 519: Scientific Visualization - University of Illinois Urbana-Champaign, https://courses.grainger.illinois.edu/cs519/fa2017/Lecture%2012%20-%20Volume%20Visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] SREESUBBARAYUDU/Parallel_Volume_Rendering, https://github.com/SREESUBBARAYUDU/Parallel_Volume_Rendering, fetched 2026-10-27 (unofficial)
