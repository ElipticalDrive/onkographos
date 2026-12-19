# Forward Projection (aTx)

Also called: Fan Beam Projection, Parallel Beam Projection, X-ray projection, aTx

## Overview
Forward Projection (aTx) is a composition scheme where interpolated voxel samples along a viewing ray are simply summed to produce a 2D projection image [S1]. It solves the need for rapid, high-contrast visualization of dense anatomical structures like bones or contrast-filled vessels by mimicking traditional X-ray diagnostic imaging, explicitly sacrificing depth information for computational simplicity [S1]. It is distinguished from alpha blending by its linear accumulation model, which avoids opacity compositing and branching logic [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ of dimensions $D \times H \times W$, ray origins $\mathbf{o}$ and directions $\mathbf{d}$ for each pixel, and a step size $\Delta t$ (or number of samples $N$).
*   **Output:** A 2D image $I$ where each pixel value is the sum of the weighted path lengths through the volume.

**Data Structures:**
*   **Volume:** Stored as a contiguous 3D array or tensor. In differentiable implementations, this is often a tensor of shape `(batch, depth, height, width)` [S2, unofficial].
*   **Ray Parameters:** Arrays storing $\mathbf{o}$ and $\mathbf{d}$ for each pixel, plus precomputed intersection bounds $t_{near}$ and $t_{far}$ with the volume bounding box.

**Steps:**
1.  **Ray-Box Intersection:** For each pixel, intersect the ray $r(t) = \mathbf{o} + t\mathbf{d}$ with the volume bounding box to find the entry parameter $t_{near}$ and exit parameter $t_{far}$ [G].
2.  **Discretization:** Divide the interval $[t_{near}, t_{far}]$ into $N$ steps with step size $\Delta t = (t_{far} - t_{near}) / N$ [G].
3.  **Sampling:** For each step $i$, calculate the sample position $\mathbf{p}_i = r(t_{near} + i \cdot \Delta t)$. Retrieve the scalar value $V(\mathbf{p}_i)$ from the volume using trilinear interpolation [G].
4.  **Accumulation:** Add the interpolated value weighted by the step length to the pixel accumulator. Unlike alpha blending, no opacity $\alpha$ is computed; the contribution is strictly linear [S1].

**Formula:**
The pixel value $I(x,y)$ is calculated as:
$$
I(x,y) = \sum_{i=1}^{N} V(\mathbf{p}_i) \cdot \Delta t
$$
Where:
*   $V(\mathbf{p}_i)$ is the interpolated scalar value at sample $i$.
*   $\Delta t$ is the step size along the ray.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_projection(volume, ray_origins, ray_directions, step_size):
    """
    Performs forward projection (X-ray style) on a 3D volume.
    
    Args:
        volume: 3D array of shape (D, H, W).
        ray_origins: 2D array of shape (H_img, W_img, 3).
        ray_directions: 2D array of shape (H_img, W_img, 3).
        step_size: float, distance between consecutive samples along the ray.
        
    Returns:
        projection_image: 2D array of shape (H_img, W_img).
    """
    H_img, W_img = ray_origins.shape[:2]
    projection = [[0.0] * W_img for _ in range(H_img)]
    
    for y in range(H_img):
        for x in range(W_img):
            o = ray_origins[y, x]
            d = ray_directions[y, x]
            
            # Ray-box intersection for unit cube [0,1]^3
            t_min, t_max = 0.0, 1.0
            valid = True
            for i in range(3):
                if d[i] == 0.0:
                    if o[i] < 0.0 or o[i] > 1.0:
                        valid = False
                        break
                else:
                    t1 = (0.0 - o[i]) / d[i]
                    t2 = (1.0 - o[i]) / d[i]
                    t_near = min(t1, t2)
                    t_far = max(t1, t2)
                    t_min = max(t_min, t_near)
                    t_max = min(t_max, t_far)
            
            if not valid or t_min >= t_max or t_max <= 0.0:
                continue
                
            t_start = max(t_min, 0.0)
            t = t_start
            acc = 0.0
            
            while t < t_max:
                p = [o[k] + t * d[k] for k in range(3)]
                v = trilinear(volume, p)
                acc += v * step_size
                t += step_size
                
            projection[y][x] = acc
    return projection

def trilinear(volume, p):
    D, H, W = volume.shape
    x = p[0] * (W - 1)
    y = p[1] * (H - 1)
    z = p[2] * (D - 1)
    
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1), min(z0 + 1, D - 1)
    
    dx, dy, dz = x - x0, y - y0, z - z0
    
    v00 = volume[z0][y0][x0] * (1 - dx) + volume[z0][y0][x1] * dx
    v01 = volume[z0][y1][x0] * (1 - dx) + volume[z0][y1][x1] * dx
    v10 = volume[z1][y0][x0] * (1 - dx) + volume[z1][y0][x1] * dx
    v11 = volume[z1][y1][x0] * (1 - dx) + volume[z1][y1][x1] * dx
    
    v0 = v00 * (1 - dy) + v01 * dy
    v1 = v10 * (1 - dy) + v11 * dy
    
    return v0 * (1 - dz) + v1 * dz
```

**Edge Cases and Pitfalls:**
*   **Loss of Depth Information:** Because the method sums all values along the ray, structures at different depths are indistinguishable, leading to overlapping artifacts [S1].
*   **Precision:** Summing many small values can lead to floating-point precision errors if the volume values are very small or the number of samples is very large [G].
*   **Boundary Conditions:** Incorrect ray-box intersection calculation will lead to sampling outside the volume, returning undefined or zero values, causing dark borders [G].

## Subtopics

### [CT Initialization via Fan Beam Ray Transform and FBP](2706-ct-initialization-via-fan-beam-ray-transform-and-fbp.md)
Initializes 3D volume intensity from pre-processed projection images using direct visibility masking and multiplicative weighting. It sets itself apart from symmetry-based or Gaussian primitive methods by relying on direct visibility masking and multiplicative weighting. Choose this when accelerating iterative reconstruction convergence is required.

### [Cylindrical Symmetry Projector](3005-cylindrical-symmetry-projector.md)
Reduces 3D line integrals to 1D radial problems for axisymmetric objects using the Abel Transform. It sets itself apart by optimizing performance for symmetric geometries. Choose this when projecting objects with known cylindrical symmetry.

### [Analytic 3D Gaussian Ray Tracing for Tomography](3017-analytic-3d-gaussian-ray-tracing-for-tomography.md)
Computes line integrals of 3D Gaussian primitives analytically, providing exact geometric control for nonlinear corrections like arc-correction in PET scanners. It sets itself apart from splatting-based methods by replacing local affine approximations with exact geometric primitives. Choose this when precise ray geometry and nonlinear scanner corrections are needed.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of samples per ray and $P$ is the number of pixels (rays) [G].
*   **Memory Complexity:** $O(V)$ for the volume storage, plus $O(P)$ for the output image and ray buffers [G].
*   **Performance:** Very fast compared to alpha blending as it avoids branching and complex compositing logic [G].
*   **Strengths:** High contrast for dense structures (bones, vessels); computationally inexpensive; simple implementation [S1].
*   **Limitations:** Loses depth information [S1].
*   **When to Use:** Quick previews, bone/vessel visualization in CT/MR angiography, initialization for iterative reconstruction algorithms [S1].
*   **When Not to Use:** When depth information is critical, or for visualizing soft tissue with varying transparency [S1].

## Background
Forward projection, often referred to as X-ray projection in the context of volume rendering, is a fundamental technique derived from traditional radiography [S1]. It has been applied in medical imaging for CT and MR angiography to provide rapid visualization of high-contrast structures [S1]. The method is also known as the "aTx" operation in algebraic reconstruction techniques, representing the forward mapping from volume space to projection space [S2, unofficial].

## Sources
[S1] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S2] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
