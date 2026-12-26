# Forward Projection with Trilinear Interpolation

Also called: Summation of Equidistant Samples, Simple Method

## Overview
Forward Projection with Trilinear Interpolation is a direct volume rendering technique that approximates the line integral of a discrete voxel volume by first constructing a continuous scalar field via tri-linear interpolation and then sampling this field at equidistant points along the ray [S1, unofficial]. It separates the line-integral calculation into continuous volume construction and numerical integration [S1, unofficial]. Unlike [Köhler's Method](1085-kohlers-method.md), which uses Simpson's rule for higher-order accuracy, this method uses a simple Riemann sum, requiring a significantly higher oversampling factor to achieve comparable accuracy [S1, unofficial].

## How it works
**Inputs:**
*   Discrete voxel data $V$ defined on a grid with uniform spacing $\Delta x$ (voxel sampling distance) [S1, unofficial].
*   Ray parameterization $r(\rho)$ entering the volume at $\rho=0$ and exiting at $\rho=D$ [G].
*   Step width $h$, a free parameter controlling the sampling interval along the ray [S1, unofficial].

**Outputs:**
*   Projected intensity value for the ray, approximating the line integral of the volume density/scalar field [S1, unofficial].

**Data Structures:**
*   The volume is treated as a piecewise continuous function $f(\mathbf{x})$ constructed from discrete samples $V_{ijk}$ [S1, unofficial].
*   Tri-linear interpolation is used to evaluate $f(\mathbf{x})$ at any point $\mathbf{x}$ within the volume bounds [S1, unofficial].

**Steps:**
1.  **Continuous Volume Construction:** Define the continuous volume function $f(\mathbf{x})$ by applying tri-linear interpolation to the discrete voxel data $V$ [S1, unofficial].
2.  **Ray Sampling:** Determine the number of samples $N_{samples}$ required to cover the ray length $D$ with step width $h$:
    $$ N_{samples} = \lceil D / h \rceil $$
3.  **Equidistant Sampling:** Generate sample points $\mathbf{x}_i$ along the ray at intervals of $h$:
    $$ \mathbf{x}_i = r(i \cdot h) \quad \text{for } i = 0, 1, \dots, N_{samples}-1 $$
4.  **Integration:** Approximate the line integral $I$ by summing the interpolated values at these points, scaled by the step width $h$:
    $$ I \approx h \sum_{i=0}^{N_{samples}-1} f(\mathbf{x}_i) $$
    [G] If the ray exits the volume bounds before $N_{samples}$, subsequent samples are treated as zero or the summation terminates early.

**Parameters:**
*   **Step width $h$:** A free parameter controlling the sampling interval along the ray, trading off image quality and computation time [S1, unofficial].
*   **Oversampling factor $N$:** Defined as $N = \frac{\Delta x}{h}$ [S1, unofficial].
    *   $N=1$ corresponds to sampling at the voxel grid spacing [S1, unofficial].
    *   Typical values: High values (e.g., $N \gg 1$) are required to match the accuracy of higher-order methods like Köhler's method [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Aliasing and Accuracy:** A high oversampling factor is required to match the accuracy of methods using Simpson's rule [S1, unofficial].
*   **Computation Time:** The requirement for a high oversampling factor results in substantially more computation time compared to higher-order integration schemes [S1, unofficial].
*   **Boundary Conditions:** Tri-linear interpolation requires valid neighbor voxels [G]. Care must be taken when sampling near volume boundaries to avoid accessing out-of-bounds memory [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def forward_projection_trilinear(volume, ray_origin, ray_direction, step_width, voxel_spacing, bounds_min, bounds_max):
    # volume: 3D array of voxel values
    # ray_origin, ray_direction: 3D vectors
    # step_width: h
    # voxel_spacing: Delta_x
    # bounds_min, bounds_max: 3D vectors defining the bounding box
    ray_length = compute_intersection_length(ray_origin, ray_direction, bounds_min, bounds_max)
    num_samples = int(math.ceil(ray_length / step_width))
    integral = 0.0
    for i in range(num_samples):
        t = i * step_width
        point = ray_origin + t * ray_direction
        if is_inside(point, bounds_min, bounds_max):
            value = tri_linear_interpolate(volume, point, voxel_spacing, bounds_min, bounds_max)
            integral += value
    return integral * step_width

def compute_intersection_length(origin, direction, min_pt, max_pt):
    # [G] Standard ray-box intersection to find traversal length D
    t_min = [(min_pt[j] - origin[j]) / direction[j] if direction[j] != 0 else float('inf') for j in range(3)]
    t_max = [(max_pt[j] - origin[j]) / direction[j] if direction[j] != 0 else float('-inf') for j in range(3)]
    t_enter = max(t_min)
    t_exit = min(t_max)
    return max(0.0, t_exit - t_enter)

def is_inside(point, min_pt, max_pt):
    # [G] Component-wise bounds check
    return all(min_pt[j] <= point[j] <= max_pt[j] for j in range(3))

def tri_linear_interpolate(volume, point, spacing, min_pt, max_pt):
    # [G] Standard tri-linear interpolation implementation
    # Computes normalized grid coordinates, fetches 8 neighbors, and interpolates
    coords = [(point[j] - min_pt[j]) / spacing for j in range(3)]
    ix, iy, iz = [int(c) for c in coords]
    fx, fy, fz = [c - int(c) for c in coords]
    # Clamp indices to volume bounds [G]
    W, H, D = volume.shape
    ix = max(0, min(ix, W - 1))
    iy = max(0, min(iy, H - 1))
    iz = max(0, min(iz, D - 1))
    # Fetch 8 neighbors with clamping [G]
    def get_val(x, y, z):
        return volume[max(0, min(x, W-1)), max(0, min(y, H-1)), max(0, min(z, D-1))]
    v000 = get_val(ix, iy, iz)
    v100 = get_val(ix+1, iy, iz)
    v010 = get_val(ix, iy+1, iz)
    v110 = get_val(ix+1, iy+1, iz)
    v001 = get_val(ix, iy, iz+1)
    v101 = get_val(ix+1, iy, iz+1)
    v011 = get_val(ix, iy+1, iz+1)
    v111 = get_val(ix+1, iy+1, iz+1)
    # Interpolate along x
    v00 = v000 * (1-fx) + v100 * fx
    v01 = v010 * (1-fx) + v110 * fx
    v10 = v001 * (1-fx) + v101 * fx
    v11 = v011 * (1-fx) + v111 * fx
    # Interpolate along y
    v0 = v00 * (1-fy) + v01 * fy
    v1 = v10 * (1-fy) + v11 * fy
    # Interpolate along z
    return v0 * (1-fz) + v1 * fz
```

## Subtopics

### Line-integral projection computation
A specific application context where this method is used to compute line-integrated images from a ground truth volume $V_{gt} \in \mathbb{R}^{X \times Y \times Z}$ by extracting a $z$-axis slice ($z=n$) [S2].
*   **Definition:** Computes the integral image within a range of squares tangent to a circle of radius $R = X/\sqrt{2}$ [S2].
*   **Parameters:** For a volume with dimensions $X=Y=Z=128$, the number of line-integrated points is $L=X=128$, resulting in a $128 \times 128$ image [S2].
*   **Pitfalls:** Calculating integrals over this full range produces artifacts due to the absence of data at the corners of the volume [S2]. In training contexts, these artifacts (e.g., cutouts) may have a small effect, but in conventional estimation, they can significantly affect results [S2].

## Operating characteristics
*   **Time Complexity:** $O(D/h)$ per ray, where $D$ is the ray length inside the volume [G]. Since a high oversampling factor $N$ is needed for accuracy, the computational cost is high compared to higher-order integration methods [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray, assuming the volume data is accessible [G].
*   **Accuracy:** Low order. Requires significant oversampling to approximate the accuracy of Simpson's rule-based methods (Köhler's method) [S1, unofficial].
*   **Strengths:** Simple to implement; conceptually straightforward separation of interpolation and integration [S1, unofficial].
*   **Limitations:** Requires a high oversampling factor to match the accuracy of higher-order methods, resulting in substantially more computation time [S1, unofficial].
*   **When to use:** When implementation simplicity is prioritized over performance, or as a baseline for comparison [S1, unofficial].
*   **When not to use:** When real-time performance is critical and higher-order integration (e.g., [Köhler's Method](1085-kohlers-method.md)) can provide better accuracy with fewer samples [S1, unofficial].

## Background
The method was described by Köhler, Turbell, and Grass in 2000 as a "simple method" for calculating line-integrals in voxel volumes [S1, unofficial]. It is based on the principle that line-integral calculation can be separated into continuous volume construction via interpolation and subsequent line-integration [S1, unofficial]. The approach is detailed in Turbell's PhD thesis [S1, unofficial].

## Sources
[S1] 5 Forward Projection through Voxel Volumes, https://www.cvl.isy.liu.se/education/undergraduate/tsbb31/download/TurbellPhDCh5.pdf, fetched 2026-10-25 (unofficial)
[S2] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
