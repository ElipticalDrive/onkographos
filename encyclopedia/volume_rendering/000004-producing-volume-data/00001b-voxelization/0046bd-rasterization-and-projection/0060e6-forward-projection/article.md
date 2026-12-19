# Forward Projection

Also called: 3D → 2D Forward Projection, Voxel-to-Detector Projection, project

## Overview
Forward projection maps 3D volumetric data onto a 2D detector plane to compute synthetic X-ray projections (sinograms) [S1, S4, unofficial]. It solves the problem of generating 2D views from a 3D volume for tomographic reconstruction, simulation, or differentiable rendering [G]. It sets itself apart from sibling methods by explicitly computing the geometric mapping from 3D coordinates to 2D detector pixels, supporting both parallel and cone-beam geometries with arbitrary detector orientations [S1, unofficial]. Unlike [Multi-Plane Projection Voxelization and Aggregation](12100-multi-plane-projection-voxelization-and-aggregation.md) which aggregates slices, or [Scanline Projection (Nearest Neighbor)](19549-scanline-projection-nearest-neighbor.md) which uses nearest-neighbor binning, forward projection calculates precise ray-voxel intersections or Fourier-space sampling [S1, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data $V$ (density or attenuation), projection geometry (`source_position`, `detector_normal`, `detector_position`, `detector_offset`, `axis_position`), and optional rotation angles [S1, S3, S4, unofficial].
*   **Output:** 2D projection array $P$ (sinogram) [S1, S4, unofficial].

**Data Structures:**
*   **Volume:** 3D array, typically contiguous in memory (e.g., NumPy `float32` or `float64`) [S4, unofficial].
*   **Points:** 2D NumPy array of shape $(3, N)$ where row 0 is X, row 1 is Y, row 2 is Z, and $N$ is the number of voxel centers [S1, unofficial].
*   **Detector Geometry:** Defined by `source_position` (3-vector), `detector_normal` (3-vector), `detector_position` (3-vector), and `detector_offset` (scalar) [S1, unofficial].

**Steps:**

1.  **Geometry Initialization:**
    *   Initialize `detector_normal` to $[0, -1, 0]$ and apply detector rotations: `detector_normal = rotate_z(detector.z_angle, rotate_y(detector.y_angle, rotate_x(detector.x_angle, detector_normal)))` [S1, unofficial].
    *   Compute `detector_offset` from the plane equation $ax + by + cz + d = 0$:
        $$ \text{detector\_offset} = -\mathbf{p}_{\text{det}} \cdot \mathbf{n}_{\text{rot}} $$
        where $\mathbf{p}_{\text{det}}$ is `detector.position` and $\mathbf{n}_{\text{rot}}$ is the rotated normal [S1, unofficial].

2.  **Volume Transformation:**
    *   Apply volume rotations: `voxels = rotate_z(volume_rotation.z_angle, rotate_y(volume_rotation.y_angle, rotate_x(volume_rotation.x_angle, voxels)))` [S1, unofficial].
    *   Apply tomography rotation: `voxels = rotate_z(tomo_angle, voxels)` [S1, unofficial].
    *   Apply axis rotations if specified: `voxels = rotate_z(axis.z_angle, rotate_y(axis.y_angle, rotate_x(axis.x_angle, voxels)))` [S1, unofficial].

3.  **Ray-Plane Intersection (Core Projection):**
    *   Tile `source_position` and `detector_normal` to match `points` shape: `source_extended = np.tile(source[:, np.newaxis], [1, points.shape[1]])`, `detector_normal_extended = np.tile(detector_normal[:, np.newaxis], [1, points.shape[1]])` [S1, unofficial].
    *   Compute denominator for ray-plane intersection: `denom = np.sum((points - source_extended) * detector_normal_extended, axis=0)` [S1, unofficial].
    *   **Parallel Beam:** If `source_position[1]` is infinite, skip magnification [S1, unofficial]. If the detector is not perpendicular to the Y-axis, adjust the Y coordinate: `points[1, :] = -(detector_offset + detector_normal[0] * points[0, :] + detector_normal[2] * points[2, :]) / detector_normal[1]` [S1, unofficial].
    *   **Cone Beam:** Compute intersection parameter $u$:
        $$ u = -\frac{\text{detector\_offset} + \mathbf{s} \cdot \mathbf{n}}{\text{denom}} $$
        where $\mathbf{s}$ is `source_position` and $\mathbf{n}$ is `detector_normal` [S1, unofficial]. Tile $u$ to shape $(3, N)$ and compute projected coordinates:
        $$ \mathbf{p}_{\text{proj}} = \mathbf{s}_{\text{ext}} + (\mathbf{p} - \mathbf{s}_{\text{ext}}) \cdot u $$
        [S1, unofficial].

4.  **Detector Coordinate Mapping:**
    *   If the detector is not perpendicular to the Y-axis, translate by `detector.position` and reverse detector rotations with negative angles: `projected -= np.array([detector.position]).T`, then apply `rotate_x(-detector.x_angle)`, `rotate_y(-detector.y_angle)`, `rotate_z(-detector.z_angle)` [S1, unofficial].
    *   Compute final pixel coordinates:
        $$ x = \mathbf{p}_{\text{proj}}[0, :] + \text{axis\_position}[0] - 0.5 $$
        $$ y = \mathbf{p}_{\text{proj}}[2, :] + \text{axis\_position}[2] - 0.5 $$
        [S1, unofficial].

5.  **Accumulation:**
    *   Accumulate voxel values into the 2D projection array $P$ at $(x, y)$ [S4, unofficial]. Supports additive and multiplicative operations [S4, unofficial]. For Fourier-space methods, uses trilinear or tricubic interpolation at transformed coordinates and applies phase modulation for translations [S3, unofficial].

**Parameters:**
*   `overhead`: margin in pixels added around computed detector region bounds to prevent out-of-bounds access [S1, unofficial].
*   `sign`: either $+1$ or $-1$ (add or subtract the data) [S4, unofficial].
*   `proj`: output projection array, initialized as zeros with dtype `float32` [S4, unofficial].

**Edge Cases and Pitfalls:**
*   Parallel beam geometry is detected by checking if `source_position[1]` is infinite (`np.isinf(source_position[1])`) [S1, unofficial].
*   When the detector is not perpendicular to the Y-axis in parallel beam mode, the Y coordinate must be explicitly computed along the beam direction; otherwise, voxels map directly to detector coordinates without transformation [S1, unofficial].
*   Volume arrays must be contiguous; non-contiguous arrays (e.g., `numpy.memmap`) require copying or linking before projection [S4, unofficial].

**Pseudocode (NumPy-based Parallel/Cone Beam):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def rotate_x(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return R @ v

def rotate_y(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return R @ v

def rotate_z(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R @ v

def forward_project(volume, source_position, detector_normal, detector_position, detector_offset, axis_position=None, rotation_angles=None):
    """
    Projects a 3D volume onto a 2D detector plane.
    
    Args:
        volume: 3D numpy array (D, H, W).
        source_position: 3-vector (sx, sy, sz). Use inf for sy in parallel beam.
        detector_normal: 3-vector (nx, ny, nz).
        detector_position: 3-vector defining a point on the detector plane.
        detector_offset: Scalar, distance from origin to plane along normal.
        axis_position: 3-vector for pixel coordinate offset.
        rotation_angles: Dict with 'volume', 'tomo', 'axis', 'detector' keys containing (x, y, z) angles.
        
    Returns:
        x_img, y_img: 1D arrays of pixel coordinates for accumulation.
        projected: 2D array (3, N) of projected 3D coordinates.
    """
    # 1. Generate voxel centers as (3, N) array
    D, H, W = volume.shape
    z, y, x = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing='ij')
    points = np.vstack([x.ravel(), y.ravel(), z.ravel()])

    # 2. Apply rotations sequentially [S1, unofficial]
    if rotation_angles is not None:
        points = rotate_z(points, rotation_angles['volume'][2])
        points = rotate_y(points, rotation_angles['volume'][1])
        points = rotate_x(points, rotation_angles['volume'][0])
        points = rotate_z(points, rotation_angles['tomo'][2])
        points = rotate_z(points, rotation_angles['axis'][2])
        points = rotate_y(points, rotation_angles['axis'][1])
        points = rotate_x(points, rotation_angles['axis'][0])

    # 3. Project to detector plane
    source_ext = np.tile(source_position[:, np.newaxis], [1, points.shape[1]])
    normal_ext = np.tile(detector_normal[:, np.newaxis], [1, points.shape[1]])
    
    denom = np.sum((points - source_ext) * normal_ext, axis=0)
    
    if np.isinf(source_position[1]):
        # Parallel beam geometry [S1, unofficial]
        if np.abs(detector_normal[1]) > 1e-9:
            # Adjust Y coordinate for non-perpendicular detector
            points[1, :] = -(detector_offset + detector_normal[0] * points[0, :] + detector_normal[2] * points[2, :]) / detector_normal[1]
        projected = points
    else:
        # Cone beam geometry [S1, unofficial]
        u = -(detector_offset + np.dot(source_position, detector_normal)) / denom
        u = np.tile(u, [3, 1])
        projected = source_ext + (points - source_ext) * u
        
    # 4. Map to detector coordinates
    # Translate by detector position
    projected -= detector_position[:, np.newaxis]
    # Reverse detector rotations with negative angles [S1, unofficial]
    projected = rotate_z(projected, -rotation_angles['detector'][2])
    projected = rotate_y(projected, -rotation_angles['detector'][1])
    projected = rotate_x(projected, -rotation_angles['detector'][0])
    
    # 5. Compute final pixel coordinates
    if axis_position is None:
        axis_position = np.array([0.0, 0.0, 0.0])
    x_img = projected[0, :] + axis_position[0] - 0.5
    y_img = projected[2, :] + axis_position[2] - 0.5
    
    return x_img, y_img, projected
```

## Subtopics

### [Robust SIRT](18352-robust-sirt.md)
Robust SIRT is an iterative reconstruction method that applies robust weighting during updates to mitigate the influence of outliers. It sets itself apart from standard SIRT by enabling a `student` flag for robust mode and supporting subset processing for memory efficiency. Choose it when projection data contains significant outliers or when processing large datasets with limited memory.

### [Forward Projection with Siddon's Algorithm](18800-forward-projection-with-siddon-s-algorithm.md)
Forward Projection with Siddon's Algorithm computes the length of intersection between rays and voxels to project volume data into projection bins. It sets itself apart from sibling methods by explicitly calculating geometric ray-voxel intersections using Siddon's algorithm rather than relying on iterative reconstruction or simplified binning approximations. Choose it when precise path-length weighting is required for accurate attenuation modeling.

### Parallel Beam Forward Projection
A simulation technique to generate synthetic X-ray projection data from a 3D volume using a parallel beam geometry, assuming a perfectly monochromatic source and ideal detector response [S5]. It configures the forward projection operator for parallel beam geometry, sets the source as perfectly monochromatic, distributes projection angles uniformly between 0° and 180°, and sets detector width to 300 pixels to fully cover the sample [S5]. Each simulation time step is projected independently as a static volume [S5]. Choose it for fast simulation where beam divergence is negligible and computational speed is prioritized over physical accuracy [S5].

### Tomographic Projection Calculation (Radon Method)
Computes the Radon transform for each z-slice in the voxelized object using built-in functions, passes resulting sinograms through a Ram-Lak filter in the Fourier domain (clipping negative intensities to 0), and remaps coordinates to account for refraction at the air-vial interface and non-telecentricity of the optical source [S6]. Choose it for 2D-slice-based optical tomography or when refraction corrections are critical [S6].

### Precalculated Projection Template
Pre-calculates projected positions $x_{img}$ and $y_{img}$ for all possible $x, y, z$ cell coordinates by projecting coordinates independently, resulting in six arrays (one for each $x_{img}, y_{img}$ position of each $x, y, z$ coordinate) [S7, unofficial]. Positions are represented as integer values, but arrays contain sub-pixel coordinates to keep summation error below one pixel, as summing 3 integer values introduces an error of up to 1.5 pixels [S7, unofficial]. Choose it for real-time visualization on low-end hardware where performance is critical [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Ray-tracing (Siddon's) is $O(N \cdot M)$ where $N$ is voxels and $M$ is rays [G]. Fourier-space projection is $O(N \log N)$ due to interpolation and FFTs [S3, unofficial]. Precalculated templates achieve $O(N)$ with low constant factors [S7, unofficial].
*   **Memory Complexity:** $O(N)$ for volume storage. Fourier-space methods require $O(N)$ for complex-valued volumes [S3, unofficial]. Subset processing reduces peak memory for large datasets [S4, unofficial].
*   **Performance:** GPU implementations (e.g., ASTRA, CUDA-based differentiable projectors) accelerate computation [S2, S4, unofficial]. Parallel beam simulation is faster due to simplified geometry [S5].
*   **Strengths:** Accurate geometric modeling, supports parallel and cone-beam geometries, and enables differentiable operations for Fourier-space methods [S3, unofficial].
*   **Limitations:** Computationally intensive for high-resolution volumes with many rays [G]. Parallel beam assumptions may not match real CT scanners [S5]. Fourier-space methods require volumes to be in Fourier domain [S3, unofficial].

## Background
Modern implementations leverage GPU acceleration via the ASTRA toolbox for efficient 3D parallel and cone-beam projections [S2, S4, unofficial]. Differentiable projection libraries enable gradient-based optimization in deep learning pipelines [S3, unofficial]. It is applied in materials science for multiphase flow simulation [S5] and in optical tomography for refraction-aware projection calculations [S6].

## Sources
[S1] ufo-kit/tofu, https://github.com/ufo-kit/tofu, fetched 2026-10-26 (unofficial)
[S2] jakeoung/ShapeFromProjections, https://github.com/jakeoung/ShapeFromProjections, fetched 2026-10-26 (unofficial)
[S3] torch-projectors: A High-Performance Differentiable Projection Library for PyTorch, https://doi.org/10.64898/2026.03.10.710885, fetched 2026-10-26 (unofficial)
[S4] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S5] Improved dynamic imaging of multiphase flow by constrained tomographic reconstruction., https://doi.org/10.1038/s41598-021-91776-1, fetched 2026-10-26
[S6] Versatile volumetric additive manufacturing with 3D ray tracing, https://opg.optica.org/abstract.cfm?uri=oe-31-4-5531, fetched 2026-10-25
[S7] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
