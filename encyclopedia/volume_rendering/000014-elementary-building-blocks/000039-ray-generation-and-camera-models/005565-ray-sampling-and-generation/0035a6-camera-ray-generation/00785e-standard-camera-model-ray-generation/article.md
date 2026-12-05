# Standard Camera Model Ray Generation


## Overview
This family provides the geometric foundation for converting 2D screen coordinates into 3D viewing rays for volume rendering [G]. It distinguishes itself by supporting both perspective projection (via intrinsic/extrinsic matrices or pinhole parameters) and orthographic projection, allowing the renderer to handle calibrated camera models or simple look-at configurations [G].

## Shared principles
All methods in this family generate two primary data structures: `origins` (ray start points) and `directions` (ray vectors) [G]. The core mechanism involves mapping pixel indices $(u, v)$ or $(i, j)$ to 3D space [G].

1. **Coordinate Mapping**: Pixel indices are mapped to a normalized coordinate system (e.g., $[-1, 1]$ or $[0, 1]$) or directly to world units using focal lengths or extents [G].
2. **Basis Transformation**: Directions are computed in a local camera coordinate system (typically looking down the negative Z-axis) and then rotated into world space using a rotation matrix or basis vectors [G].
3. **Origin Assignment**:
   * For perspective cameras, all rays originate from a single camera center (eye position) [G].
   * For orthographic cameras, origins are distributed across a 2D plane perpendicular to the viewing direction [G].
4. **Direction Normalization**: Directions are often normalized to unit length for ray marching, though some implementations leave them unnormalized if the renderer handles affine scaling [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_camera_rays(width, height, K, c2w, orthographic=False, eye=None, target=None, up=None, extent=1.0):
    """
    Generates ray origins and directions for standard camera models.
    Supports both perspective (matrix-based) and orthographic (look-at) configurations.
    """
    # 1. Generate pixel grids
    j, i = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')
    
    if orthographic:
        # Orthographic: compute basis and plane offsets
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        cam_up = np.cross(right, forward)
        
        aspect = width / height
        half_w = extent * aspect
        half_h = extent
        
        u = (2.0 * (j + 0.5) / width - 1.0) * half_w
        v = (1.0 - 2.0 * (i + 0.5) / height) * half_h
        
        origins = eye + u[..., np.newaxis] * right + v[..., np.newaxis] * cam_up
        directions = np.broadcast_to(forward, (height, width, 3))
    else:
        # Perspective: compute camera-space directions
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        d_cam_x = (i - cx) / fx
        d_cam_y = -(j - cy) / fy
        d_cam_z = -1.0
        
        directions_cam = np.stack([d_cam_x, d_cam_y, d_cam_z], axis=-1)
        R_c2w = c2w[:3, :3]
        directions_world = np.matmul(directions_cam, R_c2w.T)
        origins = np.broadcast_to(c2w[:3, 3], (height, width, 3))
        
    return origins, directions_world
```

## Subtopics

### [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md)
Constructs initial rays for volume rendering by defining a projection plane parallel to the scanline and casting rays in the viewing direction within that plane. It serves as the geometric foundation for orthographic ray casting, where ray origins are distributed across a 2D grid and all rays share a single normalized direction. This method models a camera at infinity where all rays are parallel to one viewing vector, commonly used in applications like biomedicine that do not benefit from perspective distortion. Choose this when perspective distortion is undesirable or when the scene scale is large and uniform.

### [Camera Matrix Ray Generation](2172-camera-matrix-ray-generation.md)
Computes the 3D world-space origin and direction vectors for viewing rays corresponding to each pixel in a raster image, given a camera's intrinsic calibration matrix $K$ and extrinsic camera-to-world transformation matrix $c2w$. It solves the problem of mapping 2D screen coordinates to 3D rays for volume rendering or ray tracing when the camera is defined by standard computer vision parameters rather than geometric primitives like field of view. Unlike [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md), which derives rays directly from geometric primitives such as field of view (FOV), aspect ratio, and camera basis vectors, or uses a simplified look-at formulation, this method relies on explicit intrinsic and extrinsic matrices to handle precise calibration. Choose this when working with calibrated camera data from computer vision pipelines.

#### PinholeRayTracer Configuration
**Definition**:
- Camera orientation convention: Z-axis along optical axis (orthogonal to image plane), X-axis pointing towards bottom/ground, Y-axis according to right-hand rule [S1, unofficial].

**Parameters**:
- RES: Box resolution, i.e., the size of the voxel/box. Default: 0.02f [S1, unofficial].
- RANGE_MAX: Maximum range of the sensor. Default: 100000.0f [S1, unofficial].
- HFOV: Half horizontal field of view. Default: M_PI * 160.0f / 180.0f [S1, unofficial].
- VFOV: Half vertical field of view. Default: M_PI * 160.0f / 180.0f [S1, unofficial].
- HSIZE: Horizontal image size. Default: 6 [S1, unofficial].
- VSIZE: Vertical image size. Default: 4 [S1, unofficial].

## Background
The standard camera model is rooted in computer vision and graphics, specifically the pinhole camera model and its matrix representations [G]. The use of intrinsic ($K$) and extrinsic ($c2w$) matrices for ray generation is standard in photogrammetry and structure-from-motion pipelines [G]. The orthographic variant is a simplification often used in scientific visualization where depth perception via perspective is less critical than metric accuracy [G]. The specific configuration parameters for PinholeRayTracer originate from the `basic_next_best_view` project [S1, unofficial].

## Sources
[S1] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
