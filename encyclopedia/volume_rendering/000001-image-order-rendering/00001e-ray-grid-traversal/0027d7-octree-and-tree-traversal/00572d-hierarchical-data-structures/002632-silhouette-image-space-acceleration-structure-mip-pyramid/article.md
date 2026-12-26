# Silhouette Image Space Acceleration Structure (Mip Pyramid)

Also called: Hierarchical Voxelization Acceleration Structure

## Overview
This method accelerates voxelization queries by providing conservative bounds on silhouette coverage using a mip-map pyramid over silhouette images [S1]. It solves the problem of efficiently determining if a voxel intersects with the visual hull defined by multiple camera views without sampling every pixel [S1]. It differs from standard hierarchical z-buffering by storing min/max bounds of 4 texels per level to ensure no small features are missed or holes created in the voxelization [S1].

## How it works
**Inputs:**
- A voxel $v$ defined in Normalized Device Coordinate (NDC) space [S1].
- A set of $n$ silhouette images, one per camera view $i \in \{0, \dots, n-1\}$ [S1].
- Each silhouette image has an associated mip pyramid [S1].

**Outputs:**
- Conservative bounds $[min\_val, max\_val]$ for the silhouette function $\mathcal{S}(p)$ for all $p \in v$ [S1].

**Data Structures:**
- **Silhouette Mip Pyramid:** For each camera view $i$, a pyramid of textures [S1].
- Each level $l$ stores a two-channel texture where each texel contains the minimum and maximum values of the four corresponding texels at the next lower resolution level [S1].
- Format is a two-channel texture storing $(min, max)$ values [S1].

**Algorithm: `sampleSilhouette(v, i)`**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_to_image_space(ndc_corners, viewport):
    """Standard perspective divide and viewport transform [G]."""
    image_corners = []
    for c in ndc_corners:
        x, y, z = c
        w = 1.0 if z == 0 else z  # Handle degenerate NDC
        u = (x / w * 0.5 + 0.5) * viewport.width + viewport.x
        v = (y / w * 0.5 + 0.5) * viewport.height + viewport.y
        image_corners.append((u, v))
    return image_corners

def sampleSilhouette(voxel_v, camera_i, pyramid, viewport):
    # 1. Project 8 NDC corners of voxel v into 2D image space of camera i [G]
    corners_2d = project_to_image_space(voxel_v.corners, viewport)
    # 2. Compute the axis-aligned bounding rectangle
    minX = min(c[0] for c in corners_2d)
    minY = min(c[1] for c in corners_2d)
    maxX = max(c[0] for c in corners_2d)
    maxY = max(c[1] for c in corners_2d)
    # 3. Determine the sampling level in the mip pyramid
    span = max(maxX - minX, maxY - minY)
    L = 0 if span <= 0 else int(math.floor(math.log2(span)))
    # Clamp L to valid pyramid levels [G]
    L = max(0, min(L, len(pyramid[camera_i]) - 1))
    # 4. Sample texels at the corners of the bounding rectangle at level L
    # At level L, the bounding rectangle covers at most a 2x2 block of texels [S1]
    v0 = pyramid[camera_i][L][int(minX)][int(minY)]
    v1 = pyramid[camera_i][L][int(maxX)][int(minY)]
    v2 = pyramid[camera_i][L][int(minX)][int(maxY)]
    v3 = pyramid[camera_i][L][int(maxX)][int(maxY)]
    # 5. Return the minimum and maximum of the sampled texel values
    return min(v0, v1, v2, v3), max(v0, v1, v2, v3)
```

**Global Voxel Bound:**
To determine if voxel $v$ is inside the visual hull $\mathcal{S}$, compute the product of minimums and product of maximums across all $n$ views:
$$
min\_S = \prod_{i=0}^{n-1} min\_val_i, \quad max\_S = \prod_{i=0}^{n-1} max\_val_i
$$
If $min\_S > 0$, the voxel is fully inside [G]. If $max\_S = 0$, the voxel is fully outside [G]. Otherwise, it intersects the boundary [G].

**Pitfalls:**
- Conservative bounds ensure no small features are missed and no holes are created in voxelization [S1].
- The level calculation assumes the bounding rectangle is aligned with texel boundaries; sampling at corners is sufficient due to the min/max propagation [S1].
- A zero-span bounding box (degenerate voxel projection) must be handled to avoid undefined logarithms [G].

## Subtopics

### [Silhouette Image Acquisition and Filtering](3754-silhouette-image-acquisition-and-filtering.md)
Silhouette Image Acquisition and Filtering is a preprocessing pipeline that converts raw camera input into smooth, calibrated binary silhouette images used to define visual hulls in volume rendering. It solves the problem of generating accurate, noise-free boundary representations from raw sensor data by combining geometric correction, color demosaicing, and spatial smoothing in a single GPU-accelerated pass. It differs from hardware silhouette detection methods by explicitly handling raw Bayer pattern data and applying separable Gaussian filtering to control surface smoothness, whereas hardware approaches typically operate on already textured slices and rely on alpha testing. Choose this method when raw sensor data requires explicit demosaicing and controlled surface smoothing before voxelization.

## Operating characteristics
- **Performance:** The structure greatly reduces the amount of computation and data accesses needed by the oracle kernel to make a culling decision for a given voxel [S1].
- **Generation:** The $n$ image pyramids are generated by a compute kernel launched immediately after silhouette image smoothing [S1].
- **Memory Complexity:** Stores $n$ mip pyramids of $(min, max)$ texels, with each level halving the resolution of the previous one [S1].
- **Scaling:** Uses a mip pyramid to adapt sampling resolution to the projected voxel size, selecting level $L$ based on the bounding box span [S1].
- **Strengths:** Conservative bounds prevent holes in voxelization; efficient culling for sparse voxel grids [S1].
- **Limitations:** Requires pre-computation of silhouette images and mip pyramids; accuracy depends on the smoothness of the input silhouettes [S1].
- **When to use:** When accelerating voxel/silhouette coverage queries for image-based modeling [S1].
- **When not to use:** Not given in the sources.

## Background
The method is inspired by the hierarchical z-buffer [Greene et al. 1993] and was developed for real-time high-resolution sparse voxelization with application to image-based modeling [S1]. It was introduced in the paper "Real-time high-resolution sparse voxelization with application to image-based modeling" [S1].

## Sources
[S1] Real-time high-resolution sparse voxelization with application to image-based modeling, https://doi.org/10.1145/2492045.2492053, fetched 2026-11-01
