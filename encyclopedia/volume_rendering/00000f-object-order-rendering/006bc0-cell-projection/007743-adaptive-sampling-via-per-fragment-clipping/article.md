# Adaptive Sampling via Per-Fragment Clipping

Also called: Clipped Cell Projection, Per-fragment clipping for adaptive sampling

## Overview
Adaptive Sampling via Per-Fragment Clipping is a technique to avoid aliasing in volume rendering by clipping tetrahedral cells on the graphics card using up to two parallel planes, rather than geometrically splitting cells or using pre-integration [S1]. It allows for gradient-based opacity and multidimensional transfer functions, solving the aliasing problem where sharp transitions in transfer functions are missed when sampling only at cell vertices [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Classified colors, opacities, and distances to cutting planes for each tetrahedron vertex, along with a transfer function that maps scalars to color and opacity [S1].
*   **Output:** A rendered image with correctly composited clipped cell segments in back-to-front order [S1].

**Data Structures:**
*   **Tetrahedron Data:** To support per-fragment clipping, the data transfer to the GPU increases to 60 floats per tetrahedron [S1]. This replaces vertex scalars with pre-classified colors and opacities, and adds distances to the near and far cutting planes for each vertex [S1].
*   **Clipping Planes:** Defined by the distance from each vertex along the viewing ray to the plane [S1].

**Steps:**
1.  **Data Preparation:** Replace scalar values at tetrahedron vertices with classified colors and opacities, and compute the distance from each vertex to the near and far clipping planes along the viewing ray [S1].
2.  **Rasterization and Interpolation:** The rasterizer interpolates the distances to the near and far clipping planes across the projected polygon [S1].
3.  **Per-Fragment Clipping Decision:** For each fragment, determine the viewing ray segment's position relative to the interpolated near and far plane distances [S1]:
    *   If the entire segment falls between the two planes, do not clip the segment [S1].
    *   If the front part of the ray is behind the far plane or the back part of the ray is in front of the near plane, discard the segment [S1].
    *   If the front part of the segment is in front of the near plane, clamp the front scalar value to that of the near plane and shorten the segment length [S1].
    *   If the back part of the segment is behind the far plane, clip the cell at the far plane [S1].
4.  **Rendering:** Render the clipped cells piece-by-piece in back-to-front order [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clip_fragment(ray_start_dist, ray_end_dist, near_plane_dist, far_plane_dist,
                  scalar_front, scalar_back,
                  color_front, opacity_front, color_back, opacity_back):
    # Interpolate scalar value at distance d along the ray segment
    def scalar_at(d):
        t = (d - ray_start_dist) / (ray_end_dist - ray_start_dist)
        return scalar_front + t * (scalar_back - scalar_front)

    # Apply transfer function to scalar to get pre-classified color and opacity
    def transfer_function(s):
        # Standard transfer function lookup; returns (color, opacity)
        return color_lookup[s], opacity_lookup[s]

    clipped_start = ray_start_dist
    clipped_end = ray_end_dist
    c_f, o_f = color_front, opacity_front
    c_b, o_b = color_back, opacity_back

    # Clip against near plane
    if ray_start_dist < near_plane_dist:
        clipped_start = near_plane_dist
        s_near = scalar_at(near_plane_dist)
        c_f, o_f = transfer_function(s_near)

    # Clip against far plane
    if ray_end_dist > far_plane_dist:
        clipped_end = far_plane_dist
        s_far = scalar_at(far_plane_dist)
        c_b, o_b = transfer_function(s_far)

    # Discard if segment is completely outside clipping volume
    segment_length = clipped_end - clipped_start
    if segment_length <= 0.0:
        return None

    # Compute integrated opacity for the clipped segment using the exponential model
    tau_avg = (o_f + o_b) / 2.0
    alpha = 1.0 - math.exp(-tau_avg * segment_length)

    # Compute average color for the segment
    color = (c_f + c_b) / 2.0

    return color, alpha
```

**Parameters:**
*   **Data Transfer Size:** 60 floats per tetrahedron [S1].
*   **Fragment Program Overhead:** 18 instructions for clipping plus any required for ray integration [S1].
*   **Extra Cells Rendered:** On average about 2.5 percent for a randomly selected control point in a 1D transfer function across three example meshes [S1].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Aliasing occurs if transfer functions are sampled only at cell vertices because sharp transitions within cells are missed, resulting in blocky, blurry images [S1].
*   **Pre-integration Limitations:** Pre-integration limits classification to 1D transfer functions, prevents gradient-based opacity scaling, and cannot support multidimensional transfer functions or global illumination [S1].

## Operating characteristics
*   **Time Complexity:** The method introduces extra load due to extra data transfer, extra fragment program instructions (18 for clipping), and rendering clipped cells multiple times [S1]. The number of extra cells rendered depends on both the mesh and the classification used, averaging about 2.5 percent for a randomly selected control point in a 1D transfer function [S1].
*   **Memory Complexity:** Data transfer increases to 60 floats per tetrahedron [S1].
*   **Strengths:** Allows for gradient-based opacity and multidimensional transfer functions, avoiding the limitations of pre-integration [S1]. It avoids the high overhead of geometric cell splitting when transfer functions change [S1].
*   **Limitations:** Increased data transfer and fragment program overhead [S1].
*   **When to Use:** When using multidimensional or gradient-based transfer functions that cannot be handled by pre-integration, and when geometric cell splitting is too expensive [S1].
*   **When Not to Use:** When simple 1D transfer functions are sufficient and pre-integration is acceptable [S1].

## Background
The method was introduced as an alternative to pre-integration and geometric cell splitting (Williams, Max, and Stein) to solve aliasing in volume rendering [S1]. It was developed by the authors of the source paper [S1].

## Sources
[S1] A Fast High Accuracy Volume Renderer for Unstructured ..., https://www.kennethmoreland.com/partial-pre-integration/volvis04.pdf, fetched 2026-10-28
