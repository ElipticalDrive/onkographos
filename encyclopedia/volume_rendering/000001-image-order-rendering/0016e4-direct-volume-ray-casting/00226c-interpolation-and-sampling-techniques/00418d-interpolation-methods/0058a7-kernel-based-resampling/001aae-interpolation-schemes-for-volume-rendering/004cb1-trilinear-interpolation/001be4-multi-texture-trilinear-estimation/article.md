# Multi-Texture Trilinear Estimation

Also called: Axis-aligned/View-aligned slicing, Basic Slice-based Rendering with Trilinear Interpolation, Multi-Texture Trilinear Interpolation, PRI reconstruction, Rezk-Salama Multi-Texture Trilinear

## Overview
Multi-Texture Trilinear Estimation is a slice-based volume rendering technique that reconstructs scalar values from a Piecewise Regular Interval (PRI) representation using trilinear interpolation, implemented via a stack of parallel quads textured with scalar information [S1, unofficial][S3, unofficial]. It solves the problem of visualizing space data defined on a 3D rectilinear grid by substituting direct 3D texture sampling with a two-stage interpolation process (two bilinear and one linear interpolation) to improve image quality over basic 2D texture rendering while maintaining speed [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A Piecewise Regular Interval (PRI) representation of the volume data, consisting of an index texture and a knots texture [S1, unofficial][S3, unofficial]. The PRI is constructed along a specific sampling direction [S3, unofficial].
*   **Output:** A 2D image with color and opacity values computed via front-to-back or back-to-front alpha compositing [S1, unofficial][S3, unofficial].

**Data Structures:**
*   **Index Texture:** A 2D texture where each texel corresponds to a pixel on the PRI's sampling plane [S1, unofficial][S3, unofficial]. It stores indices that map to the knots texture, enabling dependent texturing to access the associated linear spline [S1, unofficial][S3, unofficial].
*   **Knots Texture:** Stores the linear splines [S1, unofficial][S3, unofficial]. In the described implementation, it is stored as two separate float textures for high precision: one for scalar values and one for knot distances [S1, unofficial]. The knots of each spline are sorted in depth [S3, unofficial].

**Steps:**
The algorithm reconstructs a trilinearly interpolated scalar value at a pixel fragment located at $(x, y, z)$ in the PRI coordinate space through three main steps [S1, unofficial][S3, unofficial]:

1.  **Projection and Neighbor Identification:** Parallel project the position of the pixel fragment to the PRI's sampling plane by dropping the $z$ coordinate [S3, unofficial]. Identify the four pixels on the sampling plane that surround the projection point $(x, y)$, i.e., the four nearest neighbors [S1, unofficial][S3, unofficial].
2.  **Spline Search:** Search each of the four linear splines associated with the neighborhood of pixels identified in Step 1 to find the specific spline segment that overlaps the pixel fragment's $z$ location [S1, unofficial][S3, unofficial].
3.  **Interpolation:** Perform trilinear interpolation by executing four linear interpolations in the $z$ direction using the four spline segments found in Step 2, followed by bilinear interpolation in the $x$ and $y$ directions [S1, unofficial][S3, unofficial].

**Implementation Details (Slicing Strategies):**
The method supports two slicing paradigms [S1, unofficial][S3, unofficial]:

*   **Axis-Aligned Slicing:** The stack of slices is positioned perpendicular to the PRI's sampling direction [S3, unofficial]. To map the index texture to each rendering slice, texture coordinates at the four corners are set to $(0, 0)$, $(0, h)$, $(w, h)$, and $(w, 0)$, where $w$ and $h$ are the pixel dimensions of the index texture [S3, unofficial]. This avoids inverse mapping from eye space to object space [S1, unofficial][S3, unofficial].
*   **View-Aligned Slicing:** In a view-aligned scheme, the stack of slices is positioned to be always parallel to the image plane [S3, unofficial]. The inverse mapping from eye space to object space is performed using OpenGL's TexGen operation, similar to shadow mapping [S3, unofficial].

**Shader Execution:**
The shader program retrieves the four nearest texels in the index texture and accesses each associated linear spline in the knots texture via dependent texturing [S1, unofficial][S3, unofficial]. Since the knots are sorted in depth, the search for the spline segment including the pixel fragment's $z$ location is performed with a binary search [S3, unofficial]. Finally, the shader computes the trilinear interpolation [S1, unofficial][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_scalar(u, v, z, index_tex, knots_scalar, knots_dist):
    """
    Computes a trilinearly interpolated scalar value for a pixel fragment at (u, v, z).
    index_tex: 2D list of spline indices.
    knots_scalar: list of 1D lists, each containing scalar values for a spline.
    knots_dist: list of 1D lists, each containing sorted distance values for a spline.
    """
    # Step 1: Project to sampling plane (drop z) and find four nearest neighbors
    fx, fy = int(u), int(v)
    neighbors = [(fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1)]
    
    z_vals = []
    for nu, nv in neighbors:
        # Clamp to texture bounds
        nu = max(0, min(nu, len(index_tex[0]) - 1))
        nv = max(0, min(nv, len(index_tex) - 1))
        
        # Dependent texturing: retrieve spline index
        spline_idx = index_tex[nv][nu]
        dists = knots_dist[spline_idx]
        scals = knots_scalar[spline_idx]
        
        # Step 2: Binary search for segment overlapping z (knots sorted in depth)
        low, high = 0, len(dists) - 2
        seg_idx = high
        while low <= high:
            mid = (low + high) // 2
            if dists[mid] <= z < dists[mid + 1]:
                seg_idx = mid
                break
            elif z < dists[mid]:
                high = mid - 1
            else:
                low = mid + 1
        
        # Linear interpolation in z
        d0, d1 = dists[seg_idx], dists[seg_idx + 1]
        s0, s1 = scals[seg_idx], scals[seg_idx + 1]
        t = (z - d0) / (d1 - d0)
        z_vals.append(s0 + t * (s1 - s0))
        
    # Step 3: Bilinear interpolation in x and y
    fx_frac = u - fx
    fy_frac = v - fy
    v00, v10, v01, v11 = z_vals[0], z_vals[1], z_vals[2], z_vals[3]
    top = v00 + fx_frac * (v10 - v00)
    bottom = v01 + fx_frac * (v11 - v01)
    return top + fy_frac * (bottom - top)
```

**Parameters and Edge Cases:**
*   **Binary Search:** The search for the spline segment is a binary search over sorted knots [S3, unofficial].
*   **Precision:** Knots texture is stored as two separate float textures (scalar and distance) to ensure high precision [S1, unofficial].
*   **View Direction:** If the view direction changes more than 45 degrees, switching artifacts may occur if multiple PRIs are not used [S2, unofficial].
*   **Performance Bottleneck:** The binary search and dependent texturing create a computational bottleneck on current GPUs [S1, unofficial][S3, unofficial].

## Subtopics

### On-the-Fly Reconstruction for 2D Texture Rendering
An optimization that eliminates the need for multiple data copies by reconstructing volumetric data on-the-fly, storing only one stack of original data [S2, unofficial]. It is beneficial when GPU texture memory is insufficient for three copies but sufficient for one [S2, unofficial]. However, it introduces a severe performance drop-off [S2, unofficial]. If the data exceeds texture memory, paging or out-of-core rendering is needed [S2, unofficial]. Examined by Engel et al. [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm requires four spline searches per pixel fragment, contributing to a considerable computational bottleneck on current GPU technology due to costly searches and interpolation [S3, unofficial].
*   **Memory Complexity:** The basic algorithm requires three copies of the volumetric data set in main memory to eliminate switching artifacts when the view direction changes more than 45 degrees [S2, unofficial]. This limits the algorithm to very small data sets [S2, unofficial].
*   **Strengths:** Improved image quality compared to plain 2D texture-based rendering without losing too much rendering speed [S2, unofficial]. View-aligned slicing requires only a single PRI at a minimum [S3, unofficial].
*   **Limitations:** High storage requirements [S2, unofficial]. Computational bottleneck due to binary search and dependent texturing [S1, unofficial][S3, unofficial].
*   **When to use:** When image quality is prioritized over raw speed and data sets are small enough to fit in memory with three copies [S2, unofficial].
*   **When not to use:** When GPU texture memory is limited and on-the-fly reconstruction causes unacceptable performance drops, or when data sets are too large for out-of-core techniques [S2, unofficial].

## Background
The method was introduced by Rezk-Salama et al. [S2, unofficial]. It was developed as an improvement over basic 2D texture-based rendering, aiming to substitute trilinear interpolation with two bilinear interpolations and one linear interpolation to achieve better image quality [S2, unofficial]. The approach is part of the broader field of image-based volume rendering using PRI representations [S1, unofficial][S3, unofficial].

## Sources
[S1] An Image-Based Modelling Approach To GPU-based Unstructured Grid Volume Rendering, https://doi.org/10.2312/vg/vg06/031-038, fetched 2026-10-24 (unofficial)
[S2] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S3] PDF An Image-Based Modelling Approach To GPU-based Unstructured Grid Volume ..., https://www3.cs.stonybrook.edu/~mueller/papers/vg06_ibr.pdf, fetched 2026-10-27 (unofficial)
