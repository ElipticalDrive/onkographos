# Wavelet-based Multiresolution Rendering

Also called: Wavelet-based Multiresolution Isosurface Rendering

## Overview
An interactive rendering method for isosurfaces in voxel grids that uses a spline wavelet hierarchy to enable adaptive, view-dependent level-of-detail selection [S1]. It differs from standard volume rendering by explicitly reconstructing piecewise algebraic surfaces via GPU-accelerated wavelet decomposition and root finding, rather than ray-marching scalar fields [S1]. It builds on [Wavelet-based Volume Rendering](1052-wavelet-based-volume-rendering.md) but focuses on isosurface extraction with continuous B-spline basis functions to avoid surface cracks [S1].

## How it works
**Inputs:**
- Voxel grid dataset $f(x,y,z)$ [S1].
- Isovalue $c$ such that $f(x,y,z) = c$ defines the surface [S1].
- Camera position and viewport parameters [S1].
- User-defined error threshold $\varepsilon$ [S1].
- Interpolation degree $d$ (e.g., $d=1$ for tri-linear, $d=3$ for tri-cubic) [S1].
- Chunk size $k$ (typically $k=8$) [S1].

**Outputs:**
- Rendered isosurface image [S1].

**Data Structures:**
- **Octree:** Nested vector spaces where nodes represent spatial regions. Leaf nodes store min/max values estimated via the convex combination property of B-spline basis functions, propagated from children to root [S1].
- **Wavelet Coefficients:** Decomposed into approximation and detail coefficients using polynomial spline wavelets [S1].
- **Chunks:** Groups of $k \times k \times k$ octree nodes processed together for GPU efficiency [S1].

**Steps:**
1. **Preprocessing (Wavelet Transform):**
   - Perform a 3D wavelet transform on the volume dataset using polynomial spline wavelets [S1].
   - Use the least possible number of vanishing moments to minimize filter support [S1].
   - Due to the separability of B-spline wavelets, sequentially perform the transformation in the x-, y-, and z-directions [S1].
   - Traverse the octree hierarchy and gather all contributions of wavelets intersecting each node (gathering instead of scattering to avoid atomic operations) [S1].
2. **Rendering Loop (Per Frame):**
   - **Traversal:** Traverse the octree hierarchy starting from the root [S1].
   - **Activation Check:** For each chunk of $k \times k \times k$ nodes, evaluate an error metric to determine if reconstruction is needed [S1].
     - A chunk is activated if:
       1. It can possibly contain the current isovalue (min/max comparison with the render tree entry) [S1].
       2. $s c > \varepsilon$, where $s$ is the node diameter, $c$ is the distance from the camera, and $\varepsilon$ is the user-defined threshold [S1].
   - **Continuity Handling:** If a chunk is activated, check if its wavelet support extends into neighboring chunks. If so, those neighbors must also be reconstructed to maintain surface continuity [S1].
   - **Reconstruction:**
     - Skip deactivated chunks [S1].
     - For active chunks, ensure all needed data resides in register space before convolution [S1].
     - Reuse data fetched for the reconstruction of the previous chunk [S1].
     - Apply CUDA kernels for convolution along each dimension. Each kernel block consists of $k \times k$ threads, where each thread computes a 1D convolution with wavelet filter kernels (low pass and high pass) [S1]. One block is responsible for a beam of $k \times k$ voxels along the current convolution direction [S1].
   - **Surface Extraction:**
     - The reconstructed function is a linear combination of basis functions:
       $$f(x, y, z) = \sum_{0 \leq i, j, k \leq d} f_{ijk} x^i y^j z^k = 0 \quad (1)$$
       where $f_{ijk}$ are the wavelet coefficients and $d$ is the surface degree along each dimension [S1].
     - Perform root finding on the piecewise algebraic surface defined by Equation (1) to extract the isosurface [S1].
     - Different root finding techniques may be compared for precision and efficiency [S1].

**Parameters:**
- **Interpolation Degree $d$:** Determines the polynomial order. Overall degree is $3d$. Common choices: $d=1$ (tri-linear), $d=3$ (tri-cubic) [S1].
- **Chunk Size $k$:** Typically $k=8$ [S1].
- **Error Threshold $\varepsilon$:** User-defined parameter controlling view-dependent LOD [S1].
- **Wavelet Type:** Polynomial spline wavelets with minimal vanishing moments [S1].

**Edge Cases and Pitfalls:**
- **Continuity:** Omitting reconstruction of neighbors whose support extends into an active chunk causes cracks [S1].
- **Zero Detail Coefficients:** If all detail coefficients for a chunk are zero, the output corresponds to the next lower resolution level [S1].
- **Precision:** Root finding precision varies by technique; trade-offs between speed and accuracy exist [S1].

## Subtopics

### [Wavelet Transform](2285-wavelet-transform.md)
The underlying multiresolution analysis algorithm that decomposes the signal into a hierarchy of approximation and detail coefficients, providing a sparse representation with spatial locality.

## Operating characteristics
- **Time Complexity:** Depends on the number of active chunks and the support size of the wavelets. Gathering contributions grows cubicly with support size (e.g., 175 coefficients for tri-cubic), but separability reduces this to 3 times the 1D case [S1].
- **Memory Complexity:** Requires storage for the octree, wavelet coefficients, and temporary registers for chunk reconstruction [S1].
- **Performance:** Tested with datasets up to $512^3$ voxels and viewport sizes up to $1024 \times 768$ pixels, achieving interactive frame rates [S1].
- **Strengths:** Adaptive LOD reduces rendering cost for distant objects; B-spline continuity avoids surface cracks; GPU implementation (CUDA) leverages high computational performance [S1].
- **Limitations:** Complex implementation due to CUDA kernel design and root finding; scattering memory access patterns are avoided by gathering, which may increase computation for large supports [S1].

## Background
Originated by Markus Steinberger and Markus Grabner at Graz University of Technology, Austria [S1]. The method addresses the challenge of rendering large volumetric datasets (e.g., from CT scans) where full-resolution isosurface rendering is infeasible [S1]. It builds on wavelet theory [Chu92] and spline wavelets [CDF92], adapting them for interactive GPU-based isosurface extraction [S1].

## Sources
[S1] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
