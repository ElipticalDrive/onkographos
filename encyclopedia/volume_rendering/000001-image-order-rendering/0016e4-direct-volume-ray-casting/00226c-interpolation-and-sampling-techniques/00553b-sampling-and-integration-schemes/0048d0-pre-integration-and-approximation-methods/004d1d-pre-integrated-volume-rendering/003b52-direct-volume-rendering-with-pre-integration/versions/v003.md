# Direct Volume Rendering with Pre-integration

Also called: GPU-accelerated raycasting for tetrahedral meshes, PIVR, Pre-integrated Volume Rendering for Tetrahedral Meshes, Pre-integrated tetrahedral rendering

## Overview
Direct Volume Rendering with Pre-integration renders unstructured volumetric data (specifically tetrahedral meshes) using GPU-accelerated raycasting [S2, unofficial]. It solves the performance bottleneck of evaluating the volume rendering integral per pixel by pre-computing the integral for all possible combinations of entry/exit scalar values and segment thickness, storing the results in a lookup table [S2, unofficial]. Unlike standard raycasting which samples the transfer function at every step, this method fetches the accumulated color and opacity for an entire tetrahedron traversal in a single texture lookup [S2, unofficial]. It is distinguished from its parent [Pre-integrated Volume Rendering](5327-pre-integrated-volume-rendering.md) by its specific adaptation to tetrahedral meshes and the use of barycentric interpolation for gradient estimation on unstructured grids [S2, unofficial].

## How it works
**Inputs:**
*   A tetrahedral mesh where each vertex has associated scalar data and gradient vectors [S2, unofficial].
*   A transfer function mapping scalar values to color and opacity [S2, unofficial].
*   Camera position and view direction [S2, unofficial].

**Outputs:**
*   A 2D image with accumulated color and opacity [S2, unofficial].

**Data Structures:**
1.  **Pre-integration Lookup Table (LUT):** A 3D texture storing pre-computed color $\tilde{C}$ and opacity $\alpha$ for every combination of entry scalar $s^{(f)}$, exit scalar $s^{(b)}$, and thickness $l$ [S2, unofficial]. The table is indexed by $(s^{(f)}, s^{(b)}, l)$ [S2, unofficial].
2.  **Mesh Textures:** Textures storing the tetrahedral mesh topology and vertex attributes (scalar values, gradients) to allow the shader to calculate the current tetrahedron and entry/exit points [S2, unofficial].

**Parameters:**
*   **Table Resolution:** The size of the LUT dimensions. Logarithmic sampling is used for the thickness dimension $l$ to handle varying segment lengths effectively [S2, unofficial].
*   **volume_mode:** A setting (e.g., in PyMOL) that enables this rendering mode when set to 1 [S3].

**Algorithm Steps:**

1.  **Pre-computation (Table Generation):**
    *   Iterate over all possible discrete values for entry scalar $s^{(f)}$, exit scalar $s^{(b)}$, and thickness $l$ [S2, unofficial].
    *   For each triplet $(s^{(f)}, s^{(b)}, l)$, compute the accumulated color $\tilde{C}$ and opacity $\alpha$ by integrating the transfer function along a segment of length $l$ with linearly interpolated scalar values from $s^{(f)}$ to $s^{(b)}$ [S2, unofficial].
    *   Store $\tilde{C}$ and $\alpha$ in the LUT at index $(s^{(f)}, s^{(b)}, l)$ [S2, unofficial].
    *   *Note:* If illustrative effects are applied, the LUT entries are modified using masking equations (see Subtopics) before or during this step [S2, unofficial].

2.  **Rendering (Ray Casting):**
    *   For each pixel, cast a ray through the scene [S2, unofficial].
    *   Intersect the ray with the tetrahedral mesh to find entry and exit points for each tetrahedron traversed [S2, unofficial].
    *   For each tetrahedron segment:
        a.  Identify the four vertices of the current tetrahedron [S2, unofficial].
        b.  Calculate the barycentric coordinates of the ray entry point $P^{(f)}$ and exit point $P^{(b)}$ relative to the tetrahedron vertices [S2, unofficial].
        c.  Interpolate the scalar values $s^{(f)}$ and $s^{(b)}$ at $P^{(f)}$ and $P^{(b)}$ using the barycentric coordinates and the vertex scalar values [S2, unofficial].
        d.  Calculate the thickness $l$ as the Euclidean distance between $P^{(f)}$ and $P^{(b)}$ [S2, unofficial].
        e.  Use $(s^{(f)}, s^{(b)}, l)$ as indices to fetch the pre-computed color $\tilde{C}$ and opacity $\alpha$ from the LUT [S2, unofficial].
        f.  Composite the fetched $\tilde{C}$ and $\alpha$ into the ray accumulator using standard volume rendering blending equations [S2, unofficial].
    *   If gradient-based effects (e.g., masked silhouettes) are used, calculate the mask $m$ in the fragment shader using interpolated gradients and view vector, then scale the fetched $\tilde{C}$ and $\alpha$ using Equations 1 and 2 [S2, unofficial].

**Formulas:**

*   **Barycentric Interpolation:** Scalar value $s$ at a point inside a tetrahedron is computed as $s = \sum_{i=1}^{4} \lambda_i s_i$, where $\lambda_i$ are barycentric coordinates and $s_i$ are vertex scalar values [S2, unofficial].
*   **Masked Opacity:** When applying illustrative masks, the modified opacity $\alpha^{(m)}$ is calculated as:
    $$ \alpha^{(m)}(s^{(f)}, s^{(b)}, l) = 1 - e^{(m \log(1 - \alpha(s^{(f)}, s^{(b)}, l)))} \quad (1) $$
    where $\alpha$ is the original opacity from the LUT and $m$ is the mask value [S2, unofficial].
*   **Masked Color:** The modified color $\tilde{C}^{(m)}$ is calculated as:
    $$ \tilde{C}^{(m)}(s^{(f)}, s^{(b)}, l) = \frac{\alpha^{(m)}(s^{(f)}, s^{(b)}, l)}{\alpha(s^{(f)}, s^{(b)}, l)} \tilde{C}(s^{(f)}, s^{(b)}, l) \quad (2) $$
    where $\tilde{C}$ is the original color from the LUT [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Constant Gradient Artifacts:** Assuming a constant gradient within each tetrahedron causes visual artifacts. This is a known limitation of the method [S2, unofficial].
*   **Headless Mode:** The implementation does not work in headless (batch) rendering modes [S3].
*   **Resolution Dependency:** Gradient estimation via barycentric interpolation is sufficient only for datasets with good resolution where regions of interest are highly sampled [S2, unofficial].

## Subtopics

### [Interpolated Pre-Integrated Lighting](23816-interpolated-pre-integrated-lighting.md)
Interpolated Pre-Integrated Lighting eliminates lighting discontinuities by linearly interpolating illumination along the view direction between front and back sample planes. It achieves high-quality lighting effects by approximating lighting along the volume rendering integral through interpolation, avoiding the need for a fully-lit pre-integrated lookup table which is not practical. Unlike special-case isosurface handling, this method allows an unlimited number of possibly transparent isosurfaces with no ordering problems or lighting discontinuities. See [Interpolated Pre-Integrated Lighting](23816-interpolated-pre-integrated-lighting.md).

### [Incremental Subrange Integration](23821-incremental-subrange-integration.md)
Incremental Subrange Integration is an algorithm for computing the exact $n \times n$ pre-integration lookup table in $O(n^2)$ time, avoiding the $O(n^3)$ cost of brute-force integration. It solves the problem that standard incremental composition fails because the non-linear opacity correction depends on the number of composited intervals $|j-i|$, which varies across the lookup table. Unlike brute-force methods, it reuses previously computed subrange integrals by organizing them along diagonals where $|j-i|$ is constant. See [Incremental Subrange Integration](23821-incremental-subrange-integration.md).

### View-dependent Gradient Enhancement
An illustrative effect that highlights essential high-gradient dataset features by masking pre-integrated table entries using an approximated view-dependent gradient magnitude [S2, unofficial]. The mask $m$ is calculated as:
$$ m = \tilde{\omega} \cdot \left( \left| \frac{s(f) - s(b)}{l} \right| \right)^p $$
where $\tilde{\omega}$ is an artificial user-defined opacity scaling factor and $p$ is a scalar controlling gradient magnitude's effect on opacity [S2, unofficial]. The pre-integrated table entries are scaled using Equations 1 and 2 with this mask [S2, unofficial].

### Gradient-based Contour Effects (Silhouettes)
An effect that highlights areas where the view vector and gradient vector are near orthogonal, showing contour lines of a surface, by using a pre-integrated table indexed by phi values [S2, unofficial]. The phi value is calculated as $\phi = \langle \vec{n}, \vec{v} \rangle$, where $\vec{n}$ is the normalized gradient vector and $\vec{v}$ is the view vector [S2, unofficial]. The pre-integrated table is constructed indexed by $(\phi(f), \phi(b), l)$ instead of $(s(f), s(b), l)$, and a one-dimensional opacity transfer function $\alpha(\phi)$ is used to highlight areas where $\phi$ is close to 0 [S2, unofficial].

### Curvature-based Contour Effects
An illustrative effect obtained by estimating the curvature for the segment between entry and exit points to generate contour effects [S2, unofficial]. The mask $m$ is calculated as:
$$ m = \omega \cdot \left( \frac{\|\vec{n}^{(f)} - \vec{n}^{(b)}\|}{l} \right)^p $$
where $\vec{n}^{(f)}$ and $\vec{n}^{(b)}$ are normal vectors at entry and exit, $l$ is thickness, $\omega$ is opacity scaling factor, and $p$ is a scalar [S2, unofficial]. The mask is applied during rendering in the shader [S2, unofficial].

### Gradient-based Masked Contour Effects
An effect that restricts contour detection to interfaces between different materials by masking pre-integrated table entries during rendering using a windowing function and phi value [S2, unofficial]. The mask $m$ is calculated as:
$$ m = g(\|\nabla f\|) \cdot (1 - |\phi|)^p $$
where $\nabla f$ is the gradient, $g(\cdot)$ is a windowing function (usually linear clamped to [0,1]), and $\phi = \langle \vec{n}, \vec{v} \rangle$ [S2, unofficial]. The masking takes place during rendering using Equations 1 and 2 [S2, unofficial].

### Masked Pre-integrated Volume Rendering
This variant masks the entries of the pre-integrated table using a mask calculated from a value $o_o$ (e.g., scalar value, gradient magnitude) [S2, unofficial]. The mask $m$ is calculated as:
$$ m = ((1 + \sin(o_o \pi k)) \cdot 0.5)^p $$
where $o_o$ is the value to mask and $p$ is a scalar [S2, unofficial]. The scaling is done during table computation, and no modification is introduced into the rendering process [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The pre-computation of the LUT is independent of the scene complexity but depends on the table resolution. Rendering performance is primarily limited by the volume rendering stage itself [S1].
*   **Memory Complexity:** Requires storing the tetrahedral mesh data in textures and the 3D pre-integration lookup table [S2, unofficial].
*   **Measured Performance:** On a standard PC with an NVidia GeForce 7800 GTX (512MB) at 640x480 resolution, the renderer supports pre-integration in vertex and fragment shaders with a peak performance of about 800,000 tetrahedra per second [S1]. Performance change due to illustrative effects is negligible even for datasets with millions of tetrahedra [S2, unofficial].
*   **Strengths:** Fast evaluation of the volume rendering integral via lookup; supports illustrative effects on unstructured grids; GPU-accelerated [S2, unofficial].
*   **Limitations:** Artifacts due to constant gradient assumption within tetrahedra; does not work in headless mode; requires good resolution for accurate gradient estimation [S2, unofficial][S3].
*   **When to use:** When rendering unstructured tetrahedral meshes with a need for fast, GPU-accelerated volume rendering with illustrative effects.
*   **When not to use:** When headless rendering is required, or when high accuracy of gradient-based effects is needed on low-resolution meshes [S2, unofficial][S3].

## Background
The method was introduced to apply illustrative techniques to unstructured volumetric data (tetrahedral meshes) using pre-integrated GPU-accelerated raycasting, extending previous work limited to regular grids [S2, unofficial]. It was implemented in PyMOL version 1.7.2 as an Incentive-PyMOL-only feature, using pre-integration to compute color and opacity along the ray exclusively with OpenGL shaders [S3]. The approach builds on earlier work in pre-integrated volume rendering for regular grids [S2, unofficial].

## Sources
[S1] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
[S2] Pre-integrated Flow Illustration for Tetrahedral Meshes, https://doi.org/10.2312/vg/vg06/063-066, fetched 2026-10-26 (unofficial)
[S3] Volume - PyMOL Wiki, https://pymolwiki.org/Volume, fetched 2026-10-29
