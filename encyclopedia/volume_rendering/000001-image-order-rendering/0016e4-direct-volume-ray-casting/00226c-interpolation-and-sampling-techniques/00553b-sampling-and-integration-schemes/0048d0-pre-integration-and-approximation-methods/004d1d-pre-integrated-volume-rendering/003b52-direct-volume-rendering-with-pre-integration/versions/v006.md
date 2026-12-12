# Direct Volume Rendering with Pre-integration

Also called: GPU-accelerated raycasting for tetrahedral meshes, PIVR, Pre-integrated Volume Rendering for Tetrahedral Meshes, Pre-integrated tetrahedral rendering

## Overview
Direct Volume Rendering with Pre-integration renders adapted tetrahedral meshes using direct volume rendering, accelerated by pre-integration computed in shaders [S1]. It solves the performance bottleneck of evaluating the volume rendering integral per ray segment by precomputing all possible results from the integral and storing them in a lookup table [S2, unofficial]. Unlike standard ray casting which evaluates the integral on-the-fly, this method extracts entry/exit scalar values and thickness to index a pre-computed table, enabling real-time rendering of unstructured volumetric data [S2, unofficial]. It sets itself apart from its parent [Pre-integrated Volume Rendering](5327-pre-integrated-volume-rendering.md) by specifically extending the technique to unstructured tetrahedral meshes rather than regular grids, and from [Adaptive Pre-integration](8075-adaptive-pre-integration.md) by using a fixed pre-integration table indexed by scalar values and thickness rather than adaptive subdivision.

## How it works
**Inputs:**
- An adapted tetrahedral mesh representing the volumetric data [S1].
- Scalar values associated with mesh vertices [S2, unofficial].
- A 1D transfer function defining opacity $\alpha(s)$ and color $\tilde{C}(s)$ for scalar values $s$ [S2, unofficial].
- Rendering parameters: maximal attribute error and maximal number of tetrahedra for mesh adaptation [S1].

**Outputs:**
- A 2D image with color and opacity values for each pixel [S1].

**Data Structures:**
1. **Tetrahedral Mesh Storage:** Stored in a set of textures used by the shader to calculate the current tetrahedron and its entry/exit points for each ray integral iteration [S2, unofficial].
2. **Pre-integration Lookup Table:** A 3D texture storing precomputed color $\tilde{C}(s^{(f)}, s^{(b)}, l)$ and opacity $\alpha(s^{(f)}, s^{(b)}, l)$ for all combinations of front scalar value $s^{(f)}$, back scalar value $s^{(b)}$, and segment thickness $l$ [S2, unofficial].
   - Indices: $(s^{(f)}, s^{(b)}, l)$ [S2, unofficial].
   - Values: $\tilde{C}$ (color), $\alpha$ (opacity) [S2, unofficial].
   - Sampling: Logarithmic sampling is implemented for the table dimensions [S2, unofficial].

**Steps:**
1. **Pre-computation (Table Generation):** For each rendering primitive (tetrahedron segment), compute the ray integral using ray entry and exit point values $s^{(f)}$ and $s^{(b)}$, and the thickness $l$ [S2, unofficial]. Store these values in the pre-integration lookup table [S2, unofficial]. If illustrative effects are applied, the table entries are scaled using a mask $m$ before storage (see Subtopics) [S2, unofficial].
2. **Rendering (Ray Casting):** For each ray intersecting the mesh, iterate through tetrahedra [S2, unofficial]. Calculate the entry and exit points of the ray segment within the current tetrahedron [S2, unofficial]. Interpolate scalar values at the entry and exit points from the tetrahedron vertices using barycentric coordinates [S2, unofficial]. Let these be $s^{(f)}$ and $s^{(b)}$ [S2, unofficial]. Calculate the thickness $l$ as the distance between the entry and exit points [S2, unofficial]. Estimate gradients using barycentric interpolation from vertex values [S2, unofficial]. This is sufficient for datasets with good resolution where regions of interest are highly sampled [S2, unofficial]. Extract $(s^{(f)}, s^{(b)}, l)$ values in the fragment shader [S2, unofficial]. Use these values as indices to fetch the contribution of the ray segment (color $\tilde{C}$ and opacity $\alpha$) from the pre-integrated table [S2, unofficial]. Composite the fetched values into the final pixel color and opacity using standard volume rendering composition equations [S2, unofficial].

**Formulas:**
- **Barycentric Interpolation:** Scalar values at entry/exit points are interpolated from vertex values using barycentric coordinates [S2, unofficial].
- **Pre-integration Table Lookup:** The contribution of a segment is retrieved as $\tilde{C}(s^{(f)}, s^{(b)}, l)$ and $\alpha(s^{(f)}, s^{(b)}, l)$ [S2, unofficial].

**Parameters:**
- `volume_mode`: A setting that enables pre-integrated volume rendering when set to 1 [S3].
- Maximal attribute error: User-defined parameter for mesh adaptation [S1].
- Maximal number of tetrahedra: User-defined parameter to prevent excessive mesh generation for low error thresholds [S1].
- Logarithmic sampling: Used for the pre-integrated table dimensions [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Constant Gradient Artifacts:** The assumption of a constant gradient within each tetrahedron causes artifacts; this is noted as an issue to be solved in future work [S2, unofficial].
- **Headless Mode:** The pre-integrated volume rendering solution does not work in headless (batch) mode [S3].
- **Occlusion:** The system currently does not take occlusion by segments into account and considers attribute errors only, which may lead to excessive tetrahedra creation if not bounded [S1].

## Subtopics

### [Interpolated Pre-Integrated Lighting](23816-interpolated-pre-integrated-lighting.md)
Interpolated Pre-Integrated Lighting is a lighting method that eliminates discontinuities by linearly interpolating illumination along the view direction between front and back sample planes. It achieves high-quality lighting effects with pre-integrated volume rendering by approximating lighting along the volume rendering integral through interpolation, avoiding the need for a fully-lit pre-integrated lookup table which is not practical. Unlike special-case isosurface handling, this method allows an unlimited number of possibly transparent isosurfaces with no ordering problems or lighting discontinuities.

### [Incremental Subrange Integration](23821-incremental-subrange-integration.md)
Incremental Subrange Integration is an algorithm for computing the exact $n \times n$ pre-integration lookup table in $O(n^2)$ time, avoiding the $O(n^3)$ cost of brute-force integration. It solves the problem that standard incremental composition fails because the non-linear opacity correction depends on the number of composited intervals $|j-i|$, which varies across the lookup table. Unlike brute-force methods, it reuses previously computed subrange integrals by organizing them along diagonals where $|j-i|$ is constant.

### [Pre-Integrated Volume Rendering with Pixel-Frustum Sampling](24469-pre-integrated-volume-rendering-with-pixel-frustum-sampling.md)
Pre-integrated volume rendering with pixel-frustum sampling is a buffering scheme designed to compute opacity and color for a pixel frustum by accessing all eight corner samples of the volume data, enabling accurate rendering of two-dimensional transfer functions and effective anti-aliasing. It sets itself apart from standard single-sample rendering and simpler pre-integration methods (like the "front and back" approach) by explicitly resolving the volume data at the corners of the pixel's spatial footprint, thereby reducing aliasing artifacts and achieving closed isolines that standard methods miss.

### View-dependent Gradient Enhancement
An illustrative effect that highlights essential high-gradient dataset features by masking pre-integrated table entries using an approximated view-dependent gradient magnitude [S2, unofficial]. It computes a mask $m$ and scales the extinction coefficient linearly to modify the associated color $\tilde{C}$ and opacity $\alpha$ stored at each entry $(s^{(f)}, s^{(b)}, l)$ of the pre-integrated table [S2, unofficial]. The mask is defined as:
$$m = \tilde{\omega} \cdot \left( \left| \frac{s^{(f)} - s^{(b)}}{l} \right| \right)^p$$
where $\tilde{\omega}$ is an artificial user-defined opacity scaling factor and $p$ is a scalar controlling gradient magnitude's effect on opacity [S2, unofficial]. The masked opacity and color are:
$$\alpha^{(m)}(s^{(f)}, s^{(b)}, l) = 1 - e^{(m \log(1 - \alpha(s^{(f)}, s^{(b)}, l)))}$$
$$\tilde{C}^{(m)}(s^{(f)}, s^{(b)}, l) = \frac{\alpha^{(m)}(s^{(f)}, s^{(b)}, l)}{\alpha(s^{(f)}, s^{(b)}, l)} \tilde{C}(s^{(f)}, s^{(b)}, l)$$
This modification is introduced in the computation of the pre-integrated table [S2, unofficial].

### Gradient-based Contour Effects (Silhouettes)
An effect that highlights areas where the view vector and gradient vector are near orthogonal, showing contour lines of a surface, by using a pre-integrated table indexed by phi values [S2, unofficial]. It calculates $\phi = \langle \vec{n}, \vec{v} \rangle$ for entry and exit points, where $\vec{n}$ is the normalized gradient vector and $\vec{v}$ is the view vector [S2, unofficial]. The pre-integrated table is constructed indexed by $(\phi^{(f)}, \phi^{(b)}, l)$ instead of $(s^{(f)}, s^{(b)}, l)$ [S2, unofficial]. A one-dimensional opacity transfer function $\alpha(\phi)$ is used to highlight areas where $\phi$ is close to 0 [S2, unofficial].

### Curvature-based Contour Effects
An illustrative effect obtained by estimating the curvature for the segment between entry and exit points to generate contour effects [S2, unofficial]. The mask $m$ is given by:
$$m = \omega \cdot \left( \frac{\|\vec{n}^{(f)} - \vec{n}^{(b)}\|}{l} \right)^p$$
where $\vec{n}^{(f)}$ and $\vec{n}^{(b)}$ are normal vectors at entry and exit, $l$ is thickness, $\omega$ is opacity scaling factor, and $p$ is a scalar [S2, unofficial]. The shader is modified to apply this mask during rendering [S2, unofficial].

### Gradient-based Masked Contour Effects
An effect that restricts contour detection to interfaces between different materials by masking pre-integrated table entries during rendering using a windowing function and phi value [S2, unofficial]. It calculates $\phi$ in the fragment shader and applies masking using Equations 1 and 2 with the mask:
$$m = g(\|\nabla f\|) \cdot (1 - |\phi|)^p$$
where $\nabla f$ is the gradient, $g(\cdot)$ is a windowing function (usually linear clamped to [0,1]), and $\phi = \langle \vec{n}, \vec{v} \rangle$ [S2, unofficial].

### Masked Pre-integrated Volume Rendering
This variant masks the entries of the pre-integrated table using a mask from Equation 5 during table computation, with no modification to the rendering process [S2, unofficial]. The mask is calculated as:
$$m = ((1 + \sin(o_o \pi k)) \cdot 0.5)^p$$
where $o_o$ is the value to mask (e.g., scalar value, gradient magnitude) and $p$ is a scalar [S2, unofficial].

### Pyramid Casting
A sampling scheme to reliably render infinitesimal thin curves specified by 2D transfer functions by using 'pixel frusta' (pyramids) instead of single rays, analogous to beam tracing [S4]. It defines a pixel frustum using eight sampling points: four adjacent pixels on the front slice and four pixels on a second (back) slice [S4]. For each of the 8 points $i=1..8$, sample pairs $(s_1^{(i)}, s_2^{(i)})$ are obtained. Minima and maxima are computed: $s_{1,\min} = \min_i s_1^{(i)}$, $s_{1,\max} = \max_i s_1^{(i)}$, $s_{2,\min} = \min_i s_2^{(i)}$, $s_{2,\max} = \max_i s_2^{(i)}$ [S4]. Eye space gradients $\nabla_{es_1}, \nabla_{es_2}$ are approximated by averaging appropriately scaled differences between sample values along parallel edges of the pixel frustum [S4]. Unlike standard pre-integration which uses one ray segment per pixel, pyramid casting uses one frustum per pixel, but the total number of unique sampling points is not increased because each point is reused for up to eight pixel frusta [S4].

### Gradient-Dependent Pre-Integration
A variant of pre-integrated volume rendering that scales the extinction coefficient by the gradient magnitude of the scalar data to render isosurfaces with silhouette enhancement [S4]. It modifies the opacity computation to:
$$\alpha(s_f, s_b, d, |\nabla s|) = 1 - \exp\left(\frac{-d}{s_b - s_f} (T(s_b) - T(s_f)) |\nabla s|\right)$$
where $s_f$ and $s_b$ are front and back scalar values, $d$ is segment length, $T$ is the 1D integral transfer function, and $|\nabla s|$ is the gradient magnitude [S4]. This $\alpha$ is used to multiply colors in the final composition [S4]. A pitfall is that surfaces can become transparent at positions of high gradient magnitude if this dependency is missing [S4].

## Operating characteristics
- **Time Complexity:** The performance is primarily limited by the volume rendering stage, which processes the adapted mesh [S1]. The pre-computation of the lookup table is done once or when transfer functions change. The rendering step involves table lookups per ray segment, which is faster than integral evaluation [S2, unofficial].
- **Memory Complexity:** Requires storage for the tetrahedral mesh in textures and the 3D pre-integration lookup table [S2, unofficial]. The size of the lookup table depends on the resolution of the logarithmic sampling [S2, unofficial].
- **Measured Performance:** On a standard PC with an NVidia GeForce 7800 GTX (512MB) at 640x480 resolution, the system supports pre-integration in vertex and fragment shaders with a peak performance of about 800,000 tetrahedra per second [S1]. Raw data format without compression allows decoding about 500K tetrahedra per second, depending on OS file system caching [S1].
- **Scaling:** Performance depends on the number of tetrahedra and the resolution of the pre-integration table [S1][S2, unofficial].
- **Strengths:** Enables real-time rendering of unstructured volumetric data (tetrahedral meshes) with illustrative effects [S2, unofficial]. Efficient due to pre-computation [S2, unofficial].
- **Limitations:** Does not work in headless mode [S3]. Artifacts arise from the constant gradient assumption within each tetrahedron [S2, unofficial]. Occlusion is not considered in mesh adaptation [S1].
- **When to use:** When real-time rendering of unstructured volumetric data with illustrative effects is required on GPU hardware [S2, unofficial].
- **When not to use:** In headless/batch mode [S3]. When high accuracy in gradient estimation is critical and artifacts from constant gradient assumption are unacceptable [S2, unofficial].

## Background
Direct Volume Rendering with Pre-integration for tetrahedral meshes was introduced to extend pre-integrated volume rendering, which was previously limited to regular grids, to unstructured grids [S2, unofficial]. It was presented in the context of pre-integrated flow illustration for tetrahedral meshes [S2, unofficial]. The technique was also implemented in PyMOL version 1.7.2 as an Incentive-PyMOL-only feature, using pre-integration to compute color and opacity along the ray, implemented exclusively with OpenGL shaders [S3]. The method builds on earlier work in pre-integrated volume rendering for regular grids [S2, unofficial][S4].

## Sources
[S1] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
[S2] Pre-integrated Flow Illustration for Tetrahedral Meshes, https://doi.org/10.2312/vg/vg06/063-066, fetched 2026-10-26 (unofficial)
[S3] Volume - PyMOL Wiki, https://pymolwiki.org/Volume, fetched 2026-10-29
[S4] Pre-Integrated Volume Rendering for Multi-Dimensional ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2008/Pre-Integrated_Volume_Rendering/vg08-kraus.pdf, fetched 2026-10-29
