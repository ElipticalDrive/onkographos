# Supersampling

Also called: Oversampling

## Overview
Supersampling is an image-order technique that mitigates aliasing artifacts, such as jagged edges and moiré patterns, by casting multiple rays per pixel at offset sub-pixel coordinates and averaging the resulting color values [S1, unofficial][S2][S3, unofficial][S4][S5][S6, S7, unofficial]. It sets itself apart from nearest alternatives by explicitly distributing sample origins within the pixel footprint to approximate the integral over the pixel area, rather than relying on post-processing convolution or adaptive depth-variance heuristics [S2][S5][S6, unofficial].

## How it works
**Inputs:** A volume dataset $V$, a camera model (viewpoint, projection matrix), a pixel grid, and a supersampling factor $s$ (typically an integer $\ge 2$).
**Outputs:** A rendered image where each pixel color $C_{pixel}$ is the average of $s^2$ (or more) sub-pixel samples.

**Data Structures:**
*   **Pixel Grid:** A 2D array of resolution $H \times W$.
*   **Sub-pixel Grid:** For each pixel $p$, a set of $s \times s$ sub-pixel coordinates.
*   **Ray Buffer:** Stores the origin and direction for each sub-pixel ray.

**Steps:**
1.  **Sub-pixel Division:** For each pixel $p$ in the image, divide the pixel area into an $s \times s$ grid of sub-pixels [S5]. Let $S(p)$ be the set of sub-pixel indices.
2.  **Ray Generation:** For each sub-pixel $j \in S(p)$, calculate the ray origin and direction.
    *   *Standard Approach:* The ray origin is offset within the pixel plane. If the pixel center is $(x_p, y_p)$ and the pixel width/height are $w, h$, the sub-pixel offset is $(\frac{j_x - s/2}{s} w, \frac{j_y - s/2}{s} h)$ [S3, unofficial][S5].
    *   *Hardware/VolumePro Approach:* For x/y supersampling, the entire volume is rendered multiple times with the base plane shifted by sub-pixel accurate amounts [S6, S9, unofficial]. For z-supersampling, additional sample slices are interpolated between existing voxel slices [S6, unofficial].
3.  **Volume Sampling:** For each generated ray, sample the volume data.
    *   *Interpolation:* Use trilinear or higher-order interpolation to retrieve scalar values at the ray positions [S6, unofficial][S11].
    *   *Weighting (Tomographic/Dose):* If calculating dose or tomographic projections, determine interaction weights with adjacent voxels. For a ray at $(x_0, y_0, z_0)$ and voxel center $(x_v, y_v, z_v)$, calculate distances $[dx, dy, dz] = |[x_0, y_0, z_0] - [x_v, y_v, z_v]|$ and weight $= |(1 - dx) * (1 - dy) * (1 - dz)|$ [S2].
    *   *NeRF/Neural Fields:* Query the neural network for color $C_{hat}(r')$ at each sub-pixel ray $r'$ [S5].
4.  **Averaging:** Compute the final pixel color by averaging the results from all sub-pixel rays [S3, S7, unofficial].
    *   *Standard Averaging:* $C_{pixel} = \frac{1}{|R'(p)|} \sum_{r' \in R'(p)} C(r')$ [S7, unofficial].
    *   *NeRF Loss:* During training, the Mean Squared Error (MSE) loss is computed by averaging the squared difference between predicted sub-pixel colors and the original pixel color $C(p)$:
        $$L_{MSE} = \sum_{p \in P} \frac{1}{|R'(p)|} \sum_{r' \in R'(p)} ||\hat{C}(r') - C(p)||^2_2$$
        where $R'(p)$ is the set of sub-pixel rays for pixel $p$, and $\hat{C}(r')$ is the predicted color [S5].

**Parameters:**
*   **Supersampling Factor ($s$):** The number of samples per dimension. Common values are 2, 4, or 5. VolumePro supports factors up to 8 in the z-direction [S3, S6, unofficial].
*   **Sampling Pattern:** Uniform, jittered, or specific patterns like Hammersley to avoid regular spacing aliasing [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Nonlinearity:** Pre-integration fails if sample points are not equidistant because the volume render integral is nonlinear. Supersampling accounts for this nonlinearity by performing dense quadrature [S4].
*   **Regular Spacing Aliasing:** Regular spacing where the distance between sample points in x- and y-directions can result in aliasing; uniform distribution is desired [S7, unofficial].
*   **Hardware Limits:** Hardware supersampling is often supported only in the z-direction (e.g., VolumePro) [S6, unofficial]. X/Y supersampling may require software blending of multiple renders [S6, S9, unofficial].
*   **Performance:** Supersampling increases computational cost by a factor of $s^2$ (or more) [S1, unofficial].

## Subtopics

### [Multi-Sample Anti-Aliasing via Ray Distribution](1219-multi-sample-anti-aliasing-via-ray-distribution.md)
Multi-Sample Anti-Aliasing via Ray Distribution is an image-order technique that mitigates aliasing artifacts, such as jagged edges and moiré patterns, by casting multiple rays per pixel at offset sub-pixel coordinates and averaging the resulting color values. It sets itself apart from nearest alternatives by explicitly distributing sample origins within the pixel footprint to approximate the integral over the pixel area, rather than relying on post-processing convolution or adaptive depth-variance heuristics. [1219-multi-sample-anti-aliasing-via-ray-distribution.md]

### [Z-direction Supersampling](1646-z-direction-supersampling.md)
Z-direction Supersampling is a hardware-accelerated technique that reduces aliasing artifacts by increasing the number of sample slices per volume in the z-direction, interpolating additional sample slices between existing voxel slices. It sets itself apart from general supersampling methods by restricting hardware support to the z-axis only, leveraging the slice-by-slice nature of ray casting pipelines to process additional samples without requiring full x/y supersampling. [1646-z-direction-supersampling.md]

### [Adaptive Supersampling](22872-adaptive-supersampling.md)
Adaptive supersampling is a technique for direct volume ray casting that maintains a user-specified 3D sampling rate by recursively splitting rays when the projected pixel area exceeds the square of the linear sampling rate, thereby avoiding the wasted computation of uniform oversampling near the eye. Unlike uniform supersampling, which wastes computation on near-eye voxels by applying a constant high sampling rate regardless of distance, adaptive supersampling ensures no computation is wasted by oversampling regions close to the eyepoint while increasing density only where necessary. [22872-adaptive-supersampling.md]

### Differential Super-Sampling
Differential Super-Sampling is a technique to mitigate interpolation artifacts in sliced-based volume rendering by adjusting the super-sampling level per slab based on its distance to the viewpoint [S10, unofficial]. It assigns a higher super-sampling level to slabs located closer to the viewpoint and a lower level to slabs farther away [S10, unofficial]. This balances image quality and rendering speed, unlike VolumePro which uses uniform super-sampling across all slabs, causing performance degradation [S10, unofficial].

### XY-direction Supersampling
XY-direction Supersampling is a software-based technique to achieve supersampling in x and y directions by rendering the volume multiple times with sub-pixel offsets and blending the results [S6, unofficial]. It renders the volume several times with slightly different sub-pixel accurate initial offsets of the base plane in the x and y dimensions, then blends the resulting images in software to create a smoother final supersampled image [S6, unofficial].

### Supersampling with Reconstruction Filters
Supersampling with Reconstruction Filters is a technique to improve image quality by supersampling a 3D data set using a high-quality reconstruction filter in a pre-processing step, then rendering the higher-resolution data set using trilinear interpolation [S11]. This approach yields noticeable quality improvements without necessarily increasing rendering time, addressing the low quality of standard trilinear interpolation [S11].

### Prefiltering / Anti-Aliasing Kernels
Prefiltering / Anti-Aliasing Kernels is a small Gaussian prefilter applied along each ray, sized to the sample step, to remove moiré artifacts and improve biological detail rendering [S12, unofficial]. It applies a Gaussian prefilter along each ray, sized to the sample step, and pairs with hardware-filtered data textures (R8 for uint8, R16 via EXT_texture_norm16 for uint16) to eliminate the kernel's cost [S12, unofficial]. Each lookup performs one filtered fetch instead of eight, making the kernel's cost mostly disappear [S12, unofficial]. On integer textures with manual trilinear filtering, the kernel is expensive (about 3–4× the GPU time per frame) [S12, unofficial]. Images produced by the filtered path match the integer path to within one 8-bit step [S12, unofficial].

### Multisampled G-buffer Antialiasing
Multisampled G-buffer Antialiasing is an antialiasing technique that renders geometry into a multisampled G-buffer where attributes like normals and view positions are evaluated at each subsample of a fragment [S13]. This allows specular lighting to be computed at a higher effective resolution, reducing specular aliasing that standard MSAA cannot fix [S13]. Unlike standard graphics hardware multisampling which only reduces aliasing at polygon edges, this method specifically targets aliased specular highlights introduced by the fragment shader by evaluating normals per subsample [S13].

## Operating characteristics
*   **Time Complexity:** $O(s^2 \cdot N)$, where $s$ is the supersampling factor and $N$ is the number of pixels. The cost increases quadratically with the sampling factor [S1, unofficial].
*   **Memory Complexity:** $O(N \cdot s^2)$ for storing intermediate samples if not computed on-the-fly, or $O(N)$ if averaged immediately [S6, unofficial].
*   **Measured Performance:** In VolumePro, supersampling by a factor of $k$ reduces the rendering rate of a $256^3$ data set to 30 frames per second [S6, unofficial]. CUDA implementations can achieve 60 frames per second with high-quality supersampling on modern hardware [S8, unofficial].
*   **Strengths:** Reduces wood-grain artifacts and increases image quality by capturing high frequencies of the transfer function [S4]. Effective for NeRF super-resolution by constraining more positions in 3D space [S5].
*   **Limitations:** Computationally expensive. Regular spacing can cause aliasing if not jittered [S7, unofficial]. Hardware support is often limited to the z-direction [S6, unofficial].
*   **When to Use:** When high visual quality is required and computational resources allow. Particularly useful for NeRF super-resolution and tomographic dose calculations [S2, S5].
*   **When Not to Use:** When real-time performance is critical and aliasing artifacts are acceptable, or when hardware does not support efficient supersampling [S6, S10, unofficial].

## Background
Supersampling originated as a standard anti-aliasing technique in computer graphics to combat artifacts caused by coarse per-pixel sampling [S7, unofficial]. It has been widely adopted in volume rendering to improve image quality, particularly in tomographic projections and dose calculations [S2]. The technique was implemented in various systems, including VolumePro, which supported hardware supersampling in the z-direction and software-based x/y supersampling [S6, S9, unofficial]. More recently, supersampling has been adapted for Neural Radiance Fields (NeRF) to achieve super-resolution by splitting training pixels into sub-pixel grids [S5].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Versatile volumetric additive manufacturing with 3D ray tracing, https://opg.optica.org/abstract.cfm?uri=oe-31-4-5531, fetched 2026-10-25
[S3] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S4] Interactive Isogeometric Volume Visualization with Pixel-Accurate Geometry, https://doi.org/10.1109/tvcg.2015.2430337, fetched 2026-10-28
[S5] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
[S6] [PDF] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S7] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S8] Volume Rendering using GPGPU - Halogenica, https://halogenica.net/graphics/volume-rendering-using-gpgpu/, fetched 2026-10-29 (unofficial)
[S9] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
[S10] Shear-warp factorization volume rendering visualization system, https://archive.org/details/0162018299360, fetched 2026-10-26 (unofficial)
[S11] Interactive Volume Visualization, https://web.cs.ucdavis.edu/~okreylos/ResDev/VolVis/MainPage.html, fetched 2026-10-28
[S12] Volume rendering: progressive multiscale loading, sorted compositing, lighting and more from a histotomography fork (2.8 TB volume @ 16bits) - what, if anything, would be worth upstreaming?, https://github.com/google/neuroglancer/issues/1134, fetched 2026-10-26 (unofficial)
[S13] Ambient Occlusion Effects for Combined Volumes and Tubular Geometry, https://doi.org/10.1109/tvcg.2012.306, fetched 2026-11-08
