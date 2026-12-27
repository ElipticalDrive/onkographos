# Dynamic Diffuse Global Illumination (DDGI)
Also called: Discrete Deep Gathers, Dynamic Depth Global Illumination

## Overview
Dynamic Diffuse Global Illumination (DDGI) is a real-time global illumination technique that uses a 3D grid of low-resolution cubemaps (probes) to store and interpolate indirect irradiance, allowing light to bounce between surfaces [S3, unofficial]. It replaces flat ambient color and sky diffuse light with bounced light computed via hardware-accelerated ray tracing or cone tracing [S2, S3, unofficial]. Unlike its parent [Hardware Ray Tracing Global Illumination](3648-hardware-ray-tracing-global-illumination.md), which traces rays per-surface, DDGI pre-computes the irradiance field in a probe grid, offering $O(1)$ rendering complexity and significantly lower memory consumption at the cost of slightly lower quality than Voxel Cone Tracing (VCT) [S2, unofficial].

## How it works
**Inputs:** Scene geometry (opaque solids), light sources (sun, emissive), camera position.
**Outputs:** Irradiance values for surface shading.

**Data Structures:**
1.  **Probe Grid:** A 3D grid of probes. Each probe stores:
    *   **Irradiance Atlas:** An octahedral atlas of irradiance, $8 \times 8$ texels [S3, unofficial].
    *   **Distance Moments:** An octahedral atlas of distance moments, $16 \times 16$ texels [S3, unofficial].
2.  **Surfel Buffer:** Stores geometry hits for up to $m \times n$ surfaces (where $m$ is active probes, $n$ is rays per probe) with position and normal data [S1, unofficial].
3.  **BVH over Proxies:** A Bounding Volume Hierarchy built from analytic proxies of scene solids (built-in shapes, bounding boxes of imported meshes) [S3, unofficial].

**Steps:**
1.  **Proxy Generation:** Collect every opaque solid in and out of view as an analytic proxy [S3, unofficial]. Built-in shapes are used as themselves; a Box Frame is represented by its 12 beams; imported meshes are represented by their bounding box [S3, unofficial].
2.  **Grid Fitting:** Fit a probe grid to the bounds of the proxies. Keep the grid and its light while it still covers the proxies [S3, unofficial]. Refit the grid by resampling each new probe from the light the old probes held where the new probe stands [S3, unofficial].
3.  **Ray Tracing (Per Frame):**
    *   For each active probe, generate $n$ rays using a spherical Fibonacci distribution, randomized per frame [S3, unofficial].
    *   Trace rays through a BVH built over the proxies [S3, unofficial].
    *   **Hit Shading:** If a ray hits a surfel, shade it with direct illumination (sun, light falloffs), shadow rays for lights whose shadows are drawn, emission, and last frame's probe light for multi-bounce [S3, unofficial].
    *   **Miss Handling:** If a ray misses, return the sky's radiance or ambient colors [S3, unofficial].
4.  **Probe Update:**
    *   Store geometry hits in the Surfel buffer [S1, unofficial].
    *   Shade surfels with direct and indirect illumination [S1, unofficial].
    *   Update texels in active probes by blending in updated shading, distance, and square-distance results for each intersected surfel [S1, unofficial].
    *   Fold rays into the octahedral atlas of irradiance ($8 \times 8$) and distance moments ($16 \times 16$) [S3, unofficial].
    *   **Blending:** Average evenly over the first few frames, then keep 95% of the new data and 5% of the old data [S3, unofficial]. Blend each frame's updated raytraced illumination into the probe atlas [S1, unofficial].
5.  **Shading (Lit Pass):**
    *   For each fragment, blend the eight surrounding probes [S3, unofficial].
    *   Use DDGI's backface and Chebyshev visibility weights for interpolation [S3, unofficial].
    *   If a probe is inside a solid, it holds no light [S3, unofficial].
    *   If none of the eight surrounding probes holds any light, the surface takes its light without GI [S3, unofficial].

**Parameters:**
*   **Quality Levels:**
    *   Off: None (default) [S3, unofficial].
    *   Low: 512 most probes, 32 rays per probe [S3, unofficial].
    *   Medium: 2048 most probes, 64 rays per probe [S3, unofficial].
    *   High: 4096 most probes, 128 rays per probe [S3, unofficial].
*   **Atlas Resolution:** Irradiance $8 \times 8$, Distance Moments $16 \times 16$ [S3, unofficial].

**Pitfalls:**
*   **Active Probes:** The method does not offer heuristics for choosing active probes, meaning all are active, though heuristics could be used to reduce updates [S1, unofficial]. All probes update every frame [S3, unofficial].
*   **Solid Tracing:** Rays see a material's component color, not a shader graph's computed base color [S3, unofficial]. Meshes trace as their bounds; a triangle BVH would fix thin and concave meshes [S3, unofficial].
*   **Limits:** More than 4096 traced solids is an error [S3, unofficial]. One solid far from the rest spreads the grid thinner while it lasts [S3, unofficial].
*   **Precision:** Scenes whose solids span more than about $10^{18}$ units pass what the shaders' float math holds, so they take their light without GI. The grid's volume and each solid's inverse frame are worked in double, so scenes up to that size still bounce light [S3, unofficial].
*   **Open Ground:** Misses return the sky's radiance or the ambient colors, so open ground lights exactly as it did without GI [S3, unofficial].

## Subtopics

### [Probe-based Global Illumination (DDGI-like)](12753-probe-based-global-illumination-ddgi-like.md)
A probe-based global illumination technique implemented for quantitative comparison with NIV, supporting visibility-based probe rejection using ray tracing. It differs from its parent [Dynamic Diffuse Global Illumination (DDGI)](8142-dynamic-diffuse-global-illumination-ddgi.md) by replacing depth-texture-based visibility with ray-traced visibility to eliminate aliasing and reduce memory overhead, while retaining the core structure of spherical harmonics probes.

## Operating characteristics
*   **Complexity:** Rendering complexity is $O(1)$ [S2, unofficial].
*   **Memory:** Consumes far less memory than Voxel Cone Tracing (VCT) [S2, unofficial].
*   **Performance:** Ideal from a performance standpoint due to $O(1)$ complexity [S2, unofficial].
*   **Quality:** Handles only diffuse GI; slightly lower quality than diffuse VCT [S2, unofficial]. No specular reflections [S2, unofficial].
*   **Strengths:** Real-time performance, low memory footprint, eliminates light/shadow leaks via depth cubemaps [S2, unofficial].
*   **Limitations:** No specular GI, lower quality than VCT, requires ray tracing hardware or cone tracing [S2, unofficial].

## Background
DDGI follows the work of Majercik et al. 2019 [S3, unofficial]. It was presented by McGuire et al. [S1, unofficial]. It is implemented in `render/scene3d_gi.c` in the chibi renderer [S3, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S2] Voxel Cone Tracing | OGRE - Open Source 3D Graphics Engine, https://www.ogre3d.org/2019/08/05/voxel-cone-tracing, fetched 2026-10-27 (unofficial)
[S3] Add realtime global illumination to the 3D renderer, https://github.com/waldnercharles/chibi/pull/340, fetched 2026-10-27 (unofficial)
