# Froxel Volume (Frustum Grid)

Also called: Froxel Volumetric Rendering, Frustum Grid, Frustum Volumes, Volumetric Fog Grid

## Overview
Froxel Volume is a real-time volumetric rendering technique that stores volumetric data in a view-frustum-aligned 3D texture grid (froxels) [S2, unofficial]. It replaces per-pixel raymarching to reduce computational cost [S1, unofficial]. The grid uses smaller voxels near the camera and larger ones at a distance to optimize for view-dependent rendering [S2, unofficial]. It covers both large and small scale effects with a single data model [S1, unofficial]. Unlike per-pixel raymarching, which scales with directional lights and pixel count, froxel rendering costs a single pass over the grid regardless of resolution [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Camera frustum parameters (near and far planes) and volumetric density and phase function data [S2, unofficial].
- **Output:** A 3D texture (froxel buffer) storing volumetric properties such as density, scattering, and absorption [S2, unofficial]. Rendering retrieves data via a single lookup into this buffer instead of performing per-pixel raymarching [S1, unofficial].

**Data Structures:**
- **Froxel Buffer:** An immutable 3D texture allocated via `glTexStorage3D` with target `GL_TEXTURE_3D` [S2, unofficial].
- **Dimensions:** $D_x \times D_y \times D_z$.
    - $D_x$ and $D_y$ map linearly to normalized device coordinates (screen space), with typical values of 160×90 or 256×144 [S2, unofficial].
    - $D_z$ is distributed exponentially between the near and far planes, with typical values of 64 or 128 [S2, unofficial].
    - A default project resolution of 64×64×64 is also specified [S1, unofficial].
- **Coordinate Mapping:** View-space depth $z$ maps to a normalized texture coordinate $w$ via:
  $$w = \frac{\ln(z / z_{near})}{\ln(z_{far} / z_{near})}$$
  where $z_{near}$ and $z_{far}$ are the camera's near and far clipping plane distances [S2, unofficial].

**Steps:**
1. **Allocate Froxel Buffer:** Create a 3D texture with dimensions $D_x \times D_y \times D_z$ using `glTexStorage3D` [S2, unofficial].
2. **Populate Froxels (Compute Pass):** Dispatch a compute shader via `glDispatchCompute` to evaluate fog density and material properties for every cell in the 3D texture [S2, unofficial].
    - For uniform fog, density is constant [S2, unofficial].
    - For dynamic or patchy fog, the compute shader samples an auxiliary 3D noise texture (e.g., Perlin-Worley) using the reconstructed world-space position of the froxel [S2, unofficial].
    - Scattering ($\sigma_s$) and absorption ($\sigma_a$) coefficients are computed based on medium parameters [S2, unofficial].
3. **Render Scene:** Perform a single lookup into the froxel buffer for rendering, rather than marching through world space again [S1, unofficial].
4. **Temporal Reprojection:** Apply temporal reprojection against the previous frame to stabilize the result with minimal performance cost [S1, unofficial].

**Parameters:**
- **Resolution:** $D_x$ and $D_y$ are typically 160×90 or 256×144, while $D_z$ is typically 64 or 128 [S2, unofficial]. The default project resolution is 64×64×64 [S1, unofficial].
- **Depth Distribution:** Exponential (logarithmic) in Z [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Geometry Shaders:** Geometry shaders must be avoided for generating froxels, as they are poorly supported on many hardware platforms, especially integrated graphics [S1, unofficial].
- **Distance Limitations:** Froxel grids typically cover a limited distance (e.g., less than 160 m) [S1, unofficial]. Beyond this range, the far slice thickness becomes too large, causing instability even with temporal integration [S1, unofficial]. A secondary raymarcher using the same data model is required for distant volumes [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The method costs one pass over the grid, independent of screen resolution and directional light count [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** It is significantly faster than per-pixel raymarching for high-resolution screens and multiple lights [S1, unofficial]. Temporal reprojection adds minimal overhead [S1, unofficial].
- **Strengths:** It provides a unified data model for large and small scale effects [S1, unofficial]. It optimizes for view-dependent rendering through non-uniform depth distribution [S2, unofficial].
- **Limitations:** It has a limited effective distance due to slice thickness and requires a fallback raymarcher beyond approximately 160 m [S1, unofficial].
- **When to Use:** Real-time volumetric fog or clouds where performance is critical and view-dependent detail is needed [S1, unofficial].
- **When Not to Use:** Scenes requiring high fidelity at large distances, as the grid undersamples data and has limited resolution [S1, unofficial].

## Background
The technique's goals align with Red Dead Redemption 2's unified volumetric system, which uses frustum volumes to cover large and small scale effects with a single data model [S1, unofficial]. The technique is also used in engines like Godot 4 for volumetric fog, where it replaces per-pixel raymarching to improve performance on integrated graphics [S1, unofficial]. The concept of frustum-aligned grids for volumetrics has been discussed in OpenGL tutorials and technical articles [S2, unofficial].

## Sources
[S1] feat(render): volumetric clouds as a spherical shell, per planet, https://github.com/lobinuxsoft/kooch/issues/731, fetched 2026-10-26 (unofficial)
[S2] Volumetric Fog Using 3D Textures in OpenGL - opengl, https://salivity.github.io/opengl/article/volumetric-fog-using-3-d-textures-in-open-gl, fetched 2026-10-27 (unofficial)
