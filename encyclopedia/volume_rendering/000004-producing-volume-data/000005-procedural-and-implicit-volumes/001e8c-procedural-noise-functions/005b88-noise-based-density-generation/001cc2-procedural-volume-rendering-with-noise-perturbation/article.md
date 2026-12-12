# Procedural Volume Rendering with Noise Perturbation

Also called: Texture Coordinate Perturbation, Noise-warped volume rendering, Procedural Volumetric Perturbation, Volume Perturbation via Procedural Noise, Volume Perturbation via Texture Coordinate Displacement

## Overview
Procedural Volume Rendering with Noise Perturbation enhances coarse, low-resolution macrostructure volumes at render time by introducing high-frequency microstructure details without increasing the underlying voxel resolution [S2, S3]. It achieves this by perturbing either the texture coordinates used to sample the volume data or the optical properties evaluated during shading, using a small 3D procedural noise volume [S1, unofficial][S2, S3]. Unlike sibling methods that generate density directly from noise functions (e.g., [Perlin-Worley Noise for Cloud Density](7139-perlin-worley-noise-for-cloud-density.md)), this method warps an existing dataset or its appearance, allowing a coarse model to appear equivalent to a dataset with at least one hundred times the resolution [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A coarse 3D volume dataset (macrostructure), a small 3D perturbation noise volume, and rendering parameters (time, scales, weights) [S2, S3].
*   **Output:** A rendered image with high-frequency details (e.g., wispy clouds, fur) or modified optical properties (e.g., iridescence) [S2, S3].

**Data Structures:**
1.  **Macrostructure Volume:** The base volume data to be rendered [S2, S3].
2.  **Perturbation Noise Volume:**
    *   **Dimensions:** Typically $32 \times 32 \times 32$ [S2, S3].
    *   **Format:** Each texel stores four 8-bit numbers in RGBA components [S2, S3].
    *   **Initialization:** Each voxel is initialized with four random 8-bit numbers [S2, S3].
    *   **Filtering:** The volume is blurred slightly to hide artifacts caused by trilinear interpolation [S2, S3].
    *   **Addressing:** Texture wrapping is set to `repeat` (or `GL_REPEAT`) to allow tiling [S1, unofficial][S2].
3.  **Parameters:**
    *   `time`: Animation time offset [S1, unofficial][S2, S3].
    *   `noiseScale`: Scale factors for different noise layers [S1, unofficial][S3].
    *   `coordPerturb` / `propPerturb`: Flags or weights for coordinate vs. property perturbation [S1, unofficial].
    *   `opacityCorrection`: Correction factor for slice count differences [S1, unofficial].
    *   `flowSpeed`: Speed of animation [S1, unofficial].

**Steps:**
1.  **Generate Perturbation Field:**
    *   Create multiple copies of the perturbation noise texture, each applied at a different scale [S2, S3].
    *   For each scale, sample the noise volume [S2, S3]. To animate, add a time-varying offset vector to the noise texture coordinates [S3].
    *   Compute the per-pixel perturbation as a weighted sum of the individual noise components from the different scales [S2, S3]. This results in a displacement vector field (for coordinate perturbation) or a set of four scalar values (for optical perturbation) [S2, S3].
    *   *Note:* Low-frequency perturbation is achieved by applying the texture once with large amplitude [S2]. High-frequency perturbation is achieved by applying the texture again with low amplitude and relying on the repeating texture address mode [S2].

2.  **Apply Perturbation (Choose One Approach):**

    *   **Approach 1: Coordinate Perturbation (Geometry/Density Warping)**
        1.  Take the first three components (RGB) of the computed perturbation vector [S2, S3].
        2.  Add this vector to the original texture coordinates $(u, v, w)$ used to sample the macrostructure volume [S2, S3].
        3.  Perform a dependent texture read: sample the macrostructure volume using the perturbed coordinates $(u', v', w')$ [S2, S3].
        4.  Render the perturbed data to a pixel buffer (render-to-texture) [S2].
        5.  Use this pixel buffer as the input volume data for the subsequent shading/compositing steps [S2].

    *   **Approach 2: Optical Property Perturbation**
        1.  Evaluate the transfer function on the original macrostructure volume data to get base color and opacity [S2, S3].
        2.  Use the four per-pixel noise components (RGBA) to modify the resulting optical properties (color, opacity, etc.) [S2, S3].
        3.  The user can select which specific optical properties are modified [S2].
        4.  Proceed with standard compositing using the modified properties [S2].

3.  **Animation:**
    *   Update the time offset in the noise texture coordinates each frame [S1, unofficial][S2, S3].
    *   Different offsets can be added to each noise texture's coordinates to create complex flow [S2].

**Pseudocode (Coordinate Perturbation):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations: sample3D(tex, coord) returns RGBA vector; 
# vec3_add, vec3_mul are standard vector operations.

def compute_perturbation(u, v, w, time, scales, weights, offsets):
    perturbation = [0.0, 0.0, 0.0]
    for i in range(4):
        noise_coord = vec3_add(vec3_mul([u, v, w], scales[i]), vec3_mul(offsets[i], time))
        noise_val = sample3D(noise_volume, noise_coord)  # Returns RGBA
        perturbation[0] += noise_val[0] * weights[i][0]
        perturbation[1] += noise_val[1] * weights[i][1]
        perturbation[2] += noise_val[2] * weights[i][2]
    return perturbation

def render_coordinate_perturbation(u, v, w, time, scales, weights, offsets):
    perturbation = compute_perturbation(u, v, w, time, scales, weights, offsets)
    perturbed_coord = vec3_add([u, v, w], perturbation)
    # Dependent texture read: sample macro volume using perturbed coordinates
    macro_color = sample3D(macro_volume, perturbed_coord)
    return macro_color
```

**Edge Cases and Pitfalls:**
*   **Trilinear Interpolation Artifacts:** The blurring of the noise volume is critical to hide artifacts caused by trilinear interpolation of the small noise volume [S2, S3].
*   **Hardware Limitations:** Limitations on the number of simultaneously applied textures and sequential dependent texture reads require an additional render-to-texture pass before the main shading steps [S2].
*   **Gradient Recomputation:** Unlike surface shading on perturbed volumes, this method avoids the need to recompute gradients based on the perturbed grid, which is computationally expensive [S2].

## Subtopics

### [Fog Animation](4611-fog-animation.md)
Fog Animation is a procedural technique for animating gaseous volumes by perturbing the sampling point through a "solid space" before evaluating noise functions, creating upward-swirling, wispy cloud-like filaments. It differs from its parent, [Procedural Volume Rendering with Noise Perturbation](1370-procedural-volume-rendering-with-noise-perturbation.md), by explicitly constructing a time-varying helical trajectory for the sampling point and using turbulence to modulate transparency rather than just density. It is distinct from Gardner’s noise-based animation, which varies mathematical texturing parameters in textured planes/ellipsoids, and from Ebert and Parent’s surface-based animation, which positions evolving planes at scene boundaries.

## Operating characteristics
*   **Time Complexity:** Adds overhead proportional to the number of noise layers and scales used. Requires an additional render-to-texture pass for coordinate perturbation [S2].
*   **Memory Complexity:** Requires storage for the macrostructure volume and the small perturbation noise volume ($32^3$ texels) [S2, S3].
*   **Measured Performance:** On NVIDIA GeForce 3 and ATI Radeon 8500, frame rates were only 50-60% slower than volume rendering with no shading, leveraging OpenGL render-to-texture extensions to avoid costly copy operations [S2].
*   **Strengths:** Produces detail equivalent to a voxel dataset 100x the resolution without increasing memory or storage costs [S2]. Efficient on modern graphics hardware [S2].
*   **Limitations:** Requires additional rendering passes due to texture read limitations [S2]. The quality is dependent on the underlying shading model; without realistic shading, results may look like deformed blobs [S2].
*   **When to Use:** When rendering coarse volumes (clouds, smoke, fur) where high-frequency detail is needed but storage or simulation resolution is limited [S2, S3].

## Background
Originating from work by Kniss et al. (2002/2003), this technique adapts procedural noise simulation for interactive volume rendering [S2, S3]. It builds on Ebert's approach for modeling clouds, which uses coarse techniques for macrostructure and procedural noise for microstructure [S2]. The method is closely related to Peachey's vector-based noise simulation technique [S2]. It is described in "Interactive Translucent Volume Rendering and Procedural Modeling" [S2] and "GPU Gems Chapter 39: Volume Rendering Techniques" [S3].

## Sources
[S1] sho3la/GPUGemsVolumeRendering, https://github.com/sho3la/GPUGemsVolumeRendering, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Translucent Volume Rendering and Procedural Modeling, https://courses.cs.duke.edu/spring03/cps296.8/papers/kniss_volumeshading02.pdf, fetched 2026-10-26
[S3] GPU Gems ch39, Volume rendering techniques, https://developer.nvidia.com/sites/all/modules/custom/gpugems/books/GPUGems/gpugems_ch39.html, fetched 2026-10-29
