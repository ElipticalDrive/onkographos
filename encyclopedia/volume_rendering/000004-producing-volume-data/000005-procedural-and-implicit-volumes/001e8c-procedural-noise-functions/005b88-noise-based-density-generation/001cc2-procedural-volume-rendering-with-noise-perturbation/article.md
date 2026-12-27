# Procedural Volume Rendering with Noise Perturbation

Also called: Texture Coordinate Perturbation, Noise-warped volume rendering, Procedural Volumetric Perturbation, Volume Perturbation via Procedural Noise, Volume Perturbation via Texture Coordinate Displacement

## Overview
Procedural Volume Rendering with Noise Perturbation enhances coarse, low-resolution volume data at render time by introducing high-frequency details (microstructure) without increasing the underlying voxel resolution [S2, S3]. It solves the problem of overly smooth appearances in volumetric objects like clouds, smoke, and fur by perturbing either the texture coordinates used to sample the volume data or the optical properties evaluated during shading [S1, unofficial][S2, S3]. Unlike its sibling [Noise-based Density Generation](16925-noise-based-density-generation.md), which modifies the density field directly, this method warps the sampling space or material response, allowing it to achieve detail equivalent to a dataset 100 times larger resolution while maintaining interactive frame rates [S2].

## How it works
The method relies on a small, tiled 3D perturbation volume and procedural noise to displace sampling coordinates or modulate material properties [S2]. It requires an additional rendering pass (or dependent texture read) due to hardware limitations on simultaneous texture bindings and sequential dependent reads [S2].

### Inputs and Outputs
*   **Input:** A coarse 3D volume dataset (macrostructure) and a small 3D perturbation noise volume.
*   **Output:** A rendered image with high-frequency volumetric detail.

### Data Structures
**Perturbation Volume:**
*   **Dimensions:** $32 \times 32 \times 32$ voxels/texels [S2, S3].
*   **Format:** 8-bit RGBA (four 8-bit numbers per texel) [S2, S3].
*   **Initialization:** Each component is initialized to a random 8-bit number [S2, S3].
*   **Filtering:** The volume is slightly blurred to hide artifacts caused by trilinear interpolation [S2, S3].
*   **Addressing:** Set to `Repeat` (wrapping) to allow tiling [S1, unofficial][S2].

**Push Constants (Vulkan Example):**
*   `mvp`: Model-View-Projection matrix [S1, unofficial].
*   `params`: Array containing `[time, noiseScale, coordPerturb, propPerturb]` [S1, unofficial].
*   `params2`: Array containing `[opacityCorrection, flowSpeed]` [S1, unofficial].
*   `opacityCorrection`: Calculated as $\frac{kReferenceSlices}{m\_numSlices}$ to normalize opacity across different slice counts [S1, unofficial].

### Algorithm Steps
1.  **Generate Perturbation Volume:** Create a $32^3$ volume [S2]. Initialize each RGBA component with random 8-bit values [S2]. Apply a slight blur filter to mitigate trilinear interpolation artifacts [S2, S3].
2.  **Compute Displacement Field (Coordinate Perturbation Approach):** Generate multiple copies of the noise texture applied to the slice at different scales [S2, S3]. For each pixel, sample the noise textures [S2]. Three components of the noise texture form a displacement vector $\vec{D}$ [S2, S3]. The vector $\vec{D}$ is computed as a weighted sum of the individual noise components from the different scales [S2, S3]. Low-frequency perturbation is achieved by applying the noise with large amplitude [S2]. High-frequency perturbation is achieved by applying the noise with low amplitude and relying on the texture's repeating address mode [S2].
3.  **Apply Perturbation:** 
    *   **Approach A (Coordinate Perturbation):** Add the displacement vector $\vec{D}$ to the original texture coordinates $\vec{C}_{orig}$ to get perturbed coordinates $\vec{C}_{pert} = \vec{C}_{orig} + \vec{D}$ [S2, S3]. Use dependent texture reads to sample the macrostructure volume at $\vec{C}_{pert}$ [S2, S3]. Render this perturbed data to a pixel buffer, which is then used as the input for the main shading/compositing pass [S2].
    *   **Approach B (Optical Property Perturbation):** Evaluate the transfer function on the original volume data to get base optical properties (color, opacity) [S2, S3]. Use the four per-pixel noise components to modify these optical properties directly (e.g., adding inhomogeneities or iridescence) [S2, S3]. The user can select which specific optical properties are modified [S2].
4.  **Animate:** To animate, add a time-varying offset vector to the noise texture coordinates in the fragment shader [S3]. Different offsets can be added to each noise texture's coordinates, updated each frame [S2, S3].

### Pseudocode
```python
def render_volume_slice(base_coords, volume_tex, noise_tex, time, noise_scale, use_coord_perturb):
    # 1. Compute displacement vector from multiple noise scales
    displacement = vec3(0.0, 0.0, 0.0)
    # Low frequency: large amplitude
    displacement += sample_noise(noise_tex, base_coords * noise_scale * 0.5, time) * 2.0
    # High frequency: small amplitude, relies on wrapping
    displacement += sample_noise(noise_tex, base_coords * noise_scale * 2.0, time) * 0.5

    if use_coord_perturb:
        # Approach A: Coordinate Perturbation
        perturbed_coords = base_coords + displacement
        # Dependent texture read to sample macrostructure
        volume_data = sample_volume(volume_tex, perturbed_coords)
        return volume_data
    else:
        # Approach B: Optical Property Perturbation
        base_data = sample_volume(volume_tex, base_coords)
        # Evaluate transfer function on base data
        optical_props = evaluate_transfer_function(base_data)
        # Modify optical properties using 4 noise components
        noise_val = sample_noise(noise_tex, base_coords * noise_scale, time)
        # User-selectable modification of specific properties [S2]
        optical_props.color += noise_val.rgb * 0.1
        optical_props.opacity *= (1.0 + noise_val.a * 0.1)
        return optical_props

def sample_noise(tex, coord, time):
    animated_coord = coord + vec3(time * 0.1, time * 0.1, time * 0.1)
    return texture_sample(tex, animated_coord)

def sample_volume(tex, coord):
    return texture_sample(tex, coord)

def evaluate_transfer_function(data):
    return apply_tf(data)
```

### Parameters and Typical Values
*   **Noise Volume Size:** $32 \times 32 \times 32$ [S2, S3].
*   **Noise Scale:** Tunable via `noiseScale` parameter [S1, unofficial].
*   **Amplitude:** Low frequency uses large amplitude; high frequency uses small amplitude [S2].
*   **Blur:** Slight blur applied to noise volume [S2, S3].

### Edge Cases and Pitfalls
*   **Trilinear Interpolation Artifacts:** The perturbation volume can show artifacts due to trilinear interpolation [S2]. Mitigated by blurring the volume slightly [S2, S3].
*   **Hardware Limits:** Limitations on the number of simultaneously applied textures and sequential dependent texture reads require an additional pass (rendering to a pixel buffer) before the main shading steps [S2].
*   **Gradient Recomputation:** Unlike surface shading on perturbed volumes, this method avoids the need to recompute gradients based on the perturbed grid, which is computationally expensive [S2].

## Subtopics

### [Fog Animation](4611-fog-animation.md)
Fog Animation is a procedural technique for animating gaseous volumes by perturbing the sampling point through a "solid space" before evaluating noise functions, creating upward-swirling, wispy cloud-like filaments. It differs from its parent, [Procedural Volume Rendering with Noise Perturbation](1370-procedural-volume-rendering-with-noise-perturbation.md), by explicitly constructing a time-varying helical trajectory for the sampling point and using turbulence to modulate transparency rather than just density. It is distinct from Gardner’s noise-based animation, which varies mathematical texturing parameters in textured planes/ellipsoids, and from Ebert and Parent’s surface-based animation, which positions evolving planes at scene boundaries.

## Operating characteristics
*   **Performance:** Frame rates are only 50-60% slower than volume rendering with no shading at all, when implemented on hardware supporting OpenGL render-to-texture extensions (e.g., NVIDIA GeForce 3, ATI Radeon 8500) [S2].
*   **Detail Gain:** The detail produced is equivalent to an unperturbed voxel dataset of at least 100 times the resolution [S2].
*   **Strengths:** Efficiently adds high-frequency details (fur, cloud structure) to coarse models without increasing memory footprint or storage size [S2, S3]. Avoids gradient recomputation costs associated with surface shading on perturbed grids [S2].
*   **Limitations:** Requires an additional rendering pass or dependent texture reads, which can be limited by hardware [S2]. The visual quality is heavily dependent on the underlying shading model; without realistic shading, results may appear as "deformed blobs" [S2].
*   **Usage:** Suitable for real-time clouds, smoke, fire, and adding fur-like details to coarse models [S1, unofficial][S2].

## Background
The technique was introduced by Kniss et al. in 2002 as part of "Interactive Translucent Volume Rendering and Procedural Modeling" [S2]. It builds on the shared principles of [Procedural Noise Functions](1799-procedural-noise-functions.md) [G]. The approach is similar to Ebert's lattice-based noise for clouds and Peachey's vector-based noise simulation [S2]. It was implemented and demonstrated on early GPU hardware (GeForce 3, Radeon 8500) to show the feasibility of interactive procedural volume effects [S2].

## Sources
[S1] sho3la/GPUGemsVolumeRendering, https://github.com/sho3la/GPUGemsVolumeRendering, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Translucent Volume Rendering and Procedural Modeling, https://courses.cs.duke.edu/spring03/cps296.8/papers/kniss_volumeshading02.pdf, fetched 2026-10-26
[S3] GPU Gems ch39, Volume rendering techniques, https://developer.nvidia.com/sites/all/modules/custom/gpugems/books/GPUGems/gpugems_ch39.html, fetched 2026-10-29
