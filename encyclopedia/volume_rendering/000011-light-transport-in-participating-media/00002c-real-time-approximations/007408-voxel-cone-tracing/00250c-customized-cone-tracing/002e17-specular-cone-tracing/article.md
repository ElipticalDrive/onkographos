# Specular Cone Tracing

Also called: Roughness-Based Cone Tracing

## Overview
Specular Cone Tracing calculates indirect specular light using cone tracing [S1, unofficial]. The cone diameter is dynamically scaled by the surface roughness parameter from Physically Based Rendering (PBR) materials [S1, unofficial]. It differs from standard cone tracing by explicitly linking cone width to microfacet roughness, ensuring smooth surfaces use narrow cones for sharp reflections and rough surfaces use wide cones to emulate light spreading [S1, unofficial].

## How it works
**Inputs:** Surface position, surface normal ($N$), incoming camera direction ($I$), surface roughness ($\alpha$), and a precomputed voxel grid [S1, unofficial][S2, unofficial].
**Outputs:** Indirect specular radiance contribution [S1, unofficial].

**Data Structures:**
*   **Cone:** Defined by origin (surface position), direction (reflected view vector), and aperture angle ($\theta$) [S1, unofficial][S2, unofficial].
*   **Voxel Grid:** 3D texture storing light transport information [S2, unofficial].

**Steps:**
1.  **Calculate Reflected Direction:** Compute the reflection vector $R$ from the surface normal $N$ and incoming camera direction $I$ [S1, unofficial].
    $$ R = \text{reflect}(I, N) $$
    [S1, unofficial]

2.  **Determine Cone Aperture:** Calculate the cone aperture angle $\theta$ based on the surface roughness $\alpha$ [S2, unofficial]. For a completely smooth surface, the cone diameter is approximately $1^\circ$ of the hemisphere [S1, unofficial]. For a completely rough surface, the diameter increases up to a maximum of $180^\circ$ coverage of the hemisphere [S1, unofficial]. Higher roughness yields a higher aperture [S2, unofficial]. The exact interpolation function between $1^\circ$ and $180^\circ$ is not specified in the sources [G].

3.  **Cast Cone:** Cast a cone originating from the surface position in the direction $R$ with aperture $\theta$ into the voxel grid [S2, unofficial].

4.  **Trace and Accumulate:** Perform cone marching through the voxel grid to sample indirect light [S2, unofficial]. The accumulated radiance is the indirect specular radiance [S1, unofficial].
    $$ \text{Indirect Specular Radiance} = \text{cone trace}(\text{cone Width}, \text{surfacePosition}, R) $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def specular_cone_tracing(surface_pos, normal, view_dir, roughness, voxel_grid, max_steps=32, step_size=0.01):
    # 1. Calculate reflected direction
    dot_val = dot(view_dir, normal)
    reflected_dir = view_dir - 2.0 * dot_val * normal
    
    # 2. Determine cone aperture based on roughness
    min_aperture_deg = 1.0
    max_aperture_deg = 180.0
    # Exact interpolation not specified in sources [G]
    aperture_deg = min_aperture_deg + roughness * (max_aperture_deg - min_aperture_deg)
    
    # 3. Cast cone and trace
    radiance = vec3(0.0)
    for i in range(max_steps):
        # March along the cone axis
        current_pos = surface_pos + i * step_size * reflected_dir
        # Cone radius scales linearly with distance and aperture
        cone_radius = i * step_size * tan(radians(aperture_deg / 2.0))
        # Standard 3D texture lookup with mip-level selection based on cone radius [G]
        voxel_sample = voxel_grid.sample(current_pos, cone_radius)
        radiance += voxel_sample
        # Early exit if voxel is empty (standard VCT optimization) [G]
        if voxel_sample == vec3(0.0):
            break
    return radiance
```

**Edge Cases and Pitfalls:**
*   **Smooth Surfaces:** Small apertures require more marching steps to cover the same volume, increasing computational cost [S2, unofficial].
*   **Rough Surfaces:** Large apertures sample a larger area, which may cause blurring or loss of detail if the voxel resolution is insufficient [G].
*   **Degenerate Input:** If the normal or view direction are not normalized, the reflection vector will be incorrect [G].

## Subtopics

### [Multi-Cone Shading](5176-multi-cone-shading.md)
Uses multiple cones per pixel to reduce noise and improve accuracy. Choose when visual fidelity outweighs the increased sampling cost.

### [Diffuse Cone Distribution](5677-diffuse-cone-distribution.md)
Applies cone tracing to diffuse lighting, often with random rotation to reduce blockiness. Choose for general indirect diffuse illumination.

### [Ambient Occlusion via Cone Tracing](6042-ambient-occlusion-via-cone-tracing.md)
Uses cone tracing to estimate occlusion factors. Choose when shadowing and contact hardening are prioritized over color bleeding.

### [CVCT Cascade Light Sampling & Blending](13876-cvct-cascade-light-sampling-blending.md)
Combines cone tracing with cascade techniques for varying resolutions. Choose for large scenes requiring multi-resolution light transport.

### [Indirect Diffuse Light and Ambient Occlusion Calculation](22793-indirect-diffuse-light-and-ambient-occlusion-calculation.md)
General method for combining indirect diffuse and AO. Choose when a unified lighting pass is required.

### Sparse Voxel Octree Global Illumination
A real-time global illumination solution using voxel based representations, developed by Epic Games [S3]. Raytracing and its variants (e.g. path tracing) are the primary starting point for today’s global illumination rendering solutions [S3].

## Operating characteristics
*   **Time Complexity:** Depends on the number of marching steps. Smooth surfaces (small cones) require more steps to traverse the same distance, making them more expensive to calculate [S2, unofficial]. Rough surfaces (large cones) may require fewer steps but sample a larger area [S2, unofficial].
*   **Memory Complexity:** Depends on the voxel grid resolution and the number of bounces [G].
*   **Strengths:** Efficiently approximates indirect specular lighting in real-time; integrates naturally with PBR roughness parameters [G].
*   **Limitations:** Can be noisy with few cones; smooth surfaces are computationally expensive; accuracy depends on voxel resolution [G].
*   **When to Use:** Real-time rendering where indirect specular lighting is desired and performance constraints allow for variable cost based on roughness [G].
*   **When Not to Use:** Offline rendering requiring high accuracy; scenes with extremely smooth surfaces where the cost of small cones is prohibitive [G].

## Background
Specular Cone Tracing is part of the Voxel Cone Tracing (VCT) technique, which was developed for real-time global illumination [G]. The specific application of roughness-based cone aperture for specular lighting is described in evaluations of VCT for real-time applications [S1, unofficial] and in reports on VCT implementations [S2, unofficial]. It builds on the standard VCT framework by adapting the cone tracing step to handle specular reflections differently from diffuse lighting [S1, unofficial].

## Sources
[S1] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S2] Voxel Cone Tracing - GitHub, https://raw.githubusercontent.com/righier/gidemo/master/report.pdf, fetched 2026-10-27 (unofficial)
[S3] Simplified voxel based visualization, https://ojs.uni-miskolc.hu/index.php/psaie/article/view/3824, fetched 2026-10-31
