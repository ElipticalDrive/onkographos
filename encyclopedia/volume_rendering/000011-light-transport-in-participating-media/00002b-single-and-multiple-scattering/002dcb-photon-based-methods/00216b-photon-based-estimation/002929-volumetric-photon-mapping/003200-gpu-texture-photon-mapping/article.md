# GPU Texture Photon Mapping
Also called: Czuczor et al. GPU Texture Photon Mapping
## Overview
GPU Texture Photon Mapping is a photon-based estimation method that accelerates the photon gathering stage by storing photon collision information in GPU texture memory and utilizing hardware texture filtering to replace conventional KD-tree nearby-seeking [S1]. It is distinct from its siblings because it trades explicit spatial neighbor searching for the speed of texture interpolation, but it is limited to surface rendering and is not effective for volume rendering [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of photons emitted from light sources, where each photon carries position, direction, and energy [G].
*   **Output:** Surface radiance estimated by gathering nearby photons via texture filtering [S1].

**Data Structures:**
*   **GPU Texture:** GPU texture memory stores photon collision information [S1].

**Steps:**
1.  **Photon Emission:** Photons are emitted from light sources and traced through the scene [G].
2.  **Texture Storage:** The recorded photon collision information is stored into GPU texture memory [S1].
3.  **Rendering Pass:** During the rendering pass, for each surface point being shaded, the algorithm samples the GPU texture around the point's location [S1].
4.  **Texture Filtering:** Instead of performing a K-nearest neighbor search using a KD-tree, the method uses hardware texture filtering (e.g., bilinear or trilinear interpolation) to gather contributions from nearby photons stored in the texture [S1].
5.  **Radiance Estimation:** The filtered texture values are used to estimate the radiance at the surface point [G].

**Parameters:**
*   **Texture Resolution:** Not given in the sources [S1].
*   **Filter Kernel:** The specific type of texture filtering is not specified, though hardware filtering is implied [S1].

**Edge Cases and Pitfalls:**
*   **Surface Only:** The method is only effective for surface rendering. It is not suitable for volume rendering (participating media) [S1].
*   **Accuracy vs. Speed:** Using texture filtering approximates the nearest-neighbor search, which may introduce smoothing artifacts or inaccuracies compared to exact KD-tree searches [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_texture_photon_mapping(photon_data, shading_points, scene_bounds, texture_res):
    """
    photon_data: List of dicts with keys 'position', 'energy', 'direction'
    shading_points: List of 3D coordinates on surfaces to shade
    scene_bounds: Tuple of (min_x, min_y, min_z, max_x, max_y, max_z)
    texture_res: 3D tuple (res_x, res_y, res_z) for GPU texture dimensions (Not given in the sources) [G]
    """
    tex_x, tex_y, tex_z = texture_res
    # Initialize texture with zeros
    texture = [[[0.0] * tex_z for _ in range(tex_y)] for _ in range(tex_x)]

    # Step 1: Store photon collision information in GPU texture memory [S1]
    for photon in photon_data:
        pos = photon['position']
        # Map 3D position to texture coordinates [0, 1]
        u = max(0.0, min(1.0, (pos[0] - scene_bounds[0]) / (scene_bounds[3] - scene_bounds[0])))
        v = max(0.0, min(1.0, (pos[1] - scene_bounds[1]) / (scene_bounds[4] - scene_bounds[1])))
        w = max(0.0, min(1.0, (pos[2] - scene_bounds[2]) / (scene_bounds[5] - scene_bounds[2])))
        # Quantize to texture indices
        tx = int(u * (tex_x - 1))
        ty = int(v * (tex_y - 1))
        tz = int(w * (tex_z - 1))
        # Accumulate photon energy in the texture cell
        texture[tx][ty][tz] += photon['energy']

    # Step 2: Gather photons via texture filtering during rendering pass [S1]
    radiance_estimates = []
    for point in shading_points:
        pos = point
        u = max(0.0, min(1.0, (pos[0] - scene_bounds[0]) / (scene_bounds[3] - scene_bounds[0])))
        v = max(0.0, min(1.0, (pos[1] - scene_bounds[1]) / (scene_bounds[4] - scene_bounds[1])))
        w = max(0.0, min(1.0, (pos[2] - scene_bounds[2]) / (scene_bounds[5] - scene_bounds[2])))
        # Hardware texture filtering (e.g., trilinear interpolation) approximates nearby photons [S1]
        # Simulated filtering: average of 8 surrounding voxels
        ix, iy, iz = int(u * (tex_x - 1)), int(v * (tex_y - 1)), int(w * (tex_z - 1))
        gathered = 0.0
        count = 0
        for dx in range(2):
            for dy in range(2):
                for dz in range(2):
                    nx, ny, nz = min(ix + dx, tex_x - 1), min(iy + dy, tex_y - 1), min(iz + dz, tex_z - 1)
                    gathered += texture[nx][ny][nz]
                    count += 1
        radiance_estimates.append(gathered / count)

    return radiance_estimates
```
## Subtopics

### [Voxel Adaptation for Photon Mapping](22441-voxel-adaptation-for-photon-mapping.md)
Voxel Adaptation for Photon Mapping adapts photon mapping for real-time voxel raytracing by decoupling photon gathering from the rendering pass, storing indirect lighting data per-voxel to eliminate per-ray gathering overhead during trace. It differs from standard photon mapping by replacing kd-tree photon storage with a uniform grid and moving the gathering step to an offline pass, trading off estimation accuracy for real-time performance.

## Operating characteristics
*   **Time Complexity:** The photon gathering step is accelerated by using texture filtering, which is generally faster than KD-tree nearest neighbor searches [S1]. The exact complexity is not specified in the sources [S1].
*   **Memory Complexity:** Requires GPU texture memory to store photon collision information [S1].
*   **Performance:** Designed for real-time rendering on surfaces [S1].
*   **Strengths:** Fast photon gathering due to hardware texture filtering; avoids KD-tree construction overhead [S1].
*   **Limitations:** Only effective for surface rendering; not suitable for volume rendering; potential loss of accuracy due to texture filtering approximation [S1].
*   **When to use:** Real-time surface rendering where speed is prioritized over exact photon gathering accuracy [S1].
*   **When not to use:** Volume rendering or participating media; scenes requiring high-accuracy photon gathering [S1].
## Background
The method was proposed by Czuczor et al. [S1]. It is part of the evolution of photon mapping techniques aimed at improving performance, following earlier work by Havran et al. on reverse photon mapping [S1]. It contrasts with real-time KD-tree approaches by Zhou et al. [S1] and hierarchical methods by Spencer and Jones [S1].
## Sources
[S1] Real-time volume rendering for three-dimensional fetal ultrasound using volumetric photon mapping., https://doi.org/10.1186/s42492-024-00177-4, fetched 2026-10-26
