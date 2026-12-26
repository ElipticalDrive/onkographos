# Specular Radiance Calculation

Also called: Direct Specular Radiance, Indirect Specular Radiance via Cone Tracing, Specular Lighting

## Overview
Calculates specular radiance that depends on camera position and surface reflection, computed in real-time rather than precomputed because it is view-dependent [S1, unofficial]. It consists of indirect specular radiance via cone tracing and direct specular radiance [S1, unofficial].

## How it works
**Inputs:**
*   $I$: Incoming camera direction vector (view direction) [S1, unofficial].
*   $N$: Surface normal vector [S1, unofficial].
*   $cone\ Width$: Diameter of the cone used for tracing, determined by surface roughness [S1, unofficial].
*   $surfacePosition$: 3D position of the surface fragment [S1, unofficial].
*   $visibility$: Shadowing/occlusion factor [S1, unofficial].

**Outputs:**
*   Specular radiance components (direct and indirect) [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**

1.  **Compute Reflection Direction:**
    Calculate the direction in which light would reflect off the surface.
    $$ \text{Reflect Direction} = \text{normalize}(I - 2.0 \cdot \text{dot}(N, I) \cdot N) $$
    Where $I$ is the incoming camera direction and $N$ is the surface normal [S1, unofficial].

2.  **Calculate Indirect Specular Radiance:**
    Use cone tracing to sample the environment for indirect lighting. The cone width is determined by the surface roughness.
    $$ \text{Indirect Specular Radiance} = \text{cone trace}(\text{cone Width}, \text{surfacePosition}, \text{Reflect Direction}) $$
    The cone tracing expands the cone radius as the ray marches forward, sampling the voxel hierarchy [S1, unofficial].

3.  **Calculate Direct Specular Radiance:**
    Compute direct lighting using a geometry term dependent on the camera's point of view hitting the surface and the light's direction, scaled by PBR shininess [S1, unofficial].
    $$ \text{Direct Specular Radiance} = \text{visibility} \cdot \max(0, \text{dot}(\text{reflectDir}, \text{light direction})) $$

4.  **Combine:**
    Sum direct and indirect components. In deferred rendering implementations, an `IndirectSpecularModifier` scalar multiplier is applied to the indirect component [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cone_trace(start, direction, cone_half_angle, max_steps=100):
    distance = 0.0
    radiance = 0.0
    occlusion = 0.0
    theta = cone_half_angle
    for _ in range(max_steps):
        if occlusion >= 1.0:
            break
        pos = start + direction * distance
        distance = distance + 2.0 * tan(theta / 2.0) * distance
        lod_level = log2(distance)
        sample = sample_voxels(pos, lod_level)  # [G] Standard trilinear/bilinear voxel lookup
        radiance = radiance + sample * (1.0 - occlusion)
        occlusion = occlusion + (1.0 - occlusion) * sample  # Fixed typo from source "radiance occlusion"
    return radiance
```

**Parameters:**
*   **Cone Width:** Scales with roughness. For a completely smooth surface, the cone diameter is close to $1^\circ$ of the hemisphere. It increases with roughness up to a maximum of $180^\circ$ coverage [S1, unofficial].
*   **IndirectSpecularModifier:** Scalar multiplier applied to the indirect specular pixel radiance [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **View Dependence:** Cannot be precomputed in a voxel texture; must be calculated in real-time [S1, unofficial].
*   **Roughness Mapping:** The cone diameter must correctly map to surface roughness to emulate light scattering on uneven surfaces [S1, unofficial].
*   **Precision:** Cone tracing requires careful handling of LOD levels and distance accumulation to avoid artifacts in the voxel texture [S1, unofficial].

## Subtopics

### Indirect Specular Pass
A specific rendering pass implementation detail where indirect specular radiance is computed separately [S2, unofficial]. It involves sampling the camera depth texture at current UV coordinates using a point clamp sampler, extracting the red channel, and converting it to linear 0-1 range [S2, unofficial]. Fragments with depth $\ge 1.0$ are discarded [S2, unofficial]. Lighting data is constructed from the input UV and depth, the indirect specular pixel radiance is computed, and multiplied by `IndirectSpecularModifier` [S2, unofficial].

## Operating characteristics
*   **Performance:** Evaluated by timing the overall program and each main function (rendering, light calculation, voxelization) for each different voxel texture size used [S1, unofficial].
*   **Strengths:** Provides accurate, view-dependent specular highlights for volumetric scenes using real-time cone tracing [S1, unofficial].
*   **Limitations:** Computationally expensive due to real-time cone tracing and cannot be precomputed [S1, unofficial].

## Background
Originated in the context of Voxel Cone Tracing for real-time applications, specifically for calculating specular radiance in voxel-based global illumination [S1, unofficial]. The method relies on the principle that specular reflections are view-dependent and thus require real-time calculation using reflection vectors and cone tracing through the voxel hierarchy [S1, unofficial].

## Sources
[S1] Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S2] Looooong/Unity-SRP-VXGI, https://github.com/Looooong/Unity-SRP-VXGI, fetched 2026-10-28 (unofficial)
