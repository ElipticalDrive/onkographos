# Cone Traced Reflections
## Overview
Cone Traced Reflections approximates indirect specular lighting by tracing cones through a voxelized scene representation, adapting the cone aperture and step size based on material roughness [S1, unofficial][S2, unofficial]. It differs from diffuse cone tracing by using a narrower cone for smooth surfaces to preserve mirror-like clarity, and widening the cone for rough surfaces to simulate diffuse scattering [S2, unofficial]. The method is recommended as a fallback when screen-space reflections are unavailable [S1, unofficial].

## How it works
The method extends the diffuse voxel cone tracing pipeline by modifying cone sampling parameters to account for material specular properties [S1, unofficial]. It assumes a pre-existing voxelized scene representation and material roughness data [G].

**Inputs:**
*   Voxel grid data (diffuse and/or specular channels) [S1, unofficial].
*   Surface position ($P$), view direction ($V$), and surface normal ($N$) [G].
*   Material roughness ($\alpha$), typically from a PBR material texture [S2, unofficial].
*   Voxel grid resolution ($R$) and maximum tracing depth [G].

**Outputs:**
*   Indirect specular radiance ($L_{spec}$) at the surface point [G].

**Data Structures:**
*   **Voxel Grid:** A 3D texture or sparse structure storing radiance. For reflections, a separate or distinct channel from diffuse GI is recommended to allow independent resolution and update frequencies [S1, unofficial].
*   **Material Properties:** Roughness value $\alpha \in [0, 1]$ [S2, unofficial].

**Algorithm Steps:**

1.  **Reflect View Direction:** Calculate the reflected view direction $R_{dir}$ using the surface normal $N$ and view direction $V$:
    $$ R_{dir} = \text{reflect}(V, N) = 2(N \cdot V)N - V $$
    [S2, unofficial]

2.  **Determine Cone Aperture:** Calculate the angular aperture of the cone based on the material roughness $\alpha$. For smooth surfaces (low $\alpha$), the cone aperture is small, approximating a ray. For rough surfaces (high $\alpha$), the cone aperture widens, approaching the size used for diffuse cone tracing. The exact mapping from $\alpha$ to aperture angle $\theta$ is not explicitly defined in the sources, but it is described as a variable control for clarity [S2, unofficial].

3.  **Cone Tracing Loop:** Trace the cone through the voxel grid starting from $P$ in direction $R_{dir}$. Adjust the step size along mip levels based on surface roughness [S1, unofficial]. For smooth surfaces, keep the mip level increasing to minimum. For rough surfaces, the cone size approaches the diffuse cone tracing size, allowing faster progression to higher mip levels [S1, unofficial].

4.  **Finalize:** Return the accumulated $L_{spec}$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_cone_reflection(origin, view_dir, normal, roughness, max_mip_levels, max_steps):
    # Reflect view direction about surface normal
    reflected_dir = normalize(2.0 * dot(normal, view_dir) * normal - view_dir)
    
    accumulated_radiance = vec3(0.0)
    current_pos = origin
    current_mip = 0
    step_size = 1.0  # Normalized step size per iteration
    
    for _ in range(max_steps):
        # Sample voxel grid at current position and mip level
        # [G] Standard 3D texture lookup or sparse octree traversal
        accumulated_radiance += sample_voxel_grid(current_pos, current_mip)
        
        # Advance position along reflected direction
        current_pos += reflected_dir * step_size
        
        # Adjust mip level based on roughness [S1, unofficial]
        # Smooth surfaces: keep mip level increasing to minimum (slow progression)
        # Rough surfaces: approach diffuse cone tracing size (fast progression)
        if roughness < 0.5:
            # Smooth: advance mip only after traversing multiple base steps
            if length(current_pos - origin) > (current_mip + 1) * 2.0:
                current_mip = min(current_mip + 1, max_mip_levels)
        else:
            # Rough: advance mip more frequently
            if length(current_pos - origin) > (current_mip + 1) * 1.0:
                current_mip = min(current_mip + 1, max_mip_levels)
                
        # Check bounds
        # [G] Standard boundary check for the voxel grid
        if not in_grid_bounds(current_pos):
            break
            
    return accumulated_radiance
```

**Edge Cases and Pitfalls:**
*   **Resolution:** The voxel grid resolution for reflections may need to be finer than that used for diffuse GI to avoid blurry or aliased reflections [S1, unofficial].
*   **Memory:** Using separate voxel data for diffuse and specular reflections increases the memory footprint [S1, unofficial].
*   **Update Frequency:** To optimize performance, diffuse and specular voxel data can be updated on alternating frames (e.g., diffuse on even frames, specular on odd frames) [S1, unofficial].
*   **Fallback:** This method should be used as a fallback to Screen Space Reflections (SSR) if SSR is available, as SSR provides more accurate results for visible surfaces [S1, unofficial].

## Subtopics

### Voxel Cone Tracing Indirect Specular Illumination
This is the specific application of cone tracing for indirect specular lighting [S2, unofficial]. It uses a smaller specular cone in the viewing direction reflected about the normal, with an aperture based on PBR material roughness [S2, unofficial]. A smaller cone creates clearer, mirror-like reflections for reflective materials, while a wider cone simulates diffuse scattering for rougher materials [S2, unofficial]. The aperture is a variable based on material roughness, controlling the clarity of the mirrored reflection [S2, unofficial].

### Mark's Cone Tracing
A method that traces circular frustums [S3, unofficial]. It is efficient for generating glossy reflections and shadows and can eliminate artifact problems [S3, unofficial]. This method is more expensive than previous methods [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Requires storing the voxel grid. Using separate voxel data for diffuse and specular reflections increases the memory footprint [S1, unofficial].
*   **Performance:** Works on fast GPUs and has been used in games like *Rise of Tomb Raider* (for voxel AO) and *The Tomorrow Children* on consoles with aggressive optimization [S1, unofficial].
*   **Strengths:** Provides view-independent indirect specular lighting, handles rough materials well, and can be optimized with sparse voxel structures and update frequency changes [S1, unofficial].
*   **Limitations:** Requires a voxelized scene representation, which can be memory-intensive. Reflections may be blurry if the voxel grid resolution is too low [S1, unofficial]. Not as accurate as SSR for visible surfaces [S1, unofficial]. Mark's variant is more expensive [S3, unofficial].
*   **When to use:** When view-independent indirect specular lighting is needed and SSR is not sufficient or available [S1, unofficial].
*   **When not to use:** When high-fidelity reflections are required and SSR is available, or when memory constraints are tight [S1, unofficial].

## Background
Cone Traced Reflections is part of the Voxel Cone Tracing technique for real-time global illumination [S1, unofficial]. It was developed as an extension of diffuse voxel cone tracing to handle specular reflections [S1, unofficial]. The technique is discussed in the context of real-time applications and has been used in commercial games [S1, unofficial]. The specific details on roughness-based aperture adjustment are attributed to PBR material properties [S2, unofficial]. Mark's Cone Tracing was presented by Mark [10] as an efficient method for glossy reflections and shadows using circular frustums [S3, unofficial].

## Sources
[S1] Voxel-based Global Illumination – Wicked Engine, https://turanszkij.wordpress.com/2017/08/30/voxel-based-global-illumination/, fetched 2026-10-28 (unofficial)
[S2] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S3] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
