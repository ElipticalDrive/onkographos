# Shadow Casting Algorithm

Also called: cast shadows algorithm

## Overview
The Shadow Casting Algorithm computes illumination in a volumetric dataset by projecting light or texture through the medium to determine shadowed regions [S1, unofficial]. It handles mixtures of geometric and volumetric data by treating the volume as a medium through which light information is cast [S1, unofficial]. Unlike standard ray marching which samples the volume along the view ray for lighting, this method pre-computes light attenuation through a 3D grid using successive resampling steps, distinguishing it from sibling methods like Soft Shadow Ray Marching [S1, unofficial][S2].

## How it works
The algorithm operates by calculating the total light intensity reaching each voxel in a 3D grid, accounting for attenuation by both the volume itself and embedded geometric objects [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset (voxel array), geometric primitives (e.g., polygons or 2D profiles), and light source definitions (position, intensity, optional texture) [S1, unofficial][G].
*   **Output:** An array of total voxel colors/intensities, where each voxel value represents the accumulated light after shadowing [S1, unofficial].

**Data Structures:**
*   **Voxel Array:** A 3D grid storing initial light strengths or accumulated intensity values [S1, unofficial].
*   **Geometric Data:** Polygonal meshes or 2D profiles loaded into the array of initial light strengths for shadow casting [S1, unofficial].

**Steps:**
1.  **Initialization:** Initialize the voxel array with light intensities. If projecting a texture, assign high-intensity source values from a texture containing a filtered rectangular grid [S1, unofficial].
2.  **Geometric Loading:** Load geometric objects (e.g., 2D profiles) into the array of initial light strengths. For extruded profiles, assign all voxels in the volumetric data a slightly non-zero opacity to simulate a medium like dust [S1, unofficial].
3.  **Resampling and Scan-Conversion:** Perform 3D scan-conversion of the geometric primitives onto the voxel grid. The standard implementation performs three successive resampling steps during shadow calculation [S1, unofficial].
4.  **Optimization:** To yield crisper shadows, reorganize the order of operations to eliminate one of the three resampling steps [S1, unofficial].
5.  **Final Output:** Return the array of total voxel colors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shadow_casting_algorithm(volume_shape, geometry, light_source, use_texture=False, texture_grid=None, medium_opacity=1e-4):
    # Initialize voxel array with light strengths
    voxel_array = [0.0] * (volume_shape[0] * volume_shape[1] * volume_shape[2])
    if use_texture and texture_grid is not None:
        # Assign high-intensity source values from a filtered rectangular grid texture
        for i in range(len(voxel_array)):
            voxel_array[i] = texture_grid[i % len(texture_grid)]
    else:
        # Assign base light intensities
        for i in range(len(voxel_array)):
            voxel_array[i] = light_source.intensity

    # Load geometric objects into the initial light strengths array
    # (Source does not specify the exact geometric loading routine)
    # voxel_array = load_geometry_into_light_array(voxel_array, geometry, volume_shape)

    # Assign slightly non-zero opacity to voxels if simulating a medium (e.g., dust)
    if medium_opacity > 0:
        for i in range(len(voxel_array)):
            voxel_array[i] *= medium_opacity

    # Perform 3D scan-conversion and shadow casting
    # Standard implementation uses 3 successive resampling steps
    for step in range(3):
        # Tri-linear interpolation causes blurring during 3D scan-conversion
        voxel_array = tri_linear_resample_3d(voxel_array, geometry, volume_shape)

    # Optimization: Reorder operations to eliminate one resampling step for crisper shadows
    # (Implementation detail omitted; source suggests reordering operations)
    # voxel_array = optimized_shadow_pass(voxel_array, geometry, volume_shape)

    return voxel_array

def tri_linear_resample_3d(data, geometry, shape):
    # Performs 3D scan-conversion using tri-linear interpolation
    # (Standard tri-linear interpolation routine)
    return data
```

**Parameters:**
*   **Resampling Filter:** Tri-linear interpolation is commonly used but causes blurring [S1, unofficial]. A better filter would reduce the amount of blurring required during 3D scan-conversion, yielding sharper polygonal edges [S1, unofficial].
*   **Opacity:** For extruded profile rendering, voxels are assigned a "slightly non-zero opacity" [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Blurring:** Frequent tri-linear interpolation during 3D scan-conversion leads to excessive blurring of shadow edges [S1, unofficial].
*   **Performance:** Adding shadows roughly doubles the time required to compute the array of total voxel colors [S1, unofficial]. However, if lighting and data are fixed and only the observer moves (with no specular highlights), the frame generation time for a rotation sequence is not affected by the shadow calculation [S1, unofficial].
*   **Texture Projection Cost:** Adding textures to embedded polygons increases image generation time by roughly 50%, depending on the number and size of textured polygons [S1, unofficial].

## Subtopics

### [Texture Projection](2002-texture-projection.md)
Texture projection is a texturing method that projects textures through space onto volumetrically defined objects by extending the shadow-casting algorithm, thereby avoiding the difficulty of knowing where defining surfaces lie. It solves the problem of wrapping textures around volumetric objects, which is hard because it requires explicit knowledge of the object's boundary surfaces. Unlike methods that require explicit surface extraction, this approach treats the volume as a medium through which texture information is cast, similar to how light casts shadows.

### Extruded 2D Profile Rendering via Shadow Casting
A strategy to render geometric objects defined by extrusion of 2D profiles using the shadow casting algorithm to simulate volumetric light shafts [S1, unofficial]. The 2D profile geometry is loaded into the array of initial light strengths, and all voxels in the volumetric data are assigned a slightly non-zero opacity to render the effect of sculpted shafts of light passing through a dust-filled room [S1, unofficial]. If the beam is assumed to pass through the volumetric data without attenuation, it can be rendered without a separate shadow pass and without the accompanying 3D representation [S1, unofficial].

### Brute Force Ray Marcher Baseline
A comparison algorithm consisting of a simple ray marcher that uses shadow maps for visibility queries [S2]. As a cache coherence optimization, the shadow map used for visibility tests is laid out in 8x8 blocks such that texels in each block are scanned in Z-order curve [S2]. This method is used to benchmark the performance of hierarchical volumetric shadow algorithms [S2].

### Shadow Map Depth Slicing
A technique to visualize minute details in volumetric shadows by dividing the shadow map depth into slices [S3, unofficial]. The optimal slice count is between 10 and 20; visual changes are visible up to 20 slices, but further slices (50, 100) produce no appreciable difference [S3, unofficial]. The frame time barely increases with the depth slice count, making higher slice counts computationally cheap [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Adding shadows roughly doubles the time required to compute the array of total voxel colors [S1, unofficial]. However, for fixed lighting and data with a moving observer and no specular highlights, the frame generation time in a rotation sequence is unaffected by the shadow calculation [S1, unofficial].
*   **Memory Complexity:** Requires storage for the voxel array and geometric data structures [G]. A separate hierarchical data structure for polygonal data could speed up the hybrid ray tracer but increases memory usage [S1, unofficial].
*   **Strengths:** Capable of handling mixtures of geometric and volumetric data; produces images free from aliasing artifacts [S1, unofficial].
*   **Limitations:** Excessive blurring from tri-linear interpolation; computational cost of multiple resampling steps [S1, unofficial].
*   **When to Use:** When rendering scenes with both explicit geometric occluders and volumetric media, particularly for applications like radiation treatment planning visualization [S1, unofficial].

## Background
The Shadow Casting Algorithm was developed in the context of rendering mixtures of geometric and volumetric data, with foundational work described in the report "Rendering Mixtures of Geometric and Volumetric Data" [S1, unofficial]. The technique was applied to problems such as radiation treatment planning, utilizing CT scans and electron density maps [S1, unofficial]. It is often compared against brute force ray marchers using shadow maps [S2] and depth-slicing techniques for particle rendering [S3, unofficial].

## Sources
[S1] DTIC ADA208085: Rendering Mixtures of Geometric and Volumetric Data, https://archive.org/details/DTIC_ADA208085, fetched 2026-10-26 (unofficial)
[S2] A hierarchical volumetric shadow algorithm for single scattering, https://doi.org/10.1145/1866158.1866200, fetched 2026-11-03
[S3] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
