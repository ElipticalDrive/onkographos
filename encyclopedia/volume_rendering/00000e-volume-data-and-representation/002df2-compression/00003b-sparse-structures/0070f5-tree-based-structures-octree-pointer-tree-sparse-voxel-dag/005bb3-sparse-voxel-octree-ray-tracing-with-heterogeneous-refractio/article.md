# Sparse Voxel Octree Ray Tracing with Heterogeneous Refraction

Also called: Real-time GPU Ray Tracing with Volumetric Effects

## Overview
A real-time GPU ray tracing method that represents volumes as a sparse voxel octree and bends light through see-through objects with spatially varying indices of refraction [S1, unofficial]. It differs from standard sparse voxel renderers by storing per-voxel index of refraction and reflectivity, enabling heterogeneous refraction where light bends at every voxel boundary with a different IOR, rather than treating the volume as a homogeneous medium [S1, unofficial].

## How it works
**Inputs:** A sparse voxel octree representing scene geometry and volume properties, camera parameters, and light sources (position, direction, intensity, attenuation coefficients) [S1, unofficial].
**Outputs:** A rendered image written directly to an OpenGL texture [S1, unofficial].

**Data Structures:**
*   **Sparse Voxel Octree:** A hierarchical subdivision of the 3D domain where empty space is never stored [S1, unofficial]. The maximum supported resolution is $2048^3$ [S1, unofficial]. A typical depth for quick generation is ~8 [S1, unofficial].
*   **Voxel Attachment:** Stored at leaf nodes, packed into 12 bytes containing colour, normal, reflectivity, and index of refraction (IOR) [S1, unofficial]. The exact bit-packing layout for the 12 bytes is not given in the sources [G].

**Algorithm Steps:**
1.  **Scene Conversion:** Convert the scene mesh into a sparse voxel octree using a voxelisation tool; empty space is never stored [S1, unofficial].
2.  **Thread Assignment:** Assign one CUDA thread per pixel [S1, unofficial].
3.  **Primary Ray Casting:** Cast the primary ray through the octree using the Laine & Karras traversal algorithm, which skips empty space efficiently and ensures each voxel is visited at most once [S1, unofficial].
4.  **Voxel Lookup:** Upon hitting a voxel, look up the voxel attachment (colour, normal, reflectivity, IOR) [S1, unofficial].
5.  **Lighting Calculation:** Calculate direct lighting including ambient, diffuse, and specular components [S1, unofficial].
6.  **Shadow Rays:** For each light source, cast a shadow ray with attenuation and a spotlight cone check [S1, unofficial].
7.  **Heterogeneous Refraction:** If the voxel is see-through, bend the ray using Snell's law and step through the volume, re-bending at each voxel boundary with the new IOR [S1, unofficial].
8.  **Output:** Write the final color directly to an OpenGL texture [S1, unofficial].

**Formulas:**
*   Point light attenuation: $\text{attenuation} = \frac{1.0}{\text{light.constant\_att} + \text{light.linear\_att} \cdot d + \text{light.quadratic\_att} \cdot d^2}$, where $d$ is the light distance [S1, unofficial].
*   Spotlight cone check: $\text{clampedCosine} = \max(0.0, \text{dot}(\text{light\_dir}, \text{normalize}(\text{light.direction})))$; if $\text{clampedCosine} < \cos(\text{light.cutoff})$, attenuation is $0.0$; otherwise, $\text{attenuation} \leftarrow \text{attenuation} \cdot \text{clampedCosine}^{\text{light.exponent}}$ [S1, unofficial].
*   Shadow ray origin outset: $\text{light\_ray.origin} = \text{hit\_pos} + \text{light\_ray.direction} \cdot \sqrt{10} \cdot 2^{-\text{hit\_scale}}$, where $\text{hit\_scale}$ relates to the voxel size at the hit point [S1, unofficial].
*   Reflection vector: $\text{reflected\_dir} = \text{normalize}(\text{norm} \cdot (2.0 \cdot \text{dot}(\text{dir}, \text{norm})) - \text{dir})$ [S1, unofficial].

**Parameters:**
*   `MAX_REFLECTION_ITERATIONS`: 0 (limits recursive reflection bounces to zero in the current implementation) [S1, unofficial].
*   Octree Depth: ~8 for quick generation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Self-Shadowing Artifacts:** Because voxels are cubes, smooth spheres may exhibit dark speckles due to self-shadowing; this is fixed by making rays aware of surface normals at a performance cost [S1, unofficial].
*   **Warp Divergence:** One thread per pixel causes warp divergence when rays have different traversal costs (e.g., translucency) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_pixel(pixel_x, pixel_y, camera, octree, lights):
    ray = camera.cast_ray(pixel_x, pixel_y)
    color = vec3(0.0)
    # Step 3: Primary ray traversal via Laine & Karras
    hit = laine_karras_traverse(ray.origin, ray.direction, octree)
    if hit is not None:
        attachment = octree.get_attachment(hit.voxel)
        # Step 5: Lighting calculation
        color = ambient + diffuse + specular
        # Step 6: Shadow rays
        for light in lights:
            outset = sqrt(10.0) * exp2(-hit.scale)
            shadow_ray = Ray(hit.pos + ray.direction * outset, light.direction)
            if not octree.intersects(shadow_ray):
                att = 1.0 / (light.constant_att + light.linear_att * light.distance + light.quadratic_att * light.distance**2)
                cos_val = max(0.0, dot(normalize(light.direction), normalize(light.direction)))
                if cos_val < cos(light.cutoff):
                    att = 0.0
                else:
                    att *= cos_val**light.exponent
                color += light.intensity * att
        # Step 7: Heterogeneous refraction
        if attachment.is_seethrough:
            dir = refract(ray.direction, attachment.normal, attachment.ior)
            pos = hit.pos + dir * epsilon
            while octree.contains(pos):
                next_hit = laine_karras_traverse(pos, dir, octree)
                if next_hit is None: break
                next_att = octree.get_attachment(next_hit.voxel)
                dir = refract(dir, next_att.normal, next_att.ior)
                pos = next_hit.pos + dir * epsilon
                color += next_att.colour
    return color
```

## Operating characteristics
*   **Time Complexity:** Frame rate halves every time pixel count doubles past 1024x1024 [S1, unofficial]. Octree scaling is efficient: each resolution step up (8x voxels) costs ~15% frame rate [S1, unofficial].
*   **Memory Complexity:** Memory usage scales with non-empty voxels: 34 MB at $512^3$, 137 MB at $1024^3$, and 544 MB at $2048^3$ [S1, unofficial].
*   **Measured Performance (GTX 670, $1024^3$ scene):** 768x768 resolution yields 85 fps (no effects), 65 fps (shadows), 59 fps (reflection), 32 fps (translucency) [S1, unofficial]. 1024x1024 yields 54/42/38/20 fps respectively [S1, unofficial]. 1920x1080 yields 26/19/17/8 fps respectively [S1, unofficial].
*   **Strengths:** Real-time performance on mid-range hardware; handles heterogeneous IOR; efficient sparsity via null nodes [S1, unofficial].
*   **Limitations:** Translucency performance drops to single digits at 1080p; self-shadowing artifacts on smooth surfaces without normal-aware rays; limited reflection depth in current implementation [S1, unofficial].
*   **When to use:** Real-time rendering of complex, see-through volumetric objects with internal structure [S1, unofficial].

## Background
Originated from a BSc dissertation in Computer Games Programming at the University of Derby (2013-2014) by Catchouli [S1, unofficial]. Implemented in C++ and CUDA for Fermi and Kepler GPUs [S1, unofficial]. The traversal algorithm is based on Laine & Karras's "Efficient Sparse Voxel Octrees" (2010) [S1, unofficial]. The author suggests future work includes better parallelization using persistent threads, memory optimization via Sparse Voxel DAGs or Laine & Karras's contours, and adding scattering effects [S1, unofficial].

## Sources
[S1] catchouli/VolumeRender, https://github.com/catchouli/VolumeRender, fetched 2026-10-26 (unofficial)
