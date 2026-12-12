# Sparse Voxel Octree Ray Tracing with Heterogeneous Refraction

Also called: Real-time GPU Ray Tracing with Volumetric Effects

## Overview
A real-time GPU ray tracing method that represents volumetric scenes as a sparse voxel octree (SVO) and simulates light bending through see-through objects with spatially varying indices of refraction (IOR) [S1, unofficial]. It differs from standard SVO renderers by storing per-voxel IOR and reflectivity data, enabling heterogeneous refraction where light is re-bent at every voxel boundary with a different IOR, rather than treating the volume as a homogeneous medium [S1, unofficial].

## How it works
**Inputs:** A scene mesh converted into a sparse voxel octree file (`.tree`) [S1, unofficial]. Camera position, orientation, and light definitions (position, direction, intensity, attenuation constants, cutoff, exponent) [G].
**Outputs:** A rendered image written directly to an OpenGL texture [S1, unofficial].

**Data Structures:**
*   **Sparse Voxel Octree:** A recursive spatial subdivision where empty space is never stored [S1, unofficial]. The maximum supported resolution is $2048^3$, with a typical generation depth of ~8 [S1, unofficial].
*   **Voxel Attachment:** Stored at leaf nodes [S1, unofficial]. Contains four fields packed into 12 bytes:
    1.  Colour (RGB)
    2.  Normal (surface normal vector)
    3.  Reflectivity (scalar)
    4.  Index of Refraction (IOR, scalar) [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Assign one CUDA thread per pixel [S1, unofficial].
2.  **Primary Ray Casting:** Cast the primary ray through the octree using the Laine & Karras traversal algorithm [S1, unofficial]. This algorithm skips empty space efficiently and ensures no voxel is visited twice [S1, unofficial].
3.  **Hit Processing:** Upon hitting a voxel, retrieve the attachment data (colour, normal, reflectivity, IOR) [S1, unofficial].
4.  **Local Lighting:** Calculate ambient, diffuse, and specular lighting contributions based on the hit normal and material properties [S1, unofficial].
5.  **Shadow Rays:** For each light source, cast a shadow ray [S1, unofficial].
    *   **Origin Offset:** To prevent self-intersection artifacts caused by cubic voxel geometry, offset the shadow ray origin:
        $$ \text{light\_ray.origin} = \text{hit\_pos} + \text{light\_ray.direction} \times \sqrt{10} \times 2^{-\text{hit\_scale}} $$
        where `hit_scale` is the depth level of the hit voxel [S1, unofficial].
    *   **Attenuation:** Calculate distance attenuation:
        $$ \text{attenuation} = \frac{1.0}{\text{light.constant\_att} + \text{light.linear\_att} \times d + \text{light.quadratic\_att} \times d^2} $$
        where $d$ is the distance to the light [S1, unofficial].
    *   **Spotlight Check:** If the light is a spotlight, check the cone:
        $$ \text{clampedCosine} = \max(0.0, \text{dot}(\text{light\_dir}, \text{normalize}(\text{light.direction}))) $$
        If $\text{clampedCosine} < \cos(\text{light.cutoff})$, attenuation becomes 0 [S1, unofficial]. Otherwise, multiply attenuation by $\text{clampedCosine}^{\text{light.exponent}}$ [S1, unofficial].
6.  **Reflection (Optional):** If reflection is enabled, calculate the reflection vector:
    $$ \text{refl} = \text{norm} \times (2.0 \times \text{dot}(\text{dir}, \text{norm})) - \text{dir} $$
    The implementation limits recursive reflection bounces to zero (`MAX_REFLECTION_ITERATIONS = 0`) [S1, unofficial].
7.  **Heterogeneous Refraction:** If the voxel is see-through (IOR $\neq$ 1.0 or environment):
    *   Bend the ray using Snell's law at the entry point [S1, unofficial].
    *   Step through the volume [S1, unofficial].
    *   At each subsequent voxel boundary, if the IOR changes, re-bend the ray using Snell's law with the new IOR [S1, unofficial].
8.  **Output:** Write the final color value to the OpenGL texture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_ray(ray_origin, ray_direction, depth, light_sources, ambient_color, background_color):
    # 1. Traverse SVO using Laine & Karras method [S1, unofficial]
    # Implementation details not provided in sources; skips empty space and never visits the same voxel twice
    hit = None # Result of traversal

    if hit is None:
        return background_color

    # 2. Retrieve voxel attachment
    colour = hit.voxel.colour
    normal = hit.voxel.normal
    reflectivity = hit.voxel.reflectivity
    ior = hit.voxel.IOR

    # 3. Calculate local lighting
    final_color = ambient_color

    for light in light_sources:
        light_dir = normalize(light.position - hit.position)
        light_distance = length(light.position - hit.position)

        # Self-intersection prevention
        outset_factor = sqrt(10.0) * (2.0 ** -hit.depth)
        shadow_origin = hit.position + light_dir * outset_factor

        # Shadow ray traversal
        shadow_hit = None # Result of traversal
        is_shadowed = (shadow_hit is not None and shadow_hit.depth < hit.depth)

        if not is_shadowed:
            # Attenuation
            att = 1.0 / (light.constant_att + light.linear_att * light_distance + light.quadratic_att * light_distance * light_distance)

            # Spotlight check
            cos_angle = max(0.0, dot(light_dir, normalize(light.direction)))
            if cos_angle < cos(light.cutoff):
                att = 0.0
            else:
                att = att * (cos_angle ** light.exponent)

            # Diffuse/Specular contribution
            diffuse = att * max(0.0, dot(normal, light_dir)) * light.intensity
            final_color += diffuse * colour

    # 4. Refraction
    if ior != 1.0:
        # Snell's law refraction [G]
        refracted_dir = refract(ray_direction, normal, 1.0 / ior)
        # Step through volume, re-bending at each voxel boundary with different IOR [S1, unofficial]
        # Iterative traversal and Snell's law application at each step not fully detailed in sources
        refracted_color = trace_refracted_volume(refracted_dir, ior, light_sources)
        final_color += refracted_color

    return final_color
```

## Operating characteristics
*   **Performance:** On a GTX 670 at $1024^3$ resolution: 85 fps (no effects), 65 fps (shadows), 59 fps (reflection), 32 fps (translucency) at 768x768; 54/42/38/20 fps at 1024x1024; 26/19/17/8 fps at 1920x1080 [S1, unofficial].
*   **Scaling:** Frame rate halves every time pixel count doubles past 1024x1024. Translucency performance drops to single digits at 1080p [S1, unofficial]. Octree scaling is efficient: each resolution step up (8x voxels) costs only ~15% frame rate [S1, unofficial].
*   **Memory:** 34 MB at $512^3$, 137 MB at $1024^3$, 544 MB at $2048^3$ [S1, unofficial].
*   **Limitations:** One thread per pixel causes warp divergence, making translucency expensive [S1, unofficial]. Cubic voxel geometry causes self-shadowing artifacts (dark speckles) on smooth surfaces; fixing this with normal-aware rays incurs a performance cost [S1, unofficial].

## Background
Developed by Catchouli as a BSc dissertation in Computer Games Programming at the University of Derby (2013-2014) [S1, unofficial]. It addresses the limitation of rasterization, which only handles surfaces, by enabling real-time rendering of internal volumetric properties like clouds, water, and glass with internal structures [S1, unofficial]. The traversal builds on Laine & Karras's "Efficient Sparse Voxel Octrees" (2010) [S1, unofficial].

## Sources
[S1] catchouli/VolumeRender, https://github.com/catchouli/VolumeRender, fetched 2026-10-26 (unofficial)
