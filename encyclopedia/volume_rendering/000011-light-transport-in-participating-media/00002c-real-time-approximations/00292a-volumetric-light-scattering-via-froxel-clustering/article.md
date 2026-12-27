# Volumetric Light Scattering via Froxel Clustering

Also called: scatter local lights in the volumetric fog volume

## Overview
Volumetric Light Scattering via Froxel Clustering is a real-time rendering technique that computes light scattering for local lights (point and spot) within a participating media volume by evaluating contributions at the midpoints of a 3D froxel grid [S1, unofficial]. It differs from [Froxel-based Volumetric Rendering](1919-froxel-based-volumetric-rendering.md) by explicitly clustering lights per froxel to optimize the evaluation of the scattering integral for multiple local sources, while skipping the sun and non-volumetric lights [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D froxel grid partitioning the view frustum, a list of scene lights, camera parameters, and fog parameters (albedo, anisotropy) [S1, unofficial].
*   **Outputs:** The accumulated scattered radiance for each froxel [S1, unofficial].

**Data Structures:**
*   **Light Struct:** Contains a boolean flag `LIGHT_VOLUMETRIC` [S1, unofficial]. Constructors for directional, point, and spot lights set this to `true`, while a zero-initialized `Light` struct leaves it `false` [S1, unofficial].
*   **Froxel Grid:** A regular 3D grid partitioning the view frustum [S1, unofficial].
*   **Light List:** A global buffer containing indices of lights affecting specific froxels, used as a fallback when cluster cells overflow or fall outside the grid [S1, unofficial].

**Algorithm Steps:**
1.  Partition the view frustum into froxels [S1, unofficial].
2.  For each froxel, determine its midpoint in world space [S1, unofficial].
3.  Perform a cluster lookup to retrieve the list of lights affecting that cell, identical to the surface rendering path [S1, unofficial]. If the froxel is outside the cluster grid or the cell is overflowing, walk the complete flat light list instead [S1, unofficial].
4.  Initialize accumulated radiance to zero [G].
5.  Iterate through the retrieved light list [S1, unofficial]:
    a. Check if the light is the sun (identified by `index + 1 == sun_light`) [S1, unofficial]. If so, skip it, as the sun is handled separately [S1, unofficial].
    b. Check if the light has the `LIGHT_VOLUMETRIC` flag set [S1, unofficial]. If not, skip it [S1, unofficial].
    c. Check if the light's `sample_light` radiance is zero [S1, unofficial]. If so, skip it [S1, unofficial].
    d. For remaining lights, compute the scattering contribution using the formula below [S1, unofficial].
6.  Accumulate the contributions from all valid lights [S1, unofficial].

**Formula:**
The contribution $C$ of a single light is calculated as:
$$ C = \text{albedo} \times \text{HG}(\text{dot}(\text{ray}, \text{light\_dir}), \text{fog\_anisotropy}) \times \text{radiance} \times \text{visibility} $$

Where:
*   $\text{albedo}$: A scalar or vector multiplier applied to the light's radiance [S1, unofficial].
*   $\text{HG}(\mu, g)$: The Henyey-Greenstein phase function, where $\mu = \text{dot}(\text{ray}, \text{light\_dir})$ and $g$ is $\text{fog\_anisotropy}$ [S1, unofficial].
*   $\text{radiance}$: The light's radiance value [S1, unofficial].
*   $\text{visibility}$: $1.0$ if the light does not cast shadows [S1, unofficial]. If the light casts shadows, visibility is determined by a single shadow sample taken with a zero normal vector ($\vec{n} = \vec{0}$) [S1, unofficial].

**Parameters:**
*   `fog_anisotropy`: The anisotropy parameter for the Henyey-Greenstein phase function [S1, unofficial].
*   `LIGHT_VOLUMETRIC`: Boolean flag controlling whether a light contributes to volumetric scattering [S1, unofficial].
*   `shadow_visibility`: A single shadow sample taken with a zero normal vector for shadowed lights [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_volumetric_scattering(froxel_midpoint, froxel_cell, cluster_grid, flat_light_list, sun_light_index, fog_albedo, fog_anisotropy, camera_position, lights):
    # Step 1: Retrieve light list
    if froxel_cell in cluster_grid and not cluster_grid[froxel_cell].overflowing:
        light_indices = cluster_grid[froxel_cell].light_list
    else:
        light_indices = flat_light_list

    accumulated_radiance = [0.0, 0.0, 0.0]

    # Step 2: Iterate lights
    for light_idx in light_indices:
        light = lights[light_idx]

        # Skip Sun
        if light_idx + 1 == sun_light_index:
            continue

        # Skip non-volumetric lights
        if not light.flags.LIGHT_VOLUMETRIC:
            continue

        # Skip zero radiance lights
        if light.sample_light().radiance == 0.0:
            continue

        # Compute Contribution
        ray_dir = normalize(froxel_midpoint - camera_position)
        light_dir = normalize(light.position - froxel_midpoint)

        dot_product = dot(ray_dir, light_dir)
        hg_phase = heney_greenstein(dot_product, fog_anisotropy)

        radiance = light.sample_light().radiance

        # Visibility: 1 if no shadow, else 1 shadow sample with zero normal
        if light.casts_shadow:
            visibility = sample_shadow(light, froxel_midpoint, [0.0, 0.0, 0.0])
        else:
            visibility = 1.0

        contribution = [fog_albedo[i] * hg_phase * radiance[i] * visibility for i in range(3)]
        accumulated_radiance = [accumulated_radiance[i] + contribution[i] for i in range(3)]

    return accumulated_radiance

def heney_greenstein(mu, g):
    # Standard Henyey-Greenstein phase function [G]
    g2 = g * g
    denom = 1.0 + g2 - 2.0 * g * mu
    return (1.0 - g2) / (4.0 * math.pi * max(denom, 1e-6) ** 1.5)

def sample_shadow(light, point, normal):
    # Single shadow sample with zero normal as per source [S1, unofficial]
    return light.cast_shadow_at(point, normal)
```

**Edge Cases and Pitfalls:**
*   **Opting Out:** Setting `LIGHT_VOLUMETRIC` to false saves radiance and shadow sample computation but does not save the cost of walking the per-light list [S1, unofficial].
*   **Fallback Performance:** Froxels outside the cluster grid fall back to a flat light list [S1, unofficial]. The percentage of such froxels increases with `far_distance` [S1, unofficial]. For a 60° vertical FOV and near plane 0.1, at `far_distance` 200, 22.6% of froxels fall outside the grid; at 500, 51.0%; at 1000, 65.4% [S1, unofficial].
*   **Sun Handling:** The sun is explicitly skipped in the loop to avoid double-counting, as it is added separately [S1, unofficial].

## Subtopics

### [Froxel Light Assignment](13184-froxel-light-assignment.md)
Froxel Light Assignment partitions the camera frustum into a 3D grid of froxels and assigns scene lights to them using compute shaders. It differs from [Froxel Grid Construction](13185-froxel-grid-construction.md) by handling the spatial assignment logic and buffer indexing rather than the geometric partitioning. Choose this when optimizing the build phase of clustered lighting for participating media.

### [Froxel Grid Construction](13185-froxel-grid-construction.md)
Froxel Grid Construction partitions the 3D view frustum into a regular 3D grid of voxels (froxels) to spatially organize lights for efficient real-time volumetric light scattering and clustered shading. It differs from standard clustered lighting by explicitly targeting participating media, where light contributions are evaluated at froxel midpoints rather than screen-space pixels, and by excluding the sun and non-volumetric lights from the clustering process [G]. Choose this when defining the spatial discretization for clustered volumetric rendering.

### Froxel Scene-Light Integration
Integration of volumetric scene lights into the froxel rendering pipeline, allowing local lights to affect volumetric media within froxel bounds [S2, unofficial]. It collects volumetric scene lights (`Light3D`) and projects their positions into the froxel space, integrates these lights into the froxel data structure to update local light contribution, and clears pending emissive proxies after consumption to manage memory and state [S2, unofficial]. Implemented in `VolumetricLights.cpp` [S2, unofficial].

### One-Shot Emissive Proxy Injection
A mechanism to inject temporary emissive proxies into the froxel system for localized volumetric glow effects without persistent light entities [S2, unofficial]. It creates a temporary emissive proxy with specific radiance and radius, injects the proxy into the froxel system for a single frame or until consumed, and adjusts ambient lighting if necessary to demonstrate the localized effect [S2, unofficial]. Demonstrated in `main.nut` [S2, unofficial].

### Volumetric-Only Emissive Proxies
A mechanism to create point lights that contribute exclusively to volumetric rendering (media scattering) while being excluded from surface/PBR lighting calculations, preventing double-lighting of emissive surfaces [S2, unofficial]. It creates a `Light2D` or `Light3D` entity and sets its `volumetricOnly` flag to true [S2, unofficial]. During surface light packing, the `RenderSystem` explicitly filters out entities with `volumetricOnly=true` from the regular 2D surface list [S2, unofficial]. During PBR mesh light packing, the `RenderSystem3D` explicitly filters out entities with `volumetricOnly=true` from the mesh-light pack [S2, unofficial]. Implemented in `Light.cpp` and `Light.h` [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Complexity is proportional to the number of froxels multiplied by the average number of lights per froxel [S1, unofficial]. At 1440p on an RTX 4090, 64 lamps at a default 14m range cost approximately 0.0983ms, comparable to 4 lamps everywhere (0.0829ms) [S1, unofficial]. On lavapipe (1280x720), 64 lamps in Layout A cost 19.56ms, dropping to 9.89ms if opted out [S1, unofficial].
*   **Memory:** Requires storage for the froxel grid, cluster offsets, and the flat light list [S1, unofficial]. The `LightGpu` structure size remains unchanged as `LIGHT_VOLUMETRIC` is packed into existing flags [S1, unofficial].

**Scaling:**
*   Performance scales with the number of lights and the density of the froxel grid [S1, unofficial]. Increasing `far_distance` significantly increases the number of froxels falling back to the flat list, degrading performance if not managed by increasing `max_distance` [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Efficiently handles multiple local lights in volumetric fog using existing clustered lighting infrastructure [S1, unofficial]. Low overhead for scenes with few volumetric lights [S1, unofficial].
*   **Limitations:** Fallback to flat lists for distant froxels can become a bottleneck [S1, unofficial]. Does not handle the sun (handled separately) [S1, unofficial]. Opting out of scattering does not reduce list traversal cost [S1, unofficial].

**When to Use:**
*   Use for real-time volumetric fog with multiple local lights (point/spot) where performance is critical and the sun is handled via a separate pass [S1, unofficial].
*   Avoid when the scene requires complex multiple scattering solutions or when the majority of froxels fall outside the cluster grid due to large `far_distance` settings [S1, unofficial].

## Background
This method was introduced as part of a feature update to scatter local lights in the volumetric fog volume, specifically addressing issue #357 [S1, unofficial]. It was implemented by fesoliveira014 and merged into the main branch of the c3d.c3l repository on October 12, 2026 [S1, unofficial]. The implementation builds on existing clustered lighting principles and integrates with the engine's light serialization (version 2) and GPU data structures [S1, unofficial].

## Sources
[S1] Render: scatter local lights in the volumetric fog volume, https://github.com/fesoliveira014/c3d.c3l/pull/458, fetched 2026-10-26 (unofficial)
[S2] Improve volumetric lighting and emissive glow proxies, https://github.com/EVEngine/EVEngine/pull/462, fetched 2026-10-26 (unofficial)
