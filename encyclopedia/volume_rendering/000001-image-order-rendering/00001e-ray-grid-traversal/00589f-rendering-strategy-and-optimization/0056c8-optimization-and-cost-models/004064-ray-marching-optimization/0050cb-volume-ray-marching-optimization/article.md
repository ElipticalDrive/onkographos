# Volume Ray Marching Optimization


## Overview
Volume Ray Marching Optimization refers to techniques that dynamically determine the required data resolution during ray-casting to balance visual fidelity and performance [S2]. Unlike static LOD approaches, this method allows rays to automatically determine the locally required data resolution, either on a per-sample or per-brick basis [S2].

## How it works
**Inputs and Outputs:**
*   Input: Ray origin, ray direction, volume data hierarchy, and optimization parameters [G].
*   Output: Optimized sample positions, resolution levels, and composited color [G].

**Data Structures:**
The method relies on a hierarchical data structure, such as a brick-based grid or an octree, where nodes represent different resolution levels [S2].

**Steps:**
1.  **Ray Initialization:** Compute the ray entry and exit distances against the volume bounding box to handle rays starting inside or missing the volume [G].
2.  **Traversal & LOD Selection:** Traverse the hierarchy along the ray path [S2]. At each step, determine the required resolution based on local detail requirements [S2]. This can be performed per-sample, where the resolution is evaluated for each individual sample point along the ray [S2], or per-brick, where the resolution is determined for an entire brick or node before processing its samples [S2].
3.  **Conservative Density Evaluation:** Check a conservative density threshold attribute [S1]. When the value is greater than 0, the material is evaluated; otherwise, the next sample is skipped directly to save performance [S1].
4.  **Data Fetching & Evaluation:** Load the data at the determined resolution level and evaluate density and color [G].
5.  **Compositing:** Accumulate color and alpha using front-to-back blending [G].
6.  **Termination:** Stop when the ray exits the volume or opacity accumulates to a threshold [G].

**Formulas:**
Not given in the sources.

**Parameters:**
*   LOD selection granularity: Per-sample or Per-brick [S2].
*   Conservative density threshold: X component of a float vector attribute, defaulting to 0 to enable skipping [S1].
*   Multi-scattering approximation octave counts: Max 2, default 0 (single scattering) [S1].
*   Thresholds for resolution switching: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Cache Eviction:** Bricks can be evicted from GPU cache if they are no longer needed, potentially causing performance drops if not managed [S2].
*   **Zero Direction Components:** Handle division by zero when computing ray-slab intersections by using infinity [G].
*   **Precision:** Floating-point accumulation errors may occur over long ray paths; use compensated summation if necessary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_ray_marching_optimization(ray_origin, ray_direction, volume_bounds, step_size, max_steps):
    # Compute ray entry and exit distances for the bounding box [G]
    inv_dir = [1.0 / d if d != 0.0 else float('inf') for d in ray_direction]
    t_min = max((volume_bounds.min - ray_origin) * inv_dir)
    t_max = min((volume_bounds.max - ray_origin) * inv_dir)
    if t_min > t_max:
        return [0.0, 0.0, 0.0]  # Ray misses volume
    t = max(t_min, 0.0)  # Start at entry or 0 if origin inside

    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    ray_dir = normalize(ray_direction)
    step_dist = step_size

    for _ in range(max_steps):
        if t > t_max or accumulated_alpha >= 1.0:
            break

        pos = ray_origin + ray_dir * t

        # Conservative Density Skip [S1]
        conservative_density = get_conservative_density_at(pos)
        if conservative_density <= 0.0:
            t += step_dist
            continue

        # LOD Selection: Determine resolution per-sample or per-brick [S2]
        lod_level = select_lod_for(pos)

        # Data Fetching & Evaluation [G]
        # The exact memory fetch or interpolation routine is implementation-specific [G]
        density = fetch_density_at(pos, lod_level)
        color, alpha = evaluate_material(density, pos)

        # Front-to-back compositing [G]
        accumulated_color += color * alpha * (1.0 - accumulated_alpha)
        accumulated_alpha += alpha * (1.0 - accumulated_alpha)

        t += step_dist

    return accumulated_color
```

## Subtopics

### Per-brick LOD selection
Per-brick LOD selection is a variant where the required data resolution is determined on a per-brick basis [S2]. This approach determines the resolution for an entire brick before processing its samples, potentially reducing overhead compared to per-sample decisions [S2]. It is cited as an alternative to per-sample LOD selection [S2].

### [Per-sample LOD selection](20737-per-sample-lod-selection.md)
Per-sample LOD selection is a volume ray marching optimization where the required data resolution is determined on a per-sample basis. Rays automatically determine the locally required data resolution during ray-casting. It builds on [Volume Ray Marching Optimization](14309-volume-ray-marching-optimization.md).

### [Octree-based Address Translation](15384-octree-based-address-translation.md)
Octree-based address translation manages multi-resolution volume data during ray-guided rendering by intrinsically coupling the down-sampling ratio between resolution levels with the spatial subdivision of an octree structure. Each octree node corresponds to exactly one brick in the data set. Unlike page-table hierarchies, this approach requires keeping the entire subtree from the root node to the target node in memory to reach a high-resolution brick, which can lead to sub-optimal GPU memory utilization due to the tight coupling of the multi-resolution hierarchy and spatial subdivision.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Adapts to local detail requirements, reducing unnecessary computation [S2]. Conservative density evaluation accelerates ray marching by skipping expensive material evaluation early on [S1].
*   **Limitations:** Not given in the sources.

## Background
Gobbetti et al. [GMG08] were among the first to implement a volume ray-caster with stackless GPU octree traversal, using occlusion queries to determine, load, and possibly refine visible nodes [S2]. Crassin et al. [CN09] introduced the Gigavoxels system for GPU-based octree volume rendering with ray-guided streaming of volume data [S2]. The concepts of per-sample and per-brick LOD selection were further developed in subsequent research, such as [HBJP12] and [FSK13] [S2].

## Sources
[S1] Volumetric Cloud Component in Unreal Engine | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
[S2] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
