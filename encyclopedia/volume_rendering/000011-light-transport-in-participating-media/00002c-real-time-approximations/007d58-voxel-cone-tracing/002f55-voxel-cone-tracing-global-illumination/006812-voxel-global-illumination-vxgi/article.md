# Voxel Global Illumination (VXGI)

Also called: Voxel Cone GI, Voxel Cone Tracing on a Clipmap, Voxel GI, Voxel cones

## Overview

Voxel Global Illumination (VXGI) is a real-time global illumination technique that voxelizes the scene into a clipmap of 3D textures around the camera to store lit geometry, allowing pixels to gather light via cone tracing without ray queries or shadow maps [S2, S3, unofficial]. It is inspired by Sparse Voxel Octree Global Illumination (SVOGI) but uses a clipmap instead of an octree to support fully dynamic scenes with minimal voxelization cost [S1, unofficial]. It computes diffuse, rough specular, and fine specular lighting by tracing cones through the voxel volume and gathering cosine-weighted cones per pixel, seeing geometry off-screen and in enclosed spaces [S1, S3, unofficial].

## How it works

**Inputs and Outputs:**
*   **Input:** Scene geometry (opaque bins, instance sets, patch surfaces), light sources, camera position, and `GI_VOXEL_PARAMS` defining clipmap resolution and range [S2, S3, unofficial].
*   **Output:** Final pixel color combining direct lighting with indirect diffuse and specular lighting gathered from the voxel volume [S1, S3, unofficial].

**Data Structures:**
*   **Clipmap:** A series of concentric 3D voxel grids centered on the camera. Each level $L$ is a box of $res^3$ voxels [S2, S3, unofficial]. Voxels double in size each level [S2, S3, unofficial]. At High quality, there are 5 levels of $128^3$ voxels starting from 0.125 m [S2, S3, unofficial].
*   **Voxel Storage:** Voxels are stored toroidally in renderer-owned 3D textures to handle seam filtering via a repeating sampler [S2, S3, unofficial].
*   **Voxel Data:** Each voxel stores `World_Position` [S2, S3, unofficial]. Additional data includes albedo, normal, opacity, and emittance/light data [S1, S3, unofficial].

**Numbered Steps:**
1.  **Voxelization Update:** A level voxelizes when its box moves, plus one additional level per frame in turn [S3, unofficial]. Perform shadow views, then cull and draw the scene's opaque bins, instance sets, and patch surfaces in three orthographic views [S3, unofficial]. Use a new `Voxelize` material pass. If `Features.Conservative_Raster` is available (D3D12 tier 1+), use conservative rasterization to ensure triangles smaller than a voxel still mark it [S3, unofficial]. In the pixel shader `ps_voxelize`: keep each fragment only in the view of its triangle's dominant axis to prevent edge-on extrapolation artifacts [S2, S3, unofficial]; use `InterlockedMax` under a hash of the voxel position to ensure idempotency (re-voxelizing holds the same voxels) [S2, S3, unofficial]; offer albedo and normal [S2, S3, unofficial]; determine opacity using a half-size cube mask based on the largest covered cross-section [S2, S3, unofficial]. The views take a level of detail of half a voxel from all meshlets (`VIEW_VOXELS`) and test no normal cone [S3, unofficial].
2.  **Lighting Pass:** Each frame, light every level's voxels on the compute queue, finest first [S2, S3, unofficial]. For each light: apply shadows [S2, S3, unofficial]; trace a bounce as cones through the voxels themselves [S2, S3, unofficial]. This requires no ray queries or shadow maps and sees what is off-screen [S3, unofficial].
3.  **Filtering:** Filter each level into the next [S2, S3, unofficial]. Compose opacity along columns so that a one-voxel wall still blocks light [S2, S3, unofficial]. This addresses opacity loss where a mean filter would halve a wall's opacity at each level [S2, S3, unofficial].
4.  **Gathering:** Each pixel gathers 6 cosine-weighted cones and a reflection cone into the GI histories [S2, S3, unofficial].
5.  **Final Compositing:** Combine direct lighting only with direct and indirect lighting for the final result [S1, unofficial]. Support multi-bounce GI through a temporal feedback loop on irradiance [S1, unofficial].

**Formulas:**
*   Opacity compositing along columns: $O_{filtered} = 1 - (1 - O_{coarse})(1 - O_{fine})$, where $O_{coarse}$ and $O_{fine}$ are the opacity values from the coarser and finer voxel levels respectively [G].

**Parameters:**
*   `GI_VOXEL_PARAMS`: Defines clipmap resolution and range. High quality uses 5 levels of $128^3$ voxels starting from 0.125 m [S2, S3, unofficial].
*   `VIEW_VOXELS`: Level of detail setting, taking half a voxel from all meshlets [S3, unofficial].

**Edge Cases and Pitfalls:**
*   Conservative rasterization extrapolates edge-on triangle fragments far from the triangle, scattering artifacts through the scene. Fixed by keeping fragments only in the view of the triangle's dominant axis [S2, S3, unofficial].
*   A mean filter halves a wall's opacity at each level. Fixed by composing opacity along columns during filtering [S2, S3, unofficial].
*   A march that stops once a cone outgrows the last level's voxels lets cones see up to 22 times the reference's sky. Requires proper boundary clamping [S2, S3, unofficial].
*   Voxel cones leak light into enclosed spaces, up to 3.4 times the reference value [S2, S3, unofficial].
*   Running means in a compare-and-swap, with a cone turn that moves each frame, flicker a still view at a spread p99 of 5.0 [S2, S3, unofficial].
*   Reflections on glossy floors show the finest voxels as squares [S2, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2): return sum(a*b for a,b in zip(v1, v2))
def normalize(v): s = math.sqrt(sum(x*x for x in v)); return [x/s for x in v]

def get_clipmap_bounds(level_idx, camera_pos, base_res=128, base_range=0.125):
    half_range = base_range * (2 ** level_idx)
    min_corner = [camera_pos[i] - half_range for i in range(3)]
    max_corner = [camera_pos[i] + half_range for i in range(3)]
    return min_corner, max_corner, base_res

def voxelize_level(level_idx, camera_pos, scene_objects, use_conservative_raster=False):
    # [G] Standard conservative rasterization setup if device supports Features.Conservative_Raster
    min_c, max_c, res = get_clipmap_bounds(level_idx, camera_pos)
    # 3D grid for voxels at this level
    voxels = [[[None for _ in range(res)] for _ in range(res)] for _ in range(res)]
    for obj in scene_objects:
        if not intersects_grid(obj, min_c, max_c): continue
        # [G] Rasterize triangle to fragments in the voxel grid
        for frag in rasterize_triangle(obj, min_c, max_c, use_conservative_raster):
            # [G] Keep fragment only in view of triangle's dominant axis to prevent extrapolation artifacts
            if not is_in_dominant_axis_view(frag, obj.normal): continue
            voxel_hash = hash(frag.voxel_pos)
            # [G] InterlockedMax under hash for idempotency
            update_voxel_atomic(voxels, frag.voxel_pos, frag.albedo, frag.normal, voxel_hash)
            # [G] Half-size cube mask for opacity based on largest covered cross-section
            opacity = compute_half_size_cube_mask_opacity(frag, min_c, max_c)
            set_voxel_opacity(voxels, frag.voxel_pos, opacity)
    return voxels

def light_voxels(voxels, lights):
    lit_voxels = copy_grid(voxels)
    for light in lights:
        # [S2, S3, unofficial] Apply shadows
        apply_shadows_to_voxels(lit_voxels, light)
        # [S2, S3, unofficial] Trace bounce as cones through voxels themselves
        trace_cone_bounce(lit_voxels, light)
    return lit_voxels

def filter_voxels(coarse_voxels, fine_voxels):
    filtered = copy_grid(fine_voxels)
    for pos in fine_voxels:
        coarse_op = sample_voxel(coarse_voxels, pos)
        fine_op = fine_voxels[pos].opacity
        # [G] Compose opacity along columns so a one-voxel wall still blocks
        filtered[pos].opacity = 1.0 - (1.0 - coarse_op) * (1.0 - fine_op)
        filtered[pos].albedo = filter_attribute(coarse_voxels, pos, 'albedo')
        filtered[pos].normal = filter_attribute(coarse_voxels, pos, 'normal')
    return filtered

def gather_gi(pixel_screen_pos, camera_view, voxels):
    ray = screen_to_world_ray(pixel_screen_pos, camera_view)
    diffuse_contribution = 0.0
    # [S2, S3, unofficial] Gather 6 cosine-weighted cones
    for i in range(6):
        cone_dir = get_cosine_weighted_direction(i, ray.dir)
        cone_sample = trace_cone_through_voxels(voxels, ray.origin, cone_dir)
        diffuse_contribution += cone_sample.intensity * cosine_weight(i)
    # [S2, S3, unofficial] Gather a reflection cone
    reflection_contribution = trace_cone_through_voxels(voxels, ray.origin, reflect(ray.dir, camera_view.up))
    return diffuse_contribution, reflection_contribution

def render_frame(scene, camera, lights, num_levels=5):
    clipmap_levels = [type('Level', (), {'index': i, 'voxels': None, 'lit_voxels': None, 'filtered_voxels': None, 'box_moved': False})() for i in range(num_levels)]
    frame_level_to_update = 0
    for i, level in enumerate(clipmap_levels):
        if level.box_moved or i == frame_level_to_update:
            level.voxels = voxelize_level(i, camera.pos, scene.objects, use_conservative_raster=True)
            frame_level_to_update = (frame_level_to_update + 1) % num_levels
    for level in clipmap_levels:
        level.lit_voxels = light_voxels(level.voxels, lights)
    for i in range(1, num_levels):
        clipmap_levels[i].filtered_voxels = filter_voxels(clipmap_levels[i-1].lit_voxels, clipmap_levels[i].voxels)
    for pixel_idx in range(width * height):
        direct_light = compute_direct_lighting(pixel_idx, lights)
        diffuse_gi, specular_gi = gather_gi(pixel_idx, camera.view, clipmap_levels[0].filtered_voxels)
        # [S1, unofficial] Support multi-bounce GI through temporal feedback loop on irradiance
        indirect_light = temporal_feedback_loop(diffuse_gi, specular_gi, pixel_idx.prev_frame_gi)
        pixel_idx.color = direct_light + indirect_light
```

## Operating characteristics

*   **Time Complexity:** Voxelization cost is reduced by camera LOD (from 22 ms to 0.6 ms at the voxels' LOD) [S3, unofficial]. GI pass costs on Sponza High, RTX 5090, 911x481, no AA: 0.70 ms (Low), 0.77 ms (Medium), 0.94 ms (High), 1.31 ms (Ultra) [S2, S3, unofficial].
*   **Memory Complexity:** Memory usage on Sponza High, RTX 5090, 911x481, no AA: 30 MiB (Low), 101 MiB (Medium), 240 MiB (High), 288 MiB (Ultra) [S2, S3, unofficial].
*   **Accuracy:** Against a reference of 32 cosine rays to 64m (black hits, sky=1), Voxel Cones gave 1.34-1.80x reference at 5/7 poses, 3.35x in enclosed gallery, 0.41x on courtyard wall. Mean 16-pixel block error was 0.110 [S2, S3, unofficial]. Split cascades had mean error 0.048 [S2, S3, unofficial].
*   **Stability:** Lit view spread/step p99 was 0.00/0.00 (Still), 3.72/12.14 (Walk), 2.36/5.93 (Turn). Back after 12s 180° turn: 0.00% of pixels >16 codes off [S2, S3, unofficial]. Split cascades had 15.3% pixels off after 180° turn [S2, S3, unofficial].
*   **Strengths:** Most stable GI technique, needs no ray tracing, sees instance sets and terrain, supports fully dynamic scenes [S2, S3, unofficial].
*   **Limitations:** Less accurate than split cascades, leaks light into enclosed spaces (up to 3.4x reference), reflections on glossy floors show finest voxels as squares [S2, S3, unofficial].
*   **When to use:** When stability and dynamic scene support are prioritized over absolute accuracy, or when ray tracing hardware is unavailable [S2, S3, unofficial].
*   **When not to use:** When high accuracy is required, or when light leakage into enclosed spaces is unacceptable [S2, S3, unofficial].

## Background

Voxel Global Illumination (VXGI) is a real-time global illumination technique inspired by Sparse Voxel Octree Global Illumination (SVOGI) [S1, unofficial]. It was presented by Alexey Panteleev and Rahul Sathe from NVIDIA at GDC 2018 [S1, unofficial]. The technique uses a clipmap instead of an octree to support fully dynamic scenes [S1, unofficial]. It is used in the Cinnabar engine sample, enabled via `quality.gi = Voxel_Cones` or the Global Illumination viewport setting [S3, unofficial].

## Sources

[S1] Advances in Real-Time Voxel-Based GI, https://developer.nvidia.com/downloads/advances-realtime-voxel-based-gi, fetched 2026-10-29 (unofficial)
[S2] Voxel cone GI as a third technique, and GI as a viewport and script setting, https://github.com/aszecsei/cinnabar/pull/298, fetched 2026-11-06 (unofficial)
[S3] render gi: voxel cones, voxel cone tracing on a clipmap, as the quali… render gi: voxel cones, voxel cone tracing on a clipmap, as the quality's Voxel_Cones. Each level of the clipmap is a box of res^, https://github.com/aszecsei/cinnabar/pull/298/commits/a7a7b4bb0bf9af8b5fb16346e55be4334793557d, fetched 2026-11-08 (unofficial)
