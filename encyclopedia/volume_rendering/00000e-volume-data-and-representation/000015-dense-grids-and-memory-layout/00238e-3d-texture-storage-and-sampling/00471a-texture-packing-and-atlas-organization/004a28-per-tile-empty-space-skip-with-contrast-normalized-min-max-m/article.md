# Per-tile empty-space skip with contrast-normalized min/max metadata

Also called: VT: per-tile (min, max) metadata + contrast-floor empty-space skip, tile-level empty-space skip

## Overview
This method is a rendering-side optimization that skips raymarch stepping through resident-but-empty tiles by comparing tile-local density bounds against a global contrast floor [S1, unofficial]. It solves the gap left by residency/LOD-walk skipping, which only skips unloaded space [S1, unofficial]. It differs from its siblings by operating on resident tiles without evicting them or touching the wanted set, relying instead on per-frame contrast recomputation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Resident tile density data (R16Float), global contrast floor (`contrast_min`), ray parameters (origin, direction, step size), tile geometry (near/far boundaries) [S1, unofficial].
*   **Output:** Raymarch step advancement (skipped to tile far boundary or continued), final color/opacity [G].

**Data Structures:**
1.  **Metadata Texture:** A parallel `Rg8Unorm` texture with the same dimensions as the Page Table [S1, unofficial].
    *   **Layout:** Each texel corresponds to a tile [G].
    *   **Channel `.r`:** Stores the minimum density value, normalized to `[0, 1]` [S1, unofficial].
    *   **Channel `.g`:** Stores the maximum density value, normalized to `[0, 1]` [S1, unofficial].
    *   **Binding:** Bound at `group(1) binding 8` as a non-filtering `Float D2Array` [S1, unofficial].
2.  **Tile Min/Max Map (`tile_minmax`):** A CPU-side map mirroring the lifetime of `slot_map` [S1, unofficial].
    *   **Keys:** Tile identifiers [G].
    *   **Values:** Tuple `(min, max)` in contrast-normalized `[0, 1]` range [S1, unofficial].
    *   **Default:** `(0, 1)` if absent, meaning "never skip" [S1, unofficial].

**Numbered Steps:**

1.  **Compute Tile Bounds (Upload Phase):**
    *   When uploading a tile's density chunk (R16Float), scan the data to determine the local minimum and maximum density values [S1, unofficial].
    *   Normalize these values to the `[0, 1]` range based on the current contrast settings [S1, unofficial].
    *   Store the result in the `tile_minmax` map and write the normalized `(min, max)` to the corresponding texel in the parallel Metadata Texture [S1, unofficial].

2.  **Cache Management:**
    *   Insert `(min, max)` into `tile_minmax` on upload [S1, unofficial].
    *   Remove from `tile_minmax` on eviction or scrub [S1, unofficial].
    *   If a tile is accessed but missing from `tile_minmax` (e.g., during initial load or specific refresh paths where `refresh_page_table` re-points entries without tile bytes), default to `(0, 1)` [S1, unofficial].

3.  **Shader Execution (Per Ray Step):**
    *   Bind the Metadata Texture at `group(1) binding 8` [S1, unofficial].
    *   Sample the volume texture (`try_lod`/`sample_vvt`) [S1, unofficial].
    *   If the tile is resident, read the `tile_max` from the `.g` channel of the parallel metadata texel [S1, unofficial].
    *   Return a tuple `(value, lod, tile_max)` from the sampling function [S1, unofficial].

4.  **Skip Condition Check:**
    *   In `fs_translucent` mode 0, check if `skip_empty` flag is enabled [S1, unofficial].
    *   Evaluate `tile_max < contrast_min + ε` [S1, unofficial].
    *   If true, the tile is considered empty relative to the contrast floor [S1, unofficial].

5.  **Skip Advancement:**
    *   If the skip condition is met, jump the ray position to the resolved tile's far boundary using `tile_skip_advance` [S1, unofficial].
    *   Clamp the advancement distance to `step_size` to ensure grazing rays still make progress and do not skip over the entire tile in one step, which could cause visual artifacts or missed boundaries [S1, unofficial].
    *   If the condition is not met, or if in debug/other render modes, step verbatim [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, scalar):
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __add__(self, other):
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def length(self):
        return (self.x**2 + self.y**2 + self.z**2)**0.5

def compute_tile_min_max(density_chunk):
    """Scans R16Float chunk to find min/max."""
    min_val = min(density_chunk)
    max_val = max(density_chunk)
    return (min_val, max_val)

def update_page_table(tile_id, density_chunk, metadata_texture, tile_minmax_map):
    """Updates both the volume data and the parallel metadata texture."""
    min_val, max_val = compute_tile_min_max(density_chunk)
    tile_minmax_map[tile_id] = (min_val, max_val)
    metadata_texture.set_texel(tile_id.u, tile_id.v, min_val, max_val)

def sample_vvt(ray_origin, ray_direction, tile_id, volume_tex, metadata_tex):
    """Samples the volume texture and returns value, lod, and tile_max."""
    value = texture_sample(volume_tex, ray_origin, ray_direction)
    lod = get_lod(ray_origin)
    metadata_texel = texture_load(metadata_tex, tile_id.u, tile_id.v, 0)
    tile_max = metadata_texel.g
    return (value, lod, tile_max)

def raymarch_step(ray_origin, ray_direction, step_size, contrast_min, skip_empty, render_mode, tile_minmax_map, tile_id):
    """Advances the ray, potentially skipping empty tiles."""
    EPSILON = 1e-6
    TRANSLUCENT_MODE_0 = 0

    if tile_id in tile_minmax_map:
        _, tile_max = tile_minmax_map[tile_id]
    else:
        tile_max = 1.0

    if skip_empty and render_mode == TRANSLUCENT_MODE_0:
        if tile_max < contrast_min + EPSILON:
            far_boundary = tile_id.far_boundary
            distance_to_far = (far_boundary - ray_origin).length()
            advance_distance = min(distance_to_far, step_size)
            ray_origin = ray_origin + ray_direction * advance_distance
            return ray_origin

    ray_origin = ray_origin + ray_direction * step_size
    return ray_origin
```

**Parameters:**
*   `contrast_min`: Global contrast floor, recomputed every frame [S1, unofficial].
*   `skip_empty`: Boolean toggle in `VolumeUniforms` (repurposing `_pad0`) [S1, unofficial]. Default is `on` [S1, unofficial]. Exposed via `K` key in native renderer and `setSkipEmpty` in web wasm wrappers [S1, unofficial].
*   `ε`: Small epsilon for floating-point comparison stability [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Grazing Rays:** Without clamping `tile_skip_advance` to `step_size`, grazing rays might skip over the entire tile in one step, potentially missing boundaries or causing visual artifacts [S1, unofficial].
*   **Missing Metadata:** If a tile's metadata is absent from `tile_minmax_map` (e.g., during initial load or specific refresh paths), it defaults to `(0, 1)`, ensuring the tile is never skipped incorrectly [S1, unofficial].
*   **Render Modes:** Debug modes and other render modes step verbatim, ignoring the skip [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Reduces total raymarch steps for sparse volumes [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. Adds a small constant memory overhead (2 bytes per tile for Rg8Unorm) [G].
*   **Measured Performance:** A/B testing shows a render-pass-time delta on sparse datasets [S1, unofficial]. Metadata generation runs on the CPU during upload, while the skip logic executes in the GPU shader [S1, unofficial].
*   **Strengths:**
    *   Operates on resident tiles, avoiding residency/LOD-walk overhead [S1, unofficial].
    *   Never evicts or touches the wanted set [S1, unofficial].
    *   Coupling threshold to contrast floor is safe as it is recomputed every frame with zero re-streaming [S1, unofficial].
*   **Limitations:**
    *   Does not cover unloaded space (handled by residency/LOD-walk) [S1, unofficial].
    *   Tile-cache optimization was omitted in this implementation (left for follow-up) [S1, unofficial].
*   **When to Use:** Sparse volumes with significant empty space within resident tiles [G].
*   **When Not to Use:** Dense volumes where most tiles contain data, or when debug/other render modes are active [G].

## Background
This method was forward-ported from the `stranded phase-3-tile-cached-raymarch` branch onto the current multi-atlas Virtual Texture (VT) implementation [S1, unofficial]. It addresses the limitation of previous skipping methods that only operated on the residency layer (skipping unloaded space) [S1, unofficial]. The implementation was verified on native and WASM builds and confirmed working in the Python volume rendering example [S1, unofficial].

## Sources
[S1] VT: per-tile (min,max) metadata + contrast-floor empty-space skip, https://github.com/aganders3/bovista/pull/12, fetched 2026-10-26 (unofficial)
