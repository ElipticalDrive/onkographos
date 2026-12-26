# Shadow Resolve
## Overview
Shadow Resolve aggregates discrete per-pixel shadow ray casting results into a continuous directional-light visibility value and an estimated penumbra width in metres for spatial denoising [S1, unofficial]. It differs from sibling methods by acting as a post-processing aggregation stage that converts binary hit/miss data from parallel shadow rays into soft shadow metrics, rather than performing the ray traversal itself [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
*   `gShadowResults`: A `StructuredBuffer<TraceResult>` at register `t6` containing pre-computed shadow ray results [S1, unofficial].
*   `gShadowMode`: A constant indicating the shadowing type (`kShadowOff`, `kShadowHard`, `kShadowContact`, `kShadowHybrid`, or soft shadow mode) [S1, unofficial].
*   `gShadowSamples`: An integer specifying the requested number of soft samples [S1, unofficial].
*   `gShadowStrength`: A scalar controlling shadow intensity [S1, unofficial].
*   `gShadowSoftnessRadians`: The angular softness of the light source [S1, unofficial].
*   `gShadowPixelCount`: The total number of pixels to process, stored in `cbuffer ShadowResolveConstants` at register `b1` alongside three padding `uint`s [S1, unofficial].

**Outputs:**
*   `gShadowVisibility`: A `RWStructuredBuffer<float>` at register `u2` storing the final visibility factor per pixel [S1, unofficial].
*   `gShadowPenumbraMeters`: A `RWStructuredBuffer<float>` at register `u3` storing the estimated penumbra width in metres per pixel [S1, unofficial].

### Data Structures
*   `TraceResult`: Represents a single shadow ray sample [S1, unofficial].
    *   `hit`: `uint` (1 if occluded, 0 if clear) [S1, unofficial].
    *   `distance`: `float` (distance to the occluder if hit, undefined otherwise) [S1, unofficial].

### Steps
1.  **Initialization:** For each pixel index `p`, set `gShadowPenumbraMeters[p] = 0.0F` [S1, unofficial].
2.  **Mode Check (Off):** If `gShadowMode == kShadowOff`, set `gShadowVisibility[p] = 1.0F` and return [S1, unofficial].
3.  **Hard/Contact Shadow:** If `gShadowMode == kShadowHard` or `gShadowMode == kShadowContact`:
    *   Calculate `baseIndex = p * kMaximumShadowSamples` [S1, unofficial].
    *   Fetch `result = gShadowResults[baseIndex]` [S1, unofficial].
    *   Compute visibility: `gShadowVisibility[p] = VisibilityFromOcclusion(float(result.hit))` [S1, unofficial].
    *   Return [S1, unofficial].
4.  **Soft/Hybrid Shadow Setup:**
    *   Determine `softOffset`: `1` if `gShadowMode == kShadowHybrid`, else `0` [S1, unofficial].
    *   Calculate `softSamples = min(max(gShadowSamples, 1u), kMaximumShadowSamples - softOffset)` [S1, unofficial].
    *   Initialize `occluded = 0u` and `blockerDistance = 0.0F` [S1, unofficial].
5.  **Sample Aggregation:** Loop `sample` from `0` to `softSamples - 1`:
    *   Fetch `result = gShadowResults[baseIndex + softOffset + sample]` [S1, unofficial].
    *   Increment `occluded` by `result.hit` [S1, unofficial].
    *   If `result.hit != 0u`, add `result.distance` to `blockerDistance` [S1, unofficial].
6.  **Occlusion Ratio & Hybrid Override:** Compute `softOcclusion = occluded / softSamples` [S1, unofficial]. If `gShadowMode == kShadowHybrid`, update `softOcclusion = max(softOcclusion, float(gShadowResults[baseIndex].hit))` to include the contact shadow sample [S1, unofficial].
7.  **Visibility Calculation:** Compute final visibility using `VisibilityFromOcclusion(softOcclusion)` and store in `gShadowVisibility[p]` [S1, unofficial].
8.  **Penumbra Calculation:** If `occluded > 0`, compute `penumbraMeters = 2.0 * tan(gShadowSoftnessRadians) * VoxelUnitsToMeters(blockerDistance / occluded)` and store in `gShadowPenumbraMeters[p]` [S1, unofficial].

### Formulas
*   **Soft Occlusion Ratio:**
    $$ softOcclusion = \frac{occluded}{softSamples} $$
    Where `occluded` is the count of hit samples and `softSamples` is the number of processed soft samples [S1, unofficial].
*   **Penumbra Width (Meters):**
    $$ penumbraMeters = 2.0 \times \tan(gShadowSoftnessRadians) \times \text{VoxelUnitsToMeters}\left(\frac{blockerDistance}{occluded}\right) $$
    This is only computed if `occluded > 0` [S1, unofficial].
*   **Visibility from Occlusion:**
    $$ VisibilityFromOcclusion(occlusion) = \text{saturate}(1.0 - \text{saturate}(gShadowStrength) \times \text{saturate}(occlusion)) $$
    Where `saturate(x)` clamps `x` to $[0, 1]$ [G]. The function applies clamping to both the strength and occlusion inputs before multiplication [S1, unofficial].

### Parameters
*   `kMaximumShadowSamples`: `uint`, value 16. The hard limit on shadow samples per pixel [S1, unofficial].
*   `gShadowStrength`: Controls shadow intensity [S1, unofficial].
*   `gShadowSoftnessRadians`: Depends on the light source angular size [S1, unofficial].
*   `gShadowSamples`: Used to compute the actual number of soft samples, clamped between 1 and `kMaximumShadowSamples - softOffset` [S1, unofficial].

### Edge Cases and Pitfalls
*   **No Hits:** If `occluded == 0`, the penumbra remains `0.0` and visibility is `1.0` (fully lit) [S1, unofficial].
*   **Hybrid Mode:** The hybrid mode combines a contact shadow sample (at `baseIndex`) with soft samples. The contact shadow is treated as a binary occlusion that overrides the soft occlusion ratio via a maximum operation [S1, unofficial].
*   **Boundary Conditions:** `softSamples` is clamped by `kMaximumShadowSamples`. If `gShadowSamples` exceeds this, it is capped [S1, unofficial].
*   **Precision:** Distance accumulation in `blockerDistance` may suffer from floating-point precision issues if distances are very large or very small. The source applies `VoxelUnitsToMeters` to the average distance rather than individual samples [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shadow_resolve(pixel_index, g_shadow_results, g_shadow_mode, g_shadow_samples,
                   g_shadow_strength, g_shadow_softness_radians, k_maximum_shadow_samples,
                   voxel_units_to_meters, out_visibility, out_penumbra):
    # 1. Initialization
    out_penumbra[pixel_index] = 0.0
    base_index = pixel_index * k_maximum_shadow_samples

    # 2. Mode Check (Off)
    if g_shadow_mode == "kShadowOff":
        out_visibility[pixel_index] = 1.0
        return

    # 3. Hard/Contact Shadow
    if g_shadow_mode in ("kShadowHard", "kShadowContact"):
        result = g_shadow_results[base_index]
        out_visibility[pixel_index] = visibility_from_occlusion(float(result.hit), g_shadow_strength)
        return

    # 4. Soft/Hybrid Shadow Setup
    soft_offset = 1 if g_shadow_mode == "kShadowHybrid" else 0
    soft_samples = min(max(g_shadow_samples, 1), k_maximum_shadow_samples - soft_offset)
    occluded = 0
    blocker_distance = 0.0

    # 5. Sample Aggregation
    for sample in range(soft_samples):
        result = g_shadow_results[base_index + soft_offset + sample]
        occluded += result.hit
        if result.hit != 0:
            blocker_distance += result.distance

    # 6. Occlusion Ratio & Hybrid Override
    soft_occlusion = occluded / soft_samples
    if g_shadow_mode == "kShadowHybrid":
        contact_result = g_shadow_results[base_index]
        soft_occlusion = max(soft_occlusion, float(contact_result.hit))

    # 7. Visibility Calculation
    out_visibility[pixel_index] = visibility_from_occlusion(soft_occlusion, g_shadow_strength)

    # 8. Penumbra Calculation
    if occluded > 0:
        avg_blocker_voxels = blocker_distance / occluded
        avg_blocker_meters = voxel_units_to_meters(avg_blocker_voxels)
        out_penumbra[pixel_index] = 2.0 * tan(g_shadow_softness_radians) * avg_blocker_meters

def visibility_from_occlusion(occlusion, strength):
    # saturate(x) clamps x to [0.0, 1.0] [G]
    occlusion = max(0.0, min(1.0, occlusion))
    strength = max(0.0, min(1.0, strength))
    return max(0.0, min(1.0, 1.0 - strength * occlusion))
```
## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the number of shadow samples per pixel [G].
*   **Memory Complexity:** $O(N \cdot S)$ for input results, $O(N)$ for output buffers [G].
*   **Strengths:** Provides physically plausible soft shadows and penumbra data for denoising. Supports multiple shadow modes for flexibility [S1, unofficial].
*   **Limitations:** Relies on the quality of the input shadow ray results. If the shadow rays are sparse or noisy, the resolved shadows may be inaccurate [S1, unofficial].
## Background
Shadow Resolve is part of a destructible voxel engine [S1, unofficial]. It is designed to handle shadowing in voxel-based environments where traditional shadow mapping or ray tracing techniques may be inefficient or difficult to apply due to the discrete nature of the volume data [S1, unofficial]. The method aggregates results from parallel shadow rays to produce soft shadows and penumbra information, which can be used for further processing such as denoising [S1, unofficial].
## Sources
[S1] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
