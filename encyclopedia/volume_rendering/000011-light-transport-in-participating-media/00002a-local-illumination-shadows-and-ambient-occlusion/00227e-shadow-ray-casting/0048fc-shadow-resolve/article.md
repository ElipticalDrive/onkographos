# Shadow Resolve
## Overview
Shadow Resolve aggregates discrete shadow ray casting results into a continuous directional-light visibility value and a penumbra width in metres for spatial denoising [S1, unofficial]. It differs from sibling methods like [Ambient Occlusion via Shadow Rays](878-ambient-occlusion-via-shadow-rays.md), [Lookup Table Shadow Rendering](3588-lookup-table-shadow-rendering.md), [Recursive Ray Tracing](5600-recursive-ray-tracing.md), [Bounded Directional Shadow Ray Generation](12387-bounded-directional-shadow-ray-generation.md), [Shadow Volume Atmospheric Scattering](13668-shadow-volume-atmospheric-scattering.md), [Volumetric Shadow Sampling and Ray Casting](14241-volumetric-shadow-sampling-and-ray-casting.md), [Object Insertion and Shadow Casting](16178-object-insertion-and-shadow-casting.md), and [Extended Triangle Shadow Testing with Barycentric Coordinates](17431-extended-triangle-shadow-testing-with-barycentric-coordinate.md) by operating exclusively on pre-casted per-pixel shadow samples rather than performing ray traversal itself [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** `StructuredBuffer<TraceResult> gShadowResults` at register `t6` [S1, unofficial].
*   **Output:** `RWStructuredBuffer<float> gShadowVisibility` at register `u2` [S1, unofficial].
*   **Output:** `RWStructuredBuffer<float> gShadowPenumbraMeters` at register `u3` [S1, unofficial].
*   **Constants:** `cbuffer ShadowResolveConstants` at register `b1` containing `uint gShadowPixelCount` and three padding `uint`s [S1, unofficial].

**Data Structures**
*   `TraceResult`: Contains `hit` (uint, 0 or 1) and `distance` (float) [S1, unofficial].
*   `gShadowResults`: A structured buffer where each pixel occupies a contiguous block of samples starting at `baseIndex = pixelIndex * kMaximumShadowSamples` [S1, unofficial].

**Parameters**
*   `kMaximumShadowSamples`: Maximum number of shadow samples per pixel, value 16 [S1, unofficial].
*   `gShadowMode`: Enum controlling shadow evaluation (`kShadowOff`, `kShadowHard`, `kShadowContact`, `kShadowHybrid`, or soft mode) [S1, unofficial].
*   `gShadowSamples`: Requested number of soft samples [S1, unofficial].
*   `gShadowSoftnessRadians`: Angular softness parameter for penumbra calculation [S1, unofficial].
*   `gShadowStrength`: Shadow intensity multiplier [S1, unofficial].
*   `VoxelUnitsToMeters(value)`: Function or macro that converts a voxel-space distance to metres [S1, unofficial].

**Steps**
1.  Initialize `gShadowPenumbraMeters[pixelIndex] = 0.0F` [S1, unofficial].
2.  If `gShadowMode == kShadowOff`, set `gShadowVisibility[pixelIndex] = 1.0F` and return [S1, unofficial].
3.  If `gShadowMode == kShadowHard` or `gShadowMode == kShadowContact`, compute `baseIndex = pixelIndex * kMaximumShadowSamples` [S1, unofficial]. Fetch `result = gShadowResults[baseIndex]` [S1, unofficial]. Set `gShadowVisibility[pixelIndex] = VisibilityFromOcclusion(float(result.hit))` and return [S1, unofficial].
4.  For soft/hybrid shadows, determine `softOffset` (1 if `gShadowMode == kShadowHybrid`, else 0) [S1, unofficial]. Compute `softSamples = min(max(gShadowSamples, 1u), kMaximumShadowSamples - softOffset)` [S1, unofficial]. Initialize `occluded = 0u`, `blockerDistance = 0.0F`, and `softOcclusion = 0.0F` [S1, unofficial].
5.  Loop `sample` from 0 to `softSamples - 1`: fetch `result = gShadowResults[baseIndex + softOffset + sample]` [S1, unofficial]. Increment `occluded` by `result.hit` [S1, unofficial]. If `result.hit != 0u`, add `result.distance` to `blockerDistance` [S1, unofficial].
6.  If `gShadowMode == kShadowHybrid`, update `softOcclusion = max(softOcclusion, float(gShadowResults[baseIndex].hit))` to include the contact shadow sample [S1, unofficial].
7.  Compute `softOcclusion = occluded / softSamples` [S1, unofficial]. Set `gShadowVisibility[pixelIndex] = VisibilityFromOcclusion(softOcclusion)` [S1, unofficial].
8.  If `occluded > 0`, compute `penumbraMeters = 2.0 * tan(gShadowSoftnessRadians) * VoxelUnitsToMeters(blockerDistance / occluded)` and store in `gShadowPenumbraMeters[pixelIndex]` [S1, unofficial].

**Formulas**
*   Visibility from occlusion:
    $$ VisibilityFromOcclusion(occlusion) = \text{saturate}(1.0 - \text{saturate}(gShadowStrength) \times \text{saturate}(occlusion)) $$
    where $\text{saturate}(x) = \max(0.0, \min(1.0, x))$ [S1, unofficial].
*   Penumbra width:
    $$ penumbraMeters = 2.0 \times \tan(gShadowSoftnessRadians) \times VoxelUnitsToMeters\left(\frac{blockerDistance}{occluded}\right) $$
    Calculated only if `occluded > 0` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class TraceResult:
    hit: int
    distance: float

def shadow_resolve(pixel_index: int, g_shadow_results: list, g_shadow_mode: str,
                   g_shadow_samples: int, g_shadow_softness_radians: float,
                   g_shadow_strength: float, voxel_units_to_meters) -> tuple:
    k_maximum_shadow_samples = 16
    penumbra_meters = 0.0

    if g_shadow_mode == 'kShadowOff':
        return 1.0, 0.0

    base_index = pixel_index * k_maximum_shadow_samples

    if g_shadow_mode in ('kShadowHard', 'kShadowContact'):
        result = g_shadow_results[base_index]
        visibility = visibility_from_occlusion(float(result.hit), g_shadow_strength)
        return visibility, 0.0

    soft_offset = 1 if g_shadow_mode == 'kShadowHybrid' else 0
    soft_samples = min(max(g_shadow_samples, 1), k_maximum_shadow_samples - soft_offset)

    occluded = 0
    blocker_distance = 0.0
    soft_occlusion = 0.0

    for sample in range(soft_samples):
        result = g_shadow_results[base_index + soft_offset + sample]
        occluded += result.hit
        if result.hit != 0:
            blocker_distance += result.distance

    if g_shadow_mode == 'kShadowHybrid':
        contact_hit = g_shadow_results[base_index].hit
        soft_occlusion = max(soft_occlusion, float(contact_hit))

    soft_occlusion = occluded / soft_samples
    visibility = visibility_from_occlusion(soft_occlusion, g_shadow_strength)

    if occluded > 0:
        penumbra_meters = 2.0 * math.tan(g_shadow_softness_radians) * voxel_units_to_meters(blocker_distance / occluded)

    return visibility, penumbra_meters

def visibility_from_occlusion(occlusion: float, strength: float) -> float:
    saturate = lambda x: max(0.0, min(1.0, x))
    return saturate(1.0 - saturate(strength) * saturate(occlusion))
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel, proportional to `softSamples` (capped at 16) [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for output buffers, where $N$ is the pixel count [S1, unofficial].
*   **Strengths:** Produces continuous visibility and penumbra data suitable for spatial denoising [S1, unofficial]. Supports hard, contact, hybrid, and soft shadow evaluation modes [S1, unofficial].
*   **Limitations:** Requires pre-casted shadow results and does not perform ray traversal itself [S1, unofficial]. Output precision depends on the accuracy of input `TraceResult` distances and hit flags [S1, unofficial].

## Background
Shadow Resolve originates from the destructible voxel engine implementation by HiroSakuraba [S1, unofficial]. It is designed for GPU-based shadow resolution in voxel-based environments using structured buffers [S1, unofficial].

## Sources
[S1] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
