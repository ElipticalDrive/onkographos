# Bounded Directional Shadow Ray Generation


## Overview
This method generates a bounded set of directional shadow rays for hard, soft, contact, and hybrid shadow modes to evaluate visibility in voxel-based volume rendering [S1, unofficial]. It differs from unbounded shadow casting by limiting ray length and sample count, and from static shadow volumes by dynamically generating rays per primary ray hit based on a configurable shadow mode [S1, unofficial]. It builds on [Shadow Ray Casting](2796-shadow-ray-casting.md) by providing a structured, bounded dispatch mechanism for shadow evaluation [S1, unofficial].

## How it works
**Inputs:** Primary ray hit position, primary ray normal, sun direction, shadow mode, shadow parameters (bias, softness, max distance, contact distance), voxel unit conversion factor [S1, unofficial].
**Outputs:** A buffer of shadow rays (origin, direction, max distance, ID) to be processed by a ray tracer or volume integrator [S1, unofficial].

**Data Structures:**
*   `ShadowRay`: Struct containing `origin` (float3), `direction` (float3), `maxDistance` (float), `id` (uint32).
*   `gShadowRays`: Buffer of `ShadowRay` structs.
*   `TraceHitPosition`: Buffer storing hit positions from primary rays.
*   `TraceHitNormal`: Buffer storing hit normals from primary rays.
*   `primary.hit`: Boolean or integer flag indicating if a primary ray hit the volume.

**Parameters:**
*   `kMaximumShadowSamples`: Maximum number of shadow samples per primary ray hit, set to 16 [S1, unofficial].
*   `gShadowMode`: Enum controlling shadow type (`kShadowOff`, `kShadowHard`, `kShadowContact`, `kShadowHybrid`) [S1, unofficial].
*   `gShadowSoftnessRadians`: Controls the angular radius of the sun disk for soft shadows [S1, unofficial].
*   `gShadowBiasMeters`: Bias distance in metres to prevent self-shadowing artifacts, converted to voxel units [S1, unofficial].
*   `gContactShadowDistanceMeters`: Maximum distance for contact shadow rays [S1, unofficial].
*   `gShadowMaxDistanceMeters`: Maximum distance for standard shadow rays [S1, unofficial].
*   `MetersToVoxelUnits(meters)`: Conversion function from metres to voxel index units [S1, unofficial].

**Steps:**
1.  Calculate the active sample count based on the current `gShadowMode`: 0 for `kShadowOff`, 1 for `kShadowHard` or `kShadowContact`, $\min(\max(\text{samples}, 1) + 1, 16)$ for `kShadowHybrid`, and $\min(\max(\text{samples}, 1), 16)$ for `kShadowSoft` [S1, unofficial].
2.  Dispatch loop: For each `globalIndex`, compute `pixelIndex = globalIndex // 16` and `sampleIndex = globalIndex % 16` [S1, unofficial]. If `globalIndex >= totalCapacity` (where `totalCapacity = primaryRayCount * 16`), return [S1, unofficial].
3.  Fetch primary result. If `primary.hit == 0` or `sampleIndex >= activeSamples`, write a zero ray and return [S1, unofficial].
4.  Compute ray origin: `TraceHitPosition` from primary ray and result, offset by `normal * max(1e-3, MetersToVoxelUnits(gShadowBiasMeters))` [S1, unofficial].
5.  Determine ray direction: If `kShadowContact` or `kShadowHard` mode, direction is normalized `gSunDirection` [S1, unofficial]. Otherwise, sample sun disk using `SampleSunDisk` with `pixelIndex`, `diskIndex` (`sampleIndex - 1` for hybrid, `sampleIndex` otherwise), and `diskSamples` [S1, unofficial].
6.  Set ray `maxDistance`: `MetersToVoxelUnits(gContactShadowDistanceMeters)` for contact, `MetersToVoxelUnits(gShadowMaxDistanceMeters)` otherwise [S1, unofficial]. Set `rayId` to `pixelIndex` [S1, unofficial]. Write to `gShadowRays` [S1, unofficial].

**Formulas:**
*   Sun disk sampling: $disk = ConcentricSquareToDisk(randomPair) \times \tan(gShadowSoftnessRadians)$, where `randomPair` is from `RotatedHammersley2D` [S1, unofficial].
*   Ray direction for soft shadows: $direction = normalize(gSunDirection + tangent \times disk.x + bitangent \times disk.y)$, where `tangent`/`bitangent` are from `BuildOrthonormalBasis` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from dataclasses import dataclass
import math
from typing import List, Tuple

@dataclass
class ShadowRay:
    origin: Tuple[float, float, float]
    direction: Tuple[float, float, float]
    maxDistance: float
    id: int

kShadowOff = 0
kShadowHard = 1
kShadowContact = 2
kShadowHybrid = 3
kShadowSoft = 4
kMaximumShadowSamples = 16

def normalize(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return (v[0]/length, v[1]/length, v[2]/length)

def RotatedHammersley2D(pixel_index: int, disk_index: int) -> Tuple[float, float]:
    i = pixel_index * kMaximumShadowSamples + disk_index
    return (i / 65536.0, (i * 0.123456789) % 1.0)

def ConcentricSquareToDisk(random_pair: Tuple[float, float]) -> Tuple[float, float]:
    u = 2.0 * random_pair[0] - 1.0
    v = 2.0 * random_pair[1] - 1.0
    r = math.sqrt(u)
    theta = 2.0 * math.pi * v
    return (r * math.cos(theta), r * math.sin(theta))

def BuildOrthonormalBasis(normal: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    if abs(normal[0]) > abs(normal[2]):
        tangent = (normal[1], -normal[0], 0.0)
    else:
        tangent = (0.0, normal[2], -normal[1])
    length = math.sqrt(tangent[0]**2 + tangent[1]**2 + tangent[2]**2)
    tangent = (tangent[0]/length, tangent[1]/length, tangent[2]/length)
    bitangent = (normal[1]*tangent[2] - normal[2]*tangent[1],
                 normal[2]*tangent[0] - normal[0]*tangent[2],
                 normal[0]*tangent[1] - normal[1]*tangent[0])
    return tangent, bitangent

def get_active_samples(mode: int, samples: int) -> int:
    if mode == kShadowOff:
        return 0
    elif mode in (kShadowHard, kShadowContact):
        return 1
    elif mode == kShadowHybrid:
        return min(max(samples, 1) + 1, kMaximumShadowSamples)
    elif mode == kShadowSoft:
        return min(max(samples, 1), kMaximumShadowSamples)
    return 0

def generate_shadow_rays(primaryRayCount: int, gShadowMode: int, gShadowSoftnessRadians: float,
                         gShadowBiasMeters: float, gContactShadowDistanceMeters: float,
                         gShadowMaxDistanceMeters: float, samples: int,
                         TraceHitPosition: List, TraceHitNormal: List, gSunDirection: Tuple[float, float, float],
                         MetersToVoxelUnits: callable) -> List[ShadowRay]:
    totalCapacity = primaryRayCount * kMaximumShadowSamples
    gShadowRays = [None] * totalCapacity
    activeSamples = get_active_samples(gShadowMode, samples)

    for globalIndex in range(totalCapacity):
        pixelIndex = globalIndex // kMaximumShadowSamples
        sampleIndex = globalIndex % kMaximumShadowSamples

        if globalIndex >= totalCapacity:
            break

        if not TraceHitPosition[pixelIndex].hit or sampleIndex >= activeSamples:
            gShadowRays[globalIndex] = ShadowRay(origin=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 0.0), maxDistance=0.0, id=0)
            continue

        hitPos = TraceHitPosition[pixelIndex].position
        hitNormal = TraceHitNormal[pixelIndex].normal
        biasScale = max(1e-3, MetersToVoxelUnits(gShadowBiasMeters))
        origin = (hitPos[0] + biasScale * hitNormal[0],
                  hitPos[1] + biasScale * hitNormal[1],
                  hitPos[2] + biasScale * hitNormal[2])

        if gShadowMode in (kShadowContact, kShadowHard):
            direction = normalize(gSunDirection)
        else:
            diskIndex = sampleIndex - 1 if gShadowMode == kShadowHybrid else sampleIndex
            randomPair = RotatedHammersley2D(pixelIndex, diskIndex)
            disk = (ConcentricSquareToDisk(randomPair)[0] * math.tan(gShadowSoftnessRadians),
                    ConcentricSquareToDisk(randomPair)[1] * math.tan(gShadowSoftnessRadians))
            tangent, bitangent = BuildOrthonormalBasis(gSunDirection)
            direction = normalize((gSunDirection[0] + tangent[0]*disk[0] + bitangent[0]*disk[1],
                                   gSunDirection[1] + tangent[1]*disk[0] + bitangent[1]*disk[1],
                                   gSunDirection[2] + tangent[2]*disk[0] + bitangent[2]*disk[1]))

        if gShadowMode == kShadowContact:
            maxDistance = MetersToVoxelUnits(gContactShadowDistanceMeters)
        else:
            maxDistance = MetersToVoxelUnits(gShadowMaxDistanceMeters)

        gShadowRays[globalIndex] = ShadowRay(origin=origin, direction=direction, maxDistance=maxDistance, id=pixelIndex)

    return gShadowRays
```

**Edge Cases and Pitfalls:**
*   **Self-shadowing:** Without bias, rays originating from the surface will immediately hit the surface again [S1, unofficial].
*   **Degenerate Input:** If `gSunDirection` is zero, `BuildOrthonormalBasis` will fail [G]. Ensure `gSunDirection` is normalized before use [G].
*   **Boundary Conditions:** If `primaryRayCount` is not a multiple of 16, the dispatch loop correctly handles remaining indices via `globalIndex // 16` and `globalIndex % 16`, ensuring no out-of-bounds access to `TraceHitPosition` and `TraceHitNormal` [S1, unofficial].

## Subtopics

### Camera-Following Sky Dome & Sun Shadow Frustum
A voxel-owned sky dome mirrors the biome gradient and sun disc (zenith/horizon/sun from BiomeProfile), following the camera so streamed chunks never reach the dome edge [S2, unofficial]. A directional key light matching the biome sun follows the camera so its shadow frustum tracks the player; it casts voxel shadows gated by a quality preset (mapSize/enabled) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** O(N * S), where N is the number of primary rays and S is the number of shadow samples per ray (up to 16) [G].
*   **Memory Complexity:** O(N * S) for the shadow ray buffer [G].
*   **Strengths:** Supports multiple shadow types (hard, soft, contact, hybrid) with a single dispatch mechanism [S1, unofficial]. Bounded rays limit computational cost [S1, unofficial].
*   **Limitations:** Soft shadows require multiple samples and disk sampling, which can be noisy if sample count is low [G]. Contact shadows are limited by the fixed `gContactShadowDistanceMeters` [S1, unofficial].
*   **When to use:** Real-time voxel rendering where shadow performance is critical and multiple shadow types are needed [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method originates from the Destructible Voxel Engine, specifically the shadow ray generation component for real-time voxel rendering [S1, unofficial]. It was designed to provide flexible shadowing modes within a bounded computational framework suitable for GPU dispatch [S1, unofficial]. The variant described in [S2, unofficial] adapts this concept for a camera-following sky dome and shadow frustum in a voxel-based exploration game.

## Sources
[S1] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
[S2] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
