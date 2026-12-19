# Stratified Cosine-Weighted Diffuse Ray Generation

Also called: Stratified Cosine-Weighted Diffuse Ray Generation for One-Bounce Voxel GI, bounded one-bounce voxel GI ray gen

## Overview
Generates stratified cosine-weighted diffuse rays for bounded one-bounce voxel global illumination, sampling from primary hit positions [S1, unofficial]. It differs from its parent [Grid Ray Sampler](3930-grid-ray-sampler.md) by transforming primary intersection points into secondary GI rays using stratified sampling to reduce variance, rather than sampling camera rays directly [G]. It is distinct from [Refined Ray Generation via PDF Sampling](6837-refined-ray-generation-via-pdf-sampling.md) by using a fixed cosine-weighted hemisphere distribution rather than importance sampling based on surface BRDFs [G].

## How it works
**Inputs:**
- `globalIndex`: The unique thread ID in the compute dispatch [S1, unofficial].
- `activeSamples`: The number of GI samples actually requested for the current pixel [S1, unofficial].
- `primary.hit`: A boolean or uint indicating if the primary ray hit a surface [S1, unofficial].
- `normal`: The surface normal at the primary hit point [S1, unofficial].
- `pixelIndex`: Derived from `globalIndex` [S1, unofficial].

**Outputs:**
- A `TraceRay` structure containing the ray origin, direction, max distance, and ID, written to an output buffer [S1, unofficial].

**Data Structures:**
- `TraceRay`: Contains `origin` (vec3), `direction` (vec3), `maxDistance` (float), and `id` (uint) [G].
- `randomPair`: A 2D vector representing the stratified sample coordinates [S1, unofficial].

**Parameters:**
- `kMaximumGiSamples` (uint): Maximum number of GI samples per pixel, fixed at 16 [S1, unofficial].
- `gGiPrimaryRayCount` (uint): Number of primary rays processed in the previous pass [S1, unofficial].
- `gGiFrameSeed` (uint): Seed for the PCG random number generator [S1, unofficial].
- `gGlobalIlluminationMode` (uint): Controls GI activation; GI is active when equal to `kGlobalIlluminationVoxelOneBounce` [S1, unofficial].
- `gGlobalIlluminationSamples` (uint): User-requested number of GI samples per pixel [S1, unofficial].
- `gShadowBiasMeters` (float): Shadow bias in meters, converted to voxel units for ray origin offset [S1, unofficial].
- `gGlobalIlluminationMaxDistanceMeters` (float): Maximum distance for GI rays in meters, converted to voxel units [S1, unofficial].

**Steps:**
1. **Map Thread ID:** Calculate `pixelIndex` and `sampleIndex` from `globalIndex`. If `globalIndex >= totalCapacity`, return [S1, unofficial].
   $$ \text{pixelIndex} = \lfloor \text{globalIndex} / k\text{MaximumGiSamples} \rfloor $$
   $$ \text{sampleIndex} = \text{globalIndex} \pmod{k\text{MaximumGiSamples}} $$
2. **Fetch Primary Result:** Retrieve the primary trace result for `pixelIndex`. If `primary.hit == 0u` or `sampleIndex >= activeSamples`, return an empty `TraceRay` [S1, unofficial].
3. **Compute Stratified Sample:** Generate a 2D stratified sample coordinate `randomPair` using a rotated Hammersley sequence, seeded by a PCG hash of the pixel index and frame seed [S1, unofficial].
   $$ \text{randomPair} = \text{RotatedHammersley2D}(\text{sampleIndex}, \text{activeSamples}, \text{PcgHash}(\text{pixelIndex} \oplus g\text{GiFrameSeed})) $$
4. **Sample Direction:** Compute the ray direction by sampling from a cosine-weighted hemisphere oriented along the surface normal [S1, unofficial].
   $$ \text{ray.direction} = \text{CosineWeightedHemisphereSample}(\text{normal}, \text{randomPair}) $$
5. **Set Ray Properties:** Set the ray origin (primary hit position offset by shadow bias in voxel units), max distance (`gGlobalIlluminationMaxDistanceMeters` in voxel units), and ID, then write to the output buffer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_stratified_cosine_diffuse_ray(global_index, k_maximum_gi_samples, active_samples, primary_results, g_gi_frame_seed, shadow_bias_voxels, max_distance_voxels, total_capacity):
    # Step 1: Map Thread ID
    if global_index >= total_capacity:
        return None

    pixel_index = global_index // k_maximum_gi_samples
    sample_index = global_index % k_maximum_gi_samples

    # Step 2: Fetch Primary Result
    if pixel_index not in primary_results:
        return None

    primary = primary_results[pixel_index]
    if not primary['hit'] or sample_index >= active_samples:
        return None

    normal = primary['normal']
    position = primary['position']

    # Step 3: Compute Stratified Sample
    seed = pixel_index ^ g_gi_frame_seed
    random_pair = rotated_hammersley_2d(sample_index, active_samples, pcg_hash(seed))

    # Step 4: Sample Direction
    direction = cosine_weighted_hemisphere_sample(normal, random_pair)

    # Step 5: Set Ray Properties
    origin = position + normal * shadow_bias_voxels
    trace_ray = {
        'origin': origin,
        'direction': direction,
        'max_distance': max_distance_voxels,
        'id': global_index
    }
    return trace_ray

def rotated_hammersley_2d(i, n, seed):
    # Standard Hammersley sequence with random rotation [G]
    x = i / n
    y = reverse_bits(i, 16) / 65536.0
    angle = pcg_hash(seed + i) * 2.0 * math.pi
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    rx = x * cos_a - y * sin_a
    ry = x * sin_a + y * cos_a
    return (rx, ry)

def cosine_weighted_hemisphere_sample(normal, uv):
    # Standard cosine-weighted hemisphere sampling [G]
    theta = 2.0 * math.pi * uv[0]
    phi = math.acos(math.sqrt(uv[1]))
    local_dir = (math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi))
    # Construct orthonormal basis from normal
    if abs(normal[2]) < 0.9999:
        up = (0.0, 0.0, 1.0)
    else:
        up = (1.0, 0.0, 0.0)
    tangent = normalize(cross(normal, up))
    bitangent = cross(normal, tangent)
    world_dir = (tangent[0]*local_dir[0] + bitangent[0]*local_dir[1] + normal[0]*local_dir[2],
                 tangent[1]*local_dir[0] + bitangent[1]*local_dir[1] + normal[1]*local_dir[2],
                 tangent[2]*local_dir[0] + bitangent[2]*local_dir[1] + normal[2]*local_dir[2])
    return world_dir

def pcg_hash(value):
    state = value * 6364136223846793005 + 1442695040888963407
    return (state >> 16) & 0xFFFFFFFF

def reverse_bits(value, num_bits):
    result = 0
    for _ in range(num_bits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)
```

**Edge Cases and Pitfalls:**
- If `primary.hit` is false, no ray is generated [S1, unofficial].
- If `sampleIndex` exceeds `activeSamples`, the ray is skipped [S1, unofficial].
- If `globalIndex` exceeds `totalCapacity`, the thread returns early [S1, unofficial].
- Shadow bias must be converted to voxel units consistently with other distance parameters [S1, unofficial].

## Subtopics

### GI Update Pass
Refreshes one irradiance-atlas texel (one voxel face) per fragment [S2, unofficial]. It calculates voxel coordinates from `gl_FragCoord.xy` and `u_dims` [S2, unofficial]. It returns black if the voxel is out of bounds, not filled, or if the neighbor in the face normal direction is filled and has transmission <= 0.0 (occluding) [S2, unofficial]. It generates a random number using a hash of voxel coordinates, face, and frame [S2, unofficial]. It samples a direction using `cosine_sample(faceNrm, rng)` [S2, unofficial]. It traces a ray from `vec3(v) + 0.5 + faceNrm * (0.5 + EPS)` [S2, unofficial]. If it hits, it samples `voxel_outgoing_radiance(hitCell, hitNormal)`; otherwise, it samples the environment [S2, unofficial]. It blends the result into the atlas using `mix(prev, sampled, 1.0 / (u_gi_frame + 1))` [S2, unofficial].

## Operating characteristics
- Time complexity: Not given in the sources. [S1, unofficial]
- Memory complexity: Not given in the sources. [S1, unofficial]
- Performance: Not given in the sources. [S1, unofficial]
- Strengths: Reduces variance in one-bounce GI through stratified sampling [S1, unofficial].
- Limitations: Limited to one-bounce GI; requires accurate primary hit data [S1, unofficial].
- When to use: Real-time or near-real-time one-bounce voxel GI with reduced noise [S1, unofficial].
- When not to use: Multi-bounce GI or high-fidelity indirect lighting without temporal accumulation [S1, unofficial].

## Background
Originated in the context of voxel-based global illumination, specifically for bounded one-bounce GI [S1, unofficial]. The method leverages stratified sampling techniques to improve the quality of diffuse GI in voxel environments [S1, unofficial].

## Sources
[S1] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
[S2] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
