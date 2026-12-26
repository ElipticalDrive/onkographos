# Spatially Cached Raytraced Ambient Occlusion

Also called: Spatial Hashing for Raytraced Ambient Occlusion

## Overview
Spatially Cached Raytraced Ambient Occlusion is an optimization for raytraced ambient occlusion that stores accumulated occlusion values in spatial cells within a hashmap [S1, unofficial]. Because ambient occlusion is view-independent, these values can be accumulated into a cell without reprojection when the camera moves [S1, unofficial]. The method distinguishes itself from naive RTAO by caching results to avoid redundant ray tracing for static geometry across frames [S1, unofficial]. It differs from sibling methods like Evans Ambient Occlusion or Zhukov Ambient Occlusion by relying on spatial hashing and atomic accumulation rather than different sampling or approximation strategies [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Face position (`face_pos`), face normal (`normal`), pixel coordinate (`pixel`), frame index (`uniforms.frame_index`), cell size, hash map parameters, and voxel grid data [S1, unofficial].
*   **Outputs:** Updated hash map payloads containing occlusion count and sample count; the final AO value is derived from the hash map in a separate shading pass [S1, unofficial].

**Data Structures:**
1.  **`spatial_hash_key`**: A struct containing two 32-bit unsigned integers: `hash` (spatial hash key derived from position and normal) and `checksum` (checksum for collision verification) [S1, unofficial].
2.  **`hash_payloads`**: An array of 32-bit unsigned integers. The layout packs two 16-bit values: the upper 16 bits store `occlusion_count` (number of rays that hit geometry), and the lower 16 bits store `ray_count` (total number of rays cast for this cell, typically `VX_AO_RAYS_PER_PIXEL`) [S1, unofficial].
3.  **`hash_checksums`**: An array of 32-bit unsigned integers storing the checksum for each hash slot [S1, unofficial].
4.  **`hash_frames`**: An array of 32-bit unsigned integers storing the last frame index in which each hash slot was accessed [S1, unofficial].

**Parameters:**
*   `VX_AO_HASH_MASK`: Bitmask for the hash map size (e.g., `0xFFFFFF` for a 16 million element power-of-two map) [S1, unofficial].
*   `VX_AO_MAX_CELL_AGE`: Maximum age in frames before a cell is considered expired and overwritten [S1, unofficial].
*   `VX_AO_SAMPLE_LIMIT`: Maximum number of samples allowed per hash cell before accumulation stops [S1, unofficial].
*   `VX_AO_RAYS_PER_PIXEL`: Number of rays cast per pixel for the AO calculation [S1, unofficial].
*   `cell_size`: Size of the spatial cell for hashing [S1, unofficial].
*   Hash map size: 16 million elements, recommended to prevent running out of space during rapid camera movement at 4k resolutions [S1, unofficial].

**Steps:**
1.  **Generate Key:** Compute the spatial hash key from the face position and normal: `key = make_spatial_hash_key(face_pos, normal, cell_size)` [S1, unofficial].
2.  **Lookup/Insert:** Call `spatial_hash_find_or_insert(key)` to find or allocate an index in the hash map [S1, unofficial].
3.  **Check Validity:** If the returned index is `0xFFFFFFFF` (lookup failed) or the current sample count in the payload exceeds `VX_AO_SAMPLE_LIMIT`, return immediately without casting rays [S1, unofficial].
4.  **Offset Ray Origin:** Calculate the ray origin by offsetting the face position along the normal: `pos = offset_ray(face_pos, normal)` [S1, unofficial].
5.  **Generate Frame Seed:** Create a seed based on the current frame index to vary the sampling pattern across frames:
    $$ \text{frame\_seed} = (\text{frame\_index} \times 0x9E3779B9, \text{pcg}(\text{frame\_index} \oplus 0xA511E9B3)) $$
6.  **Generate Pixel Noise:** Compute a 2D noise vector based on the pixel coordinate and frame seed:
    $$ \text{pixel\_noise} = \text{as\_normalized\_float}(\text{pcg2d}(\text{pixel} \oplus \text{frame\_seed})) $$
7.  **Initialize Count:** Set `occlusion_count = 0` [S1, unofficial].
8.  **Cast Rays:** Loop `i` from `0` to `VX_AO_RAYS_PER_PIXEL - 1`:
    a. Calculate sample direction `u`:
       $$ u = \text{frac}(\text{pixel\_noise} + \text{r2\_sequence}(i)) $$
    b. Sample hemisphere:
       $$ v = \text{sample\_cosine\_weighted\_hemisphere}(u) $$
    c. Orient direction:
       $$ \text{dir} = \text{orient\_sample\_direction}(v, \text{normal}) $$
    d. Perform DDA ray march against the voxel grid for `uniforms.rtao_radius` [S1, unofficial].
    e. If a hit is detected, increment `occlusion_count` [S1, unofficial].
9.  **Atomic Update:** Atomically add the results to the hash map payload at the found index:
    $$ \text{hash\_payloads}[index] \leftarrow \text{hash\_payloads}[index] + ((\text{occlusion\_count} \ll 16) \mid \text{VX\_AO\_RAYS\_PER\_PIXEL}) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
VX_AO_HASH_MASK = 0xFFFFFF
VX_AO_MAX_CELL_AGE = 20
VX_AO_SAMPLE_LIMIT = 1000
VX_AO_RAYS_PER_PIXEL = 8
VX_AO_HASH_PROBE_COUNT = 16

# Helper functions defined per implementation requirements
def hash32(val):
    h = val * 0x9E3779B9
    h = (h ^ (h >> 16)) * 0x85EBCA6B
    h = (h ^ (h >> 13)) * 0xC2B2AE35
    return h & 0xFFFFFFFF

def make_spatial_hash_key(pos, normal, cell_size):
    qx, qy, qz = int(pos[0] / cell_size), int(pos[1] / cell_size), int(pos[2] / cell_size)
    h = hash32((qx, qy, qz))
    c = hash32((qx, qy, qz, normal[0], normal[1], normal[2]))
    return {"hash": h, "checksum": c}

def offset_ray(face_pos, normal):
    return (face_pos[0] + normal[0] * 1e-3, face_pos[1] + normal[1] * 1e-3, face_pos[2] + normal[2] * 1e-3)

def pcg(seed):
    state = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFF
    return ((state >> 16) ^ state) & 0xFFFFFFFF

def pcg2d(seed):
    return (pcg(seed), pcg(seed + 1))

def as_normalized_float(u):
    return u / 4294967296.0

def frac(x):
    return x - math.floor(x)

def r2_sequence(i):
    return (i / 1000.0, (i * 0.6180339887) % 1.0)

def sample_cosine_weighted_hemisphere(u):
    theta = u[0] * 2 * math.pi
    phi = math.sqrt(u[1])
    return (phi * math.cos(theta), phi * math.sin(theta), math.sqrt(1 - u[1]))

def orient_sample_direction(local_v, normal):
    up = normal
    right = (1, 0, 0) if abs(up[0]) < 0.999 else (0, 1, 0)
    right = (right[1]*up[2]-right[2]*up[1], right[2]*up[0]-right[0]*up[2], right[0]*up[1]-right[1]*up[0])
    forward = (up[1]*right[2]-up[2]*right[1], up[2]*right[0]-up[0]*right[2], up[0]*right[1]-up[1]*right[0])
    return (local_v[0]*right[0]+local_v[1]*forward[0]+local_v[2]*up[0],
            local_v[0]*right[1]+local_v[1]*forward[1]+local_v[2]*up[1],
            local_v[0]*right[2]+local_v[1]*forward[2]+local_v[2]*up[2])

def dda(origin, direction, radius):
    t = 0.0
    step = 0.01
    while t < radius:
        if voxel_hit(origin[0] + direction[0]*t, origin[1] + direction[1]*t, origin[2] + direction[2]*t):
            return True
        t += step
    return False

def atomic_cas(arr, index, expected, desired):
    old = arr[index]
    if old == expected:
        arr[index] = desired
    return old

def atomic_exchange(arr, index, desired):
    old = arr[index]
    arr[index] = desired
    return old

def atomic_add(arr, index, val):
    arr[index] += val

def compute_spatially_cached_rtao(face_pos, normal, pixel, uniforms, hash_payloads, hash_checksums, hash_frames):
    # 1. Generate Key
    key = make_spatial_hash_key(face_pos, normal, uniforms.cell_size)
    
    # 2. Lookup/Insert
    index = spatial_hash_find_or_insert(key, uniforms, hash_checksums, hash_frames, hash_payloads)
    
    # 3. Check Validity
    current_ray_count = hash_payloads[index] & 0xFFFF
    if index == 0xFFFFFFFF or current_ray_count >= VX_AO_SAMPLE_LIMIT:
        return

    # 4. Offset Ray Origin
    pos = offset_ray(face_pos, normal)
    
    # 5. Generate Frame Seed
    frame_seed_x = uniforms.frame_index * 0x9E3779B9
    frame_seed_y = pcg(uniforms.frame_index ^ 0xA511E9B3)
    frame_seed = (frame_seed_x, frame_seed_y)
    
    # 6. Generate Pixel Noise
    pixel_noise = as_normalized_float(pcg2d((pixel[0] ^ frame_seed[0], pixel[1] ^ frame_seed[1])))
    
    # 7. Initialize Count
    occlusion_count = 0
    
    # 8. Cast Rays
    for i in range(VX_AO_RAYS_PER_PIXEL):
        u = frac((pixel_noise[0] + r2_sequence(i)[0], pixel_noise[1] + r2_sequence(i)[1]))
        v = sample_cosine_weighted_hemisphere(u)
        dir = orient_sample_direction(v, normal)
        if dda(pos, dir, uniforms.rtao_radius):
            occlusion_count += 1
            
    # 9. Atomic Update
    update_value = (occlusion_count << 16) | VX_AO_RAYS_PER_PIXEL
    atomic_add(hash_payloads, index, update_value)

def spatial_hash_find_or_insert(key, uniforms, hash_checksums, hash_frames, hash_payloads):
    frame = uniforms.frame_index
    index = key["hash"] & VX_AO_HASH_MASK
    
    for probe in range(VX_AO_HASH_PROBE_COUNT):
        ex_checksum = atomic_cas(hash_checksums, index, 0, key["checksum"])
        
        if ex_checksum == 0 or ex_checksum == key["checksum"]:
            atomic_exchange(hash_frames, index, frame)
            return index
            
        ex_frame = hash_frames[index]
        
        if frame - ex_frame > VX_AO_MAX_CELL_AGE:
            atomic_exchange(hash_checksums, index, key["checksum"])
            atomic_exchange(hash_payloads, index, 0)
            atomic_exchange(hash_frames, index, frame)
            return index
            
        index = (index + 1) & VX_AO_HASH_MASK
        
    return 0xFFFFFFFF
```

**Edge Cases and Pitfalls:**
*   **Hash Map Saturation:** At 4k resolutions, the algorithm sometimes fails to find a free slot older than 20 frames, necessitating a larger hash map (16 million elements) [S1, unofficial].
*   **Atomic Overhead:** The hashmap lookup involves multiple atomic operations (`InterlockedCompareExchange`, `InterlockedExchange`, `InterlockedAdd`), which add overhead compared to regular buffer reads [S1, unofficial].
*   **Register Allocation:** Maintaining many `float3` variables during the computation can bloat register allocation, reducing shader occupancy (e.g., from ~40% to ~20% in some implementations) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Hash map lookup is $O(1)$ average case but with a high constant factor due to atomic operations and potential linear probing [S1, unofficial].
*   **Memory Complexity:** $O(M)$ where $M$ is the hash map size (16 million elements) [S1, unofficial]. Requires storage for `hash_payloads`, `hash_checksums`, and `hash_frames` [S1, unofficial].
*   **Measured Performance:** On a Macbook Air (M2) with the Sponza scene at 4k resolution:
    *   Baseline RTAO: 39.04 FPS (46.16 ms) [S1, unofficial].
    *   With SC-RTAO (Cell size 5→10): 71.73 FPS (23.50 ms), an ~83.72% improvement [S1, unofficial].
    *   Further optimizations (checkerboard update, rasterized brick coordinates) pushed FPS to ~72.00 (19.33 ms) [S1, unofficial].
*   **Strengths:** Significant performance improvement in static or slowly moving scenes by avoiding redundant ray tracing [S1, unofficial]. View-independent accumulation allows for smooth camera movement without reprojection artifacts [S1, unofficial].
*   **Limitations:** High memory usage for the hash map [S1, unofficial]. Atomic operations add overhead compared to regular buffer reads [S1, unofficial]. Precision issues with `float3` can impact shader occupancy [S1, unofficial].
*   **When to Use:** Scenes with significant static geometry where AO is a major performance bottleneck [S1, unofficial].

## Background
Spatially Cached Raytraced Ambient Occlusion was introduced in August 2026 as an optimization for a voxel raytracer, documented in the "Voxel Raytracer Devlog" by the author of the `nelari.us` blog [S1, unofficial]. The method was added in commit `4a6c4b7` to address performance issues in the RTAO hashmap update pass [S1, unofficial]. It builds on the concept of spatial hashing for raytraced ambient occlusion, leveraging the view-independence of AO to cache results across frames [S1, unofficial].

## Sources
[S1] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
