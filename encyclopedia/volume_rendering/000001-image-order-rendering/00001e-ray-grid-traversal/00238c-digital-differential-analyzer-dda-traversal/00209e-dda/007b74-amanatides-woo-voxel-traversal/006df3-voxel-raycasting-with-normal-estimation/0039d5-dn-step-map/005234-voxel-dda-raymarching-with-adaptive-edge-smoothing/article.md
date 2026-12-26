# Voxel DDA Raymarching with Adaptive Edge Smoothing

Also called: Adaptive voxel terrain marching, Corner-based volume smoothing

## Overview
This method extends standard DDA raymarching by sampling corner and edge voxel occupancy to adaptively compute volume content, eliminating stepping artifacts and spikes caused by uniform voxel traversal [S1, unofficial]. Unlike standard DDA which steps uniformly through fixed voxels, this technique smooths terrain surfaces without increasing the step count or requiring geometry subdivision [S1, unofficial]. It builds on [DN_step_map](8596-dn-step-map.md) by refining the surface normal and volume estimation at the hit voxel [G].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, voxel grid data $V$, camera field of view (FOV) [S1, unofficial].
**Outputs:** Hit position, voxel data, surface normal, and adaptive volume content [S1, unofficial].

### Data Structures
The voxel grid stores continuous noise values (floats) [S1, unofficial]. Occupancy states (`AIR`, `SURFACE`, `NON-SURFACE`) are derived during traversal [S1, unofficial]. Each voxel's base height and volume derive from a noise function generating a float value $N$ [S1, unofficial]. The terrain height offset is $H = \lfloor N \rfloor$ (integer part) [S1, unofficial]. The voxel volume content is $V_c = N - H$ (decimal part, $0 \le V_c < 1$) [S1, unofficial].

### Steps
1. **Ray Direction Correction:** Determine the ray direction based on the camera's FOV [S1, unofficial]. If the camera has a negative Z FOV (looking in the negative Z direction), the ray direction $\mathbf{d}$ must be inverted to match the coordinate system [S1, unofficial]. Failure to invert results in swapped entry/exit masks and incorrect terrain rendering [S1, unofficial].
2. **Corner Sampling:** For the current voxel being traversed, sample the occupancy state at its four corners: Northwest (NW), Northeast (NE), Southwest (SW), and Southeast (SE) [S1, unofficial].
3. **Priority Volume Calculation:** If any corner block is `NON-SURFACE` and not `AIR`, set the volume content to maximum ($1.0$) [S1, unofficial]. This `NON-SURFACE` state has the highest priority [S1, unofficial].
4. **Edge Adjacency Check:** If no `NON-SURFACE` blocks exist, check for `AIR` blocks [S1, unofficial]. For each corner, check the adjacent orthogonal blocks (e.g., NW checks West and North) [S1, unofficial]. If either adjacent orthogonal block is `AIR` or `NON-SURFACE`, set the volume content to $0$ (if `AIR`) or maximum (if `NON-SURFACE`) [S1, unofficial]. This adjacency check resolves boundary ambiguity where diagonal blocks are solid but orthogonal neighbors are empty [S1, unofficial].
5. **Zero-Volume Smoothing:** Handle voxels with zero volume to prevent visual spikes and square artifacts [S1, unofficial]. Average adjacent volumes or make zero-volume voxels shallow [S1, unofficial]. This ensures smooth transitions and avoids square artifacts when traversing near empty space [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_adaptive_volume(voxel_pos, noise_func):
    # 1. Get base noise value and derive height/volume
    n_val = noise_func(voxel_pos)
    height_offset = int(n_val)
    base_volume = n_val - height_offset

    # 2. Sample noise values at the four corners of the voxel
    nw_val = noise_func((voxel_pos.x, voxel_pos.y, voxel_pos.z))
    ne_val = noise_func((voxel_pos.x + 1, voxel_pos.y, voxel_pos.z))
    sw_val = noise_func((voxel_pos.x, voxel_pos.y + 1, voxel_pos.z))
    se_val = noise_func((voxel_pos.x + 1, voxel_pos.y + 1, voxel_pos.z))
    corners = [nw_val, ne_val, sw_val, se_val]

    # 3. Priority rule: if any corner is non-surface and non-air, return max volume
    for val in corners:
        if val > 0:  # [G] Standard occupancy threshold for non-air/non-surface
            return 1.0

    # 4. Check orthogonal neighbors for each corner to resolve edge ambiguity
    # NW -> West, North | NE -> East, North | SW -> West, South | SE -> East, South
    orthogonal_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for dx, dy in orthogonal_offsets:
        n_orth = noise_func((voxel_pos.x + dx, voxel_pos.y + dy, voxel_pos.z))
        if n_orth > 0:  # [G] Non-surface neighbor detected
            return 1.0
        if n_orth == 0:  # [G] Air neighbor detected
            return 0.0

    # 5. Zero-Volume Smoothing: average adjacent volumes or make shallow
    if base_volume == 0:
        neighbor_volumes = []
        for ox, oy, oz in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
            n_pos = (voxel_pos.x + ox, voxel_pos.y + oy, voxel_pos.z + oz)
            n_vol = noise_func(n_pos) - int(noise_func(n_pos))
            neighbor_volumes.append(n_vol)
        if neighbor_volumes:
            return sum(neighbor_volumes) / len(neighbor_volumes)
        return 0.0

    return base_volume
```

### Parameters
- **Terrain Height Offset:** Integer part of the noise value (e.g., 6 from 6.9) [S1, unofficial].
- **Voxel Volume:** Decimal part of the noise value (e.g., 0.9 from 6.9) [S1, unofficial].

### Edge Cases and Pitfalls
- **Negative FOV:** If the ray direction is not inverted to match a negative Z FOV, entry/exit masks appear swapped, causing incorrect terrain side rendering [S1, unofficial].
- **Zero-Volume Voxels:** Cause stepping artifacts and spikes; smoothing must account for adjacent empty blocks to avoid sharp transitions and over-elevation at edges [S1, unofficial].
- **Diagonal Artifacts:** Without edge checks, diagonal solid blocks can cause elevation spikes even if orthogonal neighbors are empty [S1, unofficial].

### Subtopics
#### [Corner-based Voxel Volume Calculation](14665-corner-based-voxel-volume-calculation.md)
Calculates volume based strictly on corner occupancy states. It sets itself apart by ignoring orthogonal neighbors, making it faster but prone to boundary artifacts. Choose it when computational budget is tight and terrain is uniformly dense.
#### [Voxel DDA Raymarching with Neighbor-Averaged Entry Interpolation](14668-voxel-dda-raymarching-with-neighbor-averaged-entry-interpola.md)
Averages entry point volumes across neighboring voxels to smooth transitions. It differs by interpolating at the ray entry face rather than evaluating corner/edge priority rules. Choose it when continuous surface gradients are required across voxel boundaries.
#### [Midpoint UV Calculation](14669-midpoint-uv-calculation.md)
Computes texture coordinates at the geometric midpoint of the traversed voxel face. It separates coordinate mapping from volume evaluation, unlike corner-based methods that tie UVs to occupancy logic. Choose it when precise texture alignment is prioritized over adaptive volume weighting.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Reduces visual artifacts without increasing step count [S1, unofficial]. Suitable for real-time rendering [S1, unofficial].
- **Strengths:** Eliminates stepping artifacts and spikes; smooths terrain without geometry subdivision [S1, unofficial].
- **Limitations:** Requires access to corner and edge voxel data; sensitive to noise function continuity [S1, unofficial].
- **When to Use:** Real-time voxel terrain rendering where smooth surfaces are required [S1, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
This method was developed for real-time voxel terrain rendering to address visual artifacts in standard DDA raymarching [S1, unofficial]. It adapts volume calculation based on corner and edge occupancy to smooth terrain surfaces [S1, unofficial].

## Sources
[S1] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)
