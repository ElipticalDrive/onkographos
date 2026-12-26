# Distance Map Acceleration

Also called: Chebyshev distance map ray traversal, Distance Field Ray Marching Acceleration, Space-Leaping with Distance Transformation, Chebyshev distance-based approach, Distance-Based Empty Space Skipping, Empty space skipping using distance maps, Ray Traversal with Distance Map Skipping, Accelerated Volume Rendering with Chebyshev Distance Maps, Chebyshev Distance ESS, DT-based Space Leaping, Chebyshev Distance Maps, Voxel Distance Skipping

## Overview
Distance Map Acceleration is a GPU-accelerated empty space skipping technique that uses a precomputed Chebyshev distance map to skip multiple blocks with a single sample during ray casting [S2]. It builds on [Occupancy Grid and Map-Based Empty Space Skipping](3852-occupancy-grid-and-map-based-empty-space-skipping.md) by using continuous distance values to leap over empty regions within and behind objects rather than stopping at block boundaries [S2]. Unlike CPU-based approaches, this method is fully GPU-accelerated and can resume traversal in empty space [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric data (scalar field), transfer function parameters (intensity/gradient thresholds), camera ray parameters (origin, direction, entry/exit points) [S2][S4, unofficial].
*   **Output:** Rendered image pixels [G].
*   **Precomputed Structures:** Occupancy map (binary), Distance map (Chebyshev distances), optionally Gradient map [S1][S4, unofficial].

**Data Structures:**
1.  **Occupancy Map:** A 3D texture of resolution $d_{occ} = d_{vol} / B$, where $B$ is the block size [S1]. Each voxel stores a boolean indicating if the corresponding volume block contains active voxels [S1].
2.  **Distance Map:** A 3D texture of resolution lower than the volume, typically matching the occupancy map resolution [S1, S2]. Each voxel stores the Chebyshev distance to the nearest occupied block [S1]. Occupied blocks have a distance of 0 [S2].
3.  **Transfer Function Uniform:** A buffer containing `imin`, `imax`, `gmin`, `gmax` parameters [S4, unofficial].

**Algorithm Steps:**

1.  **Preprocessing (Compute Shaders):**
    *   **Gradient Map (Optional):** If `use_precomputed_gradient` is true, compute gradient magnitudes for all voxels using the tetrahedron method [S1]. Store in a 3D texture.
        *   *Tetrahedron Method:* For a voxel at `pos`, sample 4 neighbors: `pos + k.xyy`, `pos + k.yyx`, `pos + k.yxy`, `pos + k.xxx` where `k = ivec2(1, -1)` [S1]. Compute gradient direction:
            $$ \mathbf{g} = 0.25 \cdot (k_{xyy} \cdot V_{xyy} + k_{yyx} \cdot V_{yyx} + k_{yxy} \cdot V_{yxy} + k_{xxx} \cdot V_{xxx}) $$
            Return `length(g)` [S1].
    *   **Occupancy Map:** For each block defined by $u_{occ}$, determine if it is occupied [S1].
        *   *Volume Rendering:* Occupied if any voxel in the block has non-zero alpha according to the transfer function [S1].
        *   *Isosurface Rendering:* Occupied if the isosurface threshold lies between the min and max voxel values in the block. Add a 1-voxel halo around the block to handle boundary cases [S1].
    *   **Distance Map:** Compute Chebyshev distance from each block to the nearest occupied block [S1, S2].

2.  **Ray Traversal (Fragment/Compute Shader):**
    For each pixel, cast a ray from $t_{entry}$ to $t_{exit}$ [S1].

    3.  **Calculate Sampling Parameters:**
        Determine the number of equidistant samples $n$ required to ensure at least one sample per voxel on average:
        $$ n = \lceil \max \vec{x}(\mathbf{d}) \cdot \| \mathbf{t}_{\text{exit}} - \mathbf{t}_{\text{entry}} \| \cdot f \rceil $$
        where $\mathbf{d}$ is the ray direction, $f \ge 1$ is a sampling factor (quality adjustment), and $\max \vec{x}$ is the maximum component operator [S1].
        Calculate the step in normalized texture coordinates:
        $$ \Delta t = \frac{t_{\text{exit}} - t_{\text{entry}}}{n - 1} $$
        The $i$-th sampling point is:
        $$ \mathbf{t}_i = \mathbf{t}_{\text{entry}} + i \cdot \Delta t \quad \text{for } i = 0 \dots n-1 $$
        Map volume texture coordinates $t_{vol}$ to occupancy map coordinates $t_{occ}$:
        $$ t_{occ} = \frac{d_{vol}}{B \cdot d_{occ}} t_{vol} = \frac{1}{B} t_{vol} $$
        (Assuming $d_{occ} = d_{vol}/B$) [S1].

    4.  **Skip Logic:**
        Let current normalized position be $u_M$ (mapped to occupancy grid) [S2].
        Sample the distance map at $u_M$ to get distance $D$ (in blocks) [S2].
        Calculate the number of steps $\Delta i$ to jump to the next non-empty region or the end of the current empty region:
        $$ \Delta i = \max \left( \min \left[ (\text{step}(-\Delta \mathbf{u}_M) + \text{sign}(\Delta \mathbf{u}_M) \cdot D + \mathbf{r}_M) \Delta \mathbf{u}_M^{-1} \right], 1 \right) $$
        Where $\Delta \mathbf{u}_M$ is the change in occupancy coordinates per sample, and $\mathbf{r}_M$ is an implementation-specific remainder term (definition not given in sources) [S2].
        *Simplified Interpretation:* If the distance map value is $D$, jump $D$ blocks. The exact step count $\Delta i$ ensures the ray lands exactly on the boundary of the empty region or the next occupied block [S2].

    5.  **Update Position:**
        $$ u_{new} = u_{current} + \Delta i \cdot \Delta \mathbf{u}_M $$
        If the new position is still in empty space (distance map value > 0), repeat step 4 [S2].

    6.  **Sampling:**
        Once an occupied region is reached, sample the volume (and gradient map if used) at the calculated $\mathbf{t}_i$ positions [S1]. Composite the color and opacity using standard volume rendering integration (e.g., front-to-back compositing) [G].

    7.  **Termination:**
        Stop if the ray exits the volume or if early ray termination (ERT) is triggered [S1][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distance_map_ray_traverse(ray_origin, ray_direction, t_entry, t_exit, block_size, occupancy_map, distance_map, tf_params):
    # Map ray to occupancy grid coordinates
    u_occ = ray_origin / block_size
    delta_u_occ = ray_direction / block_size
    
    # Calculate sampling parameters
    n = ceil(max_component(ray_direction) * norm(t_exit - t_entry) * sampling_factor)
    delta_t = (t_exit - t_entry) / (n - 1)
    
    for i in range(n):
        t_i = t_entry + i * delta_t
        u_occ_i = t_i / block_size
        
        # Sample distance map
        D = distance_map.sample(u_occ_i)
        
        if D == 0:
            # Occupied block: sample volume
            color, alpha = sample_volume(t_i, tf_params)
            composite(color, alpha)
        else:
            # Empty block: calculate skip steps using Eq. 11
            step_neg = 1.0 if delta_u_occ < 0 else 0.0
            sign_val = 1.0 if delta_u_occ > 0 else (-1.0 if delta_u_occ < 0 else 0.0)
            r_M = 0.0  # Remainder term; definition not given in sources
            delta_i = max(min((step_neg + sign_val * D + r_M) / delta_u_occ), 1)
            
            # Jump to next region
            u_occ_i += delta_i * delta_u_occ
            t_i = u_occ_i * block_size
            i = max(0, i + delta_i - 1)
            
        if early_ray_termination():
            break
```

**Parameters:**
*   $B$: Block size (e.g., $4^3$). Reduces memory by factor $B^3$ [S1].
*   $f$: Sampling factor ($\ge 1$) [S1].
*   `imin`, `imax`: Intensity thresholds for transfer function (default 0.1, 1.0) [S4, unofficial].
*   `gmin`, `gmax`: Gradient thresholds (default 0.0, 0.2) [S4, unofficial].
*   `clip_distance`: Distance from camera to clip volume (default 1.0f in benchmarks) [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Transfer Function Changes:** Updating the distance map when the transfer function changes can cause stuttering. Solution: Defer updates to a separate GPU thread and swap buffers when ready [S2].
*   **Boundary Conditions:** For isosurface rendering, a 1-voxel halo around blocks is required to ensure isosurfaces at block boundaries are not missed [S1].
*   **Precision:** Floating point precision in mapping $t_{vol}$ to $t_{occ}$ must be handled carefully, especially if $B$ does not evenly divide $d_{vol}$ [S1].

## Subtopics

### [Partitioned Distance Map Combination](1191-partitioned-distance-map-combination.md)
Runtime assembly phase merging precomputed partitioned distance maps into a single global map for empty space skipping using a ping-pong buffer strategy. Chosen when memory bandwidth limits binding multiple distance maps simultaneously.

### [Occupancy Map Generation](1197-occupancy-map-generation.md)
GPU compute shader routine generating occupancy maps from volume, gradient, and ITF textures using configurable reduction block sizes. Chosen as a precomputation step for empty space skipping in ray casting.

### [Ray Marching with Occupancy Grid Skipping](20643-ray-marching-with-occupancy-grid-skipping.md)
GPU-accelerated ray marching using a 3D occupancy grid for visibility culling rather than continuous distance fields. Chosen when binary occupancy culling is sufficient and scene contractions need handling.

### Brick-based Volume Rendering with Distance Table Skip
A raycasting method that renders volumetric data stored in a brick structure using a distance table for empty space skipping and trilinear interpolation for non-homogeneous bricks [S6, unofficial]. It precomputes skip tables for empty space skipping: for `i` from 0 to `MAX_DISTANCE`, calculate `toSkip = int(float(i)/samplingRate)`, then `incrTable[i]=(toSkip+1)*delta` and `incr[i]=toSkip+1` [S6, unofficial]. For each pixel, it computes camera space coordinates, initializes accumulators, and loops while opacity is below 0.95f and within max depth, determining brick indices and looking up opacity from an EDT LUT to composite colors [S6, unofficial].

### Hierarchical Volume Coherence Optimization
An optimization that reduces rendering cost by exploiting coherent regions of uninteresting voxels (opacity zero) using a hierarchical data structure to compute ray intersections [S7, unofficial]. It encodes coherence in volume data using a hierarchical enumeration represented by a pyramid of binary volumes, which is used to efficiently compute intersections between viewing rays and regions of interest in the data [S7, unofficial].

### Distance Encoding
A technique to skip empty regions by encoding at each voxel the distance to the closest non-transparent voxel [S3, unofficial]. It uses this distance information to efficiently skip empty regions during ray casting [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(d_{vol})$ for distance map generation [G]. Ray traversal is $O(N_{samples})$ where $N_{samples}$ is significantly reduced by skipping [S1].
*   **Memory Complexity:** Occupancy and Distance maps require $O(d_{vol}/B^3)$ memory. For $B=4$, this is 1/64th of the volume memory [S1].
*   **Performance:** On average, Chebyshev distance ESS more than doubled the performance of SparseLeap (5.3x vs 2.5x relative speedup) [S2]. On high occupancy scenes (e.g., King Snake at 43.9%), it improved frame rate by 1.5x, whereas other methods did not improve it [S2].
*   **Strengths:** Fully GPU-accelerated; can resume traversal in empty space within and behind objects; lower memory overhead than full-resolution distance fields [S2].
*   **Limitations:** Distance map updates cause stuttering if not deferred; performance gain decreases with very high occupancy [S2].
*   **When to Use:** Large sparse volumes with significant empty space; real-time rendering on GPU [S2].
*   **When Not to Use:** Very dense volumes where skipping provides little benefit.

## Background
The method was introduced in a 2019 SIGGRAPH Asia technical brief [S2]. It extends earlier CPU-based approaches by Sramek and Kaufman [2000] and Zdiderveld et al. [1992] by implementing the Chebyshev distance transformation and ray traversal entirely on the GPU using Vulkan compute shaders [S2][S5, unofficial]. The method is implemented in the open-source renderer `VkVolume` [S4, unofficial].

## Sources
[S1] Efficient ray casting of volumetric images using distance maps for empty space skipping, https://doi.org/10.1007/s41095-019-0155-y, fetched 2026-10-24
[S2] Accelerated Volume Rendering with Chebyshev Distance Maps, https://doi.org/10.1145/3355088.3365164, fetched 2026-11-06
[S3] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S4] GitHub - LDeakin/VkVolume: Vulkan-based volume renderer with efficient ..., https://github.com/LDeakin/VkVolume, fetched 2026-10-26 (unofficial)
[S5] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S6] besnik/parallel-volume-rendering, https://github.com/besnik/parallel-volume-rendering, fetched 2026-10-27 (unofficial)
[S7] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
