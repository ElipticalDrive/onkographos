# Brick-based Volume Raycasting

Also called: Brick-wise processing, Brick-wise raycasting, Bricked volume layout

## Overview
Brick-based volume raycasting is a CPU-based rendering technique that decomposes dense volume data into small, fixed-size 3D blocks (bricks) to exploit spatial locality and improve CPU cache coherence [S1][S2, unofficial]. Unlike linear memory layouts, which suffer from severe view-dependent performance drops due to cache thrashing when rays traverse long distances, brick-based processing maintains constant performance regardless of viewing direction [S2, unofficial]. It achieves this by ensuring that only the relevant portion of the volume resides in the cache at any given time, avoiding the memory overhead associated with spread memory layouts [S2, unofficial].

## How it works
The method operates in four main phases: pre-processing, pre-rendering, rendering, and post-rendering [S1]. It assumes a one-level subdivision hierarchy where bricks are stored linearly in xyz-order, and the bricks themselves are stored linearly in xyz-order [S2, unofficial].

### Inputs and Outputs
*   **Input:** A dense 3D scalar field (volume data), viewing parameters (camera position, direction, field of view), and transfer functions [G].
*   **Output:** A 2D image with color and opacity values [G].

### Data Structures
1.  **Brick Data:** The volume is decomposed into bricks of size $B \times B \times B$. The standard optimal size is $32 \times 32 \times 32$ voxels, corresponding to 64 KB for 16-bit data [S2, unofficial]. Brick dimensions must be a power of two [S2, unofficial].
2.  **Brick Metadata:** For each brick, store min-max density values and quantized binary histograms to enable early ray termination and brick skipping [S1].
3.  **Ray Lists:** Eight distinct lists of bricks are maintained, corresponding to the eight possible viewing octants in 3D space [S1]. Each list contains bricks sorted in front-to-back visibility order relative to the current viewing direction [S1].

### Algorithm Steps
1.  **Pre-processing (One-time):**
    *   Decompose the input volume into $32^3$ bricks [S1].
    *   Store data within bricks and the bricks themselves in common xyz-order [S1][S2, unofficial].
    *   Compute metadata (min/max, histograms) for each brick [S1].
2.  **Pre-rendering (Per Frame):**
    *   Compute the intersection of rays with the volume bounding box [S1].
    *   Determine the viewing octant based on the camera direction [S1].
    *   Select the corresponding brick list from the eight pre-defined lists [S1].
    *   Remove transparent regions from the ray traversal if applicable [S1].
3.  **Rendering (Per Frame):**
    *   Iterate through the selected brick list in visibility order [S1].
    *   For each brick, process the assigned rays [S1].
    *   For each ray segment within the brick:
        *   Perform re-sampling (interpolation) [S1].
        *   Compute gradients [S1].
        *   Apply classification (transfer function) [S1].
        *   Apply shading [S1].
        *   Composite the result using front-to-back accumulation [S1].
    *   Terminate the ray if complete opacity is reached or if the ray has exited all bricks [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def brick_based_ray_casting(volume_data, camera, transfer_function, brick_size=32):
    # 1. Pre-processing (One-time)
    bricks = decompose_volume(volume_data, brick_size)
    brick_metadata = compute_metadata(bricks)
    
    # 2. Pre-rendering (Per Frame)
    brick_lists = build_octant_lists(bricks, brick_size)
    rays = generate_rays(camera, volume_data.shape)
    image = create_empty_image(camera.resolution)
    
    octant_idx = compute_octant_index(camera.direction)
    active_list = brick_lists[octant_idx]
    
    # 3. Rendering (Per Frame)
    for brick_index, ray_indices in active_list:
        brick_data = bricks[brick_index]
        meta = brick_metadata[brick_index]
        
        if meta.max_density < transfer_function.opacity_threshold:
            continue
            
        for ray_idx in ray_indices:
            ray = rays[ray_idx]
            if ray.terminated:
                continue
                
            entry_t, exit_t = compute_brick_intersection(ray, brick_index, brick_size)
            if entry_t is None:
                continue
                
            t = max(entry_t, 0.0)
            dt = ray.step_size
            epsilon = 1e-6
            
            while t < exit_t + epsilon:
                pos = ray.origin + ray.direction * t
                sample = trilinear_sample(brick_data, pos)
                color, alpha = transfer_function.lookup(sample)
                
                image[ray_idx].color += color * alpha * (1.0 - image[ray_idx].alpha)
                image[ray_idx].alpha += alpha * (1.0 - image[ray_idx].alpha)
                
                if image[ray_idx].alpha >= 1.0:
                    ray.terminated = True
                    break
                t += dt
    return image

def decompose_volume(data, brick_size):
    # Returns list of brick data arrays [G]
    pass # Implementation omitted [G]

def compute_metadata(bricks):
    # Returns list of dicts with min/max density and histograms [G]
    pass # Implementation omitted [G]

def build_octant_lists(bricks, brick_size):
    # Returns 8 lists of (brick_index, ray_indices) sorted front-to-back [G]
    pass # Implementation omitted [G]

def generate_rays(camera, volume_shape):
    # Returns list of ray objects with origin, direction, step_size [G]
    pass # Implementation omitted [G]

def create_empty_image(resolution):
    # Returns image buffer initialized to zero [G]
    pass # Implementation omitted [G]

def compute_octant_index(direction):
    idx = 0
    if direction.x < 0: idx |= 1
    if direction.y < 0: idx |= 2
    if direction.z < 0: idx |= 4
    return idx

def compute_brick_intersection(ray, brick_index, brick_size):
    bx0, bx1 = brick_index.x * brick_size, (brick_index.x + 1) * brick_size
    by0, by1 = brick_index.y * brick_size, (brick_index.y + 1) * brick_size
    bz0, bz1 = brick_index.z * brick_size, (brick_index.z + 1) * brick_size
    
    t_min = -float('inf')
    t_max = float('inf')
    
    for axis, (d0, d1) in enumerate([(bx0, bx1), (by0, by1), (bz0, bz1)]):
        dir_val = ray.direction[axis]
        if abs(dir_val) > 1e-8:
            t1 = (d0 - ray.origin[axis]) / dir_val
            t2 = (d1 - ray.origin[axis]) / dir_val
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        else:
            if ray.origin[axis] < d0 or ray.origin[axis] > d1:
                return None, None
                
    if t_max < t_min or t_max < 0:
        return None, None
    return t_min, t_max

def trilinear_sample(data, point):
    # Standard trilinear interpolation [G]
    pass # Implementation omitted [G]
```

### Parameters and Edge Cases
*   **Brick Size:** The optimal brick size is 64 KB ($32 \times 32 \times 32$ voxels for 16-bit data) [S2, unofficial].
*   **Power of Two:** Brick dimensions must be powers of two [S2, unofficial].
*   **Cache Swapping:** In systems with limited cache (e.g., UltraVis), the volume data must map to a private cache block to prevent swapping out with transfer function tables or image tiles [S4, book]. This may require the main memory footprint to be four times the volume size to ensure address space separation [S4, book].
*   **Performance Drop-off:** Increasing brick size beyond the optimal point leads to performance decreases due to exceeding cache capacity and bricking overhead [S2, unofficial].

## Subtopics

### [Tile-based Volume Ray Marching](1678-tile-based-volume-ray-marching.md)
Tile-based volume ray marching is a variant that stores 3D scalar field data in a 1D texture array organized into 2D tiles. It decomposes the volume domain into smaller 2D sub-images to allow cache-friendly access patterns while maintaining continuous interpolation across tile boundaries. Unlike the 3D brick approach which processes 3D blocks, this method focuses on 2D tiling for GPU or specific hardware acceleration, prioritizing texture cache coherence over the explicit 3D brick lists used in CPU-based brick-wise raycasting.

### Brick-based Raycasting with Global Address Lookup
This variant uses a single global address lookup table shared by all blocks to compute indices on the CPU using simple bit manipulations [S3, unofficial]. It avoids inflating blocks with border samples from neighboring blocks, which typically increases total memory usage by approximately 20% for a $32 \times 32 \times 32$ block size [S3, unofficial]. By eliminating this storage redundancy, it prevents inefficient memory usage and reduced effective memory bandwidth [S3, unofficial].

### Bricked Volume Decomposition with Flock of Rays
This technique optimizes cache usage by tracing a "flock" of rays simultaneously across a single brick [S4, book]. The entire flock's data is brought into the private cache block once and discarded after all rays in the flock have finished traversing the brick [S4, book]. This approach requires that the volume data maps into a private cache block to prevent swapping out by competing structures like transfer function tables, which may necessitate a main memory footprint four times the volume size [S4, book].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels traversed, but with a significantly lower constant factor due to cache efficiency [S2, unofficial].
*   **Memory Complexity:** $O(V)$ where $V$ is the volume size. Unlike spread memory layouts which use $4 \times$ memory, brick-based layouts maintain low memory usage [S2, unofficial]. However, the "Flock of Rays" variant may require $4 \times$ memory to ensure private cache mapping [S4, book].
*   **Measured Performance:** On a Pentium 4 Xeon with 512 KB L2 cache, brick-based raycasting with a 64 KB brick size achieves a speedup of approximately 2.8 compared to common raycasting on a linear volume [S2, unofficial]. A 1 KB brick size yields a speedup of about 2.0 [S2, unofficial].
*   **View Dependence:** Linear layouts show enormous performance decreases depending on viewing direction [S2, unofficial]. Brick-based layouts exhibit nearly no view-dependent performance variation [S2, unofficial].
*   **Strengths:** High cache coherency, constant performance across viewing angles, low memory overhead (compared to spread layouts) [S2, unofficial].
*   **Limitations:** Performance decreases if brick size exceeds cache capacity (e.g., >64 KB on 512 KB L2) [S2, unofficial]. Additional addressing overhead for brick traversal compared to linear access [S2, unofficial].

## Background
Brick-based volume raycasting was developed to address the poor CPU utilization caused by cache misses in large volume datasets [S2, unofficial]. It builds on the well-known principle that decomposing data into small bricks exploits cache coherence [S1]. The specific implementation details regarding $32^3$ bricks and 8 viewing octants were presented in early 2000s research for CPU-based volume raycasting [S1]. The technique was further refined to support semitransparent as well as first-hit views with high real-time performance on standard PC hardware, demonstrating significant speedups over linear layouts [S2, unofficial]. Variants using global address lookups and flock-of-rays techniques were explored to further optimize memory bandwidth and cache usage [S3, unofficial][S4, book].

## Sources
[S1] Memory efficient acceleration structures and techniques for CPU-based volume raycasting of large data, https://doi.org/10.1109/svvg.2004.8, fetched 2026-10-26
[S2] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S3] Efficient Volume Visualization of Large Medical Datasets, https://old.cescg.org/CESCG-2004/web/Bruckner-Stefan/html/, fetched 2026-10-30 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
