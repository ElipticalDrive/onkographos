# Slab-based Raycasting

Also called: Image-order bricking, Slab-based Raycaster

## Overview
Slab-based raycasting is a CUDA-specific acceleration technique for direct volume rendering that groups rays into rectangular screen regions (slabs) to cache sampled voxel data in shared memory [S1]. It solves the performance bottleneck of gradient calculation for lighting models (e.g., Phong) by reusing samples for adjacent rays, distinguishing itself from hardware texture caching by being most effective when the volume resolution is high relative to the viewport size [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume texture, camera parameters (view plane, projection type), thread block dimensions ($bs_x, bs_y$), slab depth parameter ($sd$) [S1][S2, unofficial].
*   **Output:** Rendered image pixels with lighting and compositing applied [S1].

**Data Structures:**
*   **Shared Memory Cache:** A 3D array of size $bs_x \times bs_y \times sd$ storing sampled voxel values (color/opacity) [S1][S2, unofficial].
    *   Dimensions: $bs_x$ (threads in x-dimension), $bs_y$ (threads in y-dimension), $sd$ (samples per ray) [S1][S2, unofficial].
    *   Total size: $bs_x \times bs_y \times sd \times \text{sizeof(sample)}$ [S1][S2, unofficial].
    *   Layout: Rays with the same distance to the camera lie on the same slice (z-dimension) in the cache [S1].

**Parameters:**
*   $bs$: Thread block size ($bs_x \times bs_y$). Influences shared memory usage and occupancy [S2, unofficial].
*   $sd$: Slab depth. Controls the number of samples written into the cache per ray simultaneously [S1][S2, unofficial]. Optimal value $sd_{opt}$ depends on the dataset [S1][S2, unofficial].
*   Typical Values: On GTX 280, optimal configurations often approach the 16 kB shared memory limit (e.g., 15,360 bytes for $bs=16\times30, sd=16$) [S1][S2, unofficial].

**Algorithm Steps:**

1.  **Start Point Preprocessing:**
    *   To ensure correct gradient calculation, all ray start points in a slab must have the same distance to the camera [S1].
    *   Threads in a block use shared memory and synchronization to find the minimum camera distance among all rays in the slab [S1].
    *   Each ray's start point is adjusted to this minimum distance [S1].
    *   **Pitfall:** If the view plane is not parallel to a side of the proxy geometry cube, rays have different distances, causing incorrect gradients [S1]. This alignment step solves that [S1].
    *   **Boundary Check:** Before each 3D texture fetch, check if texture coordinates lie outside $[0,1]^3$ due to modified start points [S1].

2.  **Main Loop Part 1 (Cache Fill):**
    *   Traverse the ray from the start point.
    *   Write up to $sd$ samples into the shared memory cache [S1].
    *   Rays with the same distance to the camera occupy the same slice in the cache [S1].
    *   **Border Handling:** For rays adjacent to the slab boundary, execute only Part 1 to write samples into the cache for inner rays' gradient calculation [S1]. This prevents grid pattern artifacts caused by gradient discontinuities [S1][S2, unofficial].

3.  **Synchronization:**
    *   Perform a thread barrier synchronization (`__syncthreads()`) after filling the cache to ensure all samples are available [S1].

4.  **Main Loop Part 2 (Lighting and Compositing):**
    *   Traverse the ray again, starting from the beginning [S1].
    *   Read samples directly from shared memory instead of the texture [S1].
    *   Apply lighting and compositing using the cached samples [S1].

5.  **Gradient Calculation:**
    *   Calculate gradients in eye space using adjacent samples [S1].
    *   Neighbors are taken from:
        *   Top, left, bottom, right rays on the same slice (same camera distance) [S1].
        *   Next and previous samples on the current ray [S1].
    *   Transform gradients from eye space to object space for lighting [S1].
    *   **Pitfall:** Gradients computed from slab data are less exact than those from basic raycasting [S1][S2, unofficial].

6.  **Early Ray Termination (ERT):**
    *   ERT is less efficient because only complete slabs can be terminated, not individual rays [S1][S2, unofficial].
    *   Determine if *all* rays in the slab have reached the required alpha threshold before terminating further traversal [S1].
    *   Use a flag in shared memory for synchronization to check the status of all rays [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def slab_based_raycasting(volume, ray_origins, ray_directions, step_size, bs_x, bs_y, sd, vol_min, vol_max):
    # Shared memory simulation
    cache = [[[[0.0 for _ in range(sd)] for _ in range(bs_y)] for _ in range(bs_x)]]
    min_dist = float('inf')
    slab_terminated = False

    # 1. Start Point Preprocessing
    # Find minimum distance to camera for all rays in the block
    for i in range(bs_y):
        for j in range(bs_x):
            idx = i * bs_x + j
            dist = (ray_origins[idx][0]**2 + ray_origins[idx][1]**2 + ray_origins[idx][2]**2)**0.5
            if dist < min_dist:
                min_dist = dist
    # Adjust start points to min_dist
    for i in range(bs_y):
        for j in range(bs_x):
            idx = i * bs_x + j
            dist = (ray_origins[idx][0]**2 + ray_origins[idx][1]**2 + ray_origins[idx][2]**2)**0.5
            scale = min_dist / dist
            ray_origins[idx] = [ray_directions[idx][0]*scale, ray_directions[idx][1]*scale, ray_directions[idx][2]*scale]

    # 2. Main Loop Part 1: Fill Cache
    for i in range(bs_y):
        for j in range(bs_x):
            idx = i * bs_x + j
            origin = ray_origins[idx]
            direction = ray_directions[idx]
            is_border = (i == 0 or i == bs_y-1 or j == 0 or j == bs_x-1)
            
            for k in range(sd):
                pos = [origin[0] + direction[0]*(k+1)*step_size,
                       origin[1] + direction[1]*(k+1)*step_size,
                       origin[2] + direction[2]*(k+1)*step_size]
                if vol_min[0] <= pos[0] <= vol_max[0] and \
                   vol_min[1] <= pos[1] <= vol_max[1] and \
                   vol_min[2] <= pos[2] <= vol_max[2]:
                    val = volume[pos[0], pos[1], pos[2]]
                else:
                    val = 0.0
                cache[j][i][k] = val
            
            # Border rays only execute Part 1 to provide samples for inner rays' gradients [S1]
            if is_border:
                continue

    # 3. Synchronization
    # __syncthreads__()

    # 4. Main Loop Part 2: Lighting and Compositing
    for i in range(bs_y):
        for j in range(bs_x):
            idx = i * bs_x + j
            origin = ray_origins[idx]
            direction = ray_directions[idx]
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0
            
            for k in range(sd):
                sample = cache[j][i][k]
                
                # Gradient Calculation in eye space [S1]
                top = cache[j][i-1][k] if i > 0 else sample
                bottom = cache[j][i+1][k] if i < bs_y-1 else sample
                left = cache[j-1][i][k] if j > 0 else sample
                right = cache[j+1][i][k] if j < bs_x-1 else sample
                next_s = cache[j][i][k+1] if k+1 < sd else sample
                prev_s = cache[j][i][k-1] if k > 0 else sample
                
                grad_eye = [right - left, top - bottom, next_s - prev_s]
                grad_obj = grad_eye # Transform to object space [S1]
                
                # Phong lighting [S1]
                light_intensity = 1.0 + sum(grad_obj) * 0.1
                
                # Compositing
                alpha = sample * 0.5
                color = sample * light_intensity
                acc_color = [acc_color[d] + color * alpha * (1 - acc_alpha) for d in range(3)]
                acc_alpha = acc_alpha + alpha * (1 - acc_alpha)
                
                # Early Ray Termination (ERT) check [S1]
                if acc_alpha > 0.95:
                    slab_terminated = True
                    break
            
            # write_pixel(idx, acc_color)

    # 5. ERT Synchronization
    # If slab_terminated, all rays in slab stop traversal [S1]
```

**Edge Cases and Pitfalls:**
*   **Gradient Accuracy:** Gradients are less exact than basic raycasting [S1][S2, unofficial].
*   **Grid Artifacts:** If border handling is omitted, grid patterns appear due to gradient discontinuities [S1][S2, unofficial].
*   **ERT Efficiency:** Solid/non-transparent data suffers performance decreases because only complete slabs can be terminated [S1][S2, unofficial].
*   **Shared Memory Limits:** High shared memory usage may limit concurrency (e.g., only one block per multiprocessor on GTX 280) [S1][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on slab depth and viewport size. Overhead for basic raycasting (no lighting) is 23-67% due to cache management [S1][S2, unofficial].
*   **Memory Complexity:** Shared memory usage is $bs_x \times bs_y \times sd$ samples [S1][S2, unofficial].
*   **Measured Performance:**
    *   **GTX 280, vmhead (512x512x294, 16-bit, semi-transparent):** Slab-based Phong lighting achieved 67.9 FPS vs 38.1 FPS for basic CUDA (+78.2% speedup) with $bs=16\times30, sd=16$ [S1][S2, unofficial].
    *   **GTX 280, engine (256x256x128, 8-bit, solid):** Slab-based Phong lighting achieved 77.1 FPS vs 77.6 FPS for basic CUDA (-0.6% change) with $bs=8\times16$ [S1][S2, unofficial].
    *   **Speedup Range:** 12-78% for large 16-bit semi-transparent datasets; performance decreases for small 8-bit solid datasets [S2, unofficial].
*   **Scaling:** Speedup decreases with increasing viewport size because hardware texture cache hits increase with locality [S2, unofficial].
*   **Strengths:** Significant speedup for lighting calculations on high-resolution, semi-transparent data [S1][S2, unofficial].
*   **Limitations:** Inefficient for basic raycasting (overhead); less efficient ERT for solid data; less exact gradients [S1][S2, unofficial].
*   **When to Use:** Direct volume rendering with lighting (Phong) on high-resolution, semi-transparent data [S1][S2, unofficial].
*   **When Not to Use:** Basic raycasting without lighting; small, solid datasets; viewports where hardware cache locality is high [S1][S2, unofficial].

## Background
*   **Origin:** Introduced in the paper "An Advanced Volume Raycasting Technique Using GPU Stream Processing" [S1][S2, unofficial].
*   **History:** Developed as an alternative to object-order bricking, which was problematic for CUDA due to limited shared memory and difficult ray setup for individual bricks [S1]. It leverages the CUDA architecture's shared memory for image-order processing [S1].
*   **Usage:** Designed for direct volume rendering, particularly useful for semi-transparent data [S2, unofficial].

## Sources
[S1] AN ADVANCED VOLUME RAYCASTING TECHNIQUE USING GPU STREAM PROCESSING, https://pdfs.semanticscholar.org/102e/328f78bd5f5f07b13b172fae5f6cf58c818e.pdf, fetched 2026-10-26
[S2] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2010/28432/, fetched 2026-10-27 (unofficial)
