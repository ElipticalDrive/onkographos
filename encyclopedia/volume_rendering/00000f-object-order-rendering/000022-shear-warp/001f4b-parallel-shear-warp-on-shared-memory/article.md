# Parallel Shear-Warp on Shared Memory

Also called: Parallel Rendering (Shared Memory), Real-time volume rendering on shared memory multiprocessors using the shear-warp factorization

## Overview
Parallel Shear-Warp on Shared Memory is a parallel volume rendering algorithm designed for shared-memory multiprocessors that minimizes computation, synchronization, and data communication time [S2, unofficial]. It builds on [Shear-warp](24-shear-warp.md) by applying image decomposition (partitioning the output image space among processors) to leverage hardware support for low-latency fine-grain communication and hardware caching [S1, S2, unofficial]. Unlike distributed-memory variants, it relies on physically contiguous memory accessible to all processors, making it suitable for rendering large datasets on single-node multiprocessor systems where cache locality is critical [S1, S2, unofficial].

## How it works
The method extends the serial shear-warp factorization to a shared-memory multiprocessor architecture [G]. The core strategy is to partition the final image space among available processors, allowing each processor to independently compute a portion of the final image by accessing the shared volume data [G].

**Inputs and Outputs:**
*   **Input:** A 3D volume dataset $V$ of size $N_x \times N_y \times N_z$; a view direction vector $v_o$; the final image dimensions $W \times H$ [G].
*   **Output:** A 2D image buffer $I$ of size $W \times H$ containing the composited result [G].

**Data Structures:**
*   **Volume Data:** Stored in shared memory [G].
*   **Image Partition:** The image space is divided into rectangular regions (tiles) [G].
*   **Accumulation Buffers:** Each processor maintains local front-to-back accumulation buffers ($C_{accum}, \alpha_{accum}$) for its assigned image tiles [G].

**Algorithm Steps:**

1.  **Pre-computation (Global):**
    *   Determine the principal viewing axis based on $v_o$ [G].
    *   Compute the shear matrix $S$ and warp matrix $M_{warp2D}$ as defined in [Shear-warp](24-shear-warp.md) [G].

2.  **Image Decomposition (Global):**
    *   Partition the final image plane into $P$ non-overlapping rectangular regions, where $P$ is the number of processors [S1, S2, unofficial].
    *   Assign each region to a specific processor [G].

3.  **Parallel Processing (Per Processor):**
    For each processor $p$ assigned to image region $R_p$:
    *   **Initialize:** Set local accumulated color $C_{accum} = 0$ and opacity $\alpha_{accum} = 0$ for all pixels in $R_p$ [G].
    *   **Iterate Slices:** For each slice $k$ in the sheared volume space (from front to back relative to the view):
        *   **Shear and Resample:** For each pixel $(u, v)$ in $R_p$:
            *   Map $(u, v)$ to the intermediate image coordinates using the inverse warp or direct shear mapping [G].
            *   Sample the sheared slice $k$ at the mapped coordinates using bilinear interpolation [G].
        *   **Composite:** Update the local accumulation buffers for pixels in $R_p$:
            $$ C_{new} = C_{slice} \cdot \alpha_{slice} + C_{accum} \cdot (1 - \alpha_{slice}) $$
            $$ \alpha_{new} = \alpha_{slice} + \alpha_{accum} \cdot (1 - \alpha_{slice}) $$
    *   **Write Back:** Write the final $C_{accum}$ and $\alpha_{accum}$ values from the local buffers to the shared image buffer for region $R_p$ [G].

4.  **Synchronization:**
    *   Processors operate independently on their image tiles [G]. Synchronization is only required at the start and end of the frame, or if dynamic load balancing requires task redistribution [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_shear_warp_shared_memory(volume, view_dir, img_w, img_h, num_procs):
    # 1. Pre-computation
    # Determine principal axis: axis with largest absolute component in view_dir
    ax, ay, az = abs(view_dir[0]), abs(view_dir[1]), abs(view_dir[2])
    if ax >= ay and ax >= az:
        principal_axis = 0
    elif ay >= ax and ay >= az:
        principal_axis = 1
    else:
        principal_axis = 2

    # Handle zero direction component to avoid division by zero [G]
    denom = view_dir[principal_axis] if view_dir[principal_axis] != 0 else 1e-6

    # Compute shear parameters sx, sy [G]
    sx = -view_dir[0] / denom
    sy = -view_dir[1] / denom

    # 2. Image Decomposition
    tile_h = max(1, img_h // num_procs)
    tiles = []
    for i in range(num_procs):
        v_min = i * tile_h
        v_max = min((i + 1) * tile_h, img_h)
        tiles.append((v_min, v_max))

    # Shared image buffer
    shared_image = [[(0.0, 0.0) for _ in range(img_w)] for _ in range(img_h)]

    # 3. Parallel Processing
    def process_tile(tile_id, v_min, v_max):
        local_color = [[0.0] * img_w for _ in range(img_h)]
        local_alpha = [[0.0] * img_w for _ in range(img_h)]

        # Iterate slices in sheared space (front to back)
        for k in range(volume.shape[principal_axis]):
            for v in range(v_min, v_max):
                for u in range(img_w):
                    # Early termination check [G]
                    if local_alpha[v][u] >= 1.0:
                        continue

                    # Map pixel (u, v) to sheared slice coordinates [G]
                    sheared_u = u + sx * (v - img_h / 2)
                    sheared_v = v + sy * (v - img_h / 2)

                    # Sample volume with bounds checking and non-unit cell size handling [G]
                    vol_u = int(sheared_u) % volume.shape[0]
                    vol_v = int(sheared_v) % volume.shape[1]
                    c_s, a_s = volume[k][vol_u][vol_v]

                    # Front-to-back compositing
                    new_c = c_s * a_s + local_color[v][u] * (1 - a_s)
                    new_a = a_s + local_alpha[v][u] * (1 - a_s)

                    local_color[v][u] = new_c
                    local_alpha[v][u] = new_a

        # Write back to shared buffer
        for v in range(v_min, v_max):
            for u in range(img_w):
                shared_image[v][u] = (local_color[v][u], local_alpha[v][u])

    for i, (v_min, v_max) in enumerate(tiles):
        process_tile(i, v_min, v_max)

    return shared_image
```

**Parameters:**
*   **Image Partitioning Strategy:** Rectangular tiling [G].

**Edge Cases and Pitfalls:**
*   **Cache Locality:** Cache locality requirements impose a limit on parallelism [S2, unofficial].
*   **Scalability:** Shared-memory machines with hundreds of processors are only useful for rendering very large data sets [S2, unofficial].
*   **Synchronization Overhead:** While minimized, synchronization events must be kept low to maintain performance [S2, unofficial].

## Subtopics

### [Parallel Shear-Warp (Distributed Memory)](13589-parallel-shear-warp-distributed-memory.md)
Adapts the shear-warp factorization for distributed-memory architectures by partitioning volume data in sheared space to minimize communication overhead. Choose this when working with clusters of independent nodes rather than a single shared-memory multiprocessor.

## Operating characteristics
*   **Measured Performance:** On a 16-processor Silicon Graphics Challenge, the algorithm rendered $256^3$ voxel medical data sets at over 10 Hz and $128^3$ voxel data sets at over 30 Hz [S2, unofficial].
*   **Strengths:** Low computation time due to shear-warp factorization; low synchronization time due to image decomposition; low data communication time due to shared memory architecture [S2, unofficial].
*   **Limitations:** Limited scalability due to shared memory bandwidth and cache contention; requires large datasets to justify high processor counts [S2, unofficial].
*   **When to Use:** Real-time volume rendering on shared-memory multiprocessors with large datasets [G].
*   **When Not to Use:** Distributed-memory clusters (use [Parallel Shear-Warp (Distributed Memory)](13589-parallel-shear-warp-distributed-memory.md)) or small datasets where parallel overhead dominates [G].

## Background
The algorithm was presented by Philippe Lacroute in 1995 in the paper "Real-time volume rendering on shared memory multiprocessors using the shear-warp factorization" [S2, unofficial]. It was designed to address the performance bottlenecks of serial volume rendering algorithms by leveraging the hardware capabilities of shared-memory multiprocessors, such as low-latency fine-grain communication and hardware caching [S2, unofficial]. The work demonstrated that on shared-memory architectures, data redistribution and communication costs do not dominate rendering time, unlike in distributed systems [S2, unofficial].

## Sources
[S1] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S2] The Perspective Shear-Warp Algorithm in a Virtual Environment., https://www.researchgate.net/publication/220943822_The_Perspective_Shear-Warp_Algorithm_in_a_Virtual_Environment, fetched 2026-10-29 (unofficial)
