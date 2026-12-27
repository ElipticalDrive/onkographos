# Worley Noise GPU Implementation

Also called: Cell Noise, Cellular Noise, GPU-based Worley Noise, Tiled Worley Noise (GPU), Tiled Worley Noise on GPU, Voronoi Noise

## Overview
This method implements Worley noise (cellular noise) on a GPU using CUDA to generate procedural textures resembling stone, ice, or cellular structures [S1, unofficial]. It differs from serial implementations by parallelizing the generation of random point sets and the distance calculation across the image plane, utilizing shared memory to optimize access patterns for the nearest-neighbor search [S1, unofficial]. It builds on the spatial tiling strategy of [Worley Noise](1726-worley-noise.md) to limit the search space to a 3x3 neighborhood of tiles [S1, unofficial].

## How it works
**Inputs:**
- `width`, `height`: Image dimensions in pixels [S1, unofficial].
- `tile_size`: Side length of the spatial tiles in pixels (integer). Typical value: 32 [S1, unofficial].
- `points_per_tile`: Number of random points generated per tile (integer). Typical values: 1, 2, or 5 [S1, unofficial].
- `intensity`: Scaling factor for the distance calculation (float). Must be $\ge 1$. Typical value: 1 [S1, unofficial].
- `seed`: Random number generator seed (integer). If 0, uses current system time [S1, unofficial].
- `fast_math`: Boolean flag. If true, uses faster but less accurate CUDA math intrinsics; otherwise uses standard math functions [S1, unofficial].
- `shared_memory`: Boolean flag. If true, uses shared memory optimization; otherwise uses global memory [S1, unofficial].

**Outputs:**
- `d_result`: A 1D device array of integers of size `width * height`. Stores the computed noise value for each pixel, clamped to [0, 255] [S1, unofficial].

**Data Structures:**
1.  **Random Points Buffers:** Two 1D device arrays, `d_random_points_x` and `d_random_points_y`, of type `int` [S1, unofficial].
    -   Size: `tile_x * tile_y * points_per_tile` elements each, where `tile_x = DIV_CEIL(width, tile_size)` and `tile_y = DIV_CEIL(height, tile_size)` [S1, unofficial].
    -   Layout: Flattened 3D indexing. The element at tile coordinates $(i, j)$ and point index $k$ is accessed at `position3D(i, j, k, tile_x, tile_y, points_per_tile)` [S1, unofficial].
2.  **Result Buffer:** One 1D device array, `d_result`, of type `int` [S1, unofficial].
    -   Size: `width * height` elements [S1, unofficial].
    -   Layout: Flattened 2D indexing. Pixel $(x, y)$ is accessed at `position2D(x, y, width, height) = y * width + x` [S1, unofficial].

**Pseudocode (Shared Memory Variant):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def worley_noise_gpu(width, height, tile_size, points_per_tile, intensity, seed):
    # 1. Calculate tile grid dimensions
    tile_x = (width + tile_size - 1) // tile_size  # DIV_CEIL
    tile_y = (height + tile_size - 1) // tile_size

    # 2. Generate random points on device
    # Allocate d_random_points_x and d_random_points_y of size tile_x * tile_y * points_per_tile
    # Launch generateRandomPointsKernel(grid=(DIV_CEIL(tile_x, 16), DIV_CEIL(tile_y, 16)), block=(16, 16))
    # Each thread (tx, ty) generates points_per_tile points:
    #   curand_init(seed, tx * tile_y + ty, 0, &state)
    #   for z in range(points_per_tile):
    #       r = curand_uniform(&state)
    #       a_x, b_x = tx * tile_size, (tx + 1) * tile_size
    #       a_y, b_y = ty * tile_size, (ty + 1) * tile_size
    #       x_res = r * (b_x - a_x) + a_x
    #       y_res = r * (b_y - a_y) + a_y
    #       idx = position3D(tx, ty, z, tile_x, tile_y, points_per_tile)
    #       d_random_points_x[idx] = x_res
    #       d_random_points_y[idx] = y_res

    # 3. Compute noise values
    # Allocate d_result of size width * height
    # Launch normDistanceFromNearestPointSharedMemory(grid=(DIV_CEIL(width, 32), DIV_CEIL(height, 32)), block=(32, 32))
    # Each thread (x, y) computes:
    tile_x_pos = x // tile_size
    tile_y_pos = y // tile_size
    shortest_norm_dist = 255
    # Shared memory buffer: tiles_x[9 * points_per_tile], tiles_y[9 * points_per_tile]
    # Load 3x3 neighborhood into shared memory
    for i in range(tile_x_pos - 1, tile_x_pos + 2):
        for j in range(tile_y_pos - 1, tile_y_pos + 2):
            if 0 <= i < tile_x and 0 <= j < tile_y:
                for k in range(points_per_tile):
                    idx = position3D(i, j, k, tile_x, tile_y, points_per_tile)
                    px = d_random_points_x[idx]
                    py = d_random_points_y[idx]
                    # Store in shared memory at unique block-local index
                    tiles_x[shared_idx] = px
                    tiles_y[shared_idx] = py
            else:
                # Mark invalid tile with -1
                tiles_x[shared_idx] = -1
                tiles_y[shared_idx] = -1
    __syncthreads()
    # Compute distances from shared memory
    for i in range(tile_x_pos - 1, tile_x_pos + 2):
        for j in range(tile_y_pos - 1, tile_y_pos + 2):
            for k in range(points_per_tile):
                px = tiles_x[shared_idx]
                py = tiles_y[shared_idx]
                if px == -1: continue
                x_dist = (x - px) / intensity
                y_dist = (y - py) / intensity
                distance = sqrt(x_dist**2 + y_dist**2)
                if distance < shortest_norm_dist:
                    shortest_norm_dist = int(distance)
    d_result[position2D(x, y, width, height)] = shortest_norm_dist
```

**Parameters:**
- `tile_size`: The side length of the grid tiles in pixels. Typical value: 32 [S1, unofficial].
- `points_per_tile`: The number of random points generated per tile. Affects noise density. Typical values: 1 or 2 [S1, unofficial].
- `intensity`: A scaling factor applied to the distance calculation. Must be $\ge 1$. Typical value: 1 [S1, unofficial].
- `seed`: The random seed for point generation. If 0, it defaults to the current system time [S1, unofficial].

**Pitfalls:**
- **Boundary Checks:** The 3x3 tile neighborhood loop must check if tile indices $i$ and $j$ are within $[0, tile\_x)$ and $[0, tile\_y)$ respectively to avoid accessing invalid memory [S1, unofficial]. (Note: The original source code contains a bug where `tile_x_pos < tile_x` is checked instead of `i < tile_x`; this must be corrected to `i < tile_x`.)
- **Precision:** Using `fast_math` intrinsics (`__fdividef`, `__fsqrt_rd`) reduces accuracy but increases performance [S1, unofficial].
- **Integer Division:** Tile coordinates are calculated using integer division, which truncates towards zero [S1, unofficial].

## Operating characteristics
- **Performance:** The shared memory variant optimizes access patterns for the nearest point calculation by caching tile data [S1, unofficial]. Performance tests were conducted for at least 60 seconds to calculate average iteration time [S1, unofficial]. Example context: width=1000, height=1000, tile_size=32, points_per_tile=1, intensity=1, seed=768 [S1, unofficial].
- **Strengths:** High parallelism, efficient use of shared memory, scalable to large images [S1, unofficial].
- **Limitations:** Requires CUDA-capable GPU. The method is 2D; 3D extension requires more complex memory management [S1, unofficial].

## Background
Worley noise, also known as cell noise, is a procedural texturing technique used to add surface details resembling stone, water, ice, or cellular structures [S1, unofficial]. It works by calculating the distance from a query point to the nearest of a set of random fixed points in space, then normalizing this distance to create a grayscale value [S1, unofficial]. The GPU implementation described here is based on a CUDA project by Gerard Tabone [S1, unofficial].

## Sources
[S1] gertab/Worley-Noise-GPU, https://github.com/gertab/Worley-Noise-GPU, fetched 2026-11-03 (unofficial)
