# Tiled Worley Noise (Serial)
Also called: Brute-force Worley noise with spatial partitioning, Worley noise with tile-based search

## Overview
Tiled Worley Noise (Serial) computes the normalized Euclidean distance to the nearest random point for each pixel by partitioning the point cloud into a 2D grid of tiles and restricting the search to the 3x3 neighborhood of tiles containing the current pixel [S1, unofficial]. It differs from standard brute-force approaches by spatially partitioning the search space, and executes sequentially on the CPU rather than in parallel [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: `width`, `height` (output image dimensions in pixels, $>0$); `tile_size` (spatial partitioning granularity in pixels, $>0$); `points_per_tile` (number of random points generated per tile, $>0$); `intensity` (scaling factor applied to the pixel-to-point distance before computing the Euclidean norm, $\ge 1$); `seed` (random number generator seed; if 0, defaults to current system time) [S1, unofficial].
- **Outputs**: A 2D array of normalized distances, where each pixel value is the shortest normalized distance to the nearest point [S1, unofficial].

**Data Structures**
The random points are stored in two flattened 1D integer arrays: `random_points_x` and `random_points_y` [S1, unofficial].
- **Size**: Each array has size $\text{tile\_x} \times \text{tile\_y} \times \text{points\_per\_tile}$, where $\text{tile\_x} = \lceil \text{width} / \text{tile\_size} \rceil$ and $\text{tile\_y} = \lceil \text{height} / \text{tile\_size} \rceil$ [S1, unofficial].
- **Layout**: Elements are accessed via a 3D-to-1D mapping function `position3D(x, y, z, WIDTH, HEIGHT)` defined as:
  $$ \text{position3D}(x, y, z, \text{WIDTH}, \text{HEIGHT}) = \text{HEIGHT} \cdot \text{WIDTH} \cdot z + \text{WIDTH} \cdot y + x $$
  Here, $x$ is the tile column index, $y$ is the tile row index, and $z$ is the point index within the tile ($0 \le z < \text{points\_per\_tile}$) [S1, unofficial].

**Algorithm Steps**
1. **Calculate Tile Grid Dimensions**: Compute the number of tiles along each axis: $\text{tile\_x} = \lceil \text{width} / \text{tile\_size} \rceil$ and $\text{tile\_y} = \lceil \text{height} / \text{tile\_size} \rceil$ [S1, unofficial].
2. **Initialize Output**: Set the shortest normalized distance for the current pixel to the maximum output value: $\text{shortest\_norm\_dist} = 255$ [S1, unofficial].
3. **Iterate Over Neighboring Tiles**: For each pixel at coordinates $(px, py)$, determine its tile coordinates: $\text{tile\_x\_pos} = \lfloor px / \text{tile\_size} \rfloor$ and $\text{tile\_y\_pos} = \lfloor py / \text{tile\_size} \rfloor$. Iterate over the 3x3 neighboring tiles relative to $(\text{tile\_x\_pos}, \text{tile\_y\_pos})$ [S1, unofficial].
4. **Boundary Clamping**: Clamp tile coordinates $(i, j)$ to valid ranges $[0, \text{tile\_x}-1]$ and $[0, \text{tile\_y}-1]$ to prevent out-of-bounds array access during the neighborhood search [S1, unofficial].
5. **Iterate Over Points in Tile**: For each valid tile $(i, j)$, iterate through all points assigned to that tile using index $k$ from $0$ to $\text{points\_per\_tile} - 1$ [S1, unofficial].
6. **Retrieve Point Coordinates**: Get the x and y coordinates of the $k$-th point in tile $(i, j)$ from the flattened arrays using the mapping: $\text{idx} = \text{position3D}(i, j, k, \text{tile\_x}, \text{tile\_y})$ [S1, unofficial].
7. **Compute Normalized Distance**: Calculate the pixel-to-point offset: $dx = px - px_{pt}$ and $dy = py - py_{pt}$ [S1, unofficial]. Compute the normalized distance components by dividing the offset by the `intensity` parameter: $nx = dx / \text{intensity}$ and $ny = dy / \text{intensity}$ [S1, unofficial]. Calculate the Euclidean distance of the normalized components: $d = \sqrt{nx^2 + ny^2}$ [S1, unofficial].
8. **Update Minimum**: If $d < \text{shortest\_norm\_dist}$, update $\text{shortest\_norm\_dist} = d$ [S1, unofficial].
9. **Return Result**: Return the final $\text{shortest\_norm\_dist}$ value after all neighboring tiles and points have been checked [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def tiled_worley_noise_serial(width, height, tile_size, points_per_tile, intensity, seed):
    # 1. Calculate Tile Grid Dimensions
    tile_x = math.ceil(width / tile_size)
    tile_y = math.ceil(height / tile_size)

    # 2. Generate Random Points
    rng = random.Random(seed)
    total_points = tile_x * tile_y * points_per_tile
    random_points_x = [0] * total_points
    random_points_y = [0] * total_points

    # Helper for 3D to 1D mapping: position3D(x, y, z, WIDTH, HEIGHT) = HEIGHT*WIDTH*z + WIDTH*y + x
    def position3d(x, y, z, WIDTH, HEIGHT):
        return HEIGHT * WIDTH * z + WIDTH * y + x

    # Fill arrays with random coordinates within each tile's bounds
    for tx in range(tile_x):
        for ty in range(tile_y):
            for k in range(points_per_tile):
                idx = position3d(tx, ty, k, tile_x, tile_y)
                random_points_x[idx] = tx * tile_size + rng.randint(0, tile_size - 1)
                random_points_y[idx] = ty * tile_size + rng.randint(0, tile_size - 1)

    # 3. Process Each Pixel
    output_image = [[0.0] * width for _ in range(height)]

    for py in range(height):
        for px in range(width):
            # Determine tile coordinates for the current pixel
            tile_x_pos = px // tile_size
            tile_y_pos = py // tile_size

            # Initialize shortest normalized distance to the maximum output value
            shortest_norm_dist = 255

            # 4. Iterate over 3x3 neighborhood
            for i in range(tile_x_pos - 1, tile_x_pos + 2):
                for j in range(tile_y_pos - 1, tile_y_pos + 2):
                    # 5. Boundary Clamping
                    if i < 0 or i >= tile_x or j < 0 or j >= tile_y:
                        continue

                    # 6. Iterate over points in the tile
                    for k in range(points_per_tile):
                        idx = position3d(i, j, k, tile_x, tile_y)

                        # Retrieve point coordinates
                        px_pt = random_points_x[idx]
                        py_pt = random_points_y[idx]

                        # Compute normalized distance
                        dx = px - px_pt
                        dy = py - py_pt
                        nx = dx / intensity
                        ny = dy / intensity
                        d = math.sqrt(nx * nx + ny * ny)

                        # Update minimum
                        if d < shortest_norm_dist:
                            shortest_norm_dist = d

            output_image[py][px] = shortest_norm_dist

    return output_image
```

## Operating characteristics
Time complexity is not given in the sources [S1, unofficial]. Memory complexity is not given in the sources [S1, unofficial]. Measured performance is not given in the sources [S1, unofficial]. The method avoids global search by restricting computation to a fixed 3x3 tile neighborhood [S1, unofficial]. Boundary tiles must be clamped to valid tile coordinates to prevent out-of-bounds array access [S1, unofficial]. The intensity parameter must be greater than or equal to 1 [S1, unofficial].

## Background
This method is described in the GitHub repository `gertab/Worley-Noise-GPU` [S1, unofficial]. The source is an unofficial, non-peer-reviewed repository [S1, unofficial].

## Sources
[S1] gertab/Worley-Noise-GPU, https://github.com/gertab/Worley-Noise-GPU, fetched 2026-11-03 (unofficial)
