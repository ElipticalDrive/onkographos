# Fast Poisson Disk Sampling (2D)

Also called: Bridson algorithm, FPDS, Grid-based Poisson Disk Sampling, Poisson Disk Sampling (Grid-based), Poisson sampling

## Overview
Fast Poisson Disk Sampling (2D) is a point sampling algorithm that generates a set of points within a given 2D domain such that the minimum distance between any two points is at least `r` [S1, unofficial]. It uses a spatial grid to accelerate neighbor checks and an active list to manage the search process [S1, unofficial]. It sets itself apart from naive rejection sampling by using this grid-based rejection system to efficiently enforce the minimum separation constraint [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 2D domain defined by width $W$ and height $H$, a minimum separation distance $r$, and a maximum number of candidate attempts $k$ (default 30) [S1, unofficial].
- **Output:** A list of valid sample points `point_list` and the grid structure used for validation [S1, unofficial].

**Data Structures:**
1.  **Grid:** A 2D array of integers representing cells.
    -   `cell_size`: The side length of each square cell, calculated as $r / \sqrt{2.0}$ [S1, unofficial].
    -   `grid_width`: $\lceil W / \text{cell\_size} \rceil$ [S1, unofficial].
    -   `grid_height`: $\lceil H / \text{cell\_size} \rceil$ [S1, unofficial].
    -   `grid_data`: A 1D vector of size `grid_width * grid_height`, initialized to `NO_SAMPLE` (-1) [S1, unofficial].
    -   Indexing: Cell $(x, y)$ maps to `grid_data[x + grid_width * y]` [S1, unofficial].
2.  **point_list:** A list storing the world coordinates (2D vectors) of all valid samples [S1, unofficial].
3.  **active_list:** A list storing indices into `point_list` for points that are still being processed to find neighbors [S1, unofficial].

**Parameters:**
-   `r`: Minimum separation distance between samples [S1, unofficial].
-   `k`: Maximum number of candidate points to test around each active sample before rejection; default is 30 [S1, unofficial].

**Algorithm Steps:**
1.  **Initialize Grid:** Calculate `cell_size`, `grid_width`, and `grid_height`. Allocate `grid_data` and fill with `NO_SAMPLE` (-1) [S1, unofficial].
2.  **Seed Sample:** Generate a random point $P_0$ uniformly within the domain bounds $[0, W] \times [0, H]$ [S1, unofficial].
3.  **Seed Processing:**
    -   Convert $P_0$ to grid coordinates $(gx, gy)$ [S1, unofficial].
    -   Set `grid_data[gx + grid_width * gy]` to the index of $P_0$ (initially 0) [S1, unofficial].
    -   Append $P_0$ to `point_list` [S1, unofficial].
    -   Append index 0 to `active_list` [S1, unofficial].
4.  **Sampling Loop:** While `active_list` is not empty:
    -   Pick a random index $i$ from `active_list` [S1, unofficial].
    -   Let $P$ be `point_list[i]` [S1, unofficial].
    -   Set `found_sample = false` [S1, unofficial].
    -   **Candidate Generation:** Loop up to $k$ times:
        -   Generate a random angle in $[0, 2\pi]$ and a random radius in $[r, 2r]$ [S1, unofficial].
        -   Compute candidate coordinates. If out of bounds, continue to the next candidate [S1, unofficial].
        -   Check the candidate's grid cell. If occupied (value != `NO_SAMPLE`), continue to the next candidate [S1, unofficial].
        -   Check all 8 adjacent grid cells. If any occupied cell contains a sample within distance less than $r$ from the candidate, mark `valid_sample = false` and break [S1, unofficial].
        -   If `valid_sample` is true, record the candidate in the grid, add to `point_list` and `active_list`, increment `sample_index`, set `found_sample = true`, and break the $k$-loop [S1, unofficial].
    -   If `found_sample` is false, remove index $i$ from `active_list` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def fast_poisson_disk_sampling_2d(width, height, r, k=30):
    # 1. Initialize Grid
    cell_size = r / math.sqrt(2.0)
    grid_width = math.ceil(width / cell_size)
    grid_height = math.ceil(height / cell_size)
    grid_data = [-1] * (grid_width * grid_height)
    
    point_list = []
    active_list = []
    sample_index = 0
    
    def world_to_grid(x, y):
        gx = int(x / cell_size)
        gy = int(y / cell_size)
        return gx, gy

    def dist_sq(p1, p2):
        return (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2

    # 2. Seed Sample
    x0 = random.uniform(0, width)
    y0 = random.uniform(0, height)
    point_list.append((x0, y0))
    
    gx0, gy0 = world_to_grid(x0, y0)
    grid_data[gx0 + grid_width * gy0] = sample_index
    active_list.append(sample_index)
    sample_index += 1
    
    # 3. Sampling Loop
    while active_list:
        idx = random.choice(active_list)
        p = point_list[idx]
        found_sample = False
        
        for _ in range(k):
            theta = random.uniform(0, 2 * math.pi)
            rho = random.uniform(r, 2 * r)
            
            xc = p[0] + rho * math.cos(theta)
            yc = p[1] + rho * math.sin(theta)
            
            if xc < 0 or xc >= width or yc < 0 or yc >= height:
                continue
            
            gxc, gyc = world_to_grid(xc, yc)
            
            if grid_data[gxc + grid_width * gyc] != -1:
                continue
            
            valid_sample = True
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    nx = gxc + dx
                    ny = gyc + dy
                    if nx < 0 or nx >= grid_width or ny < 0 or ny >= grid_height:
                        continue
                    neighbor_idx = grid_data[nx + grid_width * ny]
                    if neighbor_idx != -1:
                        if dist_sq(point_list[neighbor_idx], (xc, yc)) < r * r:
                            valid_sample = False
                            break
                if not valid_sample:
                    break
            
            if valid_sample:
                grid_data[gxc + grid_width * gyc] = sample_index
                point_list.append((xc, yc))
                active_list.append(sample_index)
                sample_index += 1
                found_sample = True
                break
        
        if not found_sample:
            active_list.remove(idx)
            
    return point_list
```

**Edge Cases and Pitfalls:**
-   **Boundary Conditions:** Candidate points falling outside the domain bounds are discarded immediately to prevent out-of-bounds memory access or invalid sampling [S1, unofficial].
-   **Grid Bounds:** Test points pushed out of grid bounds during neighbor checks must be skipped [S1, unofficial].
-   **Duplicates:** Grid cells already containing samples are skipped to avoid duplicates [S1, unofficial].
-   **Proximity:** Samples too close to existing neighbors (distance < r) are rejected [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
It is implemented in systems such as the Nubis cloud system from Horizon Zero Dawn by Guerrilla Games [S1, unofficial].

## Sources
[S1] Klark007/OpenGL-Cloud-Renderer, https://github.com/Klark007/OpenGL-Cloud-Renderer, fetched 2026-10-27 (unofficial)
