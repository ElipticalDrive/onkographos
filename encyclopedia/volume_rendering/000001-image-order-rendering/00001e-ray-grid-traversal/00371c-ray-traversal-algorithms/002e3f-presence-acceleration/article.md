# Presence Acceleration

Also called: Binary Pyramid Ray Traversal, Binary pyramid traversal, Hierarchical Spatial Enumeration, Levoy's octree acceleration

## Overview
Presence Acceleration is a ray traversal technique that uses a binary pyramid to skip empty regions in a volume by identifying cells containing at least one opaque voxel [S1, S2, S3, unofficial]. It solves the problem of inefficiently traversing large transparent areas in volume data [S2, unofficial]. Unlike pointer-based octrees, it relies on a fixed-resolution, pointerless grid hierarchy that allows for simple, predictable memory access patterns [S1, S2, unofficial].

## How it works
**Inputs:** A volume dataset of resolution $N \times N \times N$ where $N = 2^M + 1$ for some integer $M \ge 1$ [S1, S2, unofficial]. A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
**Outputs:** A set of samples taken along the ray within non-empty elementary cells, used for compositing [S1, S2, unofficial].

### Data Structures
The method constructs a **Binary Pyramid**, which is a set of $M + 1$ volumes indexed by level $m = 0, \dots, M$ [S1, S2, unofficial].
*   **Level $V_0$:** Measures $(N - 1) \times (N - 1) \times (N - 1)$ cells [S1, S2, unofficial]. Each cell represents the rectangular region bounded by eight neighboring voxels in the original volume data [S1, S2, unofficial].
    *   **Value:** A cell value is $1$ if at least one of its eight corner voxels has opacity $> 0$. Otherwise, the value is $0$ [S1, S2, unofficial].
*   **Level $V_m$ ($m > 0$):** Measures $(N - 1)/2^m$ cells on each side [S1, S2, unofficial].
    *   **Value:** A cell at level $m$ is $0$ if all four corner cells at level $m-1$ are $0$. Otherwise, the value is $1$ [S1, S2, unofficial].
*   **Level $V_M$:** A single cell ($1 \times 1 \times 1$) representing the entire volume [S1, S2, unofficial].

The pyramid is "complete" and "pointerless," meaning the children of any cell at level $m$ are located at fixed offsets in the array $V_{m-1}$ [S1, unofficial].

### Algorithm Steps

1.  **Pyramid Construction:**
    *   Compute $V_0$ by checking the opacity of the 8 corner voxels for each cell [S1, S2, unofficial].
    *   Compute higher levels $V_m$ iteratively [S1, S2, unofficial]. For each cell in $V_m$, check the 4 corner cells in $V_{m-1}$. If all are $0$, set $V_m$ cell to $0$; else set to $1$ [S1, S2, unofficial].

2.  **Ray Initialization:**
    *   Calculate the entry point of the ray into the single cell at the top level $V_M$ [S1, S2, unofficial]. The traversal begins at this top level [S3, unofficial].

3.  **Traversal Loop:**
    *   While the current level $m \ge 0$:
        *   Check the value of the current cell in $V_m$ at the current position [S1, S2, unofficial].
        *   **If the cell value is 0 (Empty):**
            *   Calculate the intersection point of the ray with the boundary of the current cell [S3, unofficial].
            *   Advance the ray to this intersection point [S3, unofficial].
            *   Determine the next cell at the same level $m$ that the ray will enter [S1, S2, unofficial].
            *   **Parent Check:** If the parent of this next cell differs from the parent of the previous cell, move up to the parent level ($m \leftarrow m + 1$) and investigate the parent cell [S1, S2, unofficial].
            *   If the parent cell is also empty ($0$), skip it and continue iterating upwards until a non-empty parent is found or the root is reached [S1, S2, unofficial].
            *   If the parent is non-empty, move down to the appropriate child at level $m$ [S1, S2, unofficial].
        *   **If the cell value is 1 (Non-Empty):**
            *   If $m > 0$, move down one level ($m \leftarrow m - 1$) [S3, unofficial].
            *   Enter the child cell at level $m-1$ that encloses the current ray position [S3, unofficial].
            *   Update the current position to the entry point of the ray into this child cell [S3, unofficial].
            *   Repeat the loop for the new level.
            *   If $m = 0$, the ray has reached an **elementary cell** (a cell in $V_0$) that contains at least one opaque voxel [S1, unofficial].

4.  **Sampling and Compositing:**
    *   Once an elementary cell at level $0$ is identified, take samples at evenly spaced locations along the ray within this cell [S1, S2, unofficial].
    *   Perform volume compositing using these samples [S1, S2, unofficial].
    *   After compositing, the ray continues from the exit point of this elementary cell, and the traversal resumes from the current level (typically re-evaluating the current cell or moving to the next cell in $V_0$) [S1, S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def presence_acceleration_traversal(ray_o, ray_d, N, pyramid):
    """
    ray_o, ray_d: lists of 3 floats (origin and direction)
    N: int, volume resolution (N = 2^M + 1)
    pyramid: list of 3D arrays, pyramid[m][i][j][k]
    """
    import math
    
    def get_voxel_value(p):
        # Standard voxel lookup and transfer function evaluation [G]
        # Returns (alpha, color) for the sample point p
        pass 

    M = int(math.log2(N - 1))
    t = 0.0
    level = M
    pos = [ray_o[i] + ray_d[i] * t for i in range(3)]

    while level >= 0:
        cell_size = (N - 1) / (2 ** level)
        idx = [int(pos[i] / cell_size) for i in range(3)]
        limit = ((N - 1) // (2 ** level)) - 1
        idx = [max(0, min(idx[i], limit)) for i in range(3)]

        if pyramid[level][idx[0]][idx[1]][idx[2]] == 0:
            # Empty cell: compute exit distance to next boundary
            t_exit = float('inf')
            for axis in range(3):
                if ray_d[axis] > 0:
                    boundary = (idx[axis] + 1) * cell_size
                elif ray_d[axis] < 0:
                    boundary = idx[axis] * cell_size
                else:
                    boundary = float('inf')
                
                if boundary != float('inf'):
                    t_candidate = (boundary - pos[axis]) / ray_d[axis]
                    if t_candidate > 0 and t_candidate < t_exit:
                        t_exit = t_candidate

            # Advance ray to exit
            t += t_exit
            pos = [ray_o[i] + ray_d[i] * t for i in range(3)]

            # Determine next cell index at same level
            next_idx = list(idx)
            for axis in range(3):
                if ray_d[axis] > 0: next_idx[axis] += 1
                elif ray_d[axis] < 0: next_idx[axis] -= 1
            next_idx = tuple(next_idx)

            # Parent check: if parent index changes, move up
            curr_parent = tuple(i // 2 for i in idx)
            next_parent = tuple(i // 2 for i in next_idx)

            if curr_parent != next_parent:
                # Move up to parent level
                level += 1
                # Skip empty parents
                while level <= M:
                    p_idx = tuple(i // 2 for i in idx)
                    if pyramid[level][p_idx[0]][p_idx[1]][p_idx[2]] == 0:
                        level += 1
                    else:
                        # Found non-empty parent, move down to child
                        level -= 1
                        child_size = (N - 1) / (2 ** level)
                        idx = [int(pos[i] / child_size) for i in range(3)]
                        break
                if level > M:
                    break # Ray exited volume
            else:
                idx = list(next_idx)
        else:
            # Non-empty cell
            if level > 0:
                level -= 1
                child_size = (N - 1) / (2 ** level)
                idx = [int(pos[i] / child_size) for i in range(3)]
                limit = ((N - 1) // (2 ** level)) - 1
                idx = [max(0, min(idx[i], limit)) for i in range(3)]
            else:
                # Level 0: elementary cell
                cell_size = 1.0
                # Compute t_exit for this cell
                t_exit = float('inf')
                for axis in range(3):
                    if ray_d[axis] > 0:
                        boundary = idx[axis] + 1
                    elif ray_d[axis] < 0:
                        boundary = idx[axis]
                    else:
                        boundary = float('inf')
                    
                    if boundary != float('inf'):
                        t_candidate = (boundary - pos[axis]) / ray_d[axis]
                        if t_candidate > 0 and t_candidate < t_exit:
                            t_exit = t_candidate

                t_entry = t
                t += t_exit
                pos = [ray_o[i] + ray_d[i] * t for i in range(3)]

                # Sample and composite [G]
                num_samples = 8
                alpha_acc = 0.0
                color_acc = [0.0, 0.0, 0.0]
                for k in range(num_samples):
                    s_t = t_entry + (t_exit / (num_samples + 1)) * (k + 1)
                    sample_pos = [ray_o[i] + ray_d[i] * s_t for i in range(3)]
                    alpha, color = get_voxel_value(sample_pos)
                    weight = alpha * (1.0 - alpha_acc)
                    color_acc[0] += color[0] * weight
                    color_acc[1] += color[1] * weight
                    color_acc[2] += color[2] * weight
                    alpha_acc += weight

                # Advance to next cell in V_0
                next_idx = list(idx)
                for axis in range(3):
                    if ray_d[axis] > 0: next_idx[axis] += 1
                    elif ray_d[axis] < 0: next_idx[axis] -= 1
                idx = next_idx
                level = 0
```

### Parameters and Edge Cases
*   **Volume Resolution:** Must be $N = 2^M + 1$ [S1, S2, unofficial].
*   **Precision:** Floating-point precision errors in ray-cell intersection calculations can lead to missed cells or double-sampling. Robust intersection tests are recommended [G].
*   **Homogeneity:** Presence Acceleration only detects "presence" of opacity. It does not handle homogeneous transparent regions efficiently. For that, Denskin and Hanrahan's Homogeneity Acceleration (using range pyramids) is an extension [S1, S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction visits all cells, taking Not given in the sources. Traversal time depends on the number of non-empty cells and the size of empty regions traversed [S1, S2, unofficial].
*   **Memory Complexity:** The pyramid requires storage proportional to the sum of cells across all levels: $\sum_{m=0}^{M} ((N-1)/2^m)^3$ [S1, S2, unofficial].
*   **Strengths:** Simple implementation, no pointers, cache-friendly due to regular grid structure, effective for sparse volumes with large empty regions [S1, S2, S3, unofficial].
*   **Limitations:** Requires specific volume resolution ($2^M+1$). Less efficient than sparse octrees for extremely sparse data where the overhead of the pyramid is high [G]. Does not handle homogeneous regions as well as range pyramids [S1, S2, unofficial].

## Background
Presence Acceleration was introduced by Marc Levoy [S1, S2, S3, unofficial]. It is also known as Hierarchical Spatial Enumeration [S3, unofficial]. The method exploits the discrete nature of volume data to create a pointerless octree representation (binary pyramid) that allows for rapid traversal of empty space [S1, S2, unofficial]. It was later extended by Denskin and Hanrahan in 1992 with Homogeneity Acceleration, which used range pyramids to approximate homogeneous regions [S1, S2, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S2] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S3] Empty Space Skipping, https://users.cg.tuwien.ac.at/bruckner/homepage/content/mastersthesis/html/node11.html, fetched 2026-10-28 (unofficial)
