# Inter-Ray Coherency

Also called: Reference Ray Caster

## Overview
Inter-Ray Coherency is an acceleration technique for volume ray casting that reduces redundant ray-surface intersection tests by exploiting spatial correlation between adjacent rays [S1, unofficial]. It solves the problem of high computational cost in first-hit ray casting, where many neighboring rays traverse similar voxel paths and encounter the same iso-surface portions [S1, unofficial]. Unlike standard ray casting which processes each ray independently, or [Marching Caches](10066-marching-caches.md) which maintains an explicit shared cache structure, Inter-Ray Coherency uses a simple buffer to store the traversal state of the "last" ray, allowing subsequent rays to skip intersection tests if they visit the same cells [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D volume dataset, an iso-surface threshold, and a set of primary rays (one per pixel) [S1, unofficial].
- Output: A rendered image where rays terminate at the first iso-surface intersection or volume exit [S1, unofficial].

**Data Structures:**
1. **Last Ray Buffer:** A list storing the sequence of cells (voxels) encountered along the previously processed ray [S1, unofficial].
2. **Intersection Flag Buffer:** A parallel list of boolean flags corresponding to the cells in the Last Ray Buffer, indicating whether a portion of the iso-surface was found within that specific cell during the last ray's traversal [S1, unofficial].

**Algorithm Steps:**
1. **Initialize:** For the first ray in a scanline or bundle, perform standard ray casting without buffer checks [G].
2. **Traverse:** Use a fast voxel traversal algorithm to step through the volume grid along the current ray's path [S1, unofficial].
3. **Check Coherency:** For each cell entered by the current ray:
   a. Check if this cell exists in the Last Ray Buffer from the previous ray.
   b. If it exists, check the corresponding Intersection Flag.
   c. If the flag indicates an iso-surface portion was found in the previous ray's traversal of this cell, the intersection test is skipped [S1, unofficial].
   d. Otherwise, perform the fast ray-surface intersection test [S1, unofficial].
4. **Update Buffer:** After processing the current ray, replace the Last Ray Buffer with the cells traversed by this ray and update the Intersection Flags based on the intersection test results [S1, unofficial].
5. **Terminate:** Stop the ray when an intersection is confirmed or when the ray exits the volume [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters and Edge Cases:**
- **Buffer Size:** The buffer stores cells encountered along the last ray [S1, unofficial].
- **Iso-value Changes:** Distance coding is not used because it would require recomputation for each new iso-value, making the cache invalid [S1, unofficial].
- **Degenerate Input:** If rays are highly incoherent (e.g., random camera motion), the buffer provides little benefit [G].
- **Memory Complexity:** Proportional to the number of cells traversed per ray [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_ray(origin, direction, bounds, grid_dims, iso_threshold, last_cells, last_flags):
    # bounds: [x_min, x_max, y_min, y_max, z_min, z_max]
    # grid_dims: [nx, ny, nz]
    vx = (bounds[1] - bounds[0]) / grid_dims[0]
    vy = (bounds[3] - bounds[2]) / grid_dims[1]
    vz = (bounds[5] - bounds[4]) / grid_dims[2]

    # Initial cell index
    cx = int((origin[0] - bounds[0]) / vx)
    cy = int((origin[1] - bounds[2]) / vy)
    cz = int((origin[2] - bounds[4]) / vz)
    cx = max(0, min(grid_dims[0] - 1, cx))
    cy = max(0, min(grid_dims[1] - 1, cy))
    cz = max(0, min(grid_dims[2] - 1, cz))

    step = [1 if d >= 0 else -1 for d in direction]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    for i in range(3):
        if direction[i] != 0:
            t_delta[i] = step[i] / direction[i]
            if step[i] > 0:
                t_max[i] = (bounds[2*i+1] - origin[i]) / direction[i]
            else:
                t_max[i] = (bounds[2*i] - origin[i]) / direction[i]
        else:
            t_delta[i] = float('inf')
            t_max[i] = float('inf')

    ray_cells = []
    ray_flags = []
    cell = [cx, cy, cz]

    while 0 <= cell[0] < grid_dims[0] and 0 <= cell[1] < grid_dims[1] and 0 <= cell[2] < grid_dims[2]:
        ray_cells.append(tuple(cell))
        # Check inter-ray coherency
        if tuple(cell) in last_cells:
            idx = last_cells.index(tuple(cell))
            if last_flags[idx]:
                ray_flags.append(True)
                return tuple(cell)

        # Perform fast ray-surface intersection test [S1, unofficial]
        # (Implementation details not provided in sources)
        # if intersection_found:
        #     ray_flags.append(True)
        #     return tuple(cell)
        ray_flags.append(False)

        # Step to next cell
        if t_max[0] < t_max[1]:
            if t_max[0] < t_max[2]:
                cell[0] += step[0]
                t_max[0] += t_delta[0]
            else:
                cell[2] += step[2]
                t_max[2] += t_delta[2]
        else:
            if t_max[1] < t_max[2]:
                cell[1] += step[1]
                t_max[1] += t_delta[1]
            else:
                cell[2] += step[2]
                t_max[2] += t_delta[2]

    return None
```

## Subtopics

### [Marching Caches](10066-marching-caches.md)
An explicit data caching strategy that maintains a shared cache around a bundle of rays, allowing neighboring rays to share fast memory. It differs from Inter-Ray Coherency by using a structured cache that "marches" with the ray front rather than just storing the last ray's state.

### [Enforced Coherence](19842-enforced-coherence.md)
A technique that reorders rays to process all rays passing through a specific voxel together, using global sorting and shared memory. It differs by explicitly enforcing coherence through reordering, whereas Inter-Ray Coherency relies on the natural order of ray processing.

## Operating characteristics
- **Performance:** The technique accelerates rendering by about 60 percent in tested scenarios [S1, unofficial].
- **Complexity:** Time complexity is reduced by skipping intersection tests, but buffer lookup adds overhead [G]. Memory complexity is proportional to the number of cells traversed per ray [G].
- **Strengths:** Significant speedup in coherent scenes (e.g., virtual angioscopy) [S1, unofficial]. Simple to implement [G].
- **Limitations:** Effectiveness depends on ray coherence [G]. Buffer management overhead may negate gains in highly incoherent scenes [G]. Not suitable for dynamic iso-values without recomputation [S1, unofficial].

## Background
The method was introduced by Neubauer, Mroz, Hauser, and Wegenkittl in their paper "Cell-Based First-Hit Ray Casting" [S1, unofficial]. It was evaluated in medical visualization scenarios, including virtual angioscopy, where it demonstrated significant speedups over conventional ray casting [S1, unofficial]. The reference implementation was tested on a chest dataset, demonstrating significant performance improvements over conventional ray casting [S1, unofficial].

## Sources
[S1] Cell-Based First-Hit Ray Casting, https://www.researchgate.net/publication/2521319_Cell-Based_First-Hit_Ray_Casting, fetched 2026-10-27 (unofficial)
