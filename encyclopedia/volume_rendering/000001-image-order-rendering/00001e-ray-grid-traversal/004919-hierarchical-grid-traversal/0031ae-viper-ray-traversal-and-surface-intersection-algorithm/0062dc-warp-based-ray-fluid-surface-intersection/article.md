# Warp-based Ray-Fluid Surface Intersection


## Overview
A GPU rendering technique that processes one ray per thread, using warp-level parallelism to traverse the simulation domain and calculate ray-fluid surface intersections [S1]. It avoids inter-thread communication during traversal and uses intra-warp voting to identify potential intersections [S1]. It builds on [VIPER Ray-Traversal and Surface Intersection Algorithm](6590-viper-ray-traversal-and-surface-intersection-algorithm.md) [G].

## How it works
**Inputs:** A queue of rays, each defined by an origin $O$ and direction $D$; a simulation data structure containing cells with particles or field values; a warp size $w$ [S1].
**Outputs:** Intersection distances $\lambda$, normals $n$, and colors $C$ for each ray [S1].

**Data Structures:**
*   **Ray Queue:** Stores ray parameters and is processed one ray at a time per thread [S1].
*   **Simulation Domain:** Axis-Aligned Bounding Box (AABB) defined by $D_{min}$ and $C_{max}$ [S1].
*   **Cell Data:** Cells $c$ contain particles or field quantities $\phi(x)$ [S1].

**Steps:**
1.  **Ray Queue Processing:** All rays are stored in a queue. One ray is processed at a time by a single thread [S1].
2.  **Domain Intersection:** Calculate the intersection of the ray with the simulation domain AABB. This yields a close distance $\lambda_{min}$ and far distance $\lambda_{max}$ [S1]. Clamp $\lambda_{min}$ to positive values [S1].
3.  **Warp Traversal:** Execute simulation domain intersection and data structure traversal independently on all threads in a warp. No inter-thread communication is required during this phase [S1].
4.  **Synchronization:** Synchronize threads in the warp [S1].
5.  **Potential Intersection Check:** Check if any thread found a cell that can potentially contain fluid surfaces [S1].
6.  **Surface Intersection Calculation:** For the potential intersections, calculate the actual ray-fluid intersection and store results if found [S1]. This involves evaluating a single intersection of a ray with a found cell $\bar{c}$ in parallel using all threads in a warp [S1]. Sequentially process the overall set of potential intersections [S1].

**Subdivision Formula:**
To evaluate the intersection within a found cell $\bar{c}$, the interval $[\max\{\lambda_{min}^{\bar{c}}, 0\}, \lambda_{max}^{\bar{c}})$ is subdivided into $w-1$ segments for a warp size of $w$ [S1]. Each segment $s \in [0, w-1)$ is assigned a starting position $x_s$ [S1]:

$$
x_s = \text{ray}\left( \max\{\lambda_{min}^{\bar{c}}, 0\} + \frac{s}{w-1} \left( \lambda_{max}^{\bar{c}} - \max\{\lambda_{min}^{\bar{c}}, 0\} \right) \right) \quad (34)
$$

Each thread in a warp is assigned one position, with the last thread assigned $x = \text{ray}(\lambda_{max}^{\bar{c}})$ [S1]. Each ray is assigned an associated distance value $\lambda_s$ [S1].

**Cell Intersection Details:**
If a cell $c$ is found, calculate the intersection of the ray with the cell to yield $\lambda_{min}^c$ and $\lambda_{max}^c$ [S1]. The point of ray-cell intersection is $x_i = \text{ray}(\lambda_{min}^c)$ [S1]. The cell center is $x_c = D_{min} + c \circ C_{max}$, with half cell size $r_c = 0.5 C_{max}$ [S1]. The normal $n_c$ is determined by:

$$
n_c = \lfloor (1 + \epsilon) (d \oslash r_c) \rceil \quad (33)
$$

where $d = x_i - x_c$, $\epsilon$ is a small positive value, $[\cdot]$ denotes rounding to the nearest integer, $\circ$ denotes component-wise multiplication, and $\oslash$ denotes element-wise division [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def warp_based_ray_fluid_intersection(rays, domain_min, domain_max, cell_data, warp_size):
    results = []
    for ray in rays:
        # Step 1: Ray Queue Processing. Process one ray at a time in a thread [S1].
        t_min, t_max = intersect_ray_aabb(ray.origin, ray.direction, domain_min, domain_max)
        if t_min is None:
            continue
        t_min_pos = max(t_min, 0.0)

        # Step 2 & 3: Domain Intersection and Warp Traversal.
        # Execute simulation domain intersection and data structure traversal independently on all threads in a warp [S1].
        # The sources do not provide the hierarchical grid traversal implementation [Comment].
        potential_cells = []

        # Step 4: Synchronization. Synchronize threads in the warp [S1].
        # sync_warp() # Conceptual GPU barrier

        # Step 5: Potential Intersection Check. Check if any thread found a cell that can potentially contain fluid surfaces [S1].
        if not potential_cells:
            continue

        # Step 6: Surface Intersection Calculation.
        # For these potential intersections, calculate the actual ray-fluid intersection and store results if found [S1].
        # Evaluate a single intersection of a ray with a found cell c̄ in parallel using all threads in a warp [S1].
        # Sequentially process the overall set of potential intersections [S1].
        for cell in potential_cells:
            cell_min, cell_max = cell.bounds
            lambda_min_c, lambda_max_c = intersect_ray_aabb(ray.origin, ray.direction, cell_min, cell_max)
            if lambda_min_c is None:
                continue

            # Subdivision Formula [S1]
            interval_start = max(lambda_min_c, 0.0)
            interval_end = lambda_max_c
            positions = []
            for s in range(warp_size - 1):
                t = s / (warp_size - 1)
                pos = interval_start + t * (interval_end - interval_start)
                positions.append(pos)
            positions.append(interval_end) # Last thread assigned x = ray(λ_max_c) [S1]

            # Parallel evaluation across warp threads [S1]
            for pos in positions:
                x_i = ray.origin + pos * ray.direction
                # Cell intersection details [S1]
                # xc = Dmin + c ◦ Cmax [S1]
                # rc = 0.5 * Cmax [S1]
                d = x_i - cell.center
                epsilon = 1e-6
                n_c = round((1 + epsilon) * (d / cell.half_size))
                # The sources do not provide the exact cell intersection test function [Comment].
                if True: # Placeholder for intersection test
                    results.append((ray, pos, cell))
                    break
    return results

def intersect_ray_aabb(origin, direction, box_min, box_max):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return None
        else:
            t1 = (box_min[i] - origin[i]) / direction[i]
            t2 = (box_max[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_min:
                t_min = t1
            if t2 < t_max:
                t_max = t2
            if t_min > t_max:
                return None
    if t_max < 0.0:
        return None
    return (t_min, t_max)
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Depends on the simulation data structure size [S1].
*   **Strengths:** Avoids inter-thread communication during traversal [S1].
*   **Limitations:** Requires warp synchronization [S1].
*   **When to use:** Suitable for GPU rendering of fluid simulations where ray-cell or ray-particle intersections are frequent [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
Originated in the context of Smoothed Particle Hydrodynamics (SPH) simulation and rendering [S1]. The method is described in "Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics" [S1].

## Sources
[S1] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28
