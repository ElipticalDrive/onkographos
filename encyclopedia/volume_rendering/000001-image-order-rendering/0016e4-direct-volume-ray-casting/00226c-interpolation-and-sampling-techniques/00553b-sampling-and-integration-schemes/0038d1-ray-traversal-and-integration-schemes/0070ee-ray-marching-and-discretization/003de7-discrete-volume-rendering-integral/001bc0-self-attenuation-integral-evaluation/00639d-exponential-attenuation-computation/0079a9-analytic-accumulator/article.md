# Analytic Accumulator

Also called: Simple Accumulator, analytic strategy

## Overview
The Analytic Accumulator computes the exact line integral of absorption over a voxel's support, eliminating variance from the absorption accumulation step in volume rendering [S1]. It differs from the Simple Accumulator, which samples a single point and assigns all absorption to one voxel, and the Ratio Accumulator, which retains some absorption-related noise [S1]. By integrating over the entire segment length within each voxel, it provides an unbiased estimate of absorption without stochastic noise for that specific term, though variance may remain from recursive scattering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin and direction, a surface distance $s$ (stopping condition), the absorption coefficient $\mu_a$, the extinction coefficient $\mu_t$, and an importance weight $\beta$ representing the contribution of previously sampled integrals including emitted radiance [S1].
*   **Output:** Accumulated absorption values for each intersected voxel $j$ [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D grid where each voxel $j$ stores an accumulated absorption value [G].
*   **Ray State:** Current distance $t$ along the ray [G].

**Algorithm Steps:**
1.  Initialize the current distance along the ray $t = 0$ [S1].
2.  Iterate through all voxels intersected by the ray using a Digital Differential Analyzer (DDA) traversal, yielding a sequence of voxel indices $j$ and the corresponding segment lengths $dt$ within each voxel [S1].
3.  For each voxel $j$ with segment length $dt$:
    a. Update the current distance: $t \leftarrow t + dt$ [S1].
    b. Check if the current distance $t$ is greater than or equal to the surface distance $s$. If $t \ge s$, break the loop [S1].
    c. Define the segment boundaries as $t_0 = t - dt$ (entry distance) and $t_1 = t$ (exit distance) [S1].
    d. Compute the incident radiance $L_i$ at the start of the voxel boundary as the transmittance from the origin: $L_i = \exp(-\mu_t t_0)$ [S1].
    e. Calculate the analytic absorption contribution $a_j$ for voxel $j$:
       $$ a_j = L_i \frac{\mu_a}{\mu_t} \left( e^{-\mu_t t_0} - e^{-\mu_t t_1} \right) $$
       where $L_i$ is the radiance entering the voxel, $t_0$ is the entry distance, and $t_1$ is the exit distance [S1].
    f. Accumulate the weighted contribution into voxel $j$:
       $$ \text{accumulate}(j, a_j \cdot \beta) $$
       [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def accumulate_analytic(ray, s, mu_a, mu_t, beta):
    """Accumulates absorption analytically using DDA traversal [S1]."""
    t = 0.0
    for j, dt in traverse_dda(ray):
        t += dt
        if t >= s:
            break
        t0 = t - dt
        t1 = t
        tr_start = exp(-mu_t * t0)
        accumulate(j, (mu_a / mu_t) * tr_start * (1.0 - exp(-mu_t * dt)) * beta)

def traverse_dda(ray):
    """[G] Standard 3D DDA voxel traversal. Yields (voxel_index, segment_length)."""
    origin = ray.origin
    dir = ray.direction
    inv_dir = [1.0 / d if d != 0 else 1e30 for d in dir]
    t_max = [inv_dir[i] * (grid_min[i] - origin[i]) for i in range(3)]
    t_delta = [inv_dir[i] * cell_size for i in range(3)]
    step = [1 if dir[i] > 0 else -1 for i in range(3)]
    voxel = [int((origin[i] - grid_min[i]) / cell_size) for i in range(3)]
    while True:
        yield voxel, min(t_max)
        if min(t_max) == t_max[0]:
            t_max[0] += t_delta[0]; voxel[0] += step[0]
        elif min(t_max) == t_max[1]:
            t_max[1] += t_delta[1]; voxel[1] += step[1]
        else:
            t_max[2] += t_delta[2]; voxel[2] += step[2]

def accumulate(voxel_index, value):
    """[G] Adds value to the accumulator of the specified voxel."""
    pass
```

**Parameters:**
*   $\mu_a$: Absorption coefficient [S1].
*   $\mu_t$: Extinction coefficient [S1].
*   $\beta$: Importance weight of all previously sampled integrals including emitted radiance [S1].
*   $s$: Surface distance, the distance at which the ray terminates or interacts with a surface [S1].

**Edge Cases and Pitfalls:**
*   **High Resolution Performance:** The strategy can be slow in high-resolution volumes because it must always visit every voxel intersected by the ray, unlike sampling-based methods that might skip empty space or use coarser steps [S1].
*   **Variance:** While it removes variance from the absorption accumulation itself, variance remains from recursive scattering by particles [S1].
*   **Low Extinction:** If the extinction is too low, rays may escape the volume, leading to potential issues with energy conservation or visibility depending on the broader context, though the analytic integration remains valid for the segment [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels intersected by the ray [S1]. In high-resolution volumes, this can be computationally expensive compared to sparse traversal methods [S1].
*   **Strengths:** Removes all variance from the absorption accumulation term, providing a smooth, noise-free estimate for absorption [S1].
*   **Limitations:** Computationally intensive for high-resolution grids due to mandatory voxel traversal [S1].
*   **When to Use:** When unbiased, noise-free absorption estimates are required and computational resources allow for full voxel traversal [S1].
*   **When Not to Use:** In very high-resolution volumes where performance is a bottleneck and some noise is acceptable [S1]. The Ratio Accumulator is preferable if some absorption-related noise is tolerable [S1].

## Background
The Analytic Accumulator is described in the context of inverse rendering for tomographic volumetric additive manufacturing [S1]. It is presented as an improvement over the Simple and Ratio Accumulators, specifically addressing the variance in absorption estimation [S1]. The method relies on the Digital Differential Analyzer (DDA) for voxel traversal, a technique originally introduced by Amanatides et al. [S1]. The approach is analogous to regular tracking for transmittance estimation [S1].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
