# Regular Tracking

Also called: Semi-Analytic Free-path Sampling, Surface Tracking

## Overview
Regular Tracking is a semi-analytic method for sampling free paths in piecewise-simple (e.g., piecewise-constant) media by replacing integration with summation over a structured grid [S1, unofficial]. It visits boundaries along the ray and integrates the optical thickness of individual regions until the negative exponentiated accumulated value reaches a stochastically chosen transmittance [S2].

## How it works
**Inputs:** A ray origin $\mathbf{o}$ and direction $\mathbf{d}$; a piecewise homogeneous medium defined by a hierarchical voxel grid or octree where each cell has a constant extinction coefficient $\mu_t$; a uniform random number $\xi \in (0, 1]$ [S2].
**Outputs:** The distance $t$ to the next collision point [S2].

**Data Structures:**
The medium is represented as a hierarchical grid (e.g., voxel grid or octree) [S1, unofficial][S2]. Each leaf node or cell stores the constant extinction coefficient $\mu_t$ for that region [S2]. The structure allows for efficient traversal to identify boundaries along the ray [S2].

**Steps:**
1. Initialize the accumulated optical thickness $\tau_{acc} = 0$ and the current ray parameter $t_{curr} = 0$ [G].
2. Sample the target transmittance $T_{target} = \xi$ and compute the required optical thickness $\tau_{target} = -\ln(T_{target})$ [S2].
3. Traverse the grid to find the sequence of boundaries the ray crosses along its path [S2].
4. For each segment between consecutive boundaries (or from the origin to the first boundary), calculate the segment length $\Delta t$ and the optical thickness contribution $\Delta \tau = \mu_t \cdot \Delta t$, where $\mu_t$ is the extinction coefficient of the current cell [S2].
5. Update the accumulator: $\tau_{acc} \leftarrow \tau_{acc} + \Delta \tau$ [S2].
6. If $\tau_{acc} \ge \tau_{target}$, the collision occurs within the current segment. Compute the exact distance $t = t_{curr} + (\tau_{target} - (\tau_{acc} - \Delta \tau)) / \mu_t$ and return $t$ [G].
7. If $\tau_{acc} < \tau_{target}$, update $t_{curr} \leftarrow t_{curr} + \Delta t$ and repeat from step 4 [S2].

**Formulas:**
- Target optical thickness: $\tau_{target} = -\ln(\xi)$ [S2].
- Segment optical thickness: $\Delta \tau = \mu_t \cdot \Delta t$ [S2].
- Collision distance within a cell: $t = t_{curr} + \frac{\tau_{target} - (\tau_{acc} - \Delta \tau)}{\mu_t}$ [G].

**Edge Cases and Pitfalls:**
- Zero Extinction: If $\mu_t = 0$ in a cell, $\Delta \tau = 0$ and the accumulator does not increase; the algorithm must skip to the next boundary to avoid infinite loops or division by zero [G].
- Boundary Precision: Numerical errors in boundary intersection calculations can lead to missing or double-counting boundaries; robust geometric predicates are required [G].
- Performance: The method becomes expensive if the ray crosses many boundaries, as each boundary requires a grid traversal step [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regular_tracking(ray_origin, ray_direction, grid, xi):
    tau_target = -math.log(xi)
    tau_acc = 0.0
    t_curr = 0.0
    t_next = _next_grid_boundary(ray_origin, ray_direction, grid, t_curr)
    while t_next is not None:
        delta_t = t_next - t_curr
        if delta_t <= 0:
            t_curr = t_next
            t_next = _next_grid_boundary(ray_origin, ray_direction, grid, t_curr)
            continue
        mu_t = grid.get_extinction_at(ray_origin + ray_direction * t_curr)
        if mu_t == 0:
            t_curr = t_next
            t_next = _next_grid_boundary(ray_origin, ray_direction, grid, t_curr)
            continue
        delta_tau = mu_t * delta_t
        tau_acc += delta_tau
        if tau_acc >= tau_target:
            tau_prev = tau_acc - delta_tau
            t_collision = t_curr + (tau_target - tau_prev) / mu_t
            return t_collision
        t_curr = t_next
        t_next = _next_grid_boundary(ray_origin, ray_direction, grid, t_curr)
    return None

def _next_grid_boundary(origin, direction, grid, t_min):
    # Amanatides-Woo traversal: computes t_max for each axis,
    # steps through the grid, and returns the distance to the next
    # cell boundary >= t_min. Returns None if out of bounds.
    # Standard implementation details omitted [G].
    pass
```

## Subtopics

### Ray Marching
An approximate method that ignores boundaries and uses fixed steps [S1, unofficial]. It differs from Regular Tracking by trading exactness for speed and is chosen when performance is critical and thin features are not a concern [S1, unofficial]. See [Ray Marching](ray-marching.md).

### Analytic Tracking
A method that uses closed-form inverse CDFs for simple extinction functions [S1, unofficial]. It differs from Regular Tracking by avoiding boundary traversal but is limited to specific functional forms [S1, unofficial]. See [Analytic Tracking](analytic-tracking.md).

## Operating characteristics
**Time Complexity:** Proportional to the number of boundaries crossed by the ray, but becomes expensive and relatively slow when free paths cross many boundaries [S2].
**Memory Complexity:** Not given in the sources.
**Strengths:** Exact sampling for piecewise-constant media without discretization bias [S1, unofficial].
**Limitations:** Performance degrades significantly when rays cross many boundaries; requires efficient boundary discovery structures [S2].
**When to Use:** When the medium is piecewise-constant and represented in a grid or octree, and exact free-path sampling is required [S1, unofficial][S2].
**When Not to Use:** When the medium lacks a structured grid representation or when approximate results are acceptable and performance is critical [S2].

## Background
Regular Tracking, also known as surface tracking, was introduced by Sutton et al. in 1999 [S2]. It is based on the idea of visiting boundaries in piecewise homogeneous regions to integrate optical thickness [S2]. The method relies on efficient boundary traversal algorithms, such as those by Amanatides and Woo (1987) for grids and Hubert-Tremblay et al. (2006) for octrees [S2].

## Sources
[S1] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S2] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
