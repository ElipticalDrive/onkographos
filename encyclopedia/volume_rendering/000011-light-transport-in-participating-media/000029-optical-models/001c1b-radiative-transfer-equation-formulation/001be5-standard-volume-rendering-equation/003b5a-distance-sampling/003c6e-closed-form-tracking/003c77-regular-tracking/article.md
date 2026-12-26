# Regular Tracking

Also called: Semi-Analytic Free-path Sampling, Surface Tracking

## Overview
Regular Tracking is a semi-analytic method for sampling free paths in piecewise-simple (e.g., piecewise-constant) media by replacing integration with summation over a structured grid [S1, unofficial]. It visits boundaries along the ray and integrates the optical thickness of individual regions until the negative exponentiated accumulated value reaches a stochastically chosen transmittance [S2].

## How it works
**Inputs:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$; piecewise homogeneous medium on a hierarchical voxel grid or octree with constant extinction coefficient $\mu_t$ per cell; uniform random number $\xi \in (0, 1]$ [S2].
**Outputs:** Distance $t$ to the next collision point [S2].

**Data Structures:**
The medium is represented as a hierarchical grid (e.g., voxel grid or octree) [S1, unofficial][S2]. Each leaf cell stores the constant extinction coefficient $\mu_t$ for that region [S2]. The structure enables efficient boundary traversal to identify cell crossings along the ray [S2].

**Steps:**
1. Initialize accumulated optical thickness $\tau_{acc} = 0$ and current ray parameter $t_{curr} = 0$ [G].
2. Sample target transmittance $T_{target} = \xi$ and compute required optical thickness $\tau_{target} = -\ln(T_{target})$ [S2].
3. Find the distance $t_{next}$ to the next grid boundary along the ray starting from $t_{curr}$ [G].
4. Compute segment length $\Delta t = t_{next} - t_{curr}$ and optical thickness contribution $\Delta \tau = \mu_t \cdot \Delta t$ for the current cell [S2].
5. Update accumulator: $\tau_{acc} \leftarrow \tau_{acc} + \Delta \tau$ [G].
6. If $\tau_{acc} \ge \tau_{target}$, the collision lies within this segment. Compute exact distance $t = t_{curr} + (\tau_{target} - (\tau_{acc} - \Delta \tau)) / \mu_t$ and return $t$ [G].
7. Otherwise, advance $t_{curr} \leftarrow t_{next}$, find the next boundary, and repeat from step 4 [G].

**Formulas:**
- Target optical thickness: $\tau_{target} = -\ln(\xi)$ [S2].
- Segment optical thickness: $\Delta \tau = \mu_t \cdot \Delta t$ [S2].
- Collision distance within a cell: $t = t_{curr} + \frac{\tau_{target} - \tau_{acc\_prev}}{\mu_t}$ [G].

**Edge Cases and Pitfalls:**
- Zero Extinction: If $\mu_t = 0$, $\Delta \tau = 0$ and the accumulator does not increase; the algorithm must skip to the next boundary to avoid infinite loops or division by zero [G].
- Boundary Precision: Numerical errors in boundary intersection calculations can cause missed or double-counted crossings; robust geometric predicates are required [G].
- Performance: The method becomes expensive when rays cross many boundaries, as each boundary requires a grid traversal step [S2].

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
    # Amanatides-Woo traversal to find the next cell boundary >= t_min [G]
    dx, dy, dz = grid.cell_size
    nx, ny, nz = grid.dimensions
    # Initialize traversal parameters
    t_max_x = (nx * dx - origin.x) / direction.x if direction.x != 0 else float('inf')
    t_max_y = (ny * dy - origin.y) / direction.y if direction.y != 0 else float('inf')
    t_max_z = (nz * dz - origin.z) / direction.z if direction.z != 0 else float('inf')
    t_delta_x = dx / direction.x if direction.x != 0 else float('inf')
    t_delta_y = dy / direction.y if direction.y != 0 else float('inf')
    t_delta_z = dz / direction.z if direction.z != 0 else float('inf')
    # Advance traversal state to t_min
    t_curr = 0.0
    while t_curr < t_min:
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                t_curr = t_max_x
                t_max_x += t_delta_x
            else:
                t_curr = t_max_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                t_curr = t_max_y
                t_max_y += t_delta_y
            else:
                t_curr = t_max_z
                t_max_z += t_delta_z
    # Return the smallest positive boundary distance >= t_min
    candidates = []
    if t_max_x > t_min: candidates.append(t_max_x)
    if t_max_y > t_min: candidates.append(t_max_y)
    if t_max_z > t_min: candidates.append(t_max_z)
    return min(candidates) if candidates else None
```

## Subtopics

### Ray Marching
An approximate method that ignores boundaries and marches along the ray with a fixed stride [S1, unofficial]. It differs from Regular Tracking by trading exactness for speed and ignoring thin features, which introduces bias [S1, unofficial]. See [Ray Marching](ray-marching.md).

### Analytic Tracking
A method that uses closed-form inverse CDFs for simple extinction functions [S1, unofficial]. It differs from Regular Tracking by avoiding boundary traversal but is limited to specific functional forms [S1, unofficial]. See [Analytic Tracking](analytic-tracking.md).

## Operating characteristics
**Time Complexity:** Proportional to the number of boundaries crossed by the ray; becomes expensive and relatively slow when free paths cross many boundaries [S2].
**Memory Complexity:** Not given in the sources.
**Strengths:** Exact sampling for piecewise-constant media without discretization bias [S1, unofficial].
**Limitations:** Performance degrades significantly when rays cross many boundaries; requires efficient boundary discovery structures [S2].
**When to Use:** When the medium is piecewise-constant and represented in a grid or octree, and exact free-path sampling is required [S1, unofficial][S2].
**When Not to Use:** When boundary discovery is too expensive or the medium lacks a structure enabling fast traversal [S2].

## Background
Regular Tracking, also known as surface tracking, was introduced by Sutton et al. in 1999 [S2]. It is based on visiting boundaries in piecewise homogeneous regions to integrate optical thickness [S2]. The method relies on efficient boundary traversal algorithms, such as those by Amanatides and Woo (1987) for grids and Hubert-Tremblay et al. (2006) for octrees [S2].

## Sources
[S1] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
[S2] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
