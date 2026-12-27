# Particle-based Iso-surface Ray Casting

Also called: Fluid Surface Rendering via Particles, Particle-based Iso-surface Rendering

## Overview
This method renders fluid surfaces directly by extracting an iso-surface from a scalar field $\phi$ defined by particle data [S1]. It evaluates an arbitrary field quantity $\phi(\mathbf{x}): \mathbb{R}^3 \to \mathbb{R}$ along rays to find intersections with a specified iso-value $\phi_{\text{iso}}$ [S1].

## How it works
The method traverses the simulation domain along each ray to locate cells containing particles, evaluates the scalar field within those cells using shared memory, and computes the intersection depth with the iso-surface $\phi(\mathbf{x}) = \phi_{\text{iso}}$ [S1].

### Inputs and Outputs
*   **Input:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$; particle simulation data organized in a spatial grid; scalar field function $\phi(\mathbf{x})$; iso-value $\phi_{\text{iso}}$ [S1].
*   **Output:** Intersection depth $t$ (or $\lambda_f$); intersection normal $\nabla \phi(\mathbf{x})$ [S1].

### Data Structures
*   **Particle Data:** Particles are stored in a spatial grid of cells. Cell entries (lists of particle indices or data) are loaded into shared memory for fast access by threads in a warp [S1].
*   **Field Function:** $\phi: \mathbb{R}^3 \rightarrow \mathbb{R}$ [S1]. Common choices include density $\rho$, the surface distance function of Zhu and Bridson [ZB05], or the anisotropic surface distance function of Yu and Turk [YT13] [S1]. The choice of function does not influence the algorithmic process beyond potentially increasing computational workload [S1].

### Algorithm Steps

1.  **Domain Traversal:**
    *   Traverse the simulation domain along the ray to find the next cell $\bar{c}$ containing particles [S1].
    *   If no cell contains particles, continue traversal or terminate [S1].
    *   Calculate the centre of the found cell $\bar{c}$:
        $$ \bar{\mathbf{x}} = \frac{1}{2} (\bar{\mathbf{x}}_{\min} + \bar{\mathbf{x}}_{\max}) $$
    *   Determine the next cell boundary intersected by the ray:
        $$ \mathbf{x}_{\text{next}} = \bar{\mathbf{D}}_{\min} + \bar{\mathbf{x}}_{\min} + \max(\bar{\mathbf{d}}, 0) \circ \mathbf{C}_{\max} $$
        where $\circ$ denotes component-wise multiplication, $\bar{\mathbf{D}}_{\min}$ is the minimum boundary of the domain/cell, $\bar{\mathbf{x}}_{\min}$ is the minimum coordinate of the cell, $\bar{\mathbf{d}}$ is the ray direction component, and $\mathbf{C}_{\max}$ is the cell size [S1].
    *   Calculate the intersection of the ray with the found cell $\bar{c}$, yielding entry depth $\lambda_{\min\_c}$ and exit depth $\lambda_{\max\_c}$ [S1].

2.  **Segmentation and Thread Assignment:**
    *   Subdivide the interval $[\max\{\lambda_{\min\_c}, 0\}, \lambda_{\max\_c})$ into $w-1$ segments for warp size $w$ [S1].
    *   Assign starting positions $\mathbf{x}_s$ to threads in the warp:
        $$ \mathbf{x}_s = \text{ray}\left( \max\{\lambda_{\min\_c}, 0\} + \frac{\lambda_{\max\_c} - \max\{\lambda_{\min\_c}, 0\}}{w-1} \cdot s \right) $$
        where $s$ is the thread index within the warp [S1]. The last thread is assigned $\mathbf{x} = \text{ray}(\lambda_{\max\_c})$ [S1].
    *   Each thread calculates its corresponding distance value $\lambda_s$ [S1].

3.  **Field Evaluation:**
    *   Load particle data for all neighbouring cells of $\bar{c}$ into shared memory [S1].
    *   Each thread evaluates the scalar field $\phi_s = \phi(\mathbf{x}_s)$ by iterating over all particles in the neighbouring cells using the shared memory data [S1].

4.  **Intersection Calculation (Algorithm 6):**
    *   Use intra-warp voting to find the intersection depth $\lambda_f$ if an intersection exists within the segment [S1].
    *   Compute active mask: `active = ballot(p)` [S1].
    *   If `active` is non-zero, use `ffs(active)` to find the first thread with an intersection [S1].
    *   Use `shuffle(t, i)` to retrieve the depth value $t$ from the identified thread [S1].
    *   If an intersection is found, store $\lambda_f = t$ and mark the ray as processed; otherwise, continue traversal to the next cell [S1].

5.  **Normal Calculation:**
    *   If an intersection is found, calculate the normal by evaluating the gradient $\nabla \phi(\mathbf{x})$ at the intersection point [S1].
    *   Synchronization is implemented implicitly by checking after each cell traversal if any thread in the warp has found a cell that can contain fluid surfaces and performing the check immediately, which avoids threads within a warp waiting for other threads and reduces warp divergence [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def particle_iso_surface_ray_cast(ray_origin, ray_direction, grid, phi_func, phi_iso, warp_size):
    """
    Renders a single ray using particle-based iso-surface ray casting.
    Implements domain traversal, shared memory field evaluation, and Algorithm 6.
    """
    current_lambda = 0.0
    max_lambda = 1000.0  # Not given in the sources; typical ray length limit [G]
    
    while current_lambda < max_lambda:
        # 1. Domain Traversal
        cell = find_next_cell_with_particles(ray_origin, ray_direction, current_lambda, grid)
        if cell is None:
            break
            
        lambda_min_c, lambda_max_c = intersect_ray_with_cell(ray_origin, ray_direction, cell)
        
        # Clamp to valid ray segment
        start_lambda = max(lambda_min_c, 0.0)
        end_lambda = lambda_max_c
        
        if start_lambda >= end_lambda:
            current_lambda = end_lambda
            continue
            
        # 2. Segment and Assign
        num_segments = warp_size - 1
        segment_step = (end_lambda - start_lambda) / num_segments
        
        phi_values = [0.0] * warp_size
        positions = [None] * warp_size
        lambdas = [0.0] * warp_size
        predicates = [False] * warp_size
        
        for s in range(warp_size):
            if s < num_segments:
                lambdas[s] = start_lambda + s * segment_step
            else:
                lambdas[s] = end_lambda  # Last thread
            
            positions[s] = ray_origin + ray_direction * lambdas[s]
            # Load particle data for neighboring cells into shared memory
            shared_particles = get_shared_particles(cell, grid)
            phi_values[s] = phi_func(positions[s], shared_particles)
            
            # Predicate: check if segment crosses iso-value or hits threshold
            # Not given in the sources; standard root-finding or threshold check [G]
            prev_val = phi_values[max(0, s-1)] if s > 0 else phi_values[s]
            predicates[s] = (phi_values[s] - phi_iso) * (prev_val - phi_iso) < 0
            
        # 3. Intersection Calculation (Algorithm 6)
        active_mask = ballot(predicates)
        
        if active_mask != 0:
            first_thread_idx = ffs(active_mask)
            hit_lambda = lambdas[first_thread_idx]
            hit_position = positions[first_thread_idx]
            
            # Normal calculation
            shared_particles = get_shared_particles(cell, grid)
            normal = compute_gradient(phi_func, hit_position, shared_particles)
            return hit_lambda, normal
        else:
            current_lambda = end_lambda
            
    return None, None

def find_next_cell_with_particles(ray_origin, ray_direction, current_lambda, grid):
    """Steps along the ray to find the next cell containing particles."""
    # Standard domain stepping logic based on [S1]
    # Not given in the sources; standard ray-cell stepping [G]
    t = current_lambda
    while True:
        pos = ray_origin + ray_direction * t
        cell = grid.get_cell_at(pos)
        if cell and cell.has_particles:
            return cell
        # Step to next cell boundary
        # Not given in the sources; standard ray-cell stepping [G]
        t += 1.0
        if t > 10000:
            return None

def intersect_ray_with_cell(ray_origin, ray_direction, cell):
    """Returns entry and exit depths for a ray intersecting a cell's AABB."""
    # Standard ray-AABB intersection
    # Not given in the sources; standard graphics operation [G]
    tmin = -float('inf')
    tmax = float('inf')
    for i in range(3):
        if ray_direction[i] == 0:
            if ray_origin[i] < cell.min[i] or ray_origin[i] > cell.max[i]:
                return float('inf'), -float('inf')
        else:
            inv_d = 1.0 / ray_direction[i]
            t1 = (cell.min[i] - ray_origin[i]) * inv_d
            t2 = (cell.max[i] - ray_origin[i]) * inv_d
            tmin = max(tmin, min(t1, t2))
            tmax = min(tmax, max(t1, t2))
    return tmin, tmax

def get_shared_particles(cell, grid):
    """Returns particle data for the cell and its 26 neighbours."""
    # Not given in the sources; standard spatial lookup [G]
    return cell.particles + grid.get_neighbour_particles(cell)

def ballot(predicates):
    """Simulates GPU ballot instruction: returns a bitmask of threads where predicate is true."""
    mask = 0
    for i, p in enumerate(predicates):
        if p:
            mask |= (1 << i)
    return mask

def ffs(mask):
    """Returns the index of the first set bit (least significant)."""
    if mask == 0:
        return -1
    return (mask & -mask).bit_length() - 1

def compute_gradient(phi_func, point, particles):
    """Computes gradient of phi at point using particles."""
    # Not given in the sources; standard numerical differentiation [G]
    epsilon = 1e-5
    grad = [0.0, 0.0, 0.0]
    for i in range(3):
        point_plus = list(point)
        point_plus[i] += epsilon
        point_minus = list(point)
        point_minus[i] -= epsilon
        grad[i] = (phi_func(point_plus, particles) - phi_func(point_minus, particles)) / (2 * epsilon)
    return grad
```

### Parameters and Edge Cases
*   **Warp Size ($w$):** The interval is divided into $w-1$ segments [S1].
*   **Iso-value ($\phi_{\text{iso}}$):** Depends on the field [S1].
*   **Synchronization:** Implicit synchronization is used by checking after each cell traversal if any thread in the warp has found a cell with fluid surfaces [S1].
*   **Precision:** Evaluating $\phi$ requires iterating over particles [S1].
*   **Degenerate Input:** If a cell contains no particles, traversal continues [S1].

## Operating characteristics
*   **Memory Complexity:** Shared memory usage is proportional to the number of particles in neighboring cells loaded for evaluation [S1].
*   **Performance:** Tested on Nvidia RTX 2080 Ti GPU with 11 GiB VRAM [S1].

## Background
*   **Origin:** Described in "Multi-Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics" by R. Winchenbach and A. Kolb [S1].
*   **History:** Builds on earlier work in particle rendering and iso-surface extraction [S1]. Uses concepts from Zhu and Bridson's surface distance function [ZB05] and Yu and Turk's anisotropic surface distance function [YT13] [S1].
*   **Usage:** Used in real-time or near-real-time rendering of fluid simulations [S1].

## Sources
[S1] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28
