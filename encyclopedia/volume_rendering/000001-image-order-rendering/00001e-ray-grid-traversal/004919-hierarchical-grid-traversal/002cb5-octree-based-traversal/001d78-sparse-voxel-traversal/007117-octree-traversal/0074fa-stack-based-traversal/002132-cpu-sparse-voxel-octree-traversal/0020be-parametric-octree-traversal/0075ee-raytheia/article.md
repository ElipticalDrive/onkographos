# RAYTHEIA

Also called: raytheia

## Overview
RAYTHEIA is a high-performance reverse ray-tracing algorithm designed to efficiently solve three-dimensional direction-dependent radiative transfer equations in astronomical simulations, specifically for photodissociation regions (PDRs) [S1, unofficial]. It solves the problem of computing direction-dependent column densities and optical depths for large numbers of receiving grid cells by emitting rays from targets towards sources, rather than from sources to receivers [S1, unofficial]. Unlike forward ray-tracing or full-scattering Monte Carlo codes, RAYTHEIA is optimized for absorption-dominated regimes where scattering is negligible, leveraging a dual-grid framework with a leaf-only linear-octree and DDA traversal to achieve near-ideal linear speed-up [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A native simulation mesh (source grid) containing physical properties (density $\rho$, emission coefficient $j_\nu$, absorption opacity $\kappa_{\nu,a}$); an Adaptive Mesh Refinement (AMR) Cartesian contribution grid constructed for ray-walking; HEALPix ray directions defined by refinement level $\ell$ [S1, unofficial].
*   **Output:** Integrated intensity $I_\nu$ or optical depth $\tau_\nu$ along each ray direction for every cell in the source grid [S1, unofficial].

**Data Structures:**
1.  **Native Simulation Mesh:** The base grid where physical data resides [S1, unofficial].
2.  **AMR Contribution Grid:** A hierarchical structure built from the native mesh for efficient ray-walking and contribution accumulation [S1, unofficial].
    *   **Structure:** Leaf-only linear-octree. This structure stores only the leaf nodes of the octree, reducing memory overhead compared to storing internal nodes [S1, unofficial].
    *   **Indexing:** Morton Code (Z-order curve) indexing is used to map 3D spatial coordinates to 1D linear indices for fast leaf cell lookup during traversal [S1, unofficial].
    *   **Layout:** The linear array contains leaf node data. Each leaf represents a voxel in the AMR grid. The linear array is indexed by Morton codes to enable fast lookups without explicit tree pointers [S1, unofficial].

**Governing Equation:**
The algorithm solves the simplified radiative transfer equation neglecting scattering ($\kappa_{\nu,s} \approx 0$) [S1, unofficial]:
$$ \mathbf{n} \cdot \nabla I_\nu = -\kappa_{\nu,a} \rho I_\nu + j_\nu \rho $$
where:
*   $\nu$: specific frequency.
*   $I_\nu$: specific intensity.
*   $\kappa_{\nu,a}$: absorption opacity.
*   $\rho$: mass density.
*   $j_\nu$: emission coefficient.
*   $\mathbf{n}$: unit vector in the direction of propagation.

The solution along a ray yields the well-known simplified attenuation law $I_\nu(\tau_\nu) = I_{\nu,0} e^{-\tau_\nu}$, where $\tau_\nu$ is the accumulated optical depth [S1, unofficial].

**Parameters:**
*   **Ray Count:** $N_{rays} = 12 \times 4^\ell$, where $\ell$ is the HEALPix level of refinement [S1, unofficial].
*   **Ray Direction:** Rays are emanated from every grid cell in the source grid towards the entire domain using HEALPix directions [S1, unofficial]. HEALPix ensures every ray traces an identical solid angle [S1, unofficial].

**Algorithm Steps:**
1.  **Domain Decomposition:** The simulation domain is decomposed into chunks for distributed parallel processing using MPI [S1, unofficial].
2.  **Ray Emission:** For each cell in the source grid, rays are generated in all $N_{rays}$ HEALPix directions [S1, unofficial].
3.  **Path Determination (Traversal):** For each ray, a parametric octree traversal method (Digital Differential Analyzer - DDA) is employed to determine the path through the AMR contribution grid [S1, unofficial].
    *   The DDA algorithm steps through the octree, identifying the sequence of leaf cells intersected by the ray [S1, unofficial].
    *   Morton Code indexing is used to quickly locate the leaf node corresponding to the current voxel in the traversal path [S1, unofficial].
4.  **Contribution Accumulation (Ray-walk):** For each leaf cell intersected by the ray, the integral along the ray is computed [S1, unofficial].
    *   The **Slab Method** is used to analytically compute the theoretical path length $L$ of the ray through the current grid cell [S1, unofficial].
    *   The optical depth contribution $\Delta \tau_\nu$ for the cell is calculated as $\Delta \tau_\nu = \kappa_{\nu,a} \rho L$ [S1, unofficial].
    *   The intensity is updated using the attenuation law: $I_{\nu, new} = I_{\nu, old} e^{-\Delta \tau_\nu} + \frac{j_\nu}{\kappa_{\nu,a}} (1 - e^{-\Delta \tau_\nu})$ [S1, unofficial]. Gas-phase line emission is treated via the escape-probability formalism rather than by solving the full emission integral [S1, unofficial].
5.  **Parallel Communication:** A chunk-to-chunk communication strategy is used to handle data dependencies between MPI ranks during the accumulation phase [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def morton_encode(x, y, z):
    """Interleave bits of 3D coordinates into a Morton code."""
    x = x & 0x3FFFFFFF
    y = y & 0x3FFFFFFF
    z = z & 0x3FFFFFFF
    x = (x | (x << 16)) & 0x0000FF0000FF
    x = (x | (x << 8)) & 0x00F000F000F
    x = (x | (x << 4)) & 0x030C030C03
    x = (x | (x << 2)) & 0x0924924924
    y = (y | (y << 16)) & 0x0000FF0000FF
    y = (y | (y << 8)) & 0x00F000F000F
    y = (y | (y << 4)) & 0x030C030C03
    y = (y | (y << 2)) & 0x0924924924
    z = (z | (z << 16)) & 0x0000FF0000FF
    z = (z | (z << 8)) & 0x00F000F000F
    z = (z | (z << 4)) & 0x030C030C03
    z = (z | (z << 2)) & 0x0924924924
    return x | (y << 1) | (z << 2)

def init_dda(origin, direction, bounds_min, bounds_max, cell_size):
    """Amanatides & Woo DDA initialization for rays starting inside or outside the grid."""
    t_min = 0.0
    t_max = float('inf')
    step = []
    t_delta = []
    current_cell = []
    t_next_crossing = []
    for i in range(3):
        if direction[i] == 0.0:
            if not (bounds_min[i] <= origin[i] <= bounds_max[i]):
                return None
            step.append(0)
            t_delta.append(float('inf'))
            t_next_crossing.append(float('inf'))
        else:
            t1 = (bounds_min[i] - origin[i]) / direction[i]
            t2 = (bounds_max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
            step.append(1 if direction[i] > 0 else -1)
            t_delta.append(abs(1.0 / direction[i]) * cell_size)
            current_cell.append(int(math.floor((origin[i] - bounds_min[i]) / cell_size)))
            next_plane = (current_cell[i] + 1) * cell_size + bounds_min[i] if step[i] > 0 else current_cell[i] * cell_size + bounds_min[i]
            t_next_crossing.append((next_plane - origin[i]) / direction[i])
    if t_min >= t_max:
        return None
    return {'t_min': t_min, 't_max': t_max, 'step': step, 't_delta': t_delta,
            'current_cell': current_cell, 't_next_crossing': t_next_crossing}

def generate_healpix_directions(level):
    """[G] Standard HEALPix direction generation returning unit vectors for level 0 and 1."""
    if level == 0:
        # 12 standard HEALPix directions
        return [
            (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
            (1, 1, 0)/math.sqrt(2), (-1, 1, 0)/math.sqrt(2), (1, -1, 0)/math.sqrt(2), (-1, -1, 0)/math.sqrt(2),
            (1, 0, 1)/math.sqrt(2), (-1, 0, 1)/math.sqrt(2)
        ]
    elif level == 1:
        # 48 standard HEALPix directions (level 1)
        return [
            (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
            (1, 1, 0)/math.sqrt(2), (-1, 1, 0)/math.sqrt(2), (1, -1, 0)/math.sqrt(2), (-1, -1, 0)/math.sqrt(2),
            (1, 0, 1)/math.sqrt(2), (-1, 0, 1)/math.sqrt(2), (1, 0, -1)/math.sqrt(2), (-1, 0, -1)/math.sqrt(2),
            (0, 1, 1)/math.sqrt(2), (0, -1, 1)/math.sqrt(2), (0, 1, -1)/math.sqrt(2), (0, -1, -1)/math.sqrt(2),
            (1, 1, 1)/math.sqrt(3), (-1, 1, 1)/math.sqrt(3), (1, -1, 1)/math.sqrt(3), (-1, -1, 1)/math.sqrt(3),
            (1, 1, -1)/math.sqrt(3), (-1, 1, -1)/math.sqrt(3), (1, -1, -1)/math.sqrt(3), (-1, -1, -1)/math.sqrt(3),
            (2, 1, 0)/math.sqrt(5), (-2, 1, 0)/math.sqrt(5), (2, -1, 0)/math.sqrt(5), (-2, -1, 0)/math.sqrt(5),
            (2, 0, 1)/math.sqrt(5), (-2, 0, 1)/math.sqrt(5), (2, 0, -1)/math.sqrt(5), (-2, 0, -1)/math.sqrt(5),
            (0, 2, 1)/math.sqrt(5), (0, -2, 1)/math.sqrt(5), (0, 2, -1)/math.sqrt(5), (0, -2, -1)/math.sqrt(5),
            (1, 2, 0)/math.sqrt(5), (-1, 2, 0)/math.sqrt(5), (1, -2, 0)/math.sqrt(5), (-1, -2, 0)/math.sqrt(5),
            (1, 0, 2)/math.sqrt(5), (-1, 0, 2)/math.sqrt(5), (1, 0, -2)/math.sqrt(5), (-1, 0, -2)/math.sqrt(5),
            (0, 1, 2)/math.sqrt(5), (0, -1, 2)/math.sqrt(5), (0, 1, -2)/math.sqrt(5), (0, -1, -2)/math.sqrt(5)
        ]
    return []

def raytheia_traverse(source_grid, amr_octree, healpix_level, bounds_min, bounds_max, cell_size):
    """RAYTHEIA reverse ray-tracing core loop."""
    directions = generate_healpix_directions(healpix_level)
    n_rays = len(directions)
    results = [[0.0] * n_rays for _ in range(len(source_grid))]

    for src_idx, src_cell in enumerate(source_grid):
        I_nu = 0.0
        for dir_idx, n_vec in enumerate(directions):
            dda = init_dda(src_cell.center, n_vec, bounds_min, bounds_max, cell_size)
            if dda is None:
                continue
            t_current = dda['t_min']
            while t_current < dda['t_max']:
                leaf_idx = morton_encode(*dda['current_cell'])
                leaf_data = amr_octree.lookup(leaf_idx)
                t_next = min(dda['t_next_crossing'])
                path_length = t_next - t_current
                delta_tau = leaf_data.kappa * leaf_data.rho * path_length
                if leaf_data.kappa > 0:
                    source_term = leaf_data.j / leaf_data.kappa
                    I_nu = I_nu * math.exp(-delta_tau) + source_term * (1.0 - math.exp(-delta_tau))
                else:
                    I_nu = I_nu * math.exp(-delta_tau)
                t_current = t_next
                for i in range(3):
                    if abs(dda['t_next_crossing'][i] - t_next) < 1e-9:
                        dda['current_cell'][i] += dda['step'][i]
                        dda['t_next_crossing'][i] += dda['t_delta'][i]
            results[src_idx][dir_idx] = I_nu
    return results
```

**Edge Cases and Pitfalls:**
*   **Scattering:** RAYTHEIA neglects diffuse radiation (scattering), which is a valid approximation for many PDR calculations but may alter molecular abundances and line emission if scattering is significant [S1, unofficial].
*   **Resolution:** The algorithm demonstrates accuracy and convergence even at low angular resolutions, but higher HEALPix levels ($\ell$) increase $N_{rays}$ quadratically ($4^\ell$), impacting performance [S1, unofficial].
*   **Dual-Grid Framework:** The algorithm relies on a dual-grid setup where the native simulation mesh provides source data and the AMR contribution grid handles ray-walking, requiring careful data mapping between the two structures [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the number of leaf cells intersected by rays, as the DDA traversal visits each intersected cell once [S1, unofficial].
*   **Memory Complexity:** Reduced by using a leaf-only linear-octree structure, storing only leaf nodes and avoiding internal node overhead [S1, unofficial].
*   **Performance:** Achieves exceptional, near-ideal linear speed-up ratio with hybrid MPI/OpenMP parallelization [S1, unofficial].
*   **Strengths:** High performance, low memory overhead, suitable for large-scale astronomical simulations (e.g., $512^3$ grid cells) [S1, unofficial]. Optimized for direction-dependent integrations in PDR chemistry [S1, unofficial].
*   **Limitations:** Neglects scattering, making it unsuitable for dust continuum or scattered-light problems where full-scattering Monte Carlo codes (like SKIRT) are required [S1, unofficial].
*   **When to Use:** When modeling PDR chemistry and thermal balance in 3D turbulent clouds with high spatial resolution, requiring direction-dependent column densities and optical depths [S1, unofficial].
*   **When Not to Use:** When scattering is significant or when full radiative transfer with diffuse radiation is required [S1, unofficial].

## Background
RAYTHEIA was developed to address the computational demands of 3D photodissociation region (PDR) chemistry in turbulent, star-forming clouds [S1, unofficial]. It integrates with the 3d-pdr code to solve complex chemistry and radiation transfer [S1, unofficial]. The algorithm builds on reverse ray-tracing approaches used in previous works (e.g., Bisbas et al. 2012, Clark et al. 2012) and incorporates techniques from computer graphics such as DDA traversal (Amanatides et al. 1987) and the slab method (Kay & Kajiya 1986) [S1, unofficial]. It was presented in a paper by researchers from Zhejiang Laboratory and the University of Duisburg-Essen [S1, unofficial].

## Sources
[S1] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
