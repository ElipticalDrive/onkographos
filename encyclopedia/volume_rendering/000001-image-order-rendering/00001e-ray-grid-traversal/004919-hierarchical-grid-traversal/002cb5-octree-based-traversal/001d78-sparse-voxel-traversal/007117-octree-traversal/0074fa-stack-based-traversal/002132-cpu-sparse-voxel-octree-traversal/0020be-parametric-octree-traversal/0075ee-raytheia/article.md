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
    *   **Layout:** The linear array contains leaf node data. Each leaf represents a voxel in the AMR grid. The linear array is indexed by Morton codes to enable $O(1)$ or $O(\log N)$ lookups without explicit tree pointers [S1, unofficial].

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

The solution along a ray yields the attenuation law $I_\nu(\tau_\nu) = I_{\nu,0} e^{-\tau_\nu}$, where $\tau_\nu$ is the accumulated optical depth [S1, unofficial].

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
    *   The intensity is updated using the attenuation law: $I_{\nu, new} = I_{\nu, old} e^{-\Delta \tau_\nu} + \frac{j_\nu}{\kappa_{\nu,a}} (1 - e^{-\Delta \tau_\nu})$ [S1, unofficial]. If emission is neglected or treated via escape probability, the source term is omitted [S1, unofficial].
5.  **Parallel Communication:** A chunk-to-chunk communication strategy is used to handle data dependencies between MPI ranks during the accumulation phase [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_healpix_directions(level):
    """[G] Standard HEALPix ray direction generation returning unit vectors."""
    # Returns list of N_rays = 12 * 4^level unit vectors
    pass

def zeros_like(shape, dtype=float):
    """[G] Standard array initialization."""
    return [0.0] * shape

def init_dda(origin, direction, bounds):
    """[G] Amanatides & Woo DDA initialization for a bounding box."""
    t_min = 0.0
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < bounds.min[i] or origin[i] > bounds.max[i]:
                return None
        else:
            t1 = (bounds.min[i] - origin[i]) / direction[i]
            t2 = (bounds.max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min >= t_max:
        return None
    step = [1 if direction[i] > 0 else -1 for i in range(3)]
    t_delta = [abs(1.0 / direction[i]) if direction[i] != 0 else float('inf') for i in range(3)]
    current_cell = [int((origin[i] - bounds.min[i]) / bounds.cell_size) for i in range(3)]
    t_next_crossing = [t_min + t_delta[i] * (step[i] * (bounds.max_cell[i] - current_cell[i]) if direction[i] != 0 else float('inf')) for i in range(3)]
    return {
        'origin': origin, 'direction': direction, 'bounds': bounds,
        't_min': t_min, 't_max': t_max, 'step': step, 't_delta': t_delta,
        'current_cell': current_cell, 't_next_crossing': t_next_crossing
    }

def raytheia_traverse(source_grid, amr_octree, healpix_level, domain_bounds):
    """
    Main loop for RAYTHEIA reverse ray-tracing.
    source_grid: 3D array of physical properties (rho, kappa, j)
    amr_octree: Leaf-only linear-octree with Morton indexing
    healpix_level: Integer l defining ray directions
    domain_bounds: Bounding box of the AMR grid
    """
    directions = generate_healpix_directions(healpix_level)
    n_rays = len(directions)
    results = zeros_like((len(source_grid), n_rays))
    
    for src_idx, src_cell in enumerate(source_grid):
        rho_src = src_cell.density
        kappa_src = src_cell.absorption_opacity
        j_src = src_cell.emission_coefficient
        I_nu = 0.0
        
        for dir_idx, n_vec in enumerate(directions):
            dda = init_dda(src_cell.center, n_vec, domain_bounds)
            if dda is None:
                results[src_idx, dir_idx] = I_nu
                continue
                
            t_current = dda['t_min']
            while t_current < dda['t_max']:
                # Morton code lookup for current leaf
                leaf_idx = dda['current_cell'][0] + dda['current_cell'][1] * domain_bounds.dim_x + dda['current_cell'][2] * domain_bounds.dim_x * domain_bounds.dim_y
                leaf_data = amr_octree.lookup(leaf_idx)
                
                # Slab method: path length in current cell
                t_next = min(dda['t_next_crossing'])
                path_length = t_next - t_current
                
                # Accumulate optical depth
                delta_tau = leaf_data.kappa * leaf_data.rho * path_length
                
                # Update intensity
                if leaf_data.kappa > 0:
                    source_term = leaf_data.j / leaf_data.kappa
                    I_nu = I_nu * math.exp(-delta_tau) + source_term * (1.0 - math.exp(-delta_tau))
                else:
                    I_nu = I_nu * math.exp(-delta_tau)
                
                # Advance DDA
                t_current = t_next
                for i in range(3):
                    if t_next == dda['t_next_crossing'][i]:
                        dda['current_cell'][i] += dda['step'][i]
                        dda['t_next_crossing'][i] += dda['t_delta'][i]
                        
            results[src_idx, dir_idx] = I_nu
            
    return results
```

**Edge Cases and Pitfalls:**
*   **Scattering:** RAYTHEIA neglects diffuse radiation (scattering), which is a valid approximation for many PDR calculations but may alter molecular abundances and line emission if scattering is significant [S1, unofficial].
*   **Resolution:** The algorithm demonstrates accuracy and convergence even at low angular resolutions, but higher HEALPix levels ($\ell$) increase $N_{rays}$ quadratically ($4^\ell$), impacting performance [S1, unofficial].
*   **Dual-Grid Consistency:** The native simulation mesh and AMR contribution grid must be consistent, requiring interpolation or data transfer between the two grids during ray-walking [S1, unofficial].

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
