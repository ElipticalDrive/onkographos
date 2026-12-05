# Majorant Supergrid Traversal

Also called: Majorant Supergrid for Medium Traversal, Supergrid DDA

## Overview
Majorant Supergrid Traversal is a medium traversal technique that uses a supergrid to allow empty and thin regions to be crossed in far fewer null collisions than paying for the densest voxel in the volume [S1, unofficial]. It builds on [Ray-grid traversal](17-ray-grid-traversal.md) by replacing a single global majorant extinction bound with a spatially varying one on a coarse grid, reducing the overhead of null-collision sampling in heterogeneous media [S1, unofficial]. Unlike [Woodcock Tracking with Macrocell Majorant](986-woodcock-tracking-with-macrocell-majorant.md), which may use fixed macrocells, this method uses a downsampled supergrid with a configurable resolution factor to bound local extinction [S1, unofficial].

## How it works
The method combines a Digital Differential Analyzer (DDA) traversal with a null-collision sampling loop, fused into a single iteration when a supergrid is active [S1, unofficial]. It requires a majorant extinction field defined on a supergrid, which is a downsampled version of the high-resolution medium grid [S1, unofficial].

**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$, direction $\mathbf{d}$, high-resolution extinction/scattering data, supergrid resolution factor $R$, majorant safety factor $M$ [S1, unofficial].
- Output: Sequence of interaction points or null collisions along the ray [G].

**Data Structures:**
- **Supergrid:** A 3D grid with dimensions $N_x/R \times N_y/R \times N_z/R$ (assuming uniform downsampling) [G]. Each cell stores the maximum extinction coefficient $\sigma_t$ found in the corresponding region of the high-res grid [S1, unofficial].
- **Majorant:** The value used for sampling is $\sigma_{t,\text{local}} = \sigma_{t,\text{supergrid}} \times M$ [S1, unofficial].

**Parameters:**
- `majorant_resolution_factor` ($R$): Controls supergrid resolution. Default value is 8 [S1, unofficial].
- `majorant_factor` ($M$): Safety factor for the majorant. Default value is 1.2 [S1, unofficial].

**Algorithm Steps:**
1. **Initialize Supergrid:** For each cell in the supergrid, compute $\sigma_{t,\text{supergrid}}[i,j,k] = \max_{\text{voxels in cell}} (\sigma_t(\mathbf{x}))$ [S1, unofficial]. If the medium is homogeneous, this step is skipped or rejected [S1, unofficial].
2. **Ray Initialization:** Compute initial voxel indices and boundary distances using standard DDA logic [G].
3. **Fused Loop:** Iterate while the ray is within bounds:
    a. Determine the current supergrid cell containing the ray's current position [G].
    b. Retrieve the local majorant $\sigma_{t,\text{local}} = \sigma_{t,\text{supergrid}}[\text{cell}] \times M$ [S1, unofficial].
    c. Sample a null collision distance $t_{\text{null}}$ from an exponential distribution with rate $\sigma_{t,\text{local}}$: $t_{\text{null}} = -\ln(u) / \sigma_{t,\text{local}}$, where $u \in (0,1)$ is a uniform random number [G].
    d. Compare $t_{\text{null}}$ with the distance to the next DDA boundary $t_{\text{cell\_exit}}$ [G].
    e. If $t_{\text{null}} < t_{\text{cell\_exit}} - t_{\text{entry}}$: advance the ray by $t_{\text{null}}$, sample a real interaction with probability $\sigma_s(\mathbf{x}) / \sigma_{t,\text{local}}$, record the event, and update $t_{\text{entry}}$ [G].
    f. If $t_{\text{null}} \ge t_{\text{cell\_exit}} - t_{\text{entry}}$: advance the ray to $t_{\text{cell\_exit}}$ using the DDA step, update the current supergrid cell, and repeat [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def majorant_supergrid_traversal(ray_origin, ray_direction, supergrid, majorant_factor, voxel_size, grid_bounds, resolution_factor):
    # Initialize DDA state
    current_voxel = [max(grid_bounds.min[i], min(grid_bounds.max[i], int(ray_origin[i] // voxel_size))) for i in range(3)]
    step = [1 if ray_direction[i] > 0 else (-1 if ray_direction[i] < 0 else 0) for i in range(3)]
    next_boundary = [(current_voxel[i] + step[i]) * voxel_size for i in range(3)]
    t_max = [(next_boundary[i] - ray_origin[i]) / ray_direction[i] if ray_direction[i] != 0 else float('inf') for i in range(3)]
    t_delta = [voxel_size / abs(ray_direction[i]) if ray_direction[i] != 0 else 0.0 for i in range(3)]
    t_entry = 0.0
    
    while grid_bounds.min[0] <= current_voxel[0] <= grid_bounds.max[0] and \
          grid_bounds.min[1] <= current_voxel[1] <= grid_bounds.max[1] and \
          grid_bounds.min[2] <= current_voxel[2] <= grid_bounds.max[2]:
        
        # Map voxel to supergrid cell
        sg_cell = tuple(v // resolution_factor for v in current_voxel)
        mu_local = supergrid.max_extinction[sg_cell] * majorant_factor
        
        min_idx = t_max.index(min(t_max))
        t_cell_exit = t_max[min_idx]
        
        # Sample null collision
        u = random.uniform(0.0, 1.0)
        t_null = -math.log(u) / mu_local
        
        if t_null < t_cell_exit - t_entry:
            # Null collision or interaction occurs within current DDA cell
            t_event_exit = t_entry + t_null
            yield current_voxel, t_entry, t_event_exit
            t_entry = t_event_exit
            # Re-evaluate supergrid cell if position changed significantly
            sg_cell = tuple(current_voxel[i] // resolution_factor for i in range(3))
            mu_local = supergrid.max_extinction[sg_cell] * majorant_factor
        else:
            # Advance to next DDA boundary
            yield current_voxel, t_entry, t_cell_exit
            current_voxel[min_idx] += step[min_idx]
            t_max[min_idx] += t_delta[min_idx]
            t_entry = t_cell_exit
            sg_cell = tuple(current_voxel[i] // resolution_factor for i in range(3))
            mu_local = supergrid.max_extinction[sg_cell] * majorant_factor
```

**Edge Cases:**
- **Homogeneous Medium:** The 'homogeneous' medium type explicitly rejects the supergrid parameter because it cannot honour the spatially varying majorant [S1, unofficial].
- **Zero Extinction:** Stability issues may arise if $\sigma_t$ approaches zero without proper handling of the $\sigma_s / \sigma_t$ ratio [S1, unofficial].

## Subtopics

### [Progressive Null-Tracking with Super-Voxel Grid](23124-progressive-null-tracking-with-super-voxel-grid.md)
A variant that progressively estimates and updates spatially varying bounding extinctions during rendering, making null-tracking resilient to non-bounding extinctions. It builds on [Majorant Supergrid Traversal](1967-majorant-supergrid-traversal.md) by allowing the bounding extinction to adapt to local density variations rather than relying on a single global worst-case bound. Unlike progressive photon mapping or many-light methods, which introduce bias in every iteration (e.g., from blurring or loss of short-range transport), this approach's individual passes become unbiased once a bounding extinction is reached.

## Operating characteristics
- **Performance:** Supergrid traversal is faster than the global majorant approach because it avoids paying `optixTrace` for every null collision, which `prbvolpath` does in its symbolic-loop iteration [S1, unofficial]. In measurements, rendering the same frame at 64 spp with no AD graph, `prbvolpath` took 104.5 s while the supergrid plugin took 72.1 s [S1, unofficial].
- **Memory:** The supergrid adds memory overhead proportional to the downsampled grid size. The archived branch notes that a slot per segment costs about 4.6 GB more than `prbvolpath` at a specific wavefront, while one slot per lane costs 32 MiB more [S1, unofficial].
- **Limitations:** Not applicable to homogeneous media [S1, unofficial]. Stability issues may arise if $\sigma_t$ approaches zero without proper handling of the $\sigma_s / \sigma_t$ ratio [S1, unofficial].

## Background
Implemented in Mitsuba 3 to optimize null-collision sampling in heterogeneous media by fusing the DDA traversal with the null-collision walk in C++ [S1, unofficial]. The integrators always query $\sigma_s$; what is differentiable depends on the parameterization, with the DRT implementation pairing albedo with $\sigma_t$ to decouple the two and keep optimization gradients stable [S1, unofficial].

## Sources
[S1] Sample matching for extinction gradients (review branch), https://github.com/AuroraRyan0301/mitsuba3/pull/1, fetched 2026-10-26 (unofficial)
