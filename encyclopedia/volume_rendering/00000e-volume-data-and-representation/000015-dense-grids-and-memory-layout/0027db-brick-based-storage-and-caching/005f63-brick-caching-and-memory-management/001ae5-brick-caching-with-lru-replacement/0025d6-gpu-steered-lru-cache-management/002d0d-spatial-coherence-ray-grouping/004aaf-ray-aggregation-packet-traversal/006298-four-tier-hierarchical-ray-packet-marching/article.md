# Four-Tier Hierarchical Ray Packet Marching

## Overview
Four-Tier Hierarchical Ray Packet Marching (HRM) is a spatial skipping technique that processes multiple rays simultaneously in Ray Packets (RPs) to increase parallelism over single-ray methods like HESS [S1]. It solves inefficient traversal in dense neural radiance fields by integrating an Axis-Aligned Bounding Box (AABB) module that uses a Gaussian filter to mitigate occupancy grid noise, thereby constraining bitmap checks to voxels within the AABB [S1]. This approach compresses traversal paths, yielding a 70.4% reduction in computational load during coarse traversal and a 26.0% reduction in Empty Volume Traversal (EMA) operations compared to standard row-order scanning [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of rays grouped into Ray Packets (RPs); an occupancy grid with associated feature vectors; a global RP buffer [S1].
*   **Output:** Pixel values and their coordinates for the reconstructed new-view image; transmittance values for each ray [S1].

**Data Structures:**
*   **Ray Packet (RP):** Contains a group of rays. Each RP is assigned a unique pointer serving as an address in the global RP buffer and an identifier [S1].
*   **Occupancy Grid:** A bitmap indicating voxel occupancy. Noise is mitigated via a Gaussian filter applied to this grid [S1].
*   **Coarse Voxel (CV):** The unit of spatial partitioning for the Tiny MLP Engine (TME). Each CV is assigned an independent fully connected network [S1].

**The Four Tiers:**
The HRM framework comprises four tiers: coarse, fine, leaf, and micro traversal [S1].

1.  **Coarse Traversal:** Uses the AABB module to constrain checks. The Gaussian-filtered occupancy grid is checked only for voxels within the AABB, significantly reducing the search space [S1].
2.  **Fine Traversal:** Handles the transition from coarse to finer resolution. A critical challenge here is ray divergence, where rays in the same RP propagate into distinct voxels (e.g., three rays enter voxel A while one enters voxel B) [S1].
3.  **Leaf Traversal:** Operates at the voxel level, processing samples within the active voxels identified by previous tiers [S1].
4.  **Micro Traversal:** The final stage operating at the sample level within the leaf voxels, feeding interpolated feature vectors into the Tiny MLP Engine (TME) [S1].

**Ray Divergence Handling (Lag-First Traversal):**
To mitigate throughput degradation caused by rays entering distinct voxels, HRM employs a lag-first traversal strategy [S1].
*   When divergence occurs (e.g., during fine traversal), the framework selectively advances rays that are within the same voxel [S1].
*   Rays propagating into distinct voxels are temporarily deferred [S1].
*   This active synchronization promotes convergence with leading rays, restoring ray-level parallelism and reducing redundant EMA operations [S1].

**Tiny MLP Engine (TME) and Rendering:**
*   Interpolated Feature Vectors (IFVs) are processed by the TME to compute sample color and density [S1].
*   The TME uses a spatial partitioning strategy similar to KiloNeRF, assigning each CV an independent fully connected network [S1].
*   The Volume Rendering Unit (VRU) integrates sample colors along the ray to compute pixel values and transmittance [S1].

**Termination Conditions:**
An RP is considered fully processed when either:
1.  The transmittance of all remaining samples drops below a predefined threshold [S1].
2.  All its rays exit the AABB [S1].

**Execution Flow Control:**
Two feedback signals regulate execution: `retire` and `reschedule` [S1]. The `retire` path is triggered upon RP termination (conditions 1 and 2 above) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hrm_march(ray_packets, occupancy_grid, aabb_min, aabb_max, threshold):
    # Preprocess occupancy grid with Gaussian filter to mitigate noise [S1]
    filtered_grid = apply_gaussian_filter(occupancy_grid)
    
    for rp in ray_packets:
        # Initialize ray states
        for ray in rp.rays:
            ray.t = 0.0
            ray.transmittance = 1.0
            ray.active = True
            
        while any(ray.active for ray in rp.rays):
            # 1. Coarse Traversal: Identify active voxels within AABB [S1]
            coarse_voxels = get_voxels_in_aabb(aabb_min, aabb_max, filtered_grid)
            
            # 2. Fine Traversal & Divergence Handling: Group rays by current voxel [S1]
            voxel_groups = {}
            for ray in rp.rays:
                if not ray.active:
                    continue
                voxel = get_voxel_at(ray.origin + ray.direction * ray.t)
                if voxel not in voxel_groups:
                    voxel_groups[voxel] = []
                voxel_groups[voxel].append(ray)
            
            # Advance rays in the same voxel, defer others (Lag-First) [S1]
            for voxel, group in voxel_groups.items():
                if voxel in coarse_voxels:
                    for ray in group:
                        ray.t += ray.step_size
                        ray.active = ray.t < aabb_max[0]
                # Rays in distinct voxels are deferred this step [S1]
            
            # 3. Leaf & Micro Traversal: Sample and evaluate [S1]
            for ray in rp.rays:
                if not ray.active:
                    continue
                sample_pos = ray.origin + ray.direction * ray.t
                cv = get_coarse_voxel(sample_pos)
                color, density = evaluate_tiny_mlp(cv, sample_pos)
                # VRU Integration [S1]
                alpha = 1.0 - exp(-density * ray.step_size)
                ray.transmittance *= (1.0 - alpha)
                ray.color += color * alpha * ray.transmittance
                ray.t += ray.step_size
                ray.active = ray.t < aabb_max[0]
            
            # 4. Termination Check [S1]
            if all(ray.transmittance < threshold for ray in rp.rays) or all(not ray.active for ray in rp.rays):
                break
                
        # Output pixels and coordinates [S1]
        output_pixels(rp)

# Standard helper operations [G]
def apply_gaussian_filter(grid):
    return [apply_1d_gaussian(row) for row in grid]

def get_voxels_in_aabb(min_pt, max_pt, grid):
    return [v for v in grid if min_pt[0] <= v.center[0] <= max_pt[0] and min_pt[1] <= v.center[1] <= max_pt[1]]

def get_voxel_at(point):
    return grid.get_voxel_containing(point)

def get_coarse_voxel(point):
    return coarse_grid.get_voxel_containing(point)

def evaluate_tiny_mlp(cv, point):
    return cv.network.forward(point)

def output_pixels(rp):
    for ray in rp.rays:
        render_target.write(ray.pixel_id, ray.color)
```

## Subtopics

### [Lag-First Traversal](18635-lag-first-traversal.md)
Lag-first traversal is a ray divergence handling technique used within Ray Packet (RP) marching to mitigate throughput degradation caused by rays entering distinct voxels. It selectively advances lagging rays within an RP to promote convergence with leading rays, thereby restoring ray-level parallelism and reducing redundant Empty Volume Traversal (EMA) operations. Unlike standard packet marching which may stall or process divergent rays inefficiently, this method actively synchronizes the group's spatial position.

### Tiny MLP Engine (TME) with Spatial Partitioning
An MLP engine that employs a spatial partitioning strategy similar to KiloNeRF, assigning each Coarse Voxel (CV) an independent fully connected network [S1]. Each Ray Packet (RP) is assigned a unique pointer serving as an address in the global RP buffer and an identifier. The number of RPs under processing is determined by the global RP buffer capacity. An RP is considered fully processed once the transmittance of all remaining samples drops below a predefined threshold or all its rays exit the AABB [S1].

## Operating characteristics
*   **Performance:** HRM achieves a 70.4% reduction in computational load during coarse traversal and a 26.0% reduction in EMA operations compared to row-order scanning [S1].
*   **Parallelism:** By operating on RPs, it increases parallelism compared to single-ray methods like HESS [S1].
*   **Limitations:** Requires managing a global RP buffer and handling complex divergence logic (Lag-First) which may add control overhead. The reliance on a Gaussian filter for occupancy grid noise mitigation adds preprocessing cost [S1].

## Background
HRM was proposed in the paper "An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies" [S1]. It addresses the limitations of single-ray traversal methods (like HESS) by leveraging ray packet processing and hierarchical traversal with spatial coherence [S1]. The method integrates concepts from KiloNeRF for spatial partitioning of MLPs [S1].

## Sources
[S1] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
