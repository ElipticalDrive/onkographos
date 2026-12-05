# Tile-Grouping Architecture
Also called: GS-TG
## Overview
Tile-Grouping Architecture (GS-TG) is a GPU-optimized rasterization strategy for 3D Gaussian Splatting that merges adjacent tiles into larger work units to reduce redundant sorting overhead and improve data reuse within streaming multiprocessors [S1, unofficial]. It distinguishes itself from standard tiled compositing by sharing the visibility sorting order across neighboring tiles while rasterizing each tile independently, thereby bypassing the need for per-tile CUDA radix sorts [S1, unofficial][S2, unofficial].
## How it works
### Inputs and outputs
- **Inputs**: A set of 3D Gaussian primitives, camera projection parameters, and a framebuffer partitioned into a grid of tiles [G].
- **Outputs**: A rasterized image containing the final blended color and depth for each pixel [G].

### Data structures
1. **Gaussian-Tile Association List**: Stores pairs of Gaussian and tile indices for primitives that overlap tile bounding boxes [G].
2. **Shared Sort Order**: A single depth-sorted list of Gaussians for a group of adjacent tiles, which is reused for all tiles within the group [S2, unofficial].
3. **Tile State**: Per-tile accumulators for color and depth, initialized to transparent or background values [G].

### Steps
1. **Tile Grouping**: Partition the framebuffer into groups of adjacent tiles to form larger work units [G].
2. **Association**: Identify which Gaussians overlap each tile in the group and populate the association list [G].
3. **Group Sorting**: Collect all Gaussians associated with any tile in the group and sort them by depth once, replacing the per-tile sort [S2, unofficial].
4. **Independent Rasterization**: Rasterize each tile in the group independently using the shared sorted order, leveraging hardware-accelerated depth testing to bypass the CUDA radix sort [S1, unofficial].
5. **Assembly**: Combine the independently rasterized tiles into the final framebuffer [G].

### Formulas
Not given in the sources.

### Parameters
- **Group Size**: Not given in the sources [G].
- **Sort Algorithm**: Hardware-accelerated depth test is used to bypass the CUDA radix sort [S1, unofficial].

### Edge cases and pitfalls
- **Precision**: Not given in the sources [G].
- **Boundary Conditions**: Not given in the sources [G].
- **Degenerate Input**: Not given in the sources [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tile_grouping_rasterize(gaussians, camera, tiles, group_size):
    # Step 1: Group tiles into contiguous blocks [G]
    tile_groups = [tiles[i:i + group_size] for i in range(0, len(tiles), group_size)]
    
    # Step 2: Associate Gaussians with tiles [G]
    tile_to_gaussians = {}
    for g in gaussians:
        for t in tiles:
            # Standard AABB-sphere intersection [G]
            if aabb_sphere_intersect(g.bounding_sphere, t.bounding_box):
                tile_to_gaussians.setdefault(t, []).append(g)
    
    # Step 3 & 4: Process each group
    for group in tile_groups:
        # Collect Gaussians for this group
        group_gaussians = []
        for t in group:
            if t in tile_to_gaussians:
                group_gaussians.extend(tile_to_gaussians[t])
        
        # Sort Gaussians by depth once for the entire group [S2, unofficial]
        sorted_gaussians = sorted(group_gaussians, key=lambda g: camera_depth(g, camera))
        
        # Rasterize each tile independently using the shared order [S1, unofficial]
        for tile in group:
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0
            for g in sorted_gaussians:
                # Standard screen-space overlap test [G]
                if gaussian_overlaps_tile(g, tile):
                    proj = project_gaussian(g, camera)
                    # Standard front-to-back alpha blending [G]
                    acc_color, acc_alpha = alpha_composite(acc_color, acc_alpha, proj)
            write_tile_results(tile, acc_color, acc_alpha)
    
    return framebuffer

def aabb_sphere_intersect(sphere, box):
    # Standard axis-aligned bounding box vs sphere intersection test [G]
    return True

def camera_depth(g, camera):
    # Distance from camera origin to Gaussian center along view direction [G]
    return 0.0

def gaussian_overlaps_tile(g, tile):
    # Check if Gaussian screen-space projection intersects tile bounds [G]
    return True

def project_gaussian(g, camera):
    # Project Gaussian to screen space coordinates and attributes [G]
    return {}

def alpha_composite(color, alpha, proj):
    # Standard front-to-back alpha blending [G]
    return color, alpha

def write_tile_results(tile, color, alpha):
    # Store tile color and depth into the global framebuffer [G]
    pass
```
## Subtopics

### [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md)
The parent method that divides the framebuffer into disjoint tiles for parallel processing. GS-TG builds on this by grouping tiles to share sorting work.

### [Tile-Based Alpha Compositing](1215-tile-based-alpha-compositing.md)
A sibling method that performs alpha compositing per tile. GS-TG differs by sharing the sort order across multiple tiles.

### [Dynamic Load Balancing via Tile Queue](1763-dynamic-load-balancing-via-tile-queue.md)
A sibling method that uses a queue to balance load. GS-TG uses static grouping, which may lead to load imbalance if tile complexity varies significantly.

### [Adaptive Tile Sizing](1805-adaptive-tile-sizing.md)
A sibling method that adjusts tile size based on scene complexity. GS-TG uses fixed-size groups, which may not adapt to varying Gaussian density.

### [Tile Boundary Computation Setup](2678-tile-boundary-computation-setup.md)
A sibling method that computes tile boundaries. GS-TG assumes pre-computed tile boundaries for grouping.

### [Parallel Image Assembly](3271-parallel-image-assembly.md)
A sibling method that assembles the final image from tiles. GS-TG includes this as the final step.

### [Multi-Threaded Tile-Based Rendering](3784-multi-threaded-tile-based-rendering.md)
A sibling method that uses multiple threads per tile. GS-TG uses multiple tiles per thread group.

### [Tile-Based Wave Synchronization](5069-tile-based-wave-synchronization.md)
A sibling method that synchronizes waves of tiles. GS-TG avoids synchronization by sharing sort order.

### [Parallel Binary-Swap Compositing](10844-parallel-binary-swap-compositing.md)
A sibling method that uses binary-swap for compositing. GS-TG uses standard alpha compositing with shared sorting.

## Operating characteristics
- **Time Complexity**: Sorting is performed once per tile group instead of per tile, reducing redundant sorting work [S1, unofficial][S2, unofficial].
- **Memory Complexity**: Requires storage for the shared sort order and tile accumulators [G].
- **Measured Performance**: Achieves significant speedup by reducing redundant sorting work [S1, unofficial][S2, unofficial].
- **Scaling**: Improves data reuse within GPU streaming multiprocessors [S1, unofficial].
- **Strengths**: Reduces sorting overhead, improves data reuse, and leverages hardware-accelerated depth testing to bypass the CUDA radix sort [S1, unofficial].
- **Limitations**: Not given in the sources [G].
- **When to use**: When sorting overhead is a bottleneck and tile complexity is relatively uniform [G].
- **When not to use**: When tile complexity varies significantly, leading to load imbalance [G].
- **Specific benchmarks**: Not given in the sources [G].

## Background
GS-TG was proposed in the context of 3D Gaussian Splatting rasterization to address the high cost of per-tile sorting on GPUs [S1, unofficial][S2, unofficial]. It is part of a broader trend of hardware-algorithm co-design for Gaussian rendering, alongside methods like GauRast, GSAcc, and GEMM-GS [S1, unofficial].
## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
