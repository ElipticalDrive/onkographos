# Ray-grid traversal


## Overview
Ray-grid traversal determines the exact sequence of grid cells (voxels) intersected by a ray, enabling volume rendering and ray tracing to sample data only where the ray passes [S1, unofficial][S2, unofficial][S5][S7, unofficial]. It solves the inefficiency of fixed-step ray marching, which samples at arbitrary intervals and may miss thin structures or waste computation in empty space [S5][S7, unofficial]. Unlike fixed-step methods, it advances analytically from one cell boundary to the next, ensuring every intersected cell is visited in correct order [S5][S7, unofficial].

## Shared principles
All ray-grid traversal methods share the core mechanism of advancing analytically from one cell boundary to the next, avoiding fixed-distance sampling steps [S5][S7, unofficial]. The algorithm determines the next cell by comparing the distances to the upcoming boundaries on the x, y, and z axes, selecting the minimum distance to advance [G].

Let the ray be defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized or unnormalized) [G]. The grid is defined by cell boundaries. For a uniform grid with voxel size $v$ and dimensions $N_x, N_y, N_z$, the traversal calculates the distances to the next boundaries for each axis $i \in \{x, y, z\}$ [G]:

1. **Step Direction ($\text{step}_i$):** Determines the index increment direction [G].
$$
\text{step}_i = \begin{cases} 
+1 & \text{if } d_i > 0 \\
-1 & \text{if } d_i < 0 \\
0 & \text{if } d_i = 0 
\end{cases}
$$
If $d_i = 0$, the ray never crosses a boundary in that dimension, and the corresponding distance is treated as infinity [G].

2. **Time/Distance Delta ($\Delta t_i$):** The distance along the ray to traverse one voxel width [G].
$$
\Delta t_i = \frac{v}{|d_i|}
$$

3. **Time/Distance to Next Boundary ($t_{\max, i}$):** The distance from the ray origin to the first boundary crossed [G].
$$
t_{\max, i} = \frac{\text{boundary}_i - o_i}{d_i}
$$

The traversal loop proceeds by finding the minimum $t_{\max}$ among the axes, advancing the ray parameter $t$ by this amount, updating the current voxel index, and incrementing the corresponding $t_{\max}$ by $\Delta t_i$ [G].

For non-uniform grids, the grid is defined by arbitrary 1D edge arrays (walls) for each dimension [S1, unofficial]. The initial voxel index is found using `searchsortedlast` on the position relative to the walls, clamped to `[firstindex(walls), lastindex(walls) - 1]` [S1, unofficial]. The time to hit a wall in one dimension is $t = (wall\_pos - pos) / vel$ [S1, unofficial]. If $vel == 0$, the entry time is $-\infty$ and exit is $\infty$ if inside the interval, otherwise $\infty$ and $-\infty$ [S1, unofficial].

Floating-point precision errors at voxel boundaries can cause jitter or missed steps. To preserve exact ties, the reference implementation recomputes $t_{\max}$ from the new boundary coordinate rather than using incremental additions [S5]. The tie tolerance is $\varepsilon_{\mathrm{DDA}} = 64 \varepsilon_{\mathrm{machine}} \max(1\ \mathrm{cm}, L_{\mathrm{grid}})$, where $L_{\mathrm{grid}}$ is the largest grid extent [S5].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_grid_traversal(origin, direction, voxel_size, bounds_min, bounds_max, max_steps):
    step = []
    t_delta = []
    for d in direction:
        if d > 0:
            step.append(1)
            t_delta.append(voxel_size / d)
        elif d < 0:
            step.append(-1)
            t_delta.append(-voxel_size / d)
        else:
            step.append(0)
            t_delta.append(float('inf'))
            
    voxel = [int((origin[i] - bounds_min[i]) // voxel_size) for i in range(3)]
    
    t_max = []
    for i in range(3):
        if step[i] != 0:
            boundary = bounds_min[i] + (voxel[i] + step[i]) * voxel_size
            t_max.append((boundary - origin[i]) / direction[i])
        else:
            t_max.append(float('inf'))
            
    visited = []
    t_current = 0.0
    
    for _ in range(max_steps):
        if not all(bounds_min[i] <= origin[i] + t_current * direction[i] <= bounds_max[i] for i in range(3)):
            break
        visited.append(tuple(voxel))
        axis = t_max.index(min(t_max))
        t_current += t_max[axis]
        voxel[axis] += step[axis]
        t_max[axis] += t_delta[axis]
    return visited
```

## Subtopics

### [Woodcock Tracking with Macrocell Majorant](986-woodcock-tracking-with-macrocell-majorant.md)
A stochastic ray marching technique for volume rendering on unstructured tetrahedral meshes that utilizes a coarse mesh hierarchy to compute a tighter majorant extinction value. It sets itself apart by reducing null-collision rates in heterogeneous media. Choose it for unstructured tetrahedral volumes with varying extinction coefficients.

### [Majorant Supergrid Traversal](1967-majorant-supergrid-traversal.md)
A medium traversal technique that uses a supergrid to allow empty and thin regions to be crossed in fewer null collisions than paying for the densest voxel in the volume. It sets itself apart by fusing DDA traversal with null-collision sampling. Choose it for dense media with large empty regions.

### [Hierarchical Grid Traversal](2560-hierarchical-grid-traversal.md)
Accelerates ray-grid traversal by stepping through a multi-resolution grid hierarchy (mipmap) rather than traversing every fine-grained voxel. It sets itself apart by skipping empty regions at coarse levels. Choose it for sparse or large volumes.

### [Digital Differential Analyzer (DDA) Traversal](3061-digital-differential-analyzer-dda-traversal.md)
A grid traversal algorithm used in volume rendering and ray tracing to efficiently determine the sequence of voxels or grid cells intersected by a ray. It sets itself apart by using incremental arithmetic to step through adjacent cells, often eliminating branching for GPU optimization. Choose it for uniform grids requiring precise cell enumeration.

### [Z-order curve traversal with run-length encoding](3408-z-order-curve-traversal-with-run-length-encoding.md)
Traverses a uniform voxel grid in Z-order (Morton) sequence while compressing contiguous runs of identical voxel values into run-length encoded records, thereby skipping redundant sampling steps. It sets itself apart by exploiting spatial locality and data redundancy. Choose it for datasets with high spatial coherence.

### [Octree and Tree Traversal](4134-octree-and-tree-traversal.md)
Accelerates volume rendering by recursively partitioning 3D space into axis-aligned sub-volumes (octants), allowing algorithms to skip empty regions and adapt resolution to data density[G]. It sets itself apart by providing adaptive resolution. Choose it for highly sparse or variable-resolution data.

### [Ray Template Traversal](7802-ray-template-traversal.md)
An acceleration technique for image-order volume rendering that exploits inter-ray coherency in parallel (orthographic) projections by precomputing a single discretized ray path as a "template". It sets itself apart by reusing traversal state across rays. Choose it for orthographic or highly coherent camera views.

### [Ray Traversal Algorithms](7918-ray-traversal-algorithms.md)
Determines the sequence of grid cells or hierarchical nodes intersected by a ray, enabling efficient volume rendering by skipping empty space and avoiding fixed-distance sampling steps. It sets itself apart by providing the foundational geometric logic for acceleration. Choose it as a baseline for custom traversal implementations.

### [Data Structures and Utilities](8868-data-structures-and-utilities.md)

### [Grid Sphere Traversal](9649-grid-sphere-traversal.md)
A ray-grid traversal method that performs sphere tracing through a dense grid of Signed Distance Function (SDF) values. It sets itself apart by using distance bounds to skip empty space. Choose it for SDF-based rendering.

### [Uniform Grid Traversal](9652-uniform-grid-traversal.md)
A ray-grid traversal method that accelerates volume rendering and ray tracing by partitioning the scene into a regular, axis-aligned lattice of voxels. It sets itself apart by simplicity and direct memory access patterns. Choose it for dense, uniform datasets.

### [Nishita et al. Ray Casting Method](12163-nishita-et-al-ray-casting-method.md)
A ray casting technique for rendering participating media that integrates radiance only over segments of a ray that are illuminated by light sources, utilizing precomputed shadow and illumination volumes. It sets itself apart by avoiding integration in shadowed regions. Choose it for participating media with complex lighting.

### [Cell integration rendering](12366-cell-integration-rendering.md)
A volume visualization technique that renders data by integrating optical properties over each individual cell and then processing every pixel covered by the cell's projection onto the viewing plane. It sets itself apart by cell-centric projection rather than ray-centric sampling. Choose it for cell-based visualization.

### [TomoSphero Raytracer](12646-tomosphero-raytracer.md)
A differentiable raytracer designed for tomographic reconstruction on spherical grids, specifically targeting planetary and solar atmospheric modeling where spherical symmetry is prevalent. It sets itself apart by handling spherical symmetry and non-Cartesian coordinates. Choose it for spherical domain reconstruction.

### [Rendering Strategy and Optimization](16219-rendering-strategy-and-optimization.md)
Encompasses techniques to accelerate ray-grid traversal execution and determine optimal rendering parameters, balancing visual fidelity with computational efficiency [G]. It sets itself apart by optimizing cost models and grid resolution. Choose it when balancing fidelity and performance.

### [2D Projective Grid Traversal](17164-2d-projective-grid-traversal.md)
A raycasting optimization for depth meshes that replaces brute-force triangle intersection checks with a traversal of a 2D projective grid. It sets itself apart by exploiting perspective unprojection rays. Choose it for depth mesh rendering.

### [Fast Voxel Traversal 2D](17253-fast-voxel-traversal-2d.md)
An algorithm to traverse all 2D grid cells (voxels) that a line segment passes through, used for ray tracing acceleration and line-voxel intersection. It sets itself apart from Bresenham's line algorithm by producing exact geometric coverage. Choose it for 2D ray tracing acceleration.

### [Z-order Ray Generation](18624-z-order-ray-generation.md)
A hardware-oriented method that generates pixel coordinates and ray directions by traversing the image plane along a Z-order (Morton) curve rather than in row-major order. It sets itself apart by clustering adjacent rays into Ray Packets to enhance spatial locality. Choose it for hardware-accelerated or packet-based rendering.

### [Voronoi Grid Ray Traversal](19678-voronoi-grid-ray-traversal.md)
A method for computing straight-line paths through an unstructured 3D Voronoi tessellation to determine radiation field properties in radiative transfer simulations. It sets itself apart by relying on topological neighbor lists rather than explicit vertex/edge geometry. Choose it for unstructured Voronoi domains.

### [kd-restart algorithm](20751-kd-restart-algorithm.md)
A stackless traversal method for kd-trees used in volume rendering and ray tracing. It sets itself apart by eliminating the need for an explicit stack, which is particularly beneficial for GPU implementations where stack space is limited. Choose it for memory-constrained GPU traversal.

### [Discrete Ray Casting](21834-discrete-ray-casting.md)
A direct volume rendering technique that traverses a discrete, voxelized representation of the ray rather than a continuous mathematical line. It sets itself apart by using integer arithmetic for ray state updates. Choose it for integer-only or highly optimized fixed-point implementations.

### [Block-based Ray Tracing with Shared Memory Reuse](22445-block-based-ray-tracing-with-shared-memory-reuse.md)
Accelerates volume rendering by grouping primary camera rays into fixed-size screen-space blocks and reusing traversal state from previously processed rays within the same block to reduce redundant memory accesses. It sets itself apart by leveraging shared memory for state reuse. Choose it for GPU implementations with high ray coherency.

## Background
Ray-grid traversal was introduced by J. Amanatides and A. Woo in 'A Fast Voxel Traversal Algorithm for Ray Tracing', published in Eurographics '87 [S2, unofficial]. It is widely used in ray tracing, collision detection, and isosurface rendering to efficiently visit cells crossed by a ray [S2, unofficial][S5][S7, unofficial]. The method is distinguished from fixed-step ray marching by its analytical advancement from one cell boundary to the next [G]. It solves the problem of inefficiently sampling dense or sparse data by skipping empty or uniform regions [S1, unofficial]. The algorithm is implemented in various forms, including uniform grid traversal, hierarchical grid traversal, and specialized variants for unstructured meshes [S1, S2, S3, unofficial][S5][S7, unofficial].

## Sources
[S1] jw3126/VoxelRayTracers.jl, https://github.com/jw3126/VoxelRayTracers.jl, fetched 2026-10-24 (unofficial)
[S2] francisengelmann/fast_voxel_traversal, https://github.com/francisengelmann/fast_voxel_traversal, fetched 2026-10-24 (unofficial)
[S3] Victorique-GOSICK/Voxel-3D-DDA, https://github.com/Victorique-GOSICK/Voxel-3D-DDA, fetched 2026-10-24 (unofficial)
[S4] Super Fast Ray Casting in Tiled Worlds using DDA, https://www.youtube.com/watch?v=NbSee-XM7WA, fetched 2026-10-25 (unofficial)
[S5] 2026_surface_mesh_tools/docs/collision_detection/04_ray_grid_traversal ..., https://github.com/canesesmarjf/2026_surface_mesh_tools/blob/main/docs/collision_detection/04_ray_grid_traversal.md, fetched 2026-10-25
[S6] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
[S7] cvcGL VolRenNode, CUDA raycast backend, and the volren_bunny demo, https://github.com/transfix/libcvc/pull/323, fetched 2026-10-25 (unofficial)
[S8] Почему Моя Функция Трассировки Лучей Через Воксели С Использованием Dda ..., https://otvet.mail.ru/question/240929436, fetched 2026-10-25 (unofficial)
[S9] Minecraft Voxel DDA Raycast - Shadertoy, https://www.shadertoy.com/view/WccyWl, fetched 2026-10-26 (unofficial)
[S10] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S11] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S12] Linirby/HelloVoxel, https://github.com/Linirby/HelloVoxel, fetched 2026-10-27 (unofficial)
[S13] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)
[S14] DTIC ADA202661: Volumetric Rendering Techniques for the Display of Three-Dimensional Aerodynamic Flow Field Data, https://archive.org/details/DTIC_ADA202661, fetched 2026-10-26 (unofficial)
[S15] Milestone 13: MagicaVoxel look (.vox, DDA voxel grid, sun/sky, bloom, style voxel), https://github.com/adriendjn/mypbr/pull/10, fetched 2026-10-25 (unofficial)
[S16] [PDF] Sparse Volume Rendering using Hardware Ray Tracing and Block ..., https://gpuopen.com/download/SA2021_BlockWalk.pdf, fetched 2026-10-26 (unofficial)
[S17] FastLED: fl/traverse_grid.h Source File, https://fastled.io/docs/d9/d42/traverse__grid_8h_source.html, fetched 2026-10-30 (unofficial)
[S18] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S19] Uniformly Sampled Polar and Cylindrical Grid Approach for 2D, 3D Image Reconstruction using Algebraic Algorithm, https://arxiv.org/abs/2208.12964v1, fetched 2026-10-27
[S20] TINY voxels NO TRIANGLES! | Voxel Game Devlog #1, https://www.youtube.com/watch?v=yK3VRA3EsuQ, fetched 2026-10-25 (unofficial)
[S21] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
