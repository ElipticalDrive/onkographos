# Acceleration Structures and Traversal


## Overview
Acceleration Structures and Traversal provides the geometric indexing and traversal logic required to efficiently locate volume data elements intersected by rays, enabling the empty-space skipping and early termination strategies defined in [Acceleration](18-acceleration.md) [G]. It sets itself apart from sibling methods like [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) or [Kernel Selection](1647-kernel-selection.md) by focusing on the spatial indexing mechanism itself—determining *which* data elements to query—rather than the sampling density or interpolation kernels used during evaluation [G].

## Shared principles
The core mechanism shared by all children is the determination of the sequence of data elements (voxels, cells, or bricks) intersected by a ray and the retrieval of values from those elements [G]. This involves:
1.  **Path Parameterization:** Representing the ray as $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ and computing intersection intervals $[t_{\text{entry}}, t_{\text{exit}}]$ with data boundaries [G].
2.  **Coordinate Mapping:** Transforming the continuous ray parameter $t$ into discrete data indices (e.g., voxel coordinates, cell IDs, or brick IDs) [G].
3.  **Data Retrieval:** Fetching the value at the mapped index from the appropriate memory structure (texture, buffer, or mesh) [G].

Mathematically, for a uniform grid, this is often a Digital Differential Analyzer (DDA) step [G]. For irregular grids, it involves explicit boundary intersection tests [G]. For hierarchical data, it involves Level of Detail (LoD) selection and cache residency checks [G].

## Subtopics

### [Acceleration Structure Rebuild](3266-acceleration-structure-rebuild.md)
Acceleration Structure Rebuild discards the previous frame's acceleration structure and constructs a new one from scratch every frame for animated scenes. It supports arbitrary, unrestricted animation types by avoiding the complexity and limitations of incremental or hierarchical update schemes. It differs from siblings like [Adaptive Multi-Step Empty Voxel Skipping](6289-adaptive-multi-step-empty-voxel-skipping.md) or [Temporal Coherence and Caching](6372-temporal-coherence-and-caching.md) by rejecting temporal reuse of the structure itself, relying instead on full reconstruction speed and parallel processing [G].

### [Efficient Space Skipping & Adaptive Sampling of Unstructured Volumes Using H.W. Accel. Ray Tracing](8217-efficient-space-skipping-adaptive-sampling-of-unstructured-v.md)
This method enables interactive direct volume rendering of large unstructured meshes by combining a coarse spatial acceleration structure with hardware-accelerated ray tracing. It solves the performance bottleneck of sampling unstructured data by performing **empty space skipping** (avoiding transparent elements and void regions) and **adaptive sampling** (adjusting step size based on local data variance). Unlike prior methods that rely on octrees, summed area tables, or frequent structure rebuilds on transfer function changes, this approach uses a KD-tree partitioned into convex, disjoint regions tessellated into a BVH, allowing efficient traversal via OptiX. It outperforms reference ray marchers by up to 7x on large datasets.

### [Traversal and Data Access](13739-traversal-and-data-access.md)
Traversal and Data Access determines the sequence of data elements (voxels, cells, or bricks) intersected by a ray and retrieves values from those elements [G]. This family solves the performance bottleneck of processing every data element along a ray regardless of transparency or redundancy [G]. It sets itself apart from siblings like [Acceleration Structure Rebuild](3266-acceleration-structure-rebuild.md) and [Empty Space Skipping via Acceleration Structures](17387-empty-space-skipping-via-acceleration-structures.md) by focusing on the specific mechanics of stepping through the volume data structure—whether via sweep planes, hierarchical skips, or coherence prediction—rather than structure management or empty-space culling [G].

### [LLO-based Ray-casting](16481-llo-based-ray-casting.md)
LLO-based ray-casting is a volume rendering technique that accelerates image-order rendering by utilizing a Linear Level Octree (LLO) spatial data structure to skip empty space and facilitate early ray termination. It differs from brute-force ray-casting by replacing uniform voxel traversal with hierarchical octree traversal, and from other acceleration structures by encoding the octree in a linear array to optimize memory access patterns.

### [Empty Space Skipping via Acceleration Structures](17387-empty-space-skipping-via-acceleration-structures.md)
Empty space skipping accelerates volume rendering by identifying and bypassing regions of the volume or ray path that do not contribute to the final image [G]. This family sets itself apart from its siblings by using discrete segment lists, screen-space occlusion maps, or geometric bounding volumes to skip empty space or occluded blocks [G].

### [K-D Tree-Guided Voxels](20333-k-d-tree-guided-voxels.md)
K-D Tree-Guided Voxels is a density-adaptive rendering method that constructs multi-scale voxels from a K-D tree built on 3D points, allowing the skipping of empty spaces and guiding sampling based on point density as an approximation of volume density. Unlike conventional NeRFs that require explicit empty-space skipping, K-D voxels naturally stick to object surfaces described by the point cloud, automatically focusing rendering on the shape. It sets itself apart from sibling acceleration methods by deriving voxel geometry directly from the spatial partitioning of points rather than a fixed grid or octree, ensuring that voxels in the same tree layer contain the same number of points and thus uniform density.

### Two-level Data Structures for Articulated Bodies
A structure for scenes with dynamic parts [S1, unofficial]. Uses a global grid/structure where articulated bodies (rigid parts) are inserted as elementary objects [S1, unofficial]. Each rigid part has its own local grid or data structure [S1, unofficial]. A technique for accelerating ray tracing in scenes with articulated bodies (rigid parts connected by joints) by separating static and dynamic components into different acceleration structures [S1, unofficial].
- Use a separate grid or data structure for each self-contained rigid part of the articulated body [S1, unofficial].
- Use a global grid to store the individual parts as elementary objects [S1, unofficial].
- When the figure moves, only update the global grid; the local structures for rigid parts do not need updating [S1, unofficial].

### Hash-based subvolume skipping
- Approximate the hash table for a subtile by taking the union of the hash tables at the 4 surrounding corners and send it to the corresponding SPE [S2].
- The SPE skips a sampling point if it belongs to an empty subvolume by checking the hash table [S2].
- Formula: $key = (ranX \cdot x + ranY \cdot y + ranZ \cdot z) \pmod{PR}$ [S2].
- Parameters: $PR$ is a prime number equal to the hash table size; $ranX, ranY, ranZ$ are random numbers strictly less than $PR$; $x, y, z$ are the smallest coordinates of the subvolume [S2].
- Pitfall: False positives are possible (an empty subvolume may be recognized as non-empty), but false negatives never occur [S2]. The false alarm rate can be significantly reduced by setting the hash table size large enough [S2].

## Background
Acceleration structures for volume rendering evolved from object-based ray tracing techniques [G]. Early work focused on uniform grids and octrees for sparse volumes [G]. Two-level structures for articulated bodies were introduced to handle dynamic scenes efficiently by isolating local rigid body transformations from global scene updates [S1, unofficial]. Hash-based skipping was applied to parallel processing elements to skip empty subvolumes during sampling [S2].

## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S2] Streaming Model Based Volume Ray Casting Implementation ..., http://users.umiacs.umd.edu/~josephj/Streaming-model-ray-casting.pdf, fetched 2026-10-29
