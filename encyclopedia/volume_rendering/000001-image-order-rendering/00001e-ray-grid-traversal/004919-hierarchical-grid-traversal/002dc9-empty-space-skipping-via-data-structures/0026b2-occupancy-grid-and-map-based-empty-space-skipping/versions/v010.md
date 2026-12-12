# Occupancy Grid and Map-Based Empty Space Skipping

## Overview
Occupancy Grid and Map-Based Empty Space Skipping accelerates volume rendering by maintaining a secondary, lower-resolution data structure that marks spatial regions as either "occupied" (containing visible geometry or density) or "empty" (transparent) [G]. During ray traversal, the algorithm queries this structure to skip large intervals of empty space, avoiding expensive density and color evaluations in regions that contribute nothing to the final image [G]. It differs from hierarchical structures like octrees by typically using a flat or sparse uniform grid, offering a trade-off between memory overhead and traversal simplicity, and from distance-based methods by relying on binary or categorical occupancy states rather than continuous distance values [G].

## Shared principles
The core mechanism shared by all methods in this family involves three stages: construction of a secondary acceleration structure, definition of activity, and ray-based skipping [G].
1.  **Acceleration Structure Construction:** A secondary data structure is built to represent the volume [G]. This is typically a 3D grid (uniform or sparse) with resolution $d_{\text{occ}} = d_{\text{vol}} / B$, where $B$ is the block size [G]. Each voxel in this grid corresponds to a block of $B \times B \times B$ voxels in the original volume [G].
2.  **Active Region Definition:** A block or region is defined as "active" if it contributes to the final image [G]. For scalar fields, a block is occupied if any voxel within it has non-zero alpha according to the transfer function [G]. For isosurface rendering, a block is occupied if the isosurface threshold lies between the min and max voxel values in the block [G]. In neural rendering, occupancy is often determined by density thresholds or SDF values [G].
3.  **Ray Query and Skip:** During rendering, the algorithm queries the acceleration structure to find the entry and exit points of active regions along a ray [G]. If a queried block is empty, the ray is advanced to the exit boundary of that block, skipping all intermediate samples [G].
4.  **Coordinate Mapping:** Efficient mapping between ray positions and grid indices is required, typically via integer division by block size: $u_{\text{occ}} = \lfloor u_{\text{vol}} / B \rfloor$ [G]. This maps world or texture coordinates to the occupancy grid indices [G].

## Subtopics

### [Distance Map Acceleration](972-distance-map-acceleration.md)
Distance Map Acceleration uses a precomputed Chebyshev distance map to skip multiple blocks with a single sample. It differs from standard occupancy grids by storing the distance to the nearest occupied block, allowing rays to leap over empty regions within and behind objects rather than stopping at block boundaries. It is fully GPU-accelerated and can resume traversal in empty space.

### [Two-stage Ray Marching with Empty-Space Skipping](2985-two-stage-ray-marching-with-empty-space-skipping.md)
This method splits ray traversal into two phases: Stage 1 performs cheap occupancy lookups to find the entry point into a volume, and Stage 2 performs expensive density sampling only after entry. It avoids evaluating complex density functions in empty space. Unlike hierarchical structures, it typically relies on a flat or sparse occupancy grid.

### [Hierarchical Sampling with Occupancy Grid](3035-hierarchical-sampling-with-occupancy-grid.md)
This method accelerates Neural Radiance Field (NeRF) training and inference by skipping empty space during coarse sampling and refining sample positions based on coarse weights. It distinguishes itself by explicitly combining an occupancy grid for spatial culling with a hierarchical sampling strategy that uses coarse-stage transmittance weights to guide fine-stage sample placement.

### [Empty Space Filtering (Training-Time Bounding Box)](6752-empty-space-filtering-training-time-bounding-box.md)
This is a training-time optimization that restricts computation to the scene's actual content by identifying a tight bounding box dynamically from learned alpha values. Unlike static acceleration structures, it derives its acceleration structure from the coarse model during initial training stages.

### [MERF Real-Time Rendering](10175-merf-real-time-rendering.md)
MERF uses a multi-resolution occupancy grid hierarchy for empty space skipping in WebGL. It differs from CUDA-based accelerators by prioritizing browser portability and memory efficiency, combining coarse-to-fine grid queries with deferred appearance sampling.

### [Ray Marching with Occupancy Grid (Instant-NGP style)](10222-ray-marching-with-occupancy-grid-instant-ngp-style.md)
This method maintains a binary occupancy grid that marks voxels as empty or non-empty, preventing ray sampling in empty spaces. It differs by periodically updating the occupancy grid based on Signed Distance Field (SDF) values using a specific logistic density distribution, rather than relying solely on static bounds.

### [VDBEstimator](14369-vdbestimator.md)
VDBEstimator uses a volumetric data base (VDB) grid, specifically the fVDB format, to perform spatial skipping of invisible space. It maintains a mutable grid and a buffer of float occupancy values to guide sampling, allowing rays to bypass inactive regions without evaluating the volume density function.

### [Multi-Scale Uniform Grid](22436-multi-scale-uniform-grid.md)
This structure uses two or more uniform grids at different scales to divide the scene into blocks and voxels, enabling fast real-time recalculation and empty space skipping. It sets itself apart by allowing efficient skipping of large empty distances without the pointer overhead of octrees.

### [Binary Occupancy Grid Pruning](22719-binary-occupancy-grid-pruning.md)
This method accelerates volume rendering by explicitly skipping free space, minimizing sample points for hash grid features and MLP evaluations. It combines a coarse binary occupancy grid with Cylinder Pruning and Joint History- and Grid-based Pruning to achieve high rendering speeds without model baking.

## Background
The concept of using secondary structures to accelerate ray traversal in volumetric data originated in the early days of volume rendering, where uniform grids were used to quickly identify empty regions [G]. The specific use of "occupancy grids" or "occupancy maps" became prominent in the context of GPU-based volume rendering and later in Neural Radiance Fields (NeRF) and Instant-NGP, where memory efficiency and fast traversal are critical [G]. The method is widely used in real-time rendering, medical visualization, and neural scene representations [G].

## Sources
