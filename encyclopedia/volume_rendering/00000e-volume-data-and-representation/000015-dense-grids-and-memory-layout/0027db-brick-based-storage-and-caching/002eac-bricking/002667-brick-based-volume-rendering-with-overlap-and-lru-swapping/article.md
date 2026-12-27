# Brick-based Volume Rendering with Overlap and LRU Swapping

Also called: Object Space Partitioning with Uniform Texture Bricks, Texture Bricking, Uniform texture bricks

## Overview
Brick-based volume rendering with overlap and LRU swapping manages volumetric data larger than GPU memory by dividing the volume into smaller 3D texture bricks, rendering them individually, and composing the final image [S1, unofficial][S2]. It solves the problem of limited texture memory and bus bandwidth bottlenecks inherent in traditional bricking, where large bricks are loaded sequentially per frame [S1, unofficial]. Unlike traditional bricking which loads maximal bricks and transfers the entire volume over the bus every frame, this method uses considerably smaller bricks to exploit void detection and LRU swapping, ensuring that void bricks swapped out are never reloaded, thereby alleviating bus traffic [S1, unofficial]. It sets itself apart from siblings by explicitly combining small brick sizes for void culling with hardware-accelerated LRU texture swapping and boundary voxel duplication for interpolation continuity [S1, unofficial][S2].

## How it works
**Inputs:**
- Volumetric dataset [G].
- Transfer function for classification [G].
- Camera parameters defining the view volume [G].
- Brick dimensions $b \times b \times b$ (cubic bricks assumed for formula derivation) [S1, unofficial].
- Overlap size $n$ in voxels [S1, unofficial].

**Outputs:**
- Final composited image [S2].

**Data Structures:**
- **Main Memory:** Stores the full volumetric dataset and metadata for each brick (e.g., void status, quality records) [S1, unofficial][S3, unofficial].
- **Texture Memory:** Stores resident 3D textures representing bricks, bounded by GPU hardware limits [S1, unofficial].
- **Brick Metadata:** Tracks residency status and void classification for each brick [S1, unofficial].
- Exact layouts and bit packing are not given in the sources.

**Steps:**
1. **Brick Partitioning:** Split the volume data into uniform texture bricks [S2]. If the volume dimensions do not divide evenly into brick dimensions, add an additional layer of partially empty bricks in each direction or use smaller rest-bricks [S1, unofficial]. Replicate boundary voxels into adjacent bricks to achieve continuous tri-linear interpolation [S2]. Specifically, duplicate a plane of voxels at each brick boundary [S1, unofficial][S2].
2. **Void Detection:** Apply the transfer function to each brick [G]. Identify bricks that are completely void (transparent) [S1, unofficial]. Void bricks do not need to be drawn [S1, unofficial].
3. **Texture Loading and LRU Swapping:** Load bricks into video memory as 3D textures [S1, unofficial]. Graphics cards often require 3D texture sizes to be a power of 2 in every direction, so non-power-of-2 dimensions must be handled via padding or rest-bricks [S1, unofficial]. When the amount of data in the textures exceeds available texture memory, swap textures between main memory and texture memory using a Least Recently Used (LRU) policy [S1, unofficial]. If a requested brick is not resident in texture memory, load it from main memory, replacing a resident texture [S1, unofficial]. Choose brick sizes considerably smaller than the maximum possible size to increase the probability that a brick is completely void [S1, unofficial]. Once a void brick is swapped out of texture memory, it is never reloaded, alleviating the bus bottleneck [S1, unofficial].
4. **Rendering:** Process each brick like a separate volume following the basic raycasting concept [S2]. Draw the front faces of the proxy geometry of each brick in depth-sorted order [S2]. For each sample point, obtain color and opacity values from classification and accumulate with front-to-back blending [S2]. Clamp outbound rays to ensure correct transitions between bricks and avoid artifacts like holes in isosurfaces at boundaries [S2].
5. **Compositing:** Compute the final image by alpha blending the resulting fragments from all bricks [S2].

**Formulas:**
- **Memory Overhead:** For bricks of size $b \times b \times b$ voxels and an overlap of $n$ voxels, the memory overhead percentage is approximately:
  $$ \text{Overhead} \approx \frac{3 \cdot n}{b} \cdot 100\% $$
  This assumes cubic bricks and overlap in all three dimensions [S1, unofficial].

**Parameters:**
- **Brick Size ($b$):** Should be considerably smaller than the maximum possible size to maximize void detection [S1, unofficial]. Optimal size depends on available texture memory and cache characteristics [S1, unofficial].
- **Overlap ($n$):** 0 for nearest neighbor, 1 for trilinear, 2 for pre-integrated rendering or on-the-fly gradient calculation [S1, unofficial].

**Pitfalls:**
- **Power-of-2 Constraints:** Graphics cards often require 3D texture sizes to be a power of 2 in every direction, so non-power-of-2 dimensions must be handled via padding or rest-bricks [S1, unofficial].
- **Ray Clamping:** Incorrect ray termination at brick boundaries can cause significant artifacts like holes in isosurfaces if the last sampling points are not handled correctly [S2].

## Subtopics

### [Bricking with Boundary Voxel Duplication](4198-bricking-with-boundary-voxel-duplication.md)
Solves incorrect hardware texture interpolation at brick boundaries by duplicating a plane of voxels at each edge, ensuring texture units have sufficient data for consistent interpolation. Choose it when standard trilinear filtering produces black strips or visual artifacts at tile edges.

### [Level-wise Texture Merging](5274-level-wise-texture-merging.md)
Minimizes texture memory overhead in hierarchical rendering by merging adjacent bricks into larger texture maps in an octree-like hierarchy. Choose it over individual brick textures to reduce the number of distinct texture objects at coarse levels of detail.

### [Wang Cubes for Volume Rendering](6980-wang-cubes-for-volume-rendering.md)
Uses non-periodic 3D tiling of pre-synthesized cubes to represent high-resolution data within limited texture memory. Choose it when arbitrary-sized textures must be composed quickly with significantly less memory than full-resolution partitions.

### [Virtual Texture Management with Bricking](12603-virtual-texture-management-with-bricking.md)
Automates padding of non-power-of-two dimensions and virtualization of oversized textures without manual brick creation logic. Choose it when transparent loading, sorting, and swapping of oversized textures is required to prevent memory overflow and fragmentation.

### View-dependent brick upload
Optimizes texture transfer by copying only the bricks required by the current view, rather than transferring whole slices or the entire volume [S3, unofficial]. The unit of texture copy is a brick (e.g., 64 × 64 × 64 voxels), allowing the render to copy only the bricks that the view needs, avoiding copying whole slices for oblique views [S3, unofficial]. The render copies only the out-of-date bricks that its view crosses: MPR views copy bricks crossed by the plane or slab; 3D views copy bricks in the view volume [S3, unofficial]. The copy respects the limit for each render (rendering.reducedTextureFill) and copies bricks nearest to the centre of the view first [S3, unofficial]. Since `texSubImage3D` takes an offset and a size on each axis, a brick copy needs no new GL feature [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Rendering time scales with the number of non-void bricks and the cost of raycasting per brick [G]. LRU swapping introduces overhead when bricks are evicted and reloaded, but void culling reduces the number of bricks processed [S1, unofficial].
- **Memory Complexity:** Texture memory usage is bounded by the GPU's capacity, storing only a subset of bricks [S1, unofficial]. Main memory stores the full volume. Overhead is introduced by boundary voxel duplication, approximately $(3 \cdot n / b) \cdot 100\%$ [S1, unofficial].
- **Measured Performance:** Using smaller bricks reduces bus traffic compared to traditional bricking because void bricks are swapped out and never reloaded [S1, unofficial]. However, smaller bricks increase overhead due to overlap needed for interpolation [S1, unofficial].
- **Scaling:** Scales to volumes larger than GPU memory [S1, unofficial][S2].
- **Strengths:** Handles very large volumes; reduces bus bandwidth usage via void culling and LRU swapping; improves data locality on the GPU [S1, unofficial].
- **Limitations:** Requires careful tuning of brick size and overlap; boundary artifacts if not handled correctly; power-of-2 constraints may waste memory [S1, unofficial][S2].
- **When to use:** When volume size exceeds GPU texture memory and bus bandwidth is a bottleneck [S1, unofficial].
- **When not to use:** When the volume fits comfortably in memory and void culling is ineffective, or when strict real-time performance is critical and LRU swap overhead is unacceptable [G].

## Background
The concept of subdividing volume data into smaller blocks for distributed processing and empty-space-skipping is widely used in cluster-based volume rendering [S2]. The specific approach of using uniform texture bricks with LRU swapping and overlap for interpolation was detailed by Danny Ruijters in "Optimizing GPU Volume Rendering" [S1, unofficial]. This method addresses the limitations of traditional bricking, which loads large bricks sequentially and transfers the entire volume over the bus per frame [S1, unofficial].

## Sources
[S1] PDF Optimizing GPU Volume Rendering - Danny Ruijters, https://dannyruijters.nl/docs/OptimizingGPUVolumeRendering_final.pdf, fetched 2026-10-26 (unofficial)
[S2] Optimized volume raycasting for graphics-hardware-based cluster systems, https://doi.org/10.2312/EGPGV/EGPGV06/059-066, fetched 2026-10-27
[S3] Volume textures: brick copies in the render, a recorded update copy, paced renders, and a preload that states its loader, https://github.com/cornerstonejs/cornerstone3D/issues/2966, fetched 2026-10-27 (unofficial)
