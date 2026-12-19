# Brick-based Volume Rendering with Overlap and LRU Swapping

Also called: Object Space Partitioning with Uniform Texture Bricks, Texture Bricking, Uniform texture bricks

## Overview
Brick-based volume rendering with overlap and LRU swapping manages volumetric data larger than GPU memory by dividing the volume into smaller 3D texture bricks, rendering them individually, and composing the final image [S1, unofficial][S2]. It solves the problem of limited texture memory and bus bandwidth bottlenecks inherent in traditional bricking, where large bricks are loaded sequentially per frame [S1, unofficial]. Unlike traditional bricking which loads maximal bricks and transfers the entire volume over the bus every frame, this method uses considerably smaller bricks to exploit void detection and LRU swapping, ensuring that void bricks swapped out are never reloaded, thereby alleviating bus traffic [S1, unofficial]. It sets itself apart from siblings by explicitly combining small brick sizes for void culling with hardware-accelerated LRU texture swapping and boundary voxel duplication for interpolation continuity [S1, unofficial][S2].

## How it works
**Inputs:**
- Volumetric dataset $V$ with dimensions $D_x \times D_y \times D_z$ [G].
- Transfer function $T$ for classification [G].
- Camera parameters (view volume) [G].
- Brick dimensions $b \times b \times b$ (cubic bricks assumed for formula derivation) [S1, unofficial].
- Overlap size $n$ in voxels [S1, unofficial].

**Outputs:**
- Final composited image [S2].

**Data Structures:**
- **Main Memory:** Stores the full volumetric dataset $V$ and metadata for each brick (e.g., void status, quality records) [S1, unofficial][S3, unofficial].
- **Texture Memory:** Stores resident 3D textures representing bricks. The capacity is limited by GPU hardware limits [S1, unofficial].
- **Brick Metadata:** For each brick, track if it is void (after applying transfer function) and its residency status in texture memory [S1, unofficial].
- Exact layouts and bit packing are not given in the sources.

**Steps:**
1. **Brick Partitioning:** Split the volume data $V$ into uniform texture bricks of size $b \times b \times b$ [S2]. If $D_x, D_y, D_z$ are not divisible by $b$, handle the remainder by adding an additional layer of partially empty bricks in each direction or using smaller rest-bricks [S1, unofficial]. To ensure continuous tri-linear interpolation across brick boundaries, replicate boundary voxels into adjacent bricks [S2]. Specifically, duplicate a plane of voxels at each brick boundary [S1, unofficial][S2].
2. **Void Detection:** Apply the transfer function $T$ to each brick [G]. Identify bricks that are completely void (transparent) [S1, unofficial]. Void bricks do not need to be drawn [S1, unofficial].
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
- **Power-of-2 Constraints:** Many graphics cards require 3D texture sizes to be powers of 2. Failure to pad or use rest-bricks will cause errors [S1, unofficial].
- **Ray Clamping:** Incorrect ray termination at brick boundaries can cause significant artifacts like holes in isosurfaces if the last sampling points are not handled correctly [S2].

## Subtopics

### [Bricking with Boundary Voxel Duplication](4198-bricking-with-boundary-voxel-duplication.md)
Bricking with Boundary Voxel Duplication solves artifacts caused by hardware texture interpolation at the boundaries of subdivided volume bricks. When a volume is split into independent 3D texture tiles, standard trilinear filtering fails to access neighboring voxels across tile edges, resulting in incorrect sample values. This method duplicates a plane of voxels at each brick boundary to ensure that texture units have sufficient data for consistent interpolation.

### [Level-wise Texture Merging](5274-level-wise-texture-merging.md)
Level-wise texture merging minimizes texture memory overhead in hierarchical volume rendering by merging the texture data of adjacent bricks into single, larger texture maps. It creates an octree-like hierarchy where the number of bricks sharing a single texture map is multiplied by a factor of 8 on each consecutive level. This method reduces the number of distinct texture objects required for coarse levels of detail compared to assigning individual textures to every brick.

### [Wang Cubes for Volume Rendering](6980-wang-cubes-for-volume-rendering.md)
Wang Cubes is a texture synthesis and memory optimization technique that uses non-periodic 3D tiling to represent high-resolution volume data and segmentation masks within a limited texture memory footprint. It solves the problem of excessive memory requirements for large volumetric datasets by replacing full-resolution 3D textures with a small set of pre-synthesized Wang Cubes (cubes with colored faces) that are tiled together to form a seamless, non-repeating appearance. Unlike standard bricking which simply partitions data, Wang Cubes synthesize new texture detail from a sample volume, allowing arbitrary-sized textures to be composed quickly while using significantly less memory.

### [Virtual Texture Management with Bricking](12603-virtual-texture-management-with-bricking.md)
Virtual Texture Management with Bricking is a technique for handling volumetric textures that exceed available GPU texture memory by virtually partitioning them into smaller 3D bricks. It solves the problem of memory overflow and fragmentation by managing the loading, sorting, and swapping of these bricks transparently to the application. It sets itself apart from its siblings by automating the padding of non-power-of-two dimensions and the virtualization of oversized textures without requiring manual brick creation or management logic from the developer.

### View-dependent brick upload
View-dependent brick upload optimizes texture transfer by copying only the bricks required by the current view, rather than transferring whole slices or the entire volume [S3, unofficial]. The unit of texture copy is a brick (e.g., 64 × 64 × 64 voxels), allowing the render to copy only the bricks that the view needs, avoiding copying whole slices for oblique views [S3, unofficial]. The render copies only the out-of-date bricks that its view crosses: MPR views copy bricks crossed by the plane or slab; 3D views copy bricks in the view volume [S3, unofficial]. The copy respects the limit for each render (rendering.reducedTextureFill) and copies bricks nearest to the centre of the view first [S3, unofficial]. Since `texSubImage3D` takes an offset and a size on each axis, a brick copy needs no new GL feature [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Rendering time depends on the number of non-void bricks and the cost of raycasting per brick [G]. LRU swapping introduces overhead when bricks are evicted and reloaded, but void culling reduces the number of bricks processed [S1, unofficial].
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
