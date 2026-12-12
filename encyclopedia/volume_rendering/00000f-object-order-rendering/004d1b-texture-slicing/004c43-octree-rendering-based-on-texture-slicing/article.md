# Octree Rendering based on Texture-Slicing

Also called: GPU 3D Texture Mapping with LOD, Texture-Slicing Octree Rendering

## Overview
This method renders large-scale volumetric data by combining an octree data structure with GPU-based texture slicing [S1, unofficial]. It addresses the memory and performance constraints of large datasets by using levels of detail (LOD) and out-of-core texture management [S1, unofficial]. It differs from standard texture slicing by explicitly managing resolution adaptation and opacity correction to maintain visual consistency across different LOD levels [S1, unofficial].

## How it works
**Inputs:**
*   Volumetric data stored in an octree structure [S1, unofficial].
*   Camera parameters (view direction, focus point) [S1, unofficial][G].
*   User-defined LOD criteria [S1, unofficial].

**Outputs:**
*   Final composited image [S2].

**Data Structures:**
*   **Octree:** Hierarchical subdivision of the volume where nodes represent spatial regions [S1, unofficial].
*   **Texture Blocks:** Fixed-size chunks of voxel data (e.g., $64 \times 64 \times 64$) mapped to 3D textures [S2].
*   **Texture Clusters:** Groups of texture blocks (e.g., $2 \times 2$ blocks) managed together for caching [S2].
*   **Bounding Boxes:** Axis-aligned bounding boxes (AABBs) for object voxels within each texture block, used for clipping [S2].

**Steps:**
1.  **LOD Determination:** Compute the Level of Detail for each octree node based on a user-defined focus point [S1, unofficial]. The slice distance is adapted according to the desired LOD [S1, unofficial].
2.  **Cluster Ordering:** Determine the traverse order (ascending or descending) of texture clusters along each axis based on the view direction [S2].
3.  **Cluster Traversal:** Traverse texture clusters from back to front relative to the viewer [S2].
4.  **Cluster Culling:** If all blocks in a cluster are "white" (empty/transparent), skip the entire cluster [S2].
5.  **Cache Loading:** Load texture chunks not currently in the GPU texture cache into the cache [S2].
6.  **Block Traversal:** Within a non-skipped cluster, traverse texture blocks from back to front [S2].
7.  **Block Culling:** If a block is white, skip it [S2].
8.  **Polygon Generation:** For non-white blocks, generate a set of parallel slicing polygons [S2].
9.  **Clipping:** Clip the resampling polygons using the bounding box of the object voxels in the texture block [S2].
10. **Resampling:** Resample the texture block using the clipped polygons from back to front [S2].
11. **Compositing:** Compose all resampling slices from back to front to display the final image [S2].

**Parameters:**
*   **Texture Block Size:** Example size is $64 \times 64 \times 64$ [S2].
*   **Texture Cluster Size:** Example size is $2 \times 2$ blocks [S2].
*   **Focus Point:** User-defined point used to compute LOD [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Opacity Correction:** When adapting slice distance for LOD, opacity correction is required to maintain visual consistency [S1, unofficial].
*   **Interpolation:** Consistent interpolation between adjacent resolution levels must be ensured [S1, unofficial].
*   **Cache Misses:** Performance depends on efficient texture cache management; loading chunks not in cache incurs overhead [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for LOD and spacing calculation
BASE_DISTANCE = 1.0
BASE_SPACING = 1.0
texture_cache = {}

def render_octree_texture_slicing(volume_octree, camera, focus_point):
    # 1. Determine LOD for nodes based on focus point [S1, unofficial]
    lod_map = {}
    for node in volume_octree.nodes:
        dist = sqrt(sum((a - b) ** 2 for a, b in zip(node.center, focus_point)))
        lod_map[node.id] = max(1, int(dist / BASE_DISTANCE))

    # 2. Determine cluster traverse order based on view direction [S2]
    def sort_back_to_front(items, view_dir):
        return sorted(items, key=lambda x: sum(a * b for a, b in zip(x.center, view_dir)), reverse=True)

    cluster_order = sort_back_to_front(volume_octree.clusters, camera.direction)

    # 3. Traverse clusters back to front [S2]
    for cluster in cluster_order:
        # 4. Check if cluster is empty (all white blocks) [S2]
        if all(block.metadata.is_white for block in cluster.blocks):
            continue

        # 5. Load texture chunks into cache if not present [S2]
        for block in cluster.blocks:
            if block.id not in texture_cache:
                texture_cache[block.id] = block.data

        # 6. Traverse blocks in cluster back to front [S2]
        block_order = sort_back_to_front(cluster.blocks, camera.direction)

        for block in block_order:
            # 7. Skip white blocks [S2]
            if block.metadata.is_white:
                continue

            # 8. Generate parallel slicing polygons [S2]
            spacing = BASE_SPACING / (2 ** (lod_map[block.id] - 1))
            polygons = []
            for z in range(block.min_z, block.max_z, spacing):
                polygons.append(Plane(normal=(0, 0, 1), offset=z))

            # 9. Clip polygons using block's voxel bounding box [S2]
            clipped_polygons = [p for p in polygons if intersects_bbox(p, block.voxel_bounding_box)]

            # 10. Resample block using clipped polygons back to front [S2]
            slices = []
            for poly in clipped_polygons:
                samples = [sample_3d_texture(block.id, vertex) for vertex in poly.vertices]
                slices.append((poly, samples))

            # 11. Compose slices (handled by hardware blending) [S2]
            for poly, samples in slices:
                rasterize_and_blend(poly, samples)

# Standard math/graphics operations
def intersects_bbox(plane, bbox):
    return bbox.min.x <= plane.offset <= bbox.max.x

def sample_3d_texture(block_id, vertex):
    return texture_cache[block_id].sample(vertex)

def rasterize_and_blend(poly, samples):
    # Hardware compositing: C_dest = C_src * A_src + C_dest * (1 - A_src) [G]
    pass
```

## Subtopics

### Texture Block Merging
This variant optimizes rendering by grouping texture blocks into clusters and managing them as units [S2]. It determines the traverse order of clusters based on view direction, skips empty clusters, and loads texture chunks into cache only when needed [S2]. It clips resampling polygons using the bounding box of object voxels within each block to limit computation to relevant data [S2].

## Operating characteristics
*   **Time Complexity:** Depends on octree traversal and texture cache efficiency [S2]. Culling empty clusters and blocks reduces work [S2].
*   **Memory Complexity:** Bounded by texture cache size [S2].
*   **Performance:** Demonstrated on SGI Octane/MXI with R10000/195MHZ CPU, 128MB memory, and 4MB texture memory [S2]. Texture page size was $4k(32 \times 64 \times 2)$, cache size $128 \times 128 \times 64$, and block size $64 \times 64 \times 64$ [S2].
*   **Strengths:** Handles large datasets via LOD and out-of-core rendering; consistent interpolation across LOD levels [S1, unofficial].
*   **Limitations:** Requires careful opacity correction for LOD; performance sensitive to texture cache misses [S1, unofficial][S2].

## Background
Introduced by LaMar et al. in 1999, Weiler et al. in 2000, and Guthe et al. in 2002 [S1, unofficial]. It was developed to enable GPU-based large-scale scientific visualization by leveraging 3D texture mapping with arbitrary levels of detail [S1, unofficial].

## Sources
[S1] GPU-Based Large-Scale Scientific Visualization, https://johanna-b.github.io/LargeSciVis2018/slides/LargeScaleVisualization_Architectures.pdf, fetched 2026-10-29 (unofficial)
[S2] Efficiently Rendering Large Volume Data Using Texture ..., https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/FINAL.pdf, fetched 2026-10-27
