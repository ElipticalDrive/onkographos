# MeshIntegrator Integration

Also called: Mesh Voxelization via Truncated Distance Field, TSDF Voxelization

## Overview
MeshIntegrator Integration writes a triangle mesh's truncated signed distance field (TSDF) into a `VoxelBlockGrid`'s `tsdf` and `weight` attributes [S1, unofficial]. It solves the problem of efficiently rasterizing arbitrary triangle meshes into a volumetric representation suitable for surface reconstruction or neural rendering, by integrating geometric proximity information from multiple triangles into a sparse voxel structure [S1, unofficial]. It builds on the shared principles of [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh (vertices and indices) and a target `VoxelBlockGrid` structure [S1, unofficial].
*   **Output:** The `VoxelBlockGrid` is updated in-place. Every voxel in the mesh's truncation band is overwritten (not blended) [S1, unofficial]. Voxels outside the band retain their previous values unless the grid was cleared beforehand [S1, unofficial]. Blocks outside the band are untouched [S1, unofficial].

**Data Structures:**
*   **VoxelBlockGrid:** A sparse grid composed of blocks. Each block contains `tsdf` (signed distance) and `weight` attributes [S1, unofficial].
*   **Bin:** A temporary structure used during the dispatch phase to store pairs of (triangle index, candidate block index) [S1, unofficial].
*   **Parameters:**
    *   `trunc_dist`: The truncation radius. Voxels within this distance of a triangle are considered [S1, unofficial].
    *   `kMaxBinTriangles`: Maximum triangles one block's bin may hold. Value: $2^{16}$ (65536) [S1, unofficial].
    *   `kMaxVoxelsPerBlock`: Maximum voxels a block may hold. Value: $2^{12}$ (4096) [S1, unofficial].
    *   `kMaxDispatchBinEntries`: Maximum bin entries one integrate dispatch measures. Value: $2^{20}$ (1048576) [S1, unofficial].

**Algorithm Steps:**
1.  **Precondition Check:** Ensure the grid is quiescent (no concurrent writes) because the binning kernel probes the hash table without a lock [S1, unofficial].
2.  **Binning (Count Pass):** Dispatch a kernel to count how many candidate blocks each triangle intersects with its truncation band [S1, unofficial].
3.  **Binning (Fill Pass):** Dispatch a kernel to fill the bins with (triangle, block) pairs based on the counts [S1, unofficial]. Each dispatch runs one work item per (triangle, candidate block) pair. A triangle is a candidate for a block if the block's spatial extent overlaps with the triangle's truncated distance field [S1, unofficial].
4.  **Sorting:** For each block, sort its bin entries by distance to the block center (nearest first) [S1, unofficial].
5.  **Integration Dispatch:** For each block:
    *   If the number of bin entries exceeds `kMaxDispatchBinEntries`, split the work into multiple submissions [S1, unofficial].
    *   If the number of triangles in the bin exceeds `kMaxBinTriangles`, refuse the measurement (pitfall) [S1, unofficial].
    *   Launch one workgroup per block. Each workgroup processes the voxels in its block [S1, unofficial].
6.  **Voxel Processing:** For each voxel in the block:
    *   Initialize `min_dist` to infinity and `best_triangle_idx` to -1 [S1, unofficial].
    *   Iterate through the sorted triangles in the bin [S1, unofficial].
    *   For each triangle, compute the signed distance $d$ from the voxel to the triangle [S1, unofficial].
    *   **Ruling Out:** A triangle is ruled out if its distance is strictly greater than the current `min_dist` OR strictly greater than `trunc_dist` [S1, unofficial]. Since the bin is sorted nearest-first, later triangles are also ruled out, so the loop breaks [S1, unofficial].
    *   **Update:** If $d < min\_dist$, update `min_dist = d` and `best_triangle_idx = triangle_idx` [S1, unofficial].
    *   **Tie-Breaking:** If distances are equal, use the triangle index as a tie-breaker (deterministic behavior) [S1, unofficial].
    *   **Clamping and Weighting:**
        *   If `min_dist` $\le$ `trunc_dist`:
            *   $tsdf = \text{clamp}(min\_dist, -trunc\_dist, +trunc\_dist)$ [S1, unofficial].
            *   $weight = 1$ [S1, unofficial].
        *   Else:
            *   $tsdf = 0$ [S1, unofficial].
            *   $weight = 0$ [S1, unofficial].
    *   Write `tsdf` and `weight` to the voxel [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mesh_integrator_integration(mesh, grid, trunc_dist):
    # 1. Precondition: Grid must be quiescent [S1, unofficial]
    
    # 2 & 3. Binning (Count Pass then Fill Pass):
    # Each dispatch runs one work item per (triangle, candidate block) pair.
    # A triangle is a candidate for a block if the block's spatial extent overlaps with the triangle's truncated distance field [S1, unofficial].
    bins = {}  # Maps block_id to list of (triangle_idx, distance_to_block_center)
    for tri in mesh.triangles:
        # Spatial query to find blocks overlapping the triangle's truncation band [Comment: sources do not specify]
        candidate_blocks = []  # Placeholder for spatial query
        for block_id in candidate_blocks:
            dist = distance_to_block_center(tri, block_id)
            bins.setdefault(block_id, []).append((tri.idx, dist))

    # 4. Sorting: Sort bins by distance to block center (nearest first) [S1, unofficial]
    for block_id in bins:
        bins[block_id].sort(key=lambda entry: entry[1])

    # 5. Integration Dispatch
    for block_id, bin_entries in bins.items():
        # Pitfall: Refuse if bin exceeds kMaxBinTriangles [S1, unofficial]
        if len(bin_entries) > 65536:
            raise ValueError(f"Bin {block_id} exceeds kMaxBinTriangles (65536)")

        # Split if entries exceed kMaxDispatchBinEntries [S1, unofficial]
        chunk_size = 1048576
        for i in range(0, len(bin_entries), chunk_size):
            chunk = bin_entries[i:i+chunk_size]
            process_block(block_id, chunk, grid, trunc_dist)

def process_block(block_id, bin_entries, grid, trunc_dist):
    voxels = grid.get_voxels(block_id)

    for voxel in voxels:
        min_dist = float('inf')
        best_triangle_idx = -1

        # Iterate through sorted triangles [S1, unofficial]
        for tri_idx, _ in bin_entries:
            d = triangle_point_distance(mesh.get_triangle(tri_idx), voxel.center)

            # Ruling Out: strictly farther than best so far OR trunc_dist [S1, unofficial]
            if d > min_dist or d > trunc_dist:
                break  # Later triangles are also ruled out due to sorting

            if d < min_dist:
                min_dist = d
                best_triangle_idx = tri_idx
            elif d == min_dist:
                # Tie-break by triangle index [S1, unofficial]
                if tri_idx < best_triangle_idx:
                    best_triangle_idx = tri_idx

        # Clamping and Weighting [S1, unofficial]
        if min_dist <= trunc_dist:
            clamped_dist = max(-trunc_dist, min(trunc_dist, min_dist))
            grid.set_tsdf(voxel, clamped_dist)
            grid.set_weight(voxel, 1.0)
        else:
            grid.set_tsdf(voxel, 0.0)
            grid.set_weight(voxel, 0.0)

def triangle_point_distance(tri, point):
    # Standard point-to-triangle distance [G]
    pass

def distance_to_block_center(tri, block_id):
    # Standard distance calculation [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Bin Overflow:** If a bin contains more than `kMaxBinTriangles` (65536) triangles, the integration is refused [S1, unofficial]. This occurs when the mesh is far finer than voxels [S1, unofficial]. Solution: Decimate the mesh toward voxel size before integration [S1, unofficial].
*   **Grid State:** The grid must be quiescent during the call [S1, unofficial]. Concurrent access to the hash table during binning causes race conditions [S1, unofficial].
*   **Overwriting:** Voxels in the truncation band are overwritten, not blended. To integrate a single mesh cleanly, the grid must be cleared first [S1, unofficial].
*   **Watertightness:** While MeshIntegrator itself does not require a watertight mesh, downstream applications (like marching cubes) may fail if the mesh has significant holes or internal structures, leading to SDFs without negative values [S3, unofficial].

## Subtopics

### [TSDF Fusion Mesh Extraction](6831-tsdf-fusion-mesh-extraction.md)
TSDF Fusion Mesh Extraction reconstructs a 3D triangle mesh by integrating multi-view depth and color observations into a Truncated Signed Distance Function (TSDF) volume and extracting the surface via marching cubes. It differs from direct neural rendering mesh extraction by relying on explicit geometric fusion of depth maps rather than differentiable surface optimization. It builds on [MeshIntegrator Integration](3630-meshintegrator-integration.md) by performing the final integration and mesh extraction steps.

### [TSDF Volume Integration](19074-tsdf-volume-integration.md)
TSDF Volume Integration builds on [MeshIntegrator Integration](3630-meshintegrator-integration.md) to write a triangle mesh's truncated distance field into a `VoxelBlockGrid`'s `tsdf` and `weight` attributes [G]. It accumulates truncated signed distance fields from multiple RGB-D views into a voxel grid to reconstruct a 3D surface. It differs from algebraic volume rendering methods by explicitly modeling surface proximity via a truncation function, and from pure mesh extraction techniques by operating in a volumetric space before surface reconstruction [G].

### TSDF Volume Representation
TSDF can be initialized from an axis-aligned bounding box (aabb) and volume dimensions (volume_dims) using the static method `from_aabb` [S2, unofficial]. The truncation distance is calculated as `voxel_size[0] * truncation_margin` [S2, unofficial]. The TSDF dataclass contains the following fields: `voxel_coords` (TensorType[3, "xdim", "ydim", "zdim"]), `values` (TensorType["xdim", "ydim", "zdim"]), `weights` (TensorType["xdim", "ydim", "zdim"]), `colors` (TensorType["xdim", "ydim", "zdim", 3]), `voxel_size` (TensorType[3]), `origin` (TensorType[3]), and `truncation_margin` (float, default 5.0) [S2, unofficial].

### Mesh Voxelization into SDFs
This variant computes the signed distance function (SDF) for a volume grid by determining the distance of each voxel (either its corner or center) to the nearest mesh face [S3, unofficial]. The sign is negative for interior voxels and positive for exterior voxels [S3, unofficial]. The mesh is scaled to lie in the range $[0, H] \times [0, W] \times [0, D]$ corresponding to the resolution $H \times D \times W$ [S3, unofficial]. For each voxel, the distance to the nearest mesh face is calculated using a triangle-point distance implementation [S3, unofficial]. A `--center` flag determines whether voxel centers or corners are used for SDF computation (default is corners) [S3, unofficial]. If the original mesh is not watertight, the SDF might not have negative values, causing marching cubes to fail with 'Surface level must be within volume data range.' [S3, unofficial]. Using voxel centers influences the marching cubes implementation; standard PyMCubes uses corners, so a fork with center support is required for center-based SDFs [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Scratch memory usage is approximately 16 bytes per grid block slot, plus the largest mesh's inputs and bins [S1, unofficial]. Counts, prefix sums, fill cursors, and occupied bins stay on the device [S1, unofficial]. Only validation totals and bounded dispatch ranges are read back [S1, unofficial].
*   **Performance:** Performance scales with the number of triangles and the density of the voxel grid [S1, unofficial]. Fine meshes relative to voxel size can cause bin overflow, requiring decimation [S1, unofficial].
*   **Limitations:** Requires a quiescent grid [S1, unofficial]. Bin size limits restrict mesh complexity relative to voxel resolution [S1, unofficial]. Overwriting behavior requires grid clearing for single-mesh integration [S1, unofficial].
*   **When Not to Use:** When the mesh is too fine for the voxel resolution (causing bin overflow) or when blending of multiple meshes is required without clearing the grid [S1, unofficial].

## Background
The method is implemented in the `volumetric_kit` library by Tao Jin [S1, unofficial]. The triangle-point distance implementation is based on work from christopherbatty/SDFGen [S3, unofficial], and the triangle-ray intersection implementation is by Tomas Akenine-Möller [S3, unofficial]. The approach is related to TSDF fusion techniques used in RGB-D reconstruction [S2, unofficial].

## Sources
[S1] taojin-6/volumetric_kit_grid, https://github.com/taojin-6/volumetric_kit_grid, fetched 2026-10-28 (unofficial)
[S2] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S3] mesh-voxelization/README.md at master, https://github.com/davidstutz/mesh-voxelization/blob/master/README.md, fetched 2026-10-26 (unofficial)
