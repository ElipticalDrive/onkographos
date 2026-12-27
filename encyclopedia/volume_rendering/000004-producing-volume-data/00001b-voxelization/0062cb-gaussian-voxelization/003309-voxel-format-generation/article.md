# Voxel Format Generation

Also called: Gaussian Splat Collision Generation, Splat Transform Voxelizer, Splat-Transform Collision Pipeline, Splat-Transform Voxelization

## Overview
Voxel Format Generation converts a set of 3D Gaussian Splats into a sparse voxel octree (SVO) and an optional triangulated mesh to provide watertight collision geometry for scenes [S1, S2]. It solves the problem of creating navigable or collidable shells from neural radiance field data by rasterizing Gaussian density into a grid, sealing exterior voids, and carving interior walkable space [S1, S2]. It differs from [Point Cloud Voxelization](1000-point-cloud-voxelization.md) by specifically handling the opacity-weighted density of Gaussians and providing high-level semantic operations (filling, carving) tailored for agent navigation, and from [3DGS Voxelizer](12530-3dgs-voxelizer.md) by outputting a structured octree binary format rather than a dense or simple sparse grid [S1, S2].

## How it works
The method is implemented as a multi-stage pipeline, typically executed via the `splat-transform` tool [S1, S2]. It takes Gaussian Splat data (e.g., PLY format) and produces a sparse voxel octree stored in `.voxel.json` (metadata) and `.voxel.bin` (binary data), and optionally a `.collision.glb` mesh [S1, S2].

### Inputs and Outputs
*   **Input**: Gaussian Splat file (e.g., `.ply`), containing position, covariance (or scale/rotation), opacity, and spherical harmonic coefficients [S1].
*   **Output**:
    *   `.voxel.json`: Metadata describing the octree structure and bounds [S1, S2].
    *   `.voxel.bin`: Binary representation of the sparse voxel octree [S1, S2].
    *   `.collision.glb`: (Optional) Triangulated mesh derived from the voxel grid [S1, S2].

### Data Structures
The output is a Sparse Voxel Octree (SVO) [S2]. The specific binary layout is defined in the Voxel Format specification [S2]. The metadata file contains bounds and tree structure information [S1].

### Pipeline Steps
The pipeline consists of five sequential stages [S2]:

1.  **Filter-Cluster**: Isolates the central scene and discards stray floaters [S2].
2.  **Voxelize**: Converts the filtered splats into a sparse voxel grid [S2].
3.  **Fill**: Seals the voxel shell to create a watertight volume [S2].
4.  **Carve**: Hollows out the navigable space from the sealed volume [S2].
5.  **Collision Mesh**: (Optional) Generates a triangulated mesh from the carved voxels [S2].

#### Step 1: Filter-Cluster
This step removes disconnected geometry and stray splats far from the scene of interest [S2].
1.  GPU-voxelize the input splats at a coarse resolution defined by `res` [S2].
2.  Mark a voxel as solid if its accumulated opacity exceeds `op` [S2].
3.  Identify the connected component of solid voxels containing the `--seed-pos` [S2].
4.  Discard all splats that do not contribute to this connected component [S2].

**Parameters** (`--filter-cluster [res, op, min]`):
*   `res` (default 1.0): Voxel size in world units for the coarse clustering grid [S2].
*   `op` (default 0.999): Opacity threshold for a voxel to be considered solid [S2].
*   `min` (default 0.1): Minimum Gaussian contribution at a cluster voxel center required to keep a splat [S2].

#### Step 2: Voxelize
Converts the filtered splats into the primary sparse voxel grid [S2]. This is implicitly enabled when the output filename ends in `.voxel.json` [S2].
1.  For each voxel in the target grid (defined by `--voxel-size`):
2.  Accumulate the opacity contribution of all splats overlapping the voxel [S2].
3.  Mark the voxel as solid if the accumulated opacity exceeds `--voxel-opacity` [S2].

**Parameters**:
*   `--voxel-size` (default 0.05): Voxel edge length in world units [S2].
*   `--voxel-opacity` (default 0.1): Minimum splat opacity to mark a voxel solid [S2].

#### Step 3: Fill
Seals holes in the voxel shell to create a watertight volume for carving [S2]. Two mutually exclusive modes are available based on scene type [S2]:

**Mode A: `--voxel-external-fill` (Interior/Rooms)** [S2]
Used for enclosed spaces like rooms [S2].
1.  Dilate the solid voxel grid by `size` world units to bridge small holes in walls [S2].
2.  Perform a flood fill of empty space starting from the bounding box boundary [S2].
3.  Mark all voxels reachable from the outside as "exterior" [S2].
4.  Mark the exterior region as solid in the output, leaving the enclosed interior empty [S2].
5.  Sanity check: If `--seed-pos` is reachable from the outside, skip the fill and return the original grid [S2].

**Parameters**:
*   `--voxel-external-fill [size]` (default 1.6): Dilation distance in world units [S2].

**Mode B: `--voxel-floor-fill` (Exterior/Outdoor)** [S2]
Used for outdoor scenes, terrain, or objects on a ground plane [S2].
1.  For each XZ column in the bounding box:
2.  Walk upward from the bottom of the bounding box [S2].
3.  Mark all voxels below the first solid voxel as solid [S2].
4.  Restrict this patching to XZ columns that are surrounded by floor voxels within a distance of `2 * size` [S2].

**Parameters**:
*   `--voxel-floor-fill [size]` (default 1.6): Restriction radius for patching [S2].

#### Step 4: Carve
Hollows out the navigable space from the sealed volume using a capsule-shaped flood fill [S2].
1.  Initialize a queue with the voxel containing `--seed-pos` [S2].
2.  While the queue is not empty:
    a.  Pop a voxel.
    b.  If the voxel is not solid and the capsule defined by `h` and `r` fits at this position:
        i.  Mark the voxel as navigable (empty).
        ii. Add neighboring voxels to the queue.
3.  Mark all remaining empty voxels as solid (obstacles) [S2].

**Parameters** (`--voxel-carve [h, r]`):
*   `h` (default 1.6): Capsule height in world units (agent height). 0 disables carve [S2].
*   `r` (default 0.2): Capsule radius in world units (agent radius) [S2].

**Pitfalls**: If carve produces no output, the `--seed-pos` is likely inside solid geometry or the capsule is too large to fit at the seed position [S2].

#### Step 5: Collision Mesh
Generates a `.collision.glb` mesh from the final voxel grid [S2].

**Parameters** (`--collision-mesh [shape]`):
*   `shape` (default `smooth`):
    *   `smooth`: Uses marching cubes with lossless coplanar merge. Produces lower triangle count and natural contours [S1, S2].
    *   `faces`: Generates watertight axis-aligned voxel faces. Produces higher triangle count but exactly matches the voxel volume [S1, S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_format_generation(splats, seed_pos, config):
    # Step 1: Filter-Cluster
    coarse_size = config.filter_cluster.res
    coarse_grid = {}
    for splat in splats:
        for voxel_id in splat.overlapping_voxels(coarse_size):
            coarse_grid[voxel_id] = coarse_grid.get(voxel_id, 0.0) + splat.opacity_contribution(voxel_id)
    solid_coarse = {vid: True for vid, op in coarse_grid.items() if op > config.filter_cluster.op}
    seed_id = world_to_grid(seed_pos, coarse_size)
    connected = set()
    queue = [seed_id]
    while queue:
        vid = queue.pop(0)
        if vid in solid_coarse and vid not in connected:
            connected.add(vid)
            queue.extend(get_6_neighbors(vid))
    filtered_splats = [s for s in splats if any(v in connected for v in s.overlapping_voxels(coarse_size))]

    # Step 2: Voxelize
    voxel_size = config.voxel_size
    opacity_thresh = config.voxel_opacity
    sparse_grid = {}
    for splat in filtered_splats:
        for voxel_id in splat.overlapping_voxels(voxel_size):
            sparse_grid[voxel_id] = sparse_grid.get(voxel_id, 0.0) + splat.opacity_contribution(voxel_id)
    for vid in sparse_grid:
        sparse_grid[vid] = sparse_grid[vid] >= opacity_thresh

    # Step 3: Fill
    if config.fill_mode == "external":
        dilate_dist = config.voxel_external_fill.size
        dilated = dilate_voxels(sparse_grid, dilate_dist)
        bbox = get_bounding_box(dilated)
        exterior = flood_fill_from_boundary(dilated, bbox)
        for vid in exterior:
            dilated[vid] = True
        if world_to_grid(seed_pos, voxel_size) in exterior:
            return sparse_grid
        sparse_grid = dilated
    elif config.fill_mode == "floor":
        floor_dist = config.voxel_floor_fill.size
        bbox = get_bounding_box(sparse_grid)
        for x, z in get_xz_columns(bbox):
            if is_surrounded_by_floor(x, z, sparse_grid, floor_dist):
                for y in range(bbox.min_y, bbox.max_y):
                    vid = grid_key(x, y, z)
                    if sparse_grid.get(vid, False):
                        break
                    sparse_grid[vid] = True

    # Step 4: Carve
    if config.carve_enabled:
        h, r = config.voxel_carve.h, config.voxel_carve.r
        carve_q = [world_to_grid(seed_pos, voxel_size)]
        navigable = set()
        while carve_q:
            vid = carve_q.pop(0)
            if not sparse_grid.get(vid, False) and vid not in navigable:
                if capsule_fits(vid, voxel_size, h, r):
                    navigable.add(vid)
                    carve_q.extend(get_6_neighbors(vid))
        for vid in sparse_grid:
            if not sparse_grid[vid] and vid not in navigable:
                sparse_grid[vid] = True

    # Step 5: Collision Mesh
    if config.generate_mesh:
        if config.mesh_shape == "smooth":
            mesh = marching_cubes_with_coplanar_merge(sparse_grid, voxel_size)
        else:
            mesh = generate_voxel_faces(sparse_grid, voxel_size)
        export_mesh(mesh, "collision.glb")

    export_voxel_data(sparse_grid, voxel_size, "voxel.json", "voxel.bin")
    return sparse_grid
```

## Subtopics

### [Splat Transform CLI](6927-splat-transform-cli.md)
A command-line utility for converting between various Gaussian splat formats (PLY, SPLAT, KSPLAT, SOG, HTML) and generating voxel/collision data for downstream processing. It focuses on format translation and spatial data generation rather than in-memory scene rendering.

### [Gaussian Splat Voxelization for Collision](18794-gaussian-splat-voxelization-for-collision.md)
This method converts 3D Gaussian Splat data into a three-dimensional grid of occupied cells (voxels) to automatically generate a collision structure. It solves the problem of creating watertight collision shells for Gaussian splats, which lack explicit geometry, by allowing the Gaussian density data to build the shell automatically. It differs from manual mesh construction by automating the generation of a collision mesh (e.g., ~10,000 triangles for a 3-million-splat scene) from volumetric data.

### [Selected-splat Collision Mesh Generation](19397-selected-splat-collision-mesh-generation.md)
Selected-splat Collision Mesh Generation converts a user-selected subset of 3D Gaussian splats into a watertight collision mesh featuring perimeter walls and a ceiling, solving the problem of creating navigable or collidable geometry from sparse, non-manifold neural radiance field data. It differs from sibling methods by rasterizing only the selected splat centers into a sparse 3D grid to preserve floating blobs and overhangs, then explicitly constructing solid boundary walls and a unified ceiling over the horizontal footprint, rather than relying solely on implicit surface extraction.

### VDB Collision-Representation Generation
A tool to generate a VDB collision-representation of a complex environment (refinery) by using the VDB copy-stamping concept combined with camera frustum culling, avoiding the need to convert the whole city into one collision SDF [S3]. It uses the VDB copy-stamping concept [S3] and applies camera frustum culling to the stamping process [S3] to generate the VDB collision-representation of the refinery [S3].

## Operating characteristics
*   **Time Complexity**: Dominated by the GPU voxelization in Step 1 and Step 2, which is linear in the number of splats and voxels. The flood fill operations (Steps 3 and 4) are linear in the number of voxels in the bounding box [S2].
*   **Memory Complexity**: Proportional to the number of voxels in the sparse octree. The sparse nature allows handling large scenes, but dense regions or large bounding boxes (due to `--voxel-size`) increase memory usage [S2].
*   **Performance**: The pipeline is efficient for real-time or near-real-time preprocessing. The `--filter-cluster` step significantly reduces the number of splats processed in subsequent steps for large scenes with stray geometry [S2].
*   **Strengths**: Automates the creation of collision geometry from implicit data; handles both indoor and outdoor scenes; provides both raycast-friendly octree and mesh-based collision; configurable resolution and capsule size for agent navigation [S1, S2].
*   **Limitations**: Requires a seed position for filtering and carving; quality depends on the density and coverage of the input splats; holes in the splat data may require tuning of dilation/fill parameters [S2].
*   **When to use**: When generating collision data for Gaussian Splat scenes for game engines or simulation environments [S1, S2].
*   **When not to use**: When explicit geometry is already available; when high-fidelity surface reconstruction (not just collision) is required without post-processing [S2].

## Background
The method originates from the `splat-transform` tool developed by PlayCanvas [S1, S2]. It generates collision data (voxels and meshes) from existing Gaussian splats for use in applications like the SuperSplat Viewer and runtime collision detection [S2]. The VDB variant was developed for the "Jupiter Ascending" project to handle complex environments like refineries, using camera frustum culling to manage memory and processing load [S3].

## Sources
[S1] playcanvas/splat-transform, https://github.com/playcanvas/splat-transform, fetched 2026-10-27
[S2] Collision Mesh Generation | PlayCanvas Developer Site, https://developer.playcanvas.com/user-manual/splat-transform/collision/, fetched 2026-10-28
[S3] Wrangling a gas giant for jupiter ascending, https://doi.org/10.1145/2775280.2792557, fetched 2026-10-29
