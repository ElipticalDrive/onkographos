# Voxel Format Generation

Also called: Gaussian Splat Collision Generation, Splat Transform Voxelizer, Splat-Transform Collision Pipeline, Splat-Transform Voxelization

## Overview
Voxel Format Generation converts 3D Gaussian Splats into a sparse voxel octree optimized for collision detection, outputting metadata (`.voxel.json`) and binary data (`.voxel.bin`) [S1, S2]. It distinguishes itself from general-purpose voxelizers by integrating scene topology analysis (interior vs. exterior) and generating watertight collision meshes directly from the voxel grid, rather than just visual representation [S2].

## How it works
The method processes 3D Gaussian primitives to produce a sparse voxel octree structure [S1]. It involves filtering, spatial discretization, topological filling/carving, and optional mesh extraction [S2].

**Inputs and Outputs:**
*   **Input:** A 3D Gaussian Splat file (e.g., `.ply`, `.sog`) [S1].
*   **Outputs:**
    *   `.voxel.json`: Metadata describing the octree structure [S2].
    *   `.voxel.bin`: Binary data of the sparse voxel octree [S2].
    *   `.collision.glb`: (Optional) A mesh derived from the voxel grid [S2].

**Data Structures:**
The output is a sparse voxel octree. The binary format stores the octree nodes, while the JSON stores metadata [S2]. Specific internal bit-packing of the octree nodes is not given in the sources [S1].

**Parameters:**
*   `voxel-size`: Voxel edge length in world units. Default: `0.05` [S2].
*   `voxel-opacity`: Minimum splat opacity required to mark a voxel solid. Default: `0.1` [S2].
*   `filter-cluster`: Coarse voxelization parameters `[res, op, min]`. Default: `res=1.0`, `op=0.999`, `min=0.1` [S2].
*   `voxel-external-fill`: Dilation distance in world units to seal small wall gaps before flood-filling the exterior. Default: `1.6` [S2].
*   `voxel-floor-fill`: Restricts patching to XZ columns surrounded by floor within `2 * size`. Default: `1.6` [S2].
*   `voxel-carve`: Capsule dimensions `[h, r]` for carving. Default: `h=1.6`, `r=0.2` [S2].
*   `seed-pos`: World-space seed point used by filtering, fill, and carve. Default: `0,0,0` [S2].
*   `collision-mesh`: Mesh generation shape. Default: `smooth` [S2].

**Steps:**
1.  **Filtering:** Run `--filter-cluster` with `--seed-pos` to GPU-voxelize the input at a coarse resolution and keep only the connected component containing the seed, isolating the scene from stray floaters [S2].
2.  **Voxelization:** Implicitly enabled by outputting to `.voxel.json`. Voxelizes the scene into a sparse voxel grid using `voxel-size` and `voxel-opacity` [S2].
3.  **Sealing the shell:** Two mutually exclusive options seal the thin voxel shell to create a watertight volume for carving [S2].
    *   **Interior scenes (rooms):** Apply `--voxel-external-fill` [S2]. Dilates the solid grid by `size` world units to bridge small holes [S2]. Flood-fills empty space inward from the bounding-box boundary, marking reachable voxels as exterior [S2]. Marks the exterior region as solid, leaving the enclosed interior empty [S2]. Uses `seed-pos` as a sanity check: if the seed is reachable from outside, the fill is skipped and the original grid is returned [S2].
    *   **Exterior scenes (terrain):** Apply `--voxel-floor-fill` [S2]. Walks each XZ column upward from the bottom of the bounding box until it hits a solid voxel, marking everything below as solid [S2]. Restricts patching to XZ columns surrounded by floor within `2 * size` [S2].
4.  **Carving:** Apply `--voxel-carve` using `navCapsule` dimensions to flood-fill a capsule volume from `seed-pos`, marking voxels the capsule can reach as navigable. Produces the walkable region. A height of `0` disables carving [S2].
5.  **Mesh Generation (Optional):** Generate `.collision.glb` using `--collision-mesh`. `smooth` uses marching cubes with lossless coplanar merge (lower triangle count, natural contours). `faces` generates watertight axis-aligned voxel faces (higher triangle count, exactly matches voxel volume) [S2].

**Pitfalls:**
*   If carve produces no output, the seed is likely inside solid geometry or the capsule is too large to fit at the seed position [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_voxel_format(splats, scene_bounds, args):
    # Step 1: Filter cluster
    coarse_res = args.filter_cluster_res  # default 1.0
    coarse_grid = init_grid(scene_bounds, coarse_res)
    for s in splats:
        gx, gy, gz = world_to_grid(s.pos, coarse_res, scene_bounds)
        if is_inside(gx, gy, gz, coarse_grid):
            coarse_grid[gx, gy, gz] = coarse_grid[gx, gy, gz] or (s.opacity > args.filter_cluster_op)
    seed = args.seed_pos
    coarse_grid = keep_connected_component(coarse_grid, seed, coarse_res, scene_bounds)
    splats = [s for s in splats if is_inside(*world_to_grid(s.pos, coarse_res, scene_bounds), coarse_grid)]

    # Step 2: Voxelization
    voxel_size = args.voxel_size  # default 0.05
    opacity_cutoff = args.voxel_opacity  # default 0.1
    grid = init_grid(scene_bounds, voxel_size)
    for s in splats:
        gx, gy, gz = world_to_grid(s.pos, voxel_size, scene_bounds)
        if is_inside(gx, gy, gz, grid):
            grid[gx, gy, gz] += s.opacity
    grid = grid >= opacity_cutoff

    # Step 3: Fill
    if args.voxel_external_fill:
        size_world = args.external_fill_size  # default 1.6
        size_vox = int(size_world / voxel_size)
        dilated = morphological_dilate(grid, size_vox)
        exterior = np.zeros_like(grid, dtype=bool)
        queue = get_boundary_cells(grid)
        for p in queue: exterior[p] = True
        bfs_fill(exterior, dilated, queue)
        sgx, sgy, sgz = world_to_grid(seed, voxel_size, scene_bounds)
        if exterior[sgx, sgy, sgz]:
            return grid  # Sanity check: seed reachable from outside, skip fill
        grid = grid & ~exterior
    elif args.floor_fill:
        size_world = args.floor_fill_size  # default 1.6
        size_vox = int(size_world / voxel_size)
        y_min = 0
        for x in range(grid.shape[0]):
            for z in range(grid.shape[2]):
                for y in range(y_min, grid.shape[1]):
                    if grid[x, y, z]:
                        break
                    if is_surrounded_by_floor(grid, x, y, z, size_vox):
                        grid[x, y, z] = True

    # Step 4: Carve
    if args.voxel_carve and args.carve_h > 0:
        h, r = args.carve_h, args.carve_r
        navigable = np.zeros_like(grid, dtype=bool)
        queue = [world_to_grid(seed, voxel_size, scene_bounds)]
        navigable[queue[0]] = True
        while queue:
            cx, cy, cz = queue.pop(0)
            for dx, dy, dz in neighbors_6:
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if is_inside(nx, ny, nz, grid) and not navigable[nx, ny, nz]:
                    if capsule_distance((nx, ny, nz), seed, h, r, voxel_size, scene_bounds) <= 0 and not grid[nx, ny, nz]:
                        navigable[nx, ny, nz] = True
                        queue.append((nx, ny, nz))
        grid = grid & ~navigable

    # Step 5: Mesh
    mesh = None
    if args.collision_mesh:
        if args.collision_mesh == 'smooth':
            mesh = marching_cubes(grid)
            mesh = merge_coplanar_faces(mesh)
        else:
            mesh = extract_voxel_faces(grid)
    return grid, mesh

# Helper definitions
def init_grid(bounds, res):
    dims = [int((bounds.max[i] - bounds.min[i]) / res) for i in range(3)]
    return np.zeros(dims, dtype=float)

def world_to_grid(pos, res, bounds):
    return (int((pos.x - bounds.min.x) / res), int((pos.y - bounds.min.y) / res), int((pos.z - bounds.min.z) / res))

def is_inside(gx, gy, gz, grid):
    return 0 <= gx < grid.shape[0] and 0 <= gy < grid.shape[1] and 0 <= gz < grid.shape[2]

def keep_connected_component(grid, seed, res, bounds):
    sgx, sgy, sgz = world_to_grid(seed, res, bounds)
    visited = np.zeros_like(grid, dtype=bool)
    queue = [(sgx, sgy, sgz)]
    visited[sgx, sgy, sgz] = True
    while queue:
        cx, cy, cz = queue.pop(0)
        for dx, dy, dz in neighbors_6:
            nx, ny, nz = cx+dx, cy+dy, cz+dz
            if is_inside(nx, ny, nz, grid) and grid[nx, ny, nz] and not visited[nx, ny, nz]:
                visited[nx, ny, nz] = True
                queue.append((nx, ny, nz))
    return visited

def morphological_dilate(grid, size_vox):
    dilated = np.zeros_like(grid, dtype=bool)
    for x, y, z in np.argwhere(grid):
        for dx in range(-size_vox, size_vox+1):
            for dy in range(-size_vox, size_vox+1):
                for dz in range(-size_vox, size_vox+1):
                    if is_inside(x+dx, y+dy, z+dz, dilated):
                        dilated[x+dx, y+dy, z+dz] = True
    return dilated

def get_boundary_cells(grid):
    cells = []
    for x in [0, grid.shape[0]-1]:
        for y in range(grid.shape[1]):
            for z in range(grid.shape[2]): cells.append((x, y, z))
    for y in [0, grid.shape[1]-1]:
        for x in range(grid.shape[0]):
            for z in range(grid.shape[2]): cells.append((x, y, z))
    for z in [0, grid.shape[2]-1]:
        for x in range(grid.shape[0]):
            for y in range(grid.shape[1]): cells.append((x, y, z))
    return cells

def bfs_fill(exterior, dilated, queue):
    while queue:
        cx, cy, cz = queue.pop(0)
        for dx, dy, dz in neighbors_6:
            nx, ny, nz = cx+dx, cy+dy, cz+dz
            if is_inside(nx, ny, nz, dilated) and not exterior[nx, ny, nz] and not dilated[nx, ny, nz]:
                exterior[nx, ny, nz] = True
                queue.append((nx, ny, nz))

def is_surrounded_by_floor(grid, x, y, z, size_vox):
    for dx in range(-size_vox, size_vox+1):
        for dz in range(-size_vox, size_vox+1):
            if is_inside(x+dx, y, z+dz, grid) and grid[x+dx, y, z+dz]: return True
    return False

def capsule_distance(point, seed, h, r, res, bounds):
    # Standard capsule distance check [G]
    px, py, pz = [p * res + bounds.min[i] for i, p in enumerate(point)]
    sx, sy, sz = seed
    dx, dz = abs(px - sx), abs(pz - sz)
    dist_xy = max(0, (dx + dz) / 2 - r)
    dist_y = max(0, abs(py - sy) - h / 2)
    return np.sqrt(dist_xy**2 + dist_y**2)

neighbors_6 = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
```

## Subtopics

### [Splat Transform CLI](6927-splat-transform-cli.md)
A command-line utility for converting between various Gaussian splat formats (PLY, SPLAT, KSPLAT, SOG, HTML) and generating voxel/collision data for downstream processing. It distinguishes itself from in-memory converters by supporting out-of-core processing pipelines for large datasets, ensuring scalability for scenes exceeding available system RAM.

### [Gaussian Splat Voxelization for Collision](18794-gaussian-splat-voxelization-for-collision.md)
This method converts 3D Gaussian Splat data into a three-dimensional grid of occupied cells (voxels) to automatically generate a collision structure. It solves the problem of creating watertight collision shells for Gaussian splats, which lack explicit geometry, by allowing the Gaussian density data to build the shell automatically. It differs from manual mesh construction by automating the generation of a collision mesh (e.g., ~10,000 triangles for a 3-million-splat scene) from volumetric data.

### [Selected-splat Collision Mesh Generation](19397-selected-splat-collision-mesh-generation.md)
Selected-splat Collision Mesh Generation converts a user-selected subset of 3D Gaussian splats into a watertight collision mesh featuring perimeter walls and a ceiling, solving the problem of creating navigable or collidable geometry from sparse, non-manifold neural radiance field data. It differs from sibling methods by rasterizing only the selected splat centers into a sparse 3D grid to preserve floating blobs and overhangs, then explicitly constructing solid boundary walls and a unified ceiling over the horizontal footprint, rather than relying solely on implicit surface extraction.

### VDB Collision-Representation Generation
A tool to generate a VDB collision-representation of a complex environment (refinery) by using the VDB copy-stamping concept combined with camera frustum culling, avoiding the need to convert the whole city into one collision SDF [S3]. It applies camera frustum culling to the stamping process to generate the VDB collision-representation [S3].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Integrates scene topology analysis (interior/exterior) and generates watertight collision meshes directly from the voxel grid [S2].
*   **Limitations:** Requires manual selection of scene type (interior vs. exterior) and parameters like `seedPos` and `navCapsule` for correct carving [S2].

## Background
The method is implemented in the `splat-transform` tool by PlayCanvas [S1]. It is designed for preparing 3D Gaussian Splat data for physics and collision detection in interactive applications [S1].

## Sources
[S1] playcanvas/splat-transform, https://github.com/playcanvas/splat-transform, fetched 2026-10-27
[S2] Collision Mesh Generation | PlayCanvas Developer Site, https://developer.playcanvas.com/user-manual/splat-transform/collision/, fetched 2026-10-28
[S3] Wrangling a gas giant for jupiter ascending, https://doi.org/10.1145/2775280.2792557, fetched 2026-10-29
