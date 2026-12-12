# Tree LOD Chain with Instancing

Also called: Canonical crowns, Tree LOD stages

## Overview
A multi-stage Level of Detail (LOD) system for volumetric trees that transitions from full voxel detail to baked heightfield representations, using instancing for distant stages to reduce CPU overhead and draw calls [S1, unofficial]. It differs from sibling methods by selecting LOD stages based on the projected size of the tree or chunk on screen (pixels per tile) rather than raw distance, ensuring consistent visual quality across varying camera frustums [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Tree data including species, seed, bounding box (height/radius), and voxelized representation (cutout or opaque) [S1, unofficial]. Camera position, field of view (FOV), and viewport resolution [G].
*   **Output:** A set of visible meshes (voxels, canonical crowns, boxes) or heightfield updates, instanced per tree or chunk [S1, unofficial].

**Data Structures**
*   **Tree Entity:** Contains `species_id`, `seed`, `height`, `radius`, `bounds` (AABB), and `visibility_range` (floats defining near/mid/far thresholds) [G].
*   **Species Library:** Maps `species_id` to a set of pre-generated "canonical crown" meshes (low-poly approximations) and a set of voxel variants (for instancing at full detail) [G].
*   **Chunk Cache:** Stores tiles, not individual meshes [S1, unofficial]. Each tile contains the necessary data to re-mesh any LOD band on demand from disk [S1, unofficial].

**Parameters**
*   `DWARF_EYE_LOD_NEAR`: Override for the near band edge distance [S1, unofficial].
*   `DWARF_EYE_OCCLUSION`: Boolean flag to disable GPU occlusion culling on the camera [S1, unofficial].
*   `FOV`: Horizontal or vertical field of view in radians [G].
*   `ViewportHeight`: Height of the rendering window in pixels [G].

**Steps**
1.  **Calculate Projected Size:** For each tree or chunk, calculate the projected size on screen [S1, unofficial]. The threshold for the near band edge $N$ is defined as:
    $$ N = \frac{h}{2 \cdot 2 \cdot \text{px} \cdot \tan(\text{fov}/2)} \cdot 0.25 \cdot \text{tile} $$
    Where $h$ is the window height in pixels, $\text{px}$ is the pixel size of a tile at unit distance, and $\text{tile}$ is the tile size in world units [S1, unofficial]. This approximates the distance where a tree occupies a specific number of pixels [S1, unofficial].
2.  **Select LOD Stage:** Determine the active stage for each tree based on its distance from the camera relative to its `visibility_range` thresholds [S1, unofficial]:
    *   **Stage 1 (Near):** Full-resolution voxels with cutout leaves [S1, unofficial].
    *   **Stage 2 (Mid-1):** Quarter-resolution voxels with opaque leaves [S1, unofficial].
    *   **Stage 3 (Mid-2):** One canonical crown per species (a few dozen triangles), instanced [S1, unofficial].
    *   **Stage 4 (Far):** A green box (12 triangles), instanced [S1, unofficial].
    *   **Stage 5 (Horizon):** No per-tree mesh; canopy color and height are baked into the coarse heightfield [S1, unofficial].
3.  **Generate/Retrieve Meshes:**
    *   For **Stages 1 and 2**, retrieve or generate voxel meshes [S1, unofficial]. Stage 2 meshes are greedy-merged into one mesh per chunk to reduce draw calls [S1, unofficial].
    *   For **Stage 3**, select a canonical crown from the species library [S1, unofficial]. Scale it to the tree's height and radius [S1, unofficial].
    *   For **Stage 4**, use a simple box primitive [S1, unofficial].
    *   For **Stage 5**, update the heightfield tile to include the tree's canopy height and color [S1, unofficial].
4.  **Instancing:**
    *   At **Stage 3 and 4**, use GPU instancing [S1, unofficial]. Replace per-tree unique meshes with a few dozen variants per species [S1, unofficial]. This reduces held triangles and meshing time [S1, unofficial].
    *   At **Stage 1**, instancing can be used to replace per-tree rasters with variants, but note that GPU cost is per triangle and pixel, so frame time reduction is primarily from reduced cutout overdraw and triangle count, not draw call reduction [S1, unofficial].
5.  **Culling and Crossfade:**
    *   Use GPU occlusion culling if enabled (`DWARF_EYE_OCCLUSION=0`) [S1, unofficial].
    *   Apply dithered crossfade between stages 1-4 based on `VisibilityRange` to avoid popping artifacts [S1, unofficial].
    *   Stage 5 is handled by the terrain heightfield and does not have a crossfade with mesh stages [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_tree_lod_chain(tree, camera, viewport, settings, chunk_cache):
    h = viewport.height
    fov = camera.fov
    px = 1.0  # Pixel-to-tile conversion factor at unit distance [G]
    tile = 16.0  # Tile size in world units [G]

    # 1. Calculate projected size threshold for near band edge
    N = (h / (2.0 * 2.0 * px * math.tan(fov / 2.0))) * 0.25 * tile
    if settings.DWARF_EYE_LOD_NEAR is not None:
        N = settings.DWARF_EYE_LOD_NEAR

    distance = camera.position.distance(tree.bounds.center)

    # 2. Select LOD stage based on distance
    if distance < N:
        stage = 1
    elif distance < N * 2:
        stage = 2
    elif distance < N * 4:
        stage = 3
    elif distance < N * 8:
        stage = 4
    else:
        stage = 5

    mesh = None
    # 3. Generate/Retrieve Meshes
    if stage == 1:
        # Sources do not specify exact voxel mesh generation algorithm [Comment]
        mesh = chunk_cache.get_or_generate_voxel_mesh(tree, resolution=1.0, opaque=False)
    elif stage == 2:
        mesh = chunk_cache.get_or_generate_voxel_mesh(tree, resolution=0.25, opaque=True)
        # Greedy-merge into one mesh per chunk to reduce draw calls [S1, unofficial]
        mesh = chunk_cache.merge_chunk_mesh(tree.chunk_id, [mesh])
    elif stage == 3:
        # Select a canonical crown from the species library [S1, unofficial]
        crown = chunk_cache.species_library.get_canonical_crown(tree.species_id, tree.seed)
        # Scale it to the tree's height and radius [S1, unofficial]
        mesh.scale_y = tree.height
        mesh.scale_x = tree.radius
        mesh.scale_z = tree.radius
    elif stage == 4:
        # Use a simple box primitive [S1, unofficial]
        mesh = BoxMesh(width=tree.radius, height=tree.height, depth=tree.radius, material="green_canopy")
    elif stage == 5:
        # Update the heightfield tile to include the tree's canopy height and color [S1, unofficial]
        chunk_cache.update_heightfield_tile(tree.tile_id, tree.height, tree.canopy_color)
        return

    # 4. Instancing and Culling
    if stage in (3, 4):
        # Replace per-tree unique meshes with a few dozen variants per species [S1, unofficial]
        # GPU instancing: batch identical mesh+material entities [S1, unofficial]
        render_instanced(mesh, tree.bounds, camera)
    else:
        if not settings.DWARF_EYE_OCCLUSION and is_occluded(tree.bounds, camera):
            return
        render_mesh(mesh, tree.bounds, camera)

    # 5. Crossfade
    apply_dithered_crossfade(mesh, distance, N, stage)

def get_or_generate_voxel_mesh(tree, resolution, opaque):
    # Sources do not specify exact voxel mesh generation algorithm [Comment]
    return Mesh(resolution=resolution, opaque=opaque)

def merge_chunk_mesh(chunk_id, meshes):
    # Greedy-merge into one mesh per chunk to reduce draw calls [S1, unofficial]
    return Mesh(merged=True)

def get_canonical_crown(species_id, seed):
    # Select a canonical crown from the species library [S1, unofficial]
    return Mesh(type="crown")

def BoxMesh(width, height, depth, material):
    # Use a simple box primitive [S1, unofficial]
    return Mesh(type="box", triangles=12, material=material)

def update_heightfield_tile(tile_id, height, canopy_color):
    # Update the heightfield tile to include the tree's canopy height and color [S1, unofficial]
    # Sources do not specify heightfield update algorithm [Comment]

def render_instanced(mesh, bounds, camera):
    # GPU instancing: batch identical mesh+material entities [S1, unofficial]
    # Standard GPU instancing call [G]

def is_occluded(bounds, camera):
    # Two-phase depth-pyramid test per mesh [S1, unofficial]
    return False # Placeholder for occlusion test [G]

def render_mesh(mesh, bounds, camera):
    # Standard draw call [G]

def apply_dithered_crossfade(mesh, distance, N, stage):
    # Blend visibility based on VisibilityRange thresholds to avoid popping artifacts [S1, unofficial]
    # Standard crossfade implementation [G]
```

## Subtopics

### [L-System Detail Scalar LOD](20525-l-system-detail-scalar-lod.md)
Replaces discrete stages with a continuous detail scalar, ensuring smooth transitions.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Measured on a 3000-chunk forest at 720p: triangles drawn reduced from 24.5 M to 4.2 M [S1, unofficial]. FPS unchanged at 720p as it is not geometry bound [S1, unofficial]. At user window size, FPS increased from 19 to 120+ with near/mid bands [S1, unofficial].
*   **Strengths:** Reduces draw calls and triangle count significantly for distant trees [S1, unofficial]. Instancing improves CPU efficiency [S1, unofficial]. Projected size LOD ensures consistent visual quality [S1, unofficial].
*   **Limitations:** Stage 1 and 2 still have high GPU cost per triangle/pixel [S1, unofficial]. Cutout overdraw in Stage 1 can be expensive [S1, unofficial]. Requires pre-generation of canonical crowns and voxel variants [S1, unofficial].
*   **When to Use:** Open-world environments with many trees, where performance is critical at distance [S1, unofficial].
*   **When Not to Use:** Scenes with very few trees, or where high-fidelity detail is required at all distances [S1, unofficial].

## Background
Developed within the Dwarf Eye engine, specifically addressing issues #10 and #31, with implementations merged in commits 0812f98, 792bc93, 37fee9e, and 8f2d55e [S1, unofficial]. The method was designed to address the performance bottleneck of rendering large numbers of trees in an open-world setting, leveraging GPU instancing and multi-resolution voxel representations [S1, unofficial].

## Sources
[S1] Simplify cached fine chunks far from the camera into a mid-detail surface, https://github.com/aaronsb/dwarf-eye/issues/10, fetched 2026-10-26 (unofficial)
