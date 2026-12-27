# VoxelBlockyModelMesh

Also called: Mesh model

## Overview
VoxelBlockyModelMesh is a surface extraction method for blocky voxel terrain that generates voxel geometry from a custom 3D mesh resource rather than a primitive cube [S1, S2]. It solves the limitation of standard voxel cubes by allowing arbitrary shapes and UV-mapped textures within a voxel grid [S2]. It differs from sibling methods like [Cuberille Method](1718-cuberille-method.md) by relying on pre-defined mesh assets instead of procedural voxel classification, and from [Greedy face merging](8935-greedy-face-merging.md) by performing culling and mesh assembly at the voxel instance level rather than global geometry simplification [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A source 3D mesh asset (typically OBJ format) containing triangles, confined to a bounding box of $(0,0,0)$ to $(1,1,1)$ [S1, S2].
*   **Output:** A voxel mesh resource compatible with the rendering engine, where each voxel instance references this mesh [S1].

**Data Structures:**
The method uses a mesh resource structure containing:
*   `mesh`: The indexed triangle mesh. Must consist of triangles. If generated via `SurfaceTool`, it must be indexed [S2].
*   `mesh_ortho_rotation_index`: An integer specifying the orthogonal rotation applied to the mesh during baking, following the GridMap tile convention [S2].
*   `side_cutout_enabled`: A boolean flag enabling occlusion culling on voxel sides [S2].
*   `side_vertex_tolerance`: A float margin (default $0.001$) defining the proximity threshold for considering a triangle as lying on a voxel side [S2].

**Steps:**
1.  **Preparation:** The source mesh is prepared in a 3D editor such that it is confined in a bounding box from $(0,0,0)$ to $(1,1,1)$ and uses classic UV-mapping for textures [S2]. Vertices should preferably be located within the $0..1$ range in all directions, and the origin of the mesh should be its lower corner [S1].
2.  **Import:** The mesh is exported as an OBJ file, which Godot imports as a mesh resource rather than a scene [S1].
3.  **Rotation Application:** The mesh is rotated according to `mesh_ortho_rotation_index` during baking, following the GridMap tile convention [S2].
4.  **Side Classification:** Triangles are classified as belonging to a specific voxel side if their distance to that side's plane is less than `side_vertex_tolerance` [S2].
5.  **Neighbor Culling:** If `side_cutout_enabled` is true, occluded geometry on a voxel side is cut away if a neighbor voxel partially covers it [S2]. This optimization only functions if the shape of both interacting sides is a rectangle [S2].
6.  **Material Handling:** If the mesh has more than two surfaces, all surfaces after the second are ignored during generation [S2]. A second material can be used for meshes with both transparent and opaque parts, but face culling uses model properties regardless [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bake_voxel_mesh(source_mesh, rotation_index, cutout_enabled, tolerance, voxel_grid):
    if source_mesh is None or len(source_mesh.triangles) == 0:
        raise ValueError("Mesh must not be empty")
    if not source_mesh.is_indexed:
        source_mesh = create_index_buffer(source_mesh)
    for tri in source_mesh.triangles:
        if len(tri) != 3:
            raise ValueError("Mesh must consist of triangles")

    rotated_mesh = apply_gridmap_rotation(source_mesh, rotation_index)

    sides = ["left", "right", "bottom", "top", "front", "back"]
    side_triangles = {side: [] for side in sides}
    for tri in rotated_mesh.triangles:
        for side in sides:
            plane_coord = 1.0 if side in ["right", "top", "front"] else 0.0
            axis = {"left": "x", "right": "x", "bottom": "y", "top": "y", "front": "z", "back": "z"}
            if all(abs(v[axis[side]] - plane_coord) <= tolerance for v in tri.vertices):
                side_triangles[side].append(tri)

    voxel_geometry = []
    if cutout_enabled:
        for voxel in voxel_grid:
            for side in sides:
                neighbor = get_adjacent_voxel(voxel, side)
                if neighbor is not None:
                    # Sources do not specify the exact boolean geometry algorithm for side cutout.
                    # Standard implementation would compute the 2D intersection of the side projections
                    # and subtract the overlapping triangles from both sides.
                    pass

    final_mesh = combine_meshes(side_triangles, source_mesh.materials[:2])
    return final_mesh

def create_index_buffer(mesh):
    return mesh.generate_index_buffer()

def apply_gridmap_rotation(mesh, index):
    return mesh.transform(get_gridmap_basis(index))

def get_adjacent_voxel(voxel, side):
    offsets = {"left": (-1,0,0), "right": (1,0,0), "bottom": (0,-1,0), "top": (0,1,0), "front": (0,0,1), "back": (0,0,-1)}
    return voxel.grid.get_voxel(voxel.pos + offsets[side])

def combine_meshes(side_triangles, materials):
    return Mesh.from_triangles(list(side_triangles.values()), materials)
```

**Parameters:**
*   `mesh`: The source Mesh object. Must not be empty. Must be indexed. Must consist of triangles. Only triangles within the $0..1$ area on the sides of the cubic area are used for neighbor side culling [S2].
*   `mesh_ortho_rotation_index`: Integer specifying the orthogonal rotation applied to the mesh during baking. Values follow the GridMap tile convention [S2].
*   `side_cutout_enabled`: Boolean flag. When true, occluded geometry on a voxel side is cut away if a neighbor voxel partially covers it [S2].
*   `side_vertex_tolerance`: Float margin (default $0.001$). Triangles located within this distance from one of the 6 sides of the voxel are considered to be on that side for the purpose of culling decisions against neighbor sides [S2].

**Edge Cases and Pitfalls:**
*   **Coordinate Systems:** Blender is Z-up, while Godot is Y-up. Exported meshes must not go into negative coordinates when imported [S1].
*   **Performance:** Faces lying on the sides of the $1\times1\times1$ unit cube are the only faces that can be culled. If they do not line up perfectly, dramatic slowdowns occur due to unculled geometry [S1].
*   **Complexity:** Keep models low-poly. Performance decreases quickly if complex models appear frequently [S1].
*   **Transparency:** If a model is defined as non-transparent, its sides will be culled even if the middle is transparent [S1].
*   **Physics:** If using mesh-based physics and exporting with 'Export as dedicated server', ensure meshes are not stripped, as mesh data is required at runtime to generate colliders [S1].
*   **Side Cutout:** Enabling `side_cutout_enabled` can result in a higher triangle count compared to when it is disabled [S2].
*   **Material Limit:** If the mesh has more than two surfaces, all surfaces after the second are ignored during generation [S2].

## Subtopics

### Mesh Creation
Creates a Blender mesh from vertex and triangle arrays, with optional vertex and face colors [S3, unofficial]. It accepts `vertices` (np.ndarray with shape $[N, 3]$ and dtype float32 or float64), `triangles` (np.ndarray with shape $[M, 3]$ and dtype int32 or int64), `vertex_colors` (dict mapping layer name to np.ndarray of vertex colors), `face_colors` (dict mapping layer name to np.ndarray of face colors), `scalar_values` (dict mapping layer name to np.ndarray of scalar values), and `use_smooth` (bool = True; whether to use smooth shading) [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Performance decreases quickly if complex models appear frequently [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Versatile workflow allowing assignment of a mesh resource instead of cube geometry; allows versatile model creation using standard 3D editor meshes with UV-mapping [S1, S2].
*   **Limitations:** Only triangles within the $0..1$ area on the sides of the cubic area are used for neighbor side culling; if faces do not line up perfectly, dramatic slowdowns occur; only the first two materials are used; side cutout can increase triangle count [S1, S2].
*   **When to use:** When arbitrary shapes and UV-mapped textures are required for voxel models [S2].
*   **When not to use:** When high performance is critical and models are complex; when more than two materials are needed; when precise per-vertex transparency culling is required [S1, S2].

## Background
VoxelBlockyModelMesh is part of the Voxel Tools ecosystem, specifically designed for blocky terrain generation in Godot Engine [S1, S2]. It was developed to provide a more versatile alternative to the default cube geometry, allowing users to leverage standard 3D modeling workflows [S2]. The method relies on the OBJ export format for optimal compatibility with Godot's mesh resource system [S1].

## Sources
[S1] Blocky terrains - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/blocky_terrain/, fetched 2026-10-27
[S2] VoxelBlockyModelMesh - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/api/VoxelBlockyModelMesh/, fetched 2026-10-27
[S3] risteon/blender_kitti, https://github.com/risteon/blender_kitti, fetched 2026-10-27 (unofficial)
