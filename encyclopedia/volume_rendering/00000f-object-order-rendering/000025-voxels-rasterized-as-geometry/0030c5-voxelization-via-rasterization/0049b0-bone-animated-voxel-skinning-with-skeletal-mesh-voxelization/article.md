# Bone-Animated Voxel Skinning with Skeletal Mesh Voxelization

Also called: Bone-driven voxel chunks, SkeletalMesh voxelization

## Overview
This method enables real-time rendering of bone-animated voxel characters by converting a skeletal mesh into voxel data at editor time and switching between static and bone-driven voxel chunks at runtime based on asset data [S1, unofficial]. It differs from sibling methods by baking bone weights and group assignments into the voxel structure during offline voxelization, allowing runtime assembly of per-bone chunk components attached to a hidden skeleton, rather than computing skinning or deformation on the GPU during rasterization [S1, unofficial].

## How it works
**Inputs:** A SkeletalMesh (LOD0 reference pose) with vertex positions, indices, and skin weights; a target voxel resolution (grid size) [S1, unofficial].
**Outputs:** A voxel asset containing either sparse voxels (for static mode) or bone groups (for animated mode), where each bone group is a cluster of voxels assigned to a specific bone with their reference pose positions [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array of size $32^3$ (default), fitted to the mesh AABB with a 1-voxel margin [S1, unofficial].
*   **SparseVoxels:** Full voxel array for static rendering [S1, unofficial].
*   **BoneGroups:** Map of bone name to voxel cluster data [S1, unofficial].
*   **BoneChunk:** A component representing a subset of voxels assigned to a single bone [S1, unofficial].
*   **HiddenSkeleton:** An invisible `SkeletalMeshComponent` used to drive bone transforms at runtime [S1, unofficial].

**Voxelization Steps (Editor Time):**
1.  **Extract Triangles:** Extract triangles from the LOD0 reference pose of the SkeletalMesh [S1, unofficial].
2.  **Conservative Rasterization:** Determine which voxels are covered by each triangle using SAT-based triangle-AABB intersection [S1, unofficial].
3.  **Solid Fill:** Fill the interior of the mesh using a Z-slice scanline parity algorithm to create solid voxels [S1, unofficial].
4.  **Bone Weight Propagation:** Propagate bone weights to interior voxels using a Breadth-First Search (BFS) starting from surface voxels [S1, unofficial].
5.  **Bone Assignment:** Assign the dominant bone (highest accumulated weight) to each voxel for bone group assignment [S1, unofficial].
6.  **Output:** Output sparse voxels for static mode and bone groups (per-bone voxel clusters with reference pose positions) for animated mode [S1, unofficial].

**Runtime Steps (Bone-Animated Mode):**
1.  **Mode Detection:** Detect if any layer has bone data using `HasAnyBoneData()` [S1, unofficial]. If bone data is present, switch to Bone-Animated Mode; otherwise, use Static Mode [S1, unofficial].
2.  **Hidden Skeleton Setup:** Create a `HiddenSkeleton` (invisible `SkeletalMeshComponent`) to drive bone transforms [S1, unofficial].
3.  **Bone Chunks Creation:** Create `BoneChunks`, a map of bone name to chunk component, attached to the hidden skeleton [S1, unofficial].
4.  **Assemble Chunks:** Assemble per-bone chunks from `BoneGroups` using `AssembleBoned()` [S1, unofficial].
5.  **Coordinate Assignment:** Assign unique coordinates to bone chunks in the shared render cache using $(BoneIndex+1, 0, 0)$ [S1, unofficial].
6.  **Position Adjustment:** Adjust voxel origin by the reference pose bone position for correct placement [S1, unofficial].
7.  **Animation Integration:** Synchronize `UHktAnimInstance` in `ApplyPresentation()` by forwarding movement speed, stance, attack rate, and CP ratio [S1, unofficial]. Propagate gameplay tags and animation triggers, enabled only in bone-animated mode [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_skeletal_mesh(mesh, grid_size=32):
    # Step 1: Extract triangles from LOD0 reference pose
    triangles = mesh.get_lod(0).get_triangles()
    
    # Step 2: Conservative rasterization using SAT-based triangle-AABB intersection
    covered_voxels = set()
    for tri in triangles:
        for x in range(grid_size):
            for y in range(grid_size):
                for z in range(grid_size):
                    voxel_aabb = AABB(x, y, z, grid_size)
                    if sat_triangle_aabb_intersection(tri, voxel_aabb):
                        covered_voxels.add((x, y, z))
                        
    # Step 3: Solid fill via Z-slice scanline parity algorithm
    solid_voxels = set()
    for z in range(grid_size):
        slice_points = sorted([(v[0], v[1]) for v in covered_voxels if v[2] == z])
        solid_voxels.update(fill_z_slice(slice_points, z))
        
    # Step 4: Propagate bone weights to interior voxels using BFS
    surface_voxels = covered_voxels - solid_voxels
    queue = list(surface_voxels)
    visited = set(queue)
    while queue:
        cx, cy, cz = queue.pop(0)
        for nx, ny, nz in get_neighbors(cx, cy, cz, grid_size):
            if (nx, ny, nz) not in visited and (nx, ny, nz) in solid_voxels:
                propagate_weights((cx, cy, cz), (nx, ny, nz))
                visited.add((nx, ny, nz))
                queue.append((nx, ny, nz))
                
    # Step 5: Assign dominant bone to each voxel
    bone_groups = {}
    for voxel in solid_voxels:
        dominant_bone = get_dominant_bone(voxel.weights)
        if dominant_bone not in bone_groups:
            bone_groups[dominant_bone] = []
        bone_groups[dominant_bone].append(voxel)
        
    return bone_groups

def assemble_bone_chunks(bone_groups, hidden_skeleton):
    # Step 4 (Runtime): Assemble per-bone chunks from BoneGroups
    bone_chunks = {}
    for bone_name, voxels in bone_groups.items():
        chunk = create_chunk_component(voxels)
        bone_index = get_bone_index(bone_name)
        chunk.set_render_cache_coordinate((bone_index + 1, 0, 0))
        ref_pose_pos = hidden_skeleton.get_bone_reference_pose(bone_name)
        chunk.adjust_origin(ref_pose_pos)
        chunk.attach_to(hidden_skeleton, bone_name)
        bone_chunks[bone_name] = chunk
    return bone_chunks

def apply_animation(anim_instance, bone_chunks):
    # Step 7 (Runtime): Animation Integration
    anim_instance.apply_presentation(
        movement_speed=anim_instance.get_movement_speed(),
        stance=anim_instance.get_stance(),
        attack_rate=anim_instance.get_attack_rate(),
        cp_ratio=anim_instance.get_cp_ratio()
    )
    if bone_chunks:
        anim_instance.propagate_gameplay_tags()
        anim_instance.trigger_animations()

# Helper functions (standard operations [G])
class AABB:
    def __init__(self, x, y, z, grid_size):
        inv = 1.0 / grid_size
        self.min = (x * inv, y * inv, z * inv)
        self.max = ((x + 1) * inv, (y + 1) * inv, (z + 1) * inv)
        self.center = ((self.min[0] + self.max[0]) / 2, (self.min[1] + self.max[1]) / 2, (self.min[2] + self.max[2]) / 2)
        self.extents = ((self.max[0] - self.min[0]) / 2, (self.max[1] - self.min[1]) / 2, (self.max[2] - self.min[2]) / 2)

def sat_triangle_aabb_intersection(tri, aabb):
    # Separating Axis Theorem for triangle vs AABB [G]
    v0, v1, v2 = tri
    # 1. Triangle face normal
    n = cross(v1 - v0, v2 - v0)
    if dot(n, aabb.center - v0) > sum(abs(n[i]) * aabb.extents[i] for i in range(3)):
        return False
    # 2. Triangle edges cross AABB axes
    for e in [v1 - v0, v2 - v1, v0 - v2]:
        axis = cross(e, aabb.center - v0)
        if dot(axis, aabb.center - v0) > sum(abs(axis[i]) * aabb.extents[i] for i in range(3)):
            return False
    # 3. AABB axes
    for axis in [(1,0,0), (0,1,0), (0,0,1)]:
        proj_min = min(dot(axis, v0), dot(axis, v1), dot(axis, v2))
        proj_max = max(dot(axis, v0), dot(axis, v1), dot(axis, v2))
        if proj_min > aabb.max[axis[0]] or proj_max < aabb.min[axis[0]]:
            return False
    return True

def fill_z_slice(slice_points, z):
    # Scanline parity fill for a 2D slice [G]
    filled = set()
    if not slice_points:
        return filled
    slice_points.sort()
    i = 0
    while i < len(slice_points) - 1:
        x1, y1 = slice_points[i]
        x2, y2 = slice_points[i + 1]
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                filled.add((x, y, z))
        i += 2
    return filled

def get_neighbors(x, y, z, grid_size):
    for dx, dy, dz in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]:
        nx, ny, nz = x + dx, y + dy, z + dz
        if 0 <= nx < grid_size and 0 <= ny < grid_size and 0 <= nz < grid_size:
            yield (nx, ny, nz)

def propagate_weights(src, dst):
    # Accumulate weights from surface to interior [G]
    dst.weights += src.weights

def get_dominant_bone(weights):
    return max(weights, key=weights.get)

def create_chunk_component(voxels):
    return {"voxels": voxels, "render_cache_coord": None, "origin_offset": None}

def get_bone_index(bone_name):
    # Deterministic sequential index for cache [G]
    return hash(bone_name) % 1000
```

**Parameters:**
*   **Grid Size:** A $32^3$ uniform voxel grid is used, fitted to the mesh AABB with a 1-voxel margin [S1, unofficial].
*   **Mesh Scheduling:** In bone mode, the mesh scheduling is increased to 4 meshes/frame; in static mode, it reverts to 1 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Transform Order:** Component space transform multiplication order must be Local * Parent [S1, unofficial].
*   **Null Check:** `GetSkinWeightVertexBuffer()` must have a null check added [S1, unofficial].
*   **Unused Data:** `PaletteRow` is unused in `WriteToChunk`/`WriteBoneGroupToChunk` and should be marked as such [S1, unofficial].
*   **Cleanup:** Remove unused `AssembleBoned` results in `OnSkinSetChanged` [S1, unofficial].
*   **Initialization:** `AssembleBoned` chunk initialization must be based on `Contains()` [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Voxelization is performed offline at editor time, so runtime cost is dominated by chunk assembly and animation synchronization [S1, unofficial].
*   **Memory Complexity:** Stores sparse voxels for static mode or bone groups for animated mode [S1, unofficial].
*   **Scaling:** The number of meshes scheduled per frame increases from 1 (static) to 4 (bone mode) [S1, unofficial].
*   **Strengths:** Enables real-time bone animation for voxel characters without runtime skinning calculations; efficient culling via per-bone chunks [S1, unofficial].
*   **When to Use:** When rendering voxel characters with skeletal animation is required and offline processing is acceptable [S1, unofficial].
*   **When Not to Use:** For static voxel models (use static mode) or for non-skeletal deformation [S1, unofficial].

## Background
This method was introduced in a pull request to the HktGameplay repository by dkwkekzz on April 6, 2026 [S1, unofficial]. It extends the existing voxel rendering system to support skeletal mesh animation by baking bone weights and group assignments into the voxel structure during offline voxelization [S1, unofficial].

## Sources
[S1] Add bone-animated voxel skinning with skeletal mesh voxelization, https://github.com/dkwkekzz/HktGameplay/pull/114, fetched 2026-10-27 (unofficial)
