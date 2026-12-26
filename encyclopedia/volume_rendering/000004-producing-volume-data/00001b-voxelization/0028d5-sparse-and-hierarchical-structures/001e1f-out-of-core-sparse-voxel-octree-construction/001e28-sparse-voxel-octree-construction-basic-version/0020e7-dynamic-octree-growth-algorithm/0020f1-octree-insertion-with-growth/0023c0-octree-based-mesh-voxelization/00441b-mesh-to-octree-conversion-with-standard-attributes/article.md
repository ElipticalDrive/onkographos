# Mesh to Octree Conversion with Standard Attributes

Also called: MeshToOctreeStandard, Triangle Mesh to Dynamic Octree Conversion, Triangle Mesh to DynamicOctree/BFSOctree Conversion, recursive octree voxelization, toBFSOctree, toDynamicOctree

## Overview
This method converts a triangle mesh into a sparse voxel octree (specifically a `DynamicOctree` or `BFSOctree`) by recursively subdividing the mesh's bounding box and marking leaf nodes that intersect with triangles as active voxels [S2, unofficial]. It distinguishes itself from basic voxelization by interpolating standard vertex attributes (normals, UVs, tangents, bone weights) at the center of each intersected voxel using barycentric coordinates, ensuring that the resulting sparse structure retains surface detail required for rendering [S1, unofficial][S2, unofficial]. Unlike uniform voxelization, it builds a hierarchical structure where only occupied regions are stored, but it enforces a uniform leaf depth to remain compatible with specific CUDA rendering implementations [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
* A triangle mesh (e.g., from an `.fbx` file or Unity `Mesh`), consisting of vertices with positions, normals, UVs, tangents, and bone weights, and an index buffer defining triangles [S1, unofficial][S2, unofficial].
* A main texture (for color sampling) [S1, unofficial].
* `maxLevel`: The maximum node level/depth of the octree (type: `byte`) [S2, unofficial].
* `gridDimension`: The dimension of the octree's root cube (type: `double`) [S2, unofficial].

**Outputs:**
* A `DynamicOctree` or `BFSOctree` data structure where leaf nodes contain interpolated attributes [S2, unofficial].
* If `BFSOctree`, also includes animation data (bone transforms per frame) [S2, unofficial].

### Data Structures
**DynamicOctreeNode Layout:**
* `pos`: `byte`, position of the node relative to its parent [S2, unofficial].
* `dist`: `float`, distance metric (sum of normalized barycentric weights) [S2, unofficial].
* `vd`: Struct containing:
    * `normal`: `Vector3`, interpolated normal [S2, unofficial].
    * `texCoords`: `Vector2`, interpolated UVs [S2, unofficial].
    * `tangent`: `Vector3`, interpolated tangent [S2, unofficial].
* `children`: Linked list of child nodes (via `firstChild`, `nextNode`) [S2, unofficial].
* `childCount`: `byte`, number of children [S2, unofficial].

**BFSOctree Layout:**
* `_animation`: `Matrix[,]`, animation clips/channels [S2, unofficial].
* `frameCount`: `uint` [S2, unofficial].
* `boneCount`: `uint` [S2, unofficial].

### Steps
1. **Initialize Bounding Box:** Set `minX, minY, minZ` to `float.MaxValue` and `maxX, maxY, maxZ` to `float.MinValue` [S2, unofficial]. Iterate over all mesh vertices to compute the axis-aligned bounding box (AABB) [S2, unofficial].
2. **Compute Root Bounds:** Calculate `dimension = max(maxX - minX, maxY - minY, maxZ - minZ)` cast to `double` [S2, unofficial]. Calculate `halfDimension = dimension * 0.5` [S2, unofficial]. Calculate `center = ((maxX - minX) * 0.5 + minX, (maxY - minY) * 0.5 + minY, (maxZ - minZ) * 0.5 + minZ)` [S2, unofficial]. Set `min = center - (halfDimension, halfDimension, halfDimension)` and `max = center + (halfDimension, halfDimension, halfDimension)` [S2, unofficial]. Create `result = new DynamicOctree(max.X - min.X)` [S2, unofficial].
3. **Traverse Mesh Triangles:** Loop over triangles with stride 3 (index `i` from 0 to `numTriangles-1` step 3) [S2, unofficial]. For each triangle, compute its AABB (`triBBmin`, `triBBmax`) [S2, unofficial]. Call `traverse(0, 0, 0, 0, min, dimension, i, triBBmin, triBBmax, 0, maxLevel, result)` [S2, unofficial].
4. **Recursive Traversal (`traverse`):**
    * **Parameters:** `x, y, z` (`ushort`), `level` (`byte`), `gridDimension` (`double`), `octreeMin` (`Vector3`), `v0, v1, v2` (triangle vertices), `triBBmin, triBBmax` (triangle AABB), `maxLevel` (`byte`), `result` (octree) [S2, unofficial].
    * **Base Case (Level 0):** If `level == 0`, recursively call `traverse` for all 8 children with updated `x, y, z` coordinates and `level + 1` [S2, unofficial].
    * **Intersection Check:** If `level > 0`, check intersection with the triangle using `Math3DHelper.intersects(x, y, z, level, gridDimension, octreeMin, v0, v1, v2, triBBmin, triBBmax)` [S2, unofficial].
    * **Node Creation:** If intersected: Create `newParent = parent.addChild(pos)` where `pos` is the child index (0-7) [S2, unofficial]. Compute `gridCellDim = gridDimension / (1u << level)` and `gridCellHalfDim = gridCellDim * 0.5f` [S2, unofficial]. Compute voxel center: `center = (x*gridCellDim + gridCellHalfDim, y*gridCellDim + gridCellHalfDim, z*gridCellDim + gridCellHalfDim) + octreeMin` [S2, unofficial].
    * **Barycentric Interpolation:** Compute triangle area: `triArea = |Cross(v1 - v0, v2 - v0)| * 0.5f` [S2, unofficial]. Compute barycentric weights `u, v, w` using cross product areas with the voxel center: `u = |Cross(v1 - center, v2 - center)| * 0.5f` [S2, unofficial], `v = |Cross(v0 - center, v2 - center)| * 0.5f` [S2, unofficial], `w = |Cross(v0 - center, v1 - center)| * 0.5f` [S2, unofficial]. **Weight Normalization (Redundant but Implemented):** If `u + v + w < newParent.dist`, update `newParent.dist = u + v + w` [S2, unofficial]. `triArea = 1.0f / triArea` [S2, unofficial]. `u *= triArea; v *= triArea; w *= triArea` [S2, unofficial]. `sum = 1.0f / (u + v + w)` [S2, unofficial]. `u *= sum; v *= sum; w *= sum` [S2, unofficial].
    * **Attribute Interpolation:** **Normal:** `newParent.vd.normal = u*v0.normal + v*v1.normal + w*v2.normal; Normalize()` [S2, unofficial]. **TexCoords:** `newParent.vd.texCoords = u*v0.texCoord + v*v1.texCoord + w*v2.texCoord` [S2, unofficial]. **Tangent:** `e1 = v1 - v0`, `e2 = v2 - v0` [S2, unofficial]. `euv1 = v1.texCoord - v0.texCoord`, `euv2 = v2.texCoord - v0.texCoord` [S2, unofficial]. `cp = euv1.Y*euv2.X - euv1.X*euv2.Y` [S2, unofficial]. If `cp != 0.0f`: `newParent.vd.tangent = (e1*(-euv2.Y) + e2*euv1.Y)/cp; Normalize()` [S2, unofficial]. **Bone Weights:** Call `weight(newParent, vertices, indices, index, u, v, w)` [S2, unofficial]. Initialize `boneWeights[256] = 0`, `boneIndices[256] = 0..255` [S2, unofficial]. Accumulate weights: `boneWeights[v0.boneIndex0] += v0.boneWeights.X * u` (and similarly for other bones/vertices) [S2, unofficial]. Determine the 4 most influential bones [S2, unofficial].
    * **Recursion:** If `level < maxLevel`, recursively call `traverse` for all 8 children with `newParent` as the parent [S2, unofficial].
5. **Animation Handling (BFSOctree only):** Extract animation clips/channels [S2, unofficial]. Compute bone transforms per frame: `c.Update(...)`, store in `animation[frame, channel]` [S2, unofficial]. Wrap result in `BFSOctree`, set `result._animation = animation`, `result.frameCount`, `result.boneCount` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mesh_to_octree(mesh, max_level, grid_dimension):
    min_x = float('inf')
    min_y = float('inf')
    min_z = float('inf')
    max_x = float('-inf')
    max_y = float('-inf')
    max_z = float('-inf')

    for vertex in mesh.vertices:
        min_x = min(min_x, vertex.position.x)
        min_y = min(min_y, vertex.position.y)
        min_z = min(min_z, vertex.position.z)
        max_x = max(max_x, vertex.position.x)
        max_y = max(max_y, vertex.position.y)
        max_z = max(max_z, vertex.position.z)

    dimension = max(max_x - min_x, max_y - min_y, max_z - min_z)
    half_dimension = dimension * 0.5
    center = (
        (max_x - min_x) * 0.5 + min_x,
        (max_y - min_y) * 0.5 + min_y,
        (max_z - min_z) * 0.5 + min_z
    )
    octree_min = (
        center[0] - half_dimension,
        center[1] - half_dimension,
        center[2] - half_dimension
    )
    octree_max = (
        center[0] + half_dimension,
        center[1] + half_dimension,
        center[2] + half_dimension
    )
    result = DynamicOctree(octree_max[0] - octree_min[0])

    for i in range(0, len(mesh.indices), 3):
        v0 = mesh.vertices[mesh.indices[i]]
        v1 = mesh.vertices[mesh.indices[i+1]]
        v2 = mesh.vertices[mesh.indices[i+2]]
        
        tri_bb_min = (
            min(v0.position.x, v1.position.x, v2.position.x),
            min(v0.position.y, v1.position.y, v2.position.y),
            min(v0.position.z, v1.position.z, v2.position.z)
        )
        tri_bb_max = (
            max(v0.position.x, v1.position.x, v2.position.x),
            max(v0.position.y, v1.position.y, v2.position.y),
            max(v0.position.z, v1.position.z, v2.position.z)
        )
        
        traverse(0, 0, 0, 0, None, octree_min, dimension, i, tri_bb_min, tri_bb_max, 0, max_level, result, mesh)

    return result

def traverse(x, y, z, pos, parent, octree_min, grid_dimension, tri_index, tri_bb_min, tri_bb_max, level, max_level, octree, mesh):
    if level == 0:
        for child_pos in range(8):
            child_x = x + (child_pos & 1)
            child_y = y + ((child_pos >> 1) & 1)
            child_z = z + ((child_pos >> 2) & 1)
            traverse(child_x, child_y, child_z, child_pos, None, octree_min, grid_dimension, tri_index, tri_bb_min, tri_bb_max, level + 1, max_level, octree, mesh)
        return

    # Standard triangle-AABB intersection test (not given in sources)
    if not intersects(x, y, z, level, grid_dimension, octree_min, tri_index, tri_bb_min, tri_bb_max):
        return

    new_parent = parent.add_child(pos)
    
    grid_cell_dim = grid_dimension / (1 << level)
    grid_cell_half_dim = grid_cell_dim * 0.5
    
    center = (
        x * grid_cell_dim + grid_cell_half_dim + octree_min[0],
        y * grid_cell_dim + grid_cell_half_dim + octree_min[1],
        z * grid_cell_dim + grid_cell_half_dim + octree_min[2]
    )
    
    v0 = mesh.vertices[mesh.indices[tri_index]]
    v1 = mesh.vertices[mesh.indices[tri_index + 1]]
    v2 = mesh.vertices[mesh.indices[tri_index + 2]]
    
    tri_area = length(cross(v1.position - v0.position, v2.position - v0.position)) * 0.5
    
    u = length(cross(v1.position - center, v2.position - center)) * 0.5
    v = length(cross(v0.position - center, v2.position - center)) * 0.5
    w = length(cross(v0.position - center, v1.position - center)) * 0.5
    
    if u + v + w < new_parent.dist:
        new_parent.dist = u + v + w
        
    tri_area_inv = 1.0 / tri_area
    u *= tri_area_inv
    v *= tri_area_inv
    w *= tri_area_inv
    
    sum_inv = 1.0 / (u + v + w)
    u *= sum_inv
    v *= sum_inv
    w *= sum_inv
    
    new_parent.vd.normal = normalize(u * v0.normal + v * v1.normal + w * v2.normal)
    new_parent.vd.tex_coords = u * v0.tex_coord + v * v1.tex_coord + w * v2.tex_coord
    
    e1 = v1.position - v0.position
    e2 = v2.position - v0.position
    euv1 = v1.tex_coord - v0.tex_coord
    euv2 = v2.tex_coord - v0.tex_coord
    cp = euv1.y * euv2.x - euv1.x * euv2.y
    
    if cp != 0.0:
        new_parent.vd.tangent = normalize(e1 * (-euv2.y) + e2 * euv1.y) / cp
    
    weight(new_parent, v0, v1, v2, u, v, w)
    
    if level < max_level:
        for child_pos in range(8):
            child_x = x + (child_pos & 1)
            child_y = y + ((child_pos >> 1) & 1)
            child_z = z + ((child_pos >> 2) & 1)
            traverse(child_x, child_y, child_z, child_pos, new_parent, octree_min, grid_dimension, tri_index, tri_bb_min, tri_bb_max, level + 1, max_level, octree, mesh)

def weight(node, v0, v1, v2, u, v, w):
    bone_weights = [0.0] * 256
    bone_indices = list(range(256))
    
    vertices = [(v0, u), (v1, v), (v2, w)]
    for vertex, weight_val in vertices:
        for k in range(4):
            bone_weights[vertex.bone_indices[k]] += vertex.bone_weights[k] * weight_val
            
    node.vd.bone_weights = bone_weights
    node.vd.bone_indices = bone_indices

class DynamicOctreeNode:
    def __init__(self, pos):
        self.pos = pos
        self.dist = float('inf')
        self.vd = type('VD', (), {'normal': None, 'tex_coords': None, 'tangent': None, 'bone_weights': None, 'bone_indices': None})()
        self.first_child = None
        self.next_node = None
        self.child_count = 0

    def add_child(self, with_pos):
        if self.child_count == 0:
            self.first_child = DynamicOctreeNode(with_pos)
            self.child_count += 1
            return self.first_child
        current = self.first_child
        prev = None
        while current:
            if with_pos == current.pos:
                return current
            prev = current
            current = current.next_node
        new_child = DynamicOctreeNode(with_pos)
        if prev:
            prev.next_node = new_child
        else:
            self.first_child = new_child
        self.child_count += 1
        return new_child

class DynamicOctree:
    def __init__(self, size):
        self.root = DynamicOctreeNode(0)
        self.size = size
```

### Parameters
* `maxLevel`: Maximum node level/depth (type: `byte`) [S2, unofficial].
* `gridDimension`: Dimension of the octree root cube (type: `double`) [S2, unofficial].
* `pos`: Position of the current node relative to its parent (type: `byte`) [S2, unofficial].
* `x, y, z`: Coordinates within the virtual uniform grid (type: `ushort`) [S2, unofficial].
* `level`: Current tree level/depth (type: `byte`) [S2, unofficial].

### Edge Cases and Pitfalls
* **Uniform Leaf Depth:** The resulting octree must have uniform leaf depth to be compatible with CUDA rendering implementations [S2, unofficial].
* **Tangent Division by Zero:** Tangent computation divides by `cp = euv1.Y*euv2.X - euv1.X*euv2.Y` [S2, unofficial]. If `cp == 0.0f`, the tangent is not computed to avoid division by zero [S2, unofficial].
* **Redundant Normalization:** Barycentric weight normalization uses a two-step scaling (`triArea = 1.0f / triArea` followed by `sum = 1.0f / (u+v+w)`) which is redundant but implemented exactly as described [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S2, unofficial].
* **Memory Complexity:** Proportional to the number of active nodes in the octree [S2, unofficial].
* **Measured Performance:** Not given in the sources [S2, unofficial].
* **Scaling:** Scales with the resolution of the mesh and the max level [S2, unofficial].
* **Strengths:** Retains surface attributes (normals, UVs, tangents) for high-quality rendering [S1, unofficial][S2, unofficial].
* **Limitations:** Requires uniform leaf depth for CUDA compatibility [S2, unofficial].
* **When to Use:** When converting triangle meshes to sparse voxel octrees for rendering with attribute interpolation [S2, unofficial].
* **When Not to Use:** When uniform leaf depth is not required and a simpler uniform voxelization suffices [S2, unofficial].

## Background
* **Origin:** The method is part of the `asvo` (Active Sparse Voxel Octree) library, developed by `ivl` [S2, unofficial].
* **History:** The `asvo` library was used in XNA-based applications for real-time rendering of sparse voxel octrees [S2, unofficial]. The method was designed to support dynamic octree growth and attribute interpolation for rendering purposes [S2, unofficial].
* **Usage:** Used in software rasterizers and CUDA-based volume renderers that require sparse voxel representations with surface attributes [S1, unofficial][S2, unofficial].

## Sources
[S1] xandergos/unity-sparse-voxel-octrees, https://github.com/xandergos/unity-sparse-voxel-octrees, fetched 2026-10-26 (unofficial)
[S2] ivl/asvo, https://github.com/ivl/asvo, fetched 2026-11-05 (unofficial)
