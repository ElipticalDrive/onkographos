# RealityKit Voxel Mesh Generation

Also called: Asynchronous Voxel Mesh Generation, MeshDescriptor voxel mesh, Per-voxel opacity mesh

## Overview
Generates a single `MeshResource` from an array of voxel positions and colors to render ~1M voxels in real time, avoiding the per-entity overhead of instantiating individual `ModelEntity` objects [S2, unofficial]. Unlike [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md) which may imply separate entity management or simpler buffer structures, this method explicitly constructs a unified `MeshDescriptor` with contiguous buffers for positions, normals, UVs, and indices, managed via `RenderMeshPool` for efficient GPU upload and lifecycle management [S1, S2, unofficial].

## How it works
**Inputs:**
- Array of `Voxel` structs containing `position: SIMD3<Float>` and `color: SIMD4<Float>` [S2, unofficial].
- `voxelSize: Float = 1.0` (physical size of each voxel cube along each axis) [S2, unofficial].
- `elSize: Float = 0.05` (spacing/size used in example grid generation, not directly in mesh generation logic) [S2, unofficial].

**Outputs:**
- A single `MeshResource` containing a unified mesh of all voxels [S2, unofficial].
- A `RenderMesh` component attached to an entity, referencing the mesh via `firstBucketId` [S1, unofficial].

**Data Structures:**
- `Voxel`: `position: SIMD3<Float>`, `color: SIMD4<Float>` [S2, unofficial].
- Mesh Buffers (contiguous Swift arrays converted to `MeshBuffer`):
  - `positions: [SIMD3<Float>]`
  - `normals: [SIMD3<Float>]`
  - `textureCoordinates: [SIMD2<Float>]`
  - `primitives: .triangles([UInt32])` [S2, unofficial].
- Vertex count per cube: 8 [S2, unofficial].
- Index count per cube: 36 [S2, unofficial].

**Steps:**
1. **Load Data:** Load voxel grid data from the asset using `assets.read<VoxelGrid>(asset)` [S1, unofficial].
2. **Generate Vertices:** Call `RenderMeshVertex::generate(*grid, vertices)` to produce vertex data [S1, unofficial].
3. **Allocate Pool:** Store generated vertices in a `RenderMeshPool` via `pool.allocate(vertices.data(), vertices.size())` to obtain a `firstBucketId` [S1, unofficial].
4. **Create RenderMesh:** Create a `RenderMesh` component with:
   - `firstBucketId` from step 3.
   - `baseOffset = -size/2.0F`.
   - `boundingBox` with `halfSize = size/2.0F` [S1, unofficial].
5. **Update Handling:** On asset update, deallocate the old render mesh bucket, allocate a new one with updated vertices, update `firstBucketId`, and remove the `LoadRenderVoxels` component [S1, unofficial].
6. **Cleanup:** On `RenderMesh` removal, decrement the asset's reference count; if it reaches zero, deallocate the bucket and erase the state entry [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_mesh(voxels: List[Voxel], voxel_size: float = 1.0) -> MeshResource:
    """
    Generates a single MeshResource from a list of Voxel structs.
    Each voxel is expanded into a full cube with 8 vertices and 36 indices.
    """
    positions = []
    normals = []
    uvs = []
    colors = []
    indices = []
    
    vertex_offset = 0
    vertex_count_per_cube = 8
    index_count_per_cube = 36
    
    # Pre-allocate or append efficiently
    for voxel in voxels:
        # Generate cube geometry for this voxel
        half_size = voxel_size / 2.0
        pos = voxel.position
        
        # Vertices relative to voxel center, then translated
        # Front face (z = +half_size)
        v0 = [pos.x - half_size, pos.y - half_size, pos.z + half_size]
        v1 = [pos.x + half_size, pos.y - half_size, pos.z + half_size]
        v2 = [pos.x + half_size, pos.y + half_size, pos.z + half_size]
        v3 = [pos.x - half_size, pos.y + half_size, pos.z + half_size]
        # Back face (z = -half_size)
        v4 = [pos.x - half_size, pos.y - half_size, pos.z - half_size]
        v5 = [pos.x + half_size, pos.y - half_size, pos.z - half_size]
        v6 = [pos.x + half_size, pos.y + half_size, pos.z - half_size]
        v7 = [pos.x - half_size, pos.y + half_size, pos.z - half_size]
        
        cube_verts = [v0, v1, v2, v3, v4, v5, v6, v7]
        positions.extend(cube_verts)
        
        # Normals: Front(0,0,1), Back(0,0,-1), etc.
        # Front
        normals.extend([[0, 0, 1]] * 4)
        # Back
        normals.extend([[0, 0, -1]] * 4)
        # Right (x=+half_size)
        normals.extend([[1, 0, 0]] * 4)
        # Left (x=-half_size)
        normals.extend([[-1, 0, 0]] * 4)
        # Top (y=+half_size)
        normals.extend([[0, 1, 0]] * 4)
        # Bottom (y=-half_size)
        normals.extend([[0, -1, 0]] * 4)
        
        # UVs: Standard square mapping per face
        # Front
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        # Back
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        # Right
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        # Left
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        # Top
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        # Bottom
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        
        # Colors: Repeat voxel color for all 8 vertices
        colors.extend([voxel.color] * vertex_count_per_cube)
        
        # Indices: 6 faces * 2 triangles * 3 indices = 36 indices
        # Front: 0,1,2, 2,3,0
        # Right: 1,5,6, 6,2,1
        # Back: 5,4,7, 7,6,5
        # Left: 4,0,3, 3,7,4
        # Top: 3,2,6, 6,7,3
        # Bottom: 0,4,5, 5,1,0
        base_indices = [
            0, 1, 2, 2, 3, 0,
            1, 5, 6, 6, 2, 1,
            5, 4, 7, 7, 6, 5,
            4, 0, 3, 3, 7, 4,
            3, 2, 6, 6, 7, 3,
            0, 4, 5, 5, 1, 0
        ]
        indices.extend([idx + vertex_offset for idx in base_indices])
        
        vertex_offset += vertex_count_per_cube

    # Create MeshDescriptor
    descriptor = MeshDescriptor(name="voxels")
    descriptor.positions = MeshBuffer(positions)
    descriptor.normals = MeshBuffer(normals)
    descriptor.textureCoordinates = MeshBuffer(uvs)
    # Note: descriptor.colors is commented out in source, relying on UnlitMaterial blending [S2, unofficial]
    descriptor.primitives = .triangles(indices)
    descriptor.materials = .allFaces(0)
    
    # Generate MeshResource
    mesh = MeshResource.generate(from=[descriptor])
    return mesh
```

**Parameters:**
- `voxelSize: Float = 1.0` [S2, unofficial].
- `elSize: Float = 0.05` [S2, unofficial].

**Edge Cases and Pitfalls:**
- Updating per-voxel opacity requires regenerating the entire `MeshResource` and reassigning it to `entity.model?.mesh` [S2, unofficial].
- The source code comments out `descriptor.colors = MeshBuffer(colors)`, relying instead on `UnlitMaterial` blending with a global opacity, which prevents per-voxel alpha updates from taking effect if colors are not used [S2, unofficial].

## Operating characteristics
- **Time Complexity:** O(N) where N is the number of voxels, as each voxel generates a fixed number of vertices and indices [S2, unofficial].
- **Memory Complexity:** O(N) for storing positions, normals, UVs, and indices [S2, unofficial].
- **Performance:** Capable of rendering ~1M voxels in real time on visionOS 2.5, avoiding the overhead of individual `ModelEntity` instantiation [S2, unofficial].
- **Strengths:** Scalability for large voxel counts; unified draw call [S2, unofficial].
- **Limitations:** Per-voxel opacity updates are inefficient as they require full mesh regeneration [S2, unofficial].

## Background
Originated from a developer's attempt to implement a 3D voxel mesh with per-voxel opacity in RealityKit for visionOS 2.5, finding the standard `ModelEntity` approach unscalable [S2, unofficial]. The method leverages `MeshResource.generate(from:)` with `MeshDescriptor` to create a static mesh [S2, unofficial].

## Sources
[S1] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
[S2] RealityKit voxel mesh using MeshResource from MeshDescriptor and per-voxel opacity, https://stackoverflow.com/questions/79656898/realitykit-voxel-mesh-using-meshresource-from-meshdescriptor-and-per-voxel-opaci, fetched 2026-10-28 (unofficial)
