# Greedy Meshing / Face Culling

Also called: Face culling meshing, Greedy Meshing (implied by batching), Hidden Surface Removal (Face Culling)

## Overview
Greedy Meshing / Face Culling is a surface extraction technique that generates a static triangle mesh for a voxel chunk by iterating through occupied voxel positions and emitting geometry only for faces adjacent to empty space or transparent blocks [S1, S2, S3, S7, unofficial]. It solves the problem of excessive triangle counts in naive voxel rendering by excluding internal faces occluded by solid neighbors [S2, S3, unofficial].

## How it works
The method operates on a voxel chunk of configurable dimensions [S2, S8, unofficial]. It iterates through every voxel in the chunk, determines which of its six faces are exposed to air or non-solid blocks, and emits a quad for each exposed face [S5, S7, unofficial].

**Inputs and Outputs:**
- **Input:** A voxel grid (boolean or material ID) representing the chunk content [S5, S7, unofficial].
- **Output:** A list of quads (or triangles), each defined by position, normal, and optionally UV coordinates and color [S5, S7, S8, unofficial].

**Data Structures:**
- **Voxel Grid:** A 3D array or hash map mapping coordinates $(x, y, z)$ to block presence or material ID [S7, S8, unofficial].
- **Vertex Buffer:** An interleaved array of floats. Each vertex consists of 6 floats: 3 for position $(x, y, z)$ and 3 for normal $(n_x, n_y, n_z)$ [S8, unofficial].
- **Index Buffer:** An array of unsigned integers. Indices are 0-based relative to the start of a quad's 4 vertices, typically using the pattern $\{0, 1, 2, 2, 3, 0\}$ to form two triangles [S8, unofficial].

**Parameters:**
- `chunk_dims`: Tuple $(D_x, D_y, D_z)$ defining the chunk size. Typical values are $16 \times 16 \times 16$ or $32 \times 32 \times 32$ [S2, S8, unofficial].
- `block_size`: Float, scale factor for vertex positions. Default is $1.0$ [G].
- `boundary_policy`: String, `"air"` (default) or `"solid"`. Determines how out-of-bounds neighbors are treated [G].

**Steps:**
1. **Initialization:** Initialize empty vertex and index buffers [S8, unofficial].
2. **Iteration:** Loop through each voxel coordinate $(x, y, z)$ in the chunk [S5, S8, unofficial]. If the voxel is empty (or transparent, depending on policy), skip it [S5, S8, unofficial].
3. **Neighbor Check:** For each of the 6 faces (Front, Back, Left, Right, Top, Bottom), check the neighbor voxel in the direction of the face normal [S1, S5, S7, unofficial].
   - The neighbor coordinates are calculated as:
     $$
     \begin{aligned}
     \text{Front: } & (x, y, z+1) \\
     \text{Back: } & (x, y, z-1) \\
     \text{Left: } & (x-1, y, z) \\
     \text{Right: } & (x+1, y, z) \\
     \text{Bottom: } & (x, y-1, z) \\
     \text{Top: } & (x, y+1, z)
     \end{aligned}
     $$
   - A face is **exposed** if the neighbor is out of bounds (boundary check) or if the neighbor is empty/transparent [S1, S2, S5, S7, unofficial].
   - Boundary handling: If a neighbor coordinate is outside the chunk bounds, it is treated as empty (exposed) by default, or solid depending on `boundary_policy` [G].
4. **Geometry Emission:** If a face is exposed, emit a quad [S8, unofficial].
   - **Vertices:** Generate 4 vertices for the face. The position of each vertex is the voxel position plus an offset [S7, S8, unofficial]. For a face with normal $\mathbf{n}$, the vertices are located at the corners of the unit square centered on the face [S7, S8, unofficial].
     - Example for Front face ($z+1$): Vertices at $(x, y, z+1)$ with offsets $(\pm 0.5, \pm 0.5, 0)$ relative to the face center [S7, S8, unofficial].
     - Normals are hardcoded per face: $\mathbf{n}_{front}=(0,0,1)$, $\mathbf{n}_{back}=(0,0,-1)$, etc. [S7, S8, unofficial].
   - **Indices:** Append the 6 indices for the two triangles to the index buffer. The indices are relative to the 4 vertices just added [S8, unofficial].
   - **UVs/Colors:** If texture mapping is required, compute UVs based on the face texture index and atlas dimensions [S5, unofficial].
     $$
     u_{off} = (tex\_idx \mod cols) \times (1.0 / cols), \quad v_{off} = \lfloor tex\_idx / cols \rfloor \times (1.0 / rows)
     $$
     [S5, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def face_culling_meshing(voxel_grid, chunk_dims, block_size=1.0, boundary_policy="air"):
    """
    voxel_grid: dict or 3D array mapping (x, y, z) -> bool (True if solid)
    chunk_dims: tuple (Dx, Dy, Dz)
    block_size: float, scale factor for vertex positions
    boundary_policy: "air" (out-of-bounds is empty) or "solid"
    """
    vertices = []  # List of (x, y, z, nx, ny, nz)
    indices = []   # List of int
    vertex_count = 0
    
    # Face definitions: (normal, vertex_offsets)
    # Offsets are relative to the voxel center (0,0,0) for the face plane
    # Each face has 4 vertices in counter-clockwise order when viewed from outside
    faces = [
        # Front (Z+)
        {"normal": (0, 0, 1), "verts": [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]},
        # Back (Z-)
        {"normal": (0, 0, -1), "verts": [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]},
        # Right (X+)
        {"normal": (1, 0, 0), "verts": [(0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5)]},
        # Left (X-)
        {"normal": (-1, 0, 0), "verts": [(-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5), (-0.5, -0.5, -0.5)]},
        # Top (Y+)
        {"normal": (0, 1, 0), "verts": [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]},
        # Bottom (Y-)
        {"normal": (0, -1, 0), "verts": [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]}
    ]
    
    Dx, Dy, Dz = chunk_dims
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                # Check if voxel is solid
                is_solid = voxel_grid.get((x, y, z), False) if isinstance(voxel_grid, dict) else (x < len(voxel_grid) and y < len(voxel_grid[0]) and z < len(voxel_grid[0][0]) and voxel_grid[x][y][z])
                if not is_solid:
                    continue
                
                for face in faces:
                    nx, ny, nz = face["normal"]
                    
                    # Calculate neighbor coordinates
                    nb_x = x + nx
                    nb_y = y + ny
                    nb_z = z + nz
                    
                    # Check if neighbor is exposed
                    exposed = False
                    if boundary_policy == "air":
                        # Out of bounds is considered air (exposed) [S1, S8, unofficial]
                        if not (0 <= nb_x < Dx and 0 <= nb_y < Dy and 0 <= nb_z < Dz):
                            exposed = True
                        elif not voxel_grid.get((nb_x, nb_y, nb_z), False) if isinstance(voxel_grid, dict) else not voxel_grid[nb_x][nb_y][nb_z]:
                            exposed = True
                    else: # solid
                        # Out of bounds is considered solid (not exposed)
                        if 0 <= nb_x < Dx and 0 <= nb_y < Dy and 0 <= nb_z < Dz:
                            if not voxel_grid.get((nb_x, nb_y, nb_z), False) if isinstance(voxel_grid, dict) else not voxel_grid[nb_x][nb_y][nb_z]:
                                exposed = True
                        else:
                            exposed = False
                    
                    if exposed:
                        # Emit 4 vertices [S8, unofficial]
                        for vx, vy, vz in face["verts"]:
                            # Absolute position scaled by block_size
                            ax, ay, az = (x + vx) * block_size, (y + vy) * block_size, (z + vz) * block_size
                            vertices.append((ax, ay, az, nx, ny, nz))
                        
                        # Emit 2 triangles (indices 0,1,2 and 2,3,0) [S8, unofficial]
                        indices.extend([vertex_count, vertex_count + 1, vertex_count + 2])
                        indices.extend([vertex_count + 2, vertex_count + 3, vertex_count])
                        vertex_count += 4
                        
    return vertices, indices
```

## Subtopics

### [Visible Block Face Meshing](4919-visible-block-face-meshing.md)
Visible Block Face Meshing is a surface extraction technique that generates a static triangle mesh for a voxel chunk by iterating through occupied voxel positions and emitting geometry only for faces that are adjacent to empty space or transparent blocks. It differs from its parent method, Voxel Chunk Mesh Generation (Face Culling), by explicitly handling cross-chunk boundary visibility checks to ensure global consistency, and it differs from Greedy Meshing by not merging adjacent coplanar faces into larger quads. This approach reduces vertex count and draw calls compared to naive voxel rendering by excluding internal faces.

### [Voxel Mesh Synthesis](5424-voxel-mesh-synthesis.md)
Voxel Mesh Synthesis is a post-processing step that converts validated leaf voxels from an octree into standard 3D cube meshes for export. It serves as a bridge between volumetric data structures and standard polygonal formats like Wavefront .obj.

### [Chunk Mesh Generation](8755-chunk-mesh-generation.md)
Chunk Mesh Generation converts a 3D voxel grid into a GPU-renderable triangle mesh by iterating through voxel blocks and generating geometry only for faces where a block is opaque and its immediate neighbor is transparent or out-of-bounds. This method reduces vertex count and draw calls by culling interior faces, serving as the foundational geometry optimization for blocky terrain in voxel engines. It differs from standard Marching Cubes by generating axis-aligned quads for cube faces rather than interpolating vertices on edges, making it simpler and faster for blocky terrain but incapable of representing curved surfaces. It differs from Instancing by scaling better with large numbers of blocks and initializing faster at large scales, though it is harder to modify individual blocks without regenerating the entire chunk.

### [Chunk Loading and Mesh Generation](8774-chunk-loading-and-mesh-generation.md)
This method manages the lifecycle of voxel chunk geometry by loading chunk data, generating its mesh, and caching GPU resources for rendering. It solves the problem of efficiently updating visible geometry when chunks are first accessed or when their content changes, ensuring only non-empty chunks are rendered. It builds on [Greedy Meshing / Face Culling](8783-greedy-meshing-face-culling.md) for triangle generation.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the chunk. Each voxel is processed once, and 6 neighbor checks are performed [S3, S5, S7, unofficial].
- **Memory Complexity:** $O(F)$ where $F$ is the number of exposed faces. In the worst case (all faces exposed), $F = 6N$, but typically $F \ll 6N$ for solid volumes [S2, S7, unofficial].
- **Performance:** Significantly reduces triangle count compared to rendering every voxel as a cube. Batching chunks is superior to creating individual meshes per block because individual blocks generate massive overhead [S2, unofficial].
- **Strengths:** Simple to implement, fast for static chunks, reduces draw calls by grouping vertices into a single mesh per chunk [S2, unofficial].
- **Limitations:** Does not merge coplanar faces, leading to higher vertex counts than greedy meshing. Regenerating the mesh every frame causes severe performance drops; updates should only occur when block data changes [S2, unofficial].
- **When to use:** Static or semi-static voxel environments where chunk updates are infrequent [S2, unofficial].
- **When not to use:** Highly dynamic environments requiring per-frame mesh updates, or when maximum vertex reduction is required (use Greedy Meshing instead) [S2, unofficial].

## Background
The technique is often implemented as part of chunk-based rendering systems where geometry is generated asynchronously to avoid impacting frame rendering times [S2, unofficial]. Early implementations used simple neighbor checks to cull hidden faces [S1, S3, unofficial].

## Sources
[S1] Show HN: Basic voxel engine in WebGL/JavaScript with full source, https://github.com/Lallassu/vox2, fetched 2026-10-26 (unofficial)
[S2] How to do face culling in a voxel game using Java and LWJGL, https://stackoverflow.com/questions/77870072/how-to-do-face-culling-in-a-voxel-game-using-java-and-lwjgl, fetched 2026-10-26 (unofficial)
[S3] How can I draw multiple(10000) cubes in the bevy game engine for my 3D voxel game?, https://stackoverflow.com/questions/66609344/how-can-i-draw-multiple10000-cubes-in-the-bevy-game-engine-for-my-3d-voxel-gam, fetched 2026-10-26 (unofficial)
[S4] 3D-Mesh-Voxelizer - GitHub, https://github.com/Talkative-Banana/3D-Mesh-Voxelizer, fetched 2026-10-26 (unofficial)
[S5] Linirby/HelloVoxel, https://github.com/Linirby/HelloVoxel, fetched 2026-10-27 (unofficial)
[S6] nnarain/VoxelEngine, https://github.com/nnarain/VoxelEngine, fetched 2026-10-27 (unofficial)
[S7] Ry645/voxel-terrain-plugin, https://github.com/Ry645/voxel-terrain-plugin, fetched 2026-10-27 (unofficial)
[S8] FredrikErikJohansson/Proccraft, https://github.com/FredrikErikJohansson/Proccraft, fetched 2026-10-27 (unofficial)
