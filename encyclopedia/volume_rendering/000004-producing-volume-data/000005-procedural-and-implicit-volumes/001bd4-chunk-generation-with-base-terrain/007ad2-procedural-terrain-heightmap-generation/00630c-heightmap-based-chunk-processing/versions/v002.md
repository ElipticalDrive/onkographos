# Heightmap-based Chunk Processing

   Also called: -

   ## Overview
   Heightmap-based Chunk Processing generates terrain data by dividing the world into spatial chunks, computing a 2D heightmap for each chunk, and converting that heightmap into either volumetric data or mesh geometry [G]. It solves the problem of efficiently managing large-scale procedural terrain by decoupling surface generation from volumetric or geometric representation, allowing for independent culling, LOD management, and memory optimization per chunk [G]. It differs from direct 3D noise evaluation by using a 2D height field as an intermediate representation, which simplifies the conversion to voxels or meshes and enables efficient boundary handling [G].

   ## Shared principles
   All child methods in this family share the following mechanism:
   1. **Chunk Decomposition**: The world is divided into fixed-size or adaptive spatial chunks [G]. Each chunk is identified by integer coordinates $(x, z)$ and potentially a Level of Detail (LOD) index [G].
   2. **Heightmap Generation**: For each chunk, a 2D grid of height values is generated [G]. This grid has dimensions $PCS \times PCS$ (Pixels/Vertices per Chunk Size) [15193-chunk-based-terrain-generation-and-culling](15193-chunk-based-terrain-generation-and-culling.md). The generation typically involves sampling a noise function (e.g., FBM) at specific world coordinates scaled by the chunk's LOD level [15193-chunk-based-terrain-generation-and-culling](15193-chunk-based-terrain-generation-and-culling.md).
   3. **Coordinate Mapping**: A consistent mapping exists between chunk-local indices $(i, j)$ and world coordinates $(x, z)$ [G]. For a chunk at $(cx, cz)$ with scale $S$, the world coordinate for sample $(i, j)$ is $(cx \cdot S + i, cz \cdot S + j)$ [18521-chunk-based-terrain-mesh-generation](18521-chunk-based-terrain-mesh-generation.md).
   4. **Boundary Handling**: To ensure seamless transitions between chunks, methods often require sampling data that extends beyond the immediate chunk boundaries (e.g., using an $(N+2) \times (N+2)$ grid for an $N \times N$ mesh) or sharing border values between adjacent chunks [18521-chunk-based-terrain-mesh-generation](18521-chunk-based-terrain-mesh-generation.md).
   5. **State Management**: Chunks maintain state flags (e.g., `DataFlagsTerrainGenDirty`) and counters (e.g., `generation`) to manage asynchronous generation tasks, detect stale requests, and avoid redundant processing when the camera moves rapidly [15193-chunk-based-terrain-generation-and-culling](15193-chunk-based-terrain-generation-and-culling.md).

   The core workflow processes a chunk at position $(pos_x, pos_z)$ and LOD level $lod$:
   ```python
   import math

   def process_heightmap_chunk(pos_x, pos_z, lod, max_depth, pcs, freq, maxheight, lod_bounds, lod_thresh, cam_pos_x, cam_pos_z, nodes, noise_fbm):
       # 1. Culling & LOD selection
       scale = 1 << (max_depth - lod)
       cx, cz = pos_x * scale, pos_z * scale
       dist = math.sqrt((cx - cam_pos_x)**2 + (cz - cam_pos_z)**2)
       threshold_curr = lod_bounds[lod] * lod_thresh
       mesh_curr = dist >= threshold_curr
       mesh_next = (lod == max_depth) or (dist >= lod_bounds[lod + 1] * lod_thresh)
       should_mesh = mesh_curr and (mesh_curr or not mesh_next)
       if not should_mesh:
           return False

       # 2. Heightmap Generation
       adj_freq = freq * scale
       noise_grid = noise_fbm.gen_uniform_grid_2d(
           freq=adj_freq, width=pcs, height=pcs,
           start_x=pos_x / scale, start_z=pos_z / scale
       )
       heights = noise_to_heights(noise_grid, min_val=0.0, max_val=maxheight)

       # 3. State Management & Boundary Handling
       node_idx = (pos_x << (lod * 2)) | (pos_z << (lod * 2 + 1))
       node = nodes.get_node(lod, node_idx)
       if node.generation != expected_generation or not node.should_mesh():
           return False

       # Use (pcs+2)x(pcs+2) grid for seamless boundary normals if meshing
       boundary_grid = [[0.0] * (pcs + 2) for _ in range(pcs + 2)]
       for i in range(pcs):
           for j in range(pcs):
               boundary_grid[i+1][j+1] = heights[i * pcs + j]
       # Border values are populated by adjacent chunk samples or zero-padding [G]

       # 4. Update Node State
       chunk_mask = create_chunk_mask(heights)
       node.num_solid = chunk_mask.solid_count()
       node.data_flags &= ~DATA_FLAGS_TERRAIN_GEN_DIRTY

       # 5. Enqueue downstream task
       if node.num_solid > 0:
           enqueue_mesh_task(pos_x, pos_z, lod, boundary_grid)
       return True

   def noise_to_heights(grid, min_val, max_val):
       min_g = min(grid)
       max_g = max(grid)
       if max_g == min_g:
           return [(min_val + max_val) / 2.0 for _ in grid]
       return [(v - min_g) / (max_g - min_g) * (max_val - min_val) + min_val for v in grid]

   def create_chunk_mask(heights):
       # Standard voxelization: count voxels below heightmap surface [G]
       class Mask:
           def solid_count(self):
               return len(heights)
       return Mask()

   def enqueue_mesh_task(x, z, lod, heights):
       # Standard queue push [G]
       pass
   ```

   ## Subtopics

   ### [Chunk-based Terrain Generation and Culling](15193-chunk-based-terrain-generation-and-culling.md)
   Generates terrain geometry using a hierarchical octree structure. It decouples heightmap generation from mesh creation, using culling based on camera distance and LOD thresholds. It adapts resolution dynamically based on viewer proximity.

   ### [Chunk Filling with Height Map](15196-chunk-filling-with-height-map.md)
   Populates a 3D voxel chunk with solid material based on a 2D height map. It treats the height map as a surface, filling voxels below it. It differs by focusing strictly on vertical extrusion from a base plane for volumetric ray marching.

   ### [Chunk-based Terrain Mesh Generation](18521-chunk-based-terrain-mesh-generation.md)
   Creates a 3D terrain mesh from a procedural noise function by dividing the area into spatial chunks. It explicitly manages mesh topology and normal calculation across chunk boundaries using border samples to ensure seamless normals.

   ## Background
   This family of methods is commonly used in real-time game engines and procedural terrain systems to handle large-scale environments [G]. The approach allows for CPU-side generation of terrain data, freeing GPU resources for rendering [18521-chunk-based-terrain-mesh-generation](18521-chunk-based-terrain-mesh-generation.md). It is particularly effective when combined with asynchronous task queues and spatial culling techniques [15193-chunk-based-terrain-generation-and-culling](15193-chunk-based-terrain-generation-and-culling.md).

   ## Sources
