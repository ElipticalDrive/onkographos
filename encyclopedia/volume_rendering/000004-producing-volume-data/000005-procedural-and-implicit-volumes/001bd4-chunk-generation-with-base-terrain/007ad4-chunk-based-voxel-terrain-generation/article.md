# Chunk-Based Voxel Terrain Generation

Also called: Procedural Voxel Terrain Generation, Procedural voxel placement, Voxel Chunk generation, Voxel Terrain Generation, Voxel Terrain Generation and Rendering, Voxel Terrain Generation via Chunked Noise Sampling, Voxel-Based Terrain

## Overview
Chunk-Based Voxel Terrain Generation is a procedural technique that divides a 3D world into fixed-size cubic chunks and populates each chunk with voxel data by sampling multi-octave noise functions for height and moisture, then applying biome logic and elevation thresholds [S3, unofficial]. It differs from static generation by organizing output into fixed-size chunks for efficient memory management and localized updates, and from pure implicit volumes by explicitly discretizing space into a grid of typed voxels rather than a continuous field [G]. Unlike [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md) which stores 2D height data, or [Voxel Evaluation with AABB Culling](2415-voxel-evaluation-with-aabb-culling.md) which optimizes ray traversal, this method explicitly generates and manages dense voxel grids per chunk [S3, unofficial].

## How it works
**Inputs:**
- World seed (integer) [S3, unofficial].
- Configuration parameters: `world_size` (X/Z extent), `max_elevation`, `water_level`, `equator_temp`, `temp_decay_coeff` [S3, unofficial].
- Chunk coordinates $(C_x, C_y, C_z)$ defining the chunk origin in world space [S3, unofficial].

**Outputs:**
- A chunk data structure containing:
  - `enc`: A `Uint8Array` of Run-Length Encoded (RLE) voxel type data [S3, unofficial].
  - `faces`: A `Map<VoxelID, number[]>` where each entry contains packed face data (x, y, z, voxel_id, direction) [S3, unofficial].
  - `n`: Total face count [S3, unofficial].
  - `is_empty`: Boolean flag [S3, unofficial].

**Data Structures:**
- **Voxel Types:** Enumerated integers (e.g., AIR=0, GRASS=1, STONE=6, WATER=5) [S3, unofficial].
- **Chunk Dimensions:** `CHUNK_SIZE` (default 8) [S3, unofficial]. `CHUNK_LENGTH` = $CHUNK\_SIZE^3$ (512) [S3, unofficial].
- **Face Directions:** Array of 6 unit vectors: $[0,1,0], [0,-1,0], [1,0,0], [-1,0,0], [0,0,1], [0,0,-1]$ [S3, unofficial].
- **Packed Face Data:** Array `[x, y, z, voxel_id, direction_index]` [S3, unofficial].

**Parameters:**
- `CHUNK_SIZE`: 8 [S3, unofficial].
- `VOXEL_SIZE`: 1 meter [S3, unofficial].
- `CHUNK_WORLD_SIZE`: $CHUNK\_SIZE \times VOXEL\_SIZE$ [S3, unofficial].
- `max_elevation`: 255 [S3, unofficial].
- `water_level`: 40 [S3, unofficial].
- `equator_temp`: 1.0 [S3, unofficial].
- `temp_decay_coeff`: 0.1 [S3, unofficial].
- `world_size`: 1000 [S3, unofficial].
- `_chunk_size`: 32 [S4, unofficial].
- `_render_distance`: 256 [S4, unofficial].
- `_cut_off`: -0.75 [S4, unofficial].
- `dimensions`: (64, 40, 64) [S5, unofficial].
- `seed`: 1337 [S5, unofficial].

**Algorithm Steps:**

1. **Initialize Noise Functions:**
   - Create height noise from `seed` [S3, unofficial].
   - Create moisture seed by shuffling `seed` by 10 [S3, unofficial]. Create moisture noise from this seed [S3, unofficial].
   - Create wackiness seed by shuffling moisture seed by 10 [S3, unofficial]. Create wackiness noise from this seed [S3, unofficial].
   - Initialize `OctavedNoise2d` instances:
     - Height: amplitude 1.2, frequency 400.
     - Moisture: amplitude 1.0, frequency 200.
     - Wackiness: amplitude 1.0, frequency 20 [S3, unofficial].

2. **Calculate Chunk-Level Wackiness Factor:**
   - Evaluate wackiness noise at $(C_x/100, C_z/100)$ [S3, unofficial].
   - Map result to exponent `chunk_exp`:
     - If $< 0.2$: `chunk_exp` = 16.
     - If $< 0.4$: `chunk_exp` = 8.
     - If $< 0.6$: `chunk_exp` = 2.
     - If $> 0.8$: `chunk_exp` = 0.5.
     - Else: `chunk_exp` = raw value [S3, unofficial].

3. **Generate Voxel Data:**
   - Allocate `Uint8Array` of size `CHUNK_LENGTH` [S3, unofficial].
   - Iterate $x$ from 0 to $CHUNK\_SIZE-1$, $z$ from 0 to $CHUNK\_SIZE-1$:
     - Calculate world X: $W_x = C_x \times CHUNK\_WORLD\_SIZE + x \times VOXEL\_SIZE$ [S3, unofficial].
     - Calculate world Z: $W_z = C_z \times CHUNK\_WORLD\_SIZE + z \times VOXEL\_SIZE$ [S3, unofficial].
     - Evaluate height noise: $H = \text{height\_noise.eval}(W_x, W_z)$ [S3, unofficial].
     - Calculate terrain height: $genHeight = H^{\text{chunk\_exp}} \times max\_elevation$ [S3, unofficial].
     - Iterate $y$ from 0 to $CHUNK\_SIZE-1$:
       - Calculate world Y: $W_y = C_y \times CHUNK\_WORLD\_SIZE + y \times VOXEL\_SIZE$ [S3, unofficial].
       - Determine voxel type using `determineGeneratedVoxel(genHeight, wackiness, (W_x, W_y, W_z))` [S3, unofficial].
       - Store type in array at index $x + y \times CHUNK\_SIZE + z \times CHUNK\_SIZE^2$ [S3, unofficial].

4. **Determine Voxel Type (`determineGeneratedVoxel`):**
   - **Underwater Check:** If $W_y < water\_level$:
     - If $W_y \ge genHeight$: return WATER [S3, unofficial].
     - If $W_y + 2 \ge genHeight$: return SAND [S3, unofficial].
     - If $W_y + 8 \ge genHeight$: return MUD [S3, unofficial].
     - If $W_y + 14 \ge genHeight$: return SANDSTONE [S3, unofficial].
     - Else: return STONE [S3, unofficial].
   - **Air Check:** If $W_y > genHeight$: return AIR [S3, unofficial].
   - **Biome Logic:**
     - Calculate moisture $M = \text{moisture\_noise.eval}(W_x, W_z)$ [S3, unofficial].
     - Calculate temperature $T$:
       - $eq\_dist = |W_z - world\_size/2|$ [S3, unofficial].
       - $T = \text{clamp}(equator\_temp - eq\_dist \times temp\_decay\_coeff, 0, 1)$ [S3, unofficial].
     - **Desert:** If $M \le 0.3$ and $T \ge 0.7$:
       - If $W_y + 3 \ge genHeight$: return SAND [S3, unofficial].
       - If $W_y + 7 \ge genHeight$: return SANDSTONE [S3, unofficial].
       - Else: return STONE [S3, unofficial].
     - **Tundra:** If $M \le 0.4$ and $T \le 0.3$:
       - If $W_y + 1 \ge genHeight$: return SNOW [S3, unofficial].
       - If $W_y + 6 \ge genHeight$: return PACKED_DIRT [S3, unofficial].
       - Else: return STONE [S3, unofficial].
     - **Jungle/Mushroom:** If $M > 0.7$ and wackiness > 0.7 and $T > 0.7$:
       - If $W_y + 1 \ge genHeight$: return MYCELIUM [S3, unofficial].
       - If $W_y + 7 \ge genHeight$: return DIRT [S3, unofficial].
       - Else: return STONE [S3, unofficial].
     - **Default (Jungle/Forest):**
       - If $W_y + 1 \ge genHeight$: return GRASS [S3, unofficial].
       - If $W_y + 6 \ge genHeight$: return DIRT [S3, unofficial].
       - Else: return STONE [S3, unofficial].

5. **Encode Voxel Data:**
   - Run-length encode the `Uint8Array` of voxel types into `enc` [S3, unofficial].
   - If RLE length is 2 and second element is AIR, flag `is_empty` = true [S3, unofficial].

6. **Identify Visible Faces:**
   - Iterate all voxels in the chunk.
   - For each non-AIR/non-WATER voxel:
     - Check all 6 neighbors (using `FACE_DIRECTIONS`) [S3, unofficial].
     - If neighbor is out-of-bounds (OOB) or is AIR/WATER, the face is visible [S3, unofficial].
     - Pack face data $(x, y, z, \text{voxel\_id}, \text{direction\_index})$ and add to `faces` map keyed by voxel ID [S3, unofficial].

7. **Generate Mesh Geometry:**
   - For each visible face in `faces`:
     - Create 4 vertices (quad corners) [S3, unofficial].
     - Store position, vertex ID (0-3), and packed face data in buffers [S3, unofficial].
     - Generate 2 triangles (6 indices) per face using vertex indices [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
VOXEL_TYPES = {
    'AIR': 0, 'GRASS': 1, 'DIRT': 2, 'PACKED_DIRT': 3, 'SAND': 4,
    'WATER': 5, 'STONE': 6, 'MUD': 7, 'SANDSTONE': 8, 'SNOW': 9,
    'MYCELIUM': 10, 'FERTILE_DIRT': 11, 'GNEISS': 12, 'MARBLE': 13,
    'GABBRO': 14, 'ANDESITE': 15, 'BASALT': 17, 'LAVA': 18,
    'RED_SAND': 19, 'RED_SANDSTONE': 20
}

FACE_DIRECTIONS = [
    [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]
]

def run_length_encode(data):
    if not data: return []
    rle = []
    current_val = data[0]
    count = 1
    for val in data[1:]:
        if val == current_val:
            count += 1
        else:
            rle.append((current_val, count))
            current_val = val
            count = 1
    rle.append((current_val, count))
    return rle

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def generate_chunk(chunk_coords, config, noise_functions):
    CHUNK_SIZE = 8
    CHUNK_LENGTH = CHUNK_SIZE ** 3
    VOXEL_SIZE = 1
    CHUNK_WORLD_SIZE = CHUNK_SIZE * VOXEL_SIZE
    
    # Step 2: Calculate Chunk-Level Wackiness
    wackiness_val = noise_functions['wackiness'].eval(chunk_coords.x / 100, chunk_coords.z / 100)
    if wackiness_val < 0.2:
        chunk_exp = 16
    elif wackiness_val < 0.4:
        chunk_exp = 8
    elif wackiness_val < 0.6:
        chunk_exp = 2
    elif wackiness_val > 0.8:
        chunk_exp = 0.5
    else:
        chunk_exp = wackiness_val

    # Step 3: Generate Voxel Data
    voxel_data = [0] * CHUNK_LENGTH
    for x in range(CHUNK_SIZE):
        world_x = chunk_coords.x * CHUNK_WORLD_SIZE + x * VOXEL_SIZE
        for z in range(CHUNK_SIZE):
            world_z = chunk_coords.z * CHUNK_WORLD_SIZE + z * VOXEL_SIZE
            height_noise_val = noise_functions['height'].eval(world_x, world_z)
            gen_height = (height_noise_val ** chunk_exp) * config['max_elevation']
            
            for y in range(CHUNK_SIZE):
                world_y = chunk_coords.y * CHUNK_WORLD_SIZE + y * VOXEL_SIZE
                voxel_type = determine_voxel_type(gen_height, wackiness_val, world_x, world_y, world_z, config, noise_functions)
                index = x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE
                voxel_data[index] = voxel_type

    # Step 5: Encode
    enc = run_length_encode(voxel_data)
    is_empty = len(enc) == 2 and enc[1][0] == VOXEL_TYPES['AIR']

    # Step 6: Identify Visible Faces
    faces = {}
    for x in range(CHUNK_SIZE):
        for y in range(CHUNK_SIZE):
            for z in range(CHUNK_SIZE):
                voxel_type = voxel_data[x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE]
                if voxel_type in [VOXEL_TYPES['AIR'], VOXEL_TYPES['WATER']]:
                    continue
                
                for dir_idx, (dx, dy, dz) in enumerate(FACE_DIRECTIONS):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    is_visible = False
                    if 0 <= nx < CHUNK_SIZE and 0 <= ny < CHUNK_SIZE and 0 <= nz < CHUNK_SIZE:
                        neighbor_type = voxel_data[nx + ny * CHUNK_SIZE + nz * CHUNK_SIZE * CHUNK_SIZE]
                        if neighbor_type in [VOXEL_TYPES['AIR'], VOXEL_TYPES['WATER']]:
                            is_visible = True
                    else:
                        is_visible = True # OOB is visible
                    
                    if is_visible:
                        voxel_id = x + y * CHUNK_SIZE + z * CHUNK_SIZE * CHUNK_SIZE
                        packed_data = [x, y, z, voxel_id, dir_idx]
                        if voxel_id not in faces:
                            faces[voxel_id] = []
                        faces[voxel_id].append(packed_data)

    return {
        'enc': enc,
        'faces': faces,
        'n': sum(len(v) for v in faces.values()),
        'is_empty': is_empty
    }

def determine_voxel_type(gen_height, wackiness, wx, wy, wz, config, noise_functions):
    water_level = config['water_level']
    world_size = config['world_size']
    equator_temp = config['equator_temp']
    temp_decay = config['temp_decay_coeff']
    
    # Underwater
    if wy < water_level:
        if wy >= gen_height: return VOXEL_TYPES['WATER']
        if wy + 2 >= gen_height: return VOXEL_TYPES['SAND']
        if wy + 8 >= gen_height: return VOXEL_TYPES['MUD']
        if wy + 14 >= gen_height: return VOXEL_TYPES['SANDSTONE']
        return VOXEL_TYPES['STONE']
    
    # Air
    if wy > gen_height: return VOXEL_TYPES['AIR']
    
    # Biome
    moisture = noise_functions['moisture'].eval(wx, wz)
    eq_dist = abs(wz - world_size / 2)
    temperature = clamp(equator_temp - eq_dist * temp_decay, 0, 1)
    
    # Desert
    if moisture <= 0.3 and temperature >= 0.7:
        if wy + 3 >= gen_height: return VOXEL_TYPES['SAND']
        if wy + 7 >= gen_height: return VOXEL_TYPES['SANDSTONE']
        return VOXEL_TYPES['STONE']
    
    # Tundra
    if moisture <= 0.4 and temperature <= 0.3:
        if wy + 1 >= gen_height: return VOXEL_TYPES['SNOW']
        if wy + 6 >= gen_height: return VOXEL_TYPES['PACKED_DIRT']
        return VOXEL_TYPES['STONE']
    
    # Jungle/Mushroom
    if moisture > 0.7 and wackiness > 0.7 and temperature > 0.7:
        if wy + 1 >= gen_height: return VOXEL_TYPES['MYCELIUM']
        if wy + 7 >= gen_height: return VOXEL_TYPES['DIRT']
        return VOXEL_TYPES['STONE']
    
    # Default
    if wy + 1 >= gen_height: return VOXEL_TYPES['GRASS']
    if wy + 6 >= gen_height: return VOXEL_TYPES['DIRT']
    return VOXEL_TYPES['STONE']
```

**Edge Cases and Pitfalls:**
- Neighbor boundary check: When checking neighbors for visibility, if the neighbor coordinate is outside the chunk bounds (0 to $CHUNK\_SIZE-1$), the face is considered visible (exposed to void/other chunk) [S3, unofficial].
- Water visibility: Faces adjacent to WATER voxels are rendered, treating water as transparent/empty for culling purposes [S3, unofficial].
- Thread safety: `last_loading_position` must not be replaced by `loading_threshold.global_position` because it is read by worker threads; doing so causes runtime errors [S4, unofficial].
- Stale chunk processing: If the player moves during chunk generation, the thread must immediately return to avoid generating a mismatched set of chunks [S4, unofficial].

## Subtopics

### [Chunk-based Voxel World Generation](4832-chunk-based-voxel-world-generation.md)
Chunk-based Voxel World Generation is a procedural technique that constructs a 3D voxel world by sampling 3D noise functions to determine block density and height, then filtering these values against thresholds to place solid blocks. It differs from static generation by organizing the output into fixed-size chunks, enabling efficient memory management and localized updates, and from pure implicit volumes by explicitly discretizing the space into a grid of binary or typed voxels rather than a continuous field [G].

### [Dense Voxel Terrain Generation](16749-dense-voxel-terrain-generation.md)
Dense Voxel Terrain Generation is a GPU-accelerated technique that produces a dense 3D voxel grid representing terrain by evaluating mathematical functions to determine if each voxel is empty or full. It differs from sparse or chunk-based storage methods by allocating a contiguous array for every voxel in the chunk, enabling simple linear indexing and direct compute shader dispatch, at the cost of higher memory usage for large volumes.

### Polyhedral Voxel Construction
A method to construct voxel landscapes by defining 3D polyhedral shapes and determining which grid points fall within those volumes using point-in-polyhedron algorithms [S6, unofficial]. For every point in the local region of the world grid, apply a 3D point-in-polyhedron method (most often point-in-convex-hull) [S6, unofficial]. If a point falls within the volume, set that grid cell as 'present' (a voxel) [S6, unofficial]. Repeat for additional shapes to form the terrain [S6, unofficial].

### Voxel Terrain
Stores terrain data in a 3D grid. To render, either use a ray tracer or compute a mesh using algorithms like marching cubes [S7, unofficial]. Neighboring voxels are not independent for mesh generation, shaders are more complicated, and high LOD rendering can be very slow [S7, unofficial]. Uses lots of memory, often impractical to load into VRAM, requiring smaller textures to compensate [S7, unofficial]. Mesh generation from voxels (e.g., marching cubes) can produce artifacts [S7, unofficial]. Compared to heightmaps, voxels use the most storage per meaningful surface detail, even with compression like sparse octrees [S7, unofficial].

## Operating characteristics
- **Time Complexity:** $O(C^3)$ per chunk for generation and face culling, where $C$ is `CHUNK_SIZE` [G]. Noise evaluation is $O(1)$ per voxel. RLE encoding is $O(C^3)$ [S3, unofficial].
- **Memory Complexity:** $O(C^3)$ for voxel data [G]. RLE compression reduces this for homogeneous chunks [S3, unofficial]. Face data scales with surface area $O(C^2)$ [G].
- **Measured Performance:** Implemented in WebGL using 8x8x8 chunks [S3, unofficial]. Godot C++ extension uses 32x32x32 chunks with background threads and distance-sorted processing to maintain frame rates during player movement [S4, unofficial].
- **Strengths:** Localized updates allow efficient memory management. RLE compression reduces storage for large empty or uniform areas [S3, unofficial]. Face culling reduces vertex count significantly compared to naive meshing [S3, unofficial].
- **Limitations:** Chunk boundaries can cause visual seams if noise is not continuous across chunk borders. Water visibility treats water as transparent/empty for culling, which may not be desired for opaque water rendering [S3, unofficial]. Thread safety requires careful management of player position updates to avoid stale chunk generation [S4, unofficial].
- **When to use:** Real-time procedural terrain generation where memory efficiency and dynamic loading are critical. Suitable for voxel-based games with large worlds [S3, S4, unofficial].
- **When not to use:** When continuous surface rendering (e.g., marching cubes) is required without voxel discretization [S6, unofficial]. When high-frequency detail across large areas is needed without chunking artifacts [S6, unofficial].

## Background
Originating from procedural generation techniques in voxel-based games, this method was implemented in web-based WebGL environments [S3, unofficial] and Godot engine C++ extensions [S4, unofficial] around 2025-2026. It builds on the concept of chunked terrain management to handle infinite or large worlds efficiently. The use of octaved noise for height and separate noise for moisture/wackiness allows for diverse biome generation. The technique is used in real-time procedural terrain loading plugins [S4, unofficial].

## Sources
[S1] gera310/Godot4.6-voxel-with-Csharp-and-GDScript, https://github.com/gera310/Godot4.6-voxel-with-Csharp-and-GDScript, fetched 2026-10-26 (unofficial)
[S2] Voxel Terrain, https://users.soe.ucsc.edu/~pang/160/f09/projects/proj/jstockfo/index.htm, fetched 2026-10-30 (unofficial)
[S3] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
[S4] Ry645/voxel-terrain-plugin, https://github.com/Ry645/voxel-terrain-plugin, fetched 2026-10-27 (unofficial)
[S5] Rabidus4k/UnityVoxelTerrain, https://github.com/Rabidus4k/UnityVoxelTerrain, fetched 2026-10-28 (unofficial)
[S6] How are voxel terrain engines made?, https://gamedev.stackexchange.com/questions/16563/how-are-voxel-terrain-engines-made, fetched 2026-10-27 (unofficial)
[S7] Heightmap, Voxel, Polygon (geometry) terrains, https://gamedev.stackexchange.com/questions/15573/heightmap-voxel-polygon-geometry-terrains, fetched 2026-10-26 (unofficial)
