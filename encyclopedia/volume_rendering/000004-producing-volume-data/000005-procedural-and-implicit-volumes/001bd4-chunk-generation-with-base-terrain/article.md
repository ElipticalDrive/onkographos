# Chunk Generation with Base Terrain

Also called: Procedural Chunk Generation

## Overview
Chunk Generation with Base Terrain is a procedural technique that automatically populates voxel data for a new chunk upon creation or access, typically initializing the volume with a simple geometric primitive such as a flat platform [S1, unofficial]. It differs from [Procedural Noise Functions](1799-procedural-noise-functions.md) by not relying on stochastic scalar fields for the base structure, and from [Implicit Field Composition](2652-implicit-field-composition.md) by explicitly discretizing the space into a dense voxel grid rather than evaluating a continuous field on the fly [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Chunk position $(C_x, C_y, C_z)$ in chunk coordinates; Chunk dimensions $(W, H, D)$ (typically $32 \times 32 \times 32$); Base terrain parameters (e.g., base height $Y_{base}$, material type) [S1, unofficial].
*   **Output:** A populated 3D array of voxels representing the chunk [S1, unofficial].

**Data Structures:**
The core data structure is a 3D array of voxel types [S1, unofficial].
*   `voxels`: A 3D array of size $W \times H \times D$ [S1, unofficial].
*   Layout: `voxels[y][z][x]` [S1, unofficial].
*   Voxel Type: An enumeration representing material (e.g., `VoxelKind::Air`, `VoxelKind::Dirt`) [S1, unofficial].

**Steps:**
1.  **Check Existence:** Determine if the chunk at position $C$ already exists in the world storage [S1, unofficial].
2.  **Initialize Volume:** Create a new 3D array of size $W \times H \times D$ initialized to `Air` [S1, unofficial].
3.  **Apply Base Terrain:** Iterate through the voxel coordinates to apply the base terrain geometry [S1, unofficial].
    *   For a flat platform at chunk Y-coordinate $C_y = 0$:
        *   Iterate $z$ from $0$ to $W-1$.
        *   Iterate $x$ from $0$ to $W-1$.
        *   Set `voxels[0][z][x]` to the base material (e.g., `Dirt`) [S1, unofficial].
4.  **Store Chunk:** Insert the new chunk (with its voxel array) into the world's chunk map using $C$ as the key [S1, unofficial].
5.  **Return:** Return a reference to the newly created or existing chunk [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from enum import Enum
from typing import List, Tuple

class VoxelKind(Enum):
    AIR = 0
    DIRT = 1

class Vec3i:
    def __init__(self, x: int, y: int, z: int):
        self.x, self.y, self.z = x, y, z
    def __hash__(self): return hash((self.x, self.y, self.z))
    def __eq__(self, other): return self.x == other.x and self.y == other.y and self.z == other.z

class Chunk:
    def __init__(self, position: Vec3i, voxels: List[List[List[VoxelKind]]]):
        self.position = position
        self.voxels = voxels
        self.mesh = None

class World:
    def __init__(self):
        self.chunks: dict[Tuple[int, int, int], Chunk] = {}

def get_or_create_chunk(world: World, chunk_pos: Vec3i, chunk_size: int = 32) -> Chunk:
    """
    Generates a chunk with a base terrain (flat platform at y=0 for chunk y=0)
    if it does not already exist.
    """
    key = (chunk_pos.x, chunk_pos.y, chunk_pos.z)
    if key in world.chunks:
        return world.chunks[key]

    # Initialize 3D voxel array with Air: [y][z][x]
    voxels = [[[VoxelKind.AIR for _ in range(chunk_size)]
               for _ in range(chunk_size)]
              for _ in range(chunk_size)]

    # Apply base terrain: Flat platform at y=0 if chunk y is 0
    if chunk_pos.y == 0:
        for z in range(chunk_size):
            for x in range(chunk_size):
                voxels[0][z][x] = VoxelKind.DIRT

    new_chunk = Chunk(position=chunk_pos, voxels=voxels)
    world.chunks[key] = new_chunk
    return new_chunk
```

**Parameters:**
*   `chunk_size`: The dimension of the cubic chunk (e.g., 32) [S1, unofficial].
*   `base_material`: The voxel type for the base terrain (e.g., Dirt) [S1, unofficial].
*   `base_height_y`: The Y-level of the base terrain within the chunk (e.g., 0) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Empty World:** If no render distance loop is implemented, chunks are only generated when explicitly accessed or modified, leading to an empty visual world [S1, unofficial].
*   **Camera Chunk Calculation:** Determining which chunk the camera occupies requires floor division of the camera position by the chunk size [S1, unofficial].

## Subtopics

### Procedural Arch Generation
A procedural method to generate arches by sweeping a sphere along a cubic Bézier spline [S2]. It uses tapering parameters to simulate greater erosion towards the middle of the arch [S2]. It differs from simple base terrain by creating complex, non-rectilinear voids and structures [S2]. Choose this when natural-looking arches are required [S2].
*   **Steps:** Define the cubic Bézier spline using four control points [S2]. For each step $t$ of the sweep, calculate the radius using tapering parameters $T_i$ at each end of the arch [S2].
*   **Formulas:** Calculate tapering parameter $T_i$ for each end $i$: $T_i = r \cdot M_i \cdot (1 - I_i^{E_i})$, where $M_i$ is the radius multiplier, $E_i$ is the exponent, and $I_i$ is the interpolant defining where tapering occurs [S2]. Calculate the total radius: $\text{radius} = r + T_0 + T_1$ [S2]. Compute the delta value $D_{Arch}(V, P)$ for voxel $V$ and position $P$: $D_{Arch}(V, P) = \begin{cases} 1, & \text{if } \|P - V\| < \text{radius} \\ 0, & \text{otherwise} \end{cases}$ [S2].
*   **Parameters:** $M_i$: Radius multipliers for optional tapering at each end of the arch [S2]. $E_i$: Exponents for optional tapering at each end of the arch [S2]. $I_i$: Interpolants defining where the tapering occurs at each end of the arch [S2]. $r$: Base radius of the sphere being swept [S2].

### Height Query
Retrieves the height of the terrain at a given world coordinate $(x, z)$ by finding the containing chunk and querying its local height table [S3, unofficial]. It solves the problem of efficiently accessing terrain elevation without iterating through all chunks [S3, unofficial]. It differs from direct voxel lookup by abstracting the height as a scalar value derived from the chunk's data [S3, unofficial]. Choose this for collision detection or surface rendering [S3, unofficial].
*   **Steps:** 1. Calculate chunk world position: `XChunkPos = floor(x / Chunk::m_XSize)`, `ZChunkPos = floor(z / Chunk::m_ZSize)` [S3, unofficial]. 2. Create `ChunkPosition` key and check if the chunk exists in `m_Chunks`. If not, return -1 [S3, unofficial]. 3. Calculate local coordinates within the chunk: `localX = (x % Chunk::m_XSize + Chunk::m_XSize) % Chunk::m_XSize`, `localZ = (z % Chunk::m_ZSize + Chunk::m_ZSize) % Chunk::m_ZSize` [S3, unofficial]. 4. Retrieve the chunk and call `chunk->GetHeight(localX, localZ)` [S3, unofficial].
*   **Pitfall:** Negative Coordinates: The modulo operation for local coordinates adds the chunk size before taking the modulo again to ensure positive indices for negative world coordinates [S3, unofficial].

### [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md)
Procedural Terrain Heightmap Generation creates 3D voxel terrain by sampling 2D noise functions to determine column heights, then filling solid blocks from a base level up to the computed height for each $(x,z)$ position within a chunk. Unlike polygonal heightmaps which are single-surface meshes, this method produces volumetric data suitable for voxel engines, allowing for subsurface layers and easy modification.

### [Voxel Evaluation with AABB Culling](2415-voxel-evaluation-with-aabb-culling.md)
Voxel Evaluation with AABB Culling is a GPU-accelerated technique for computing Signed Distance Function (SDF) values for a chunk's voxel grid by restricting computation to voxels intersecting active SDF primitives. It solves the problem of unnecessary GPU computation for voxels far from any terrain geometry.

### [Procedural Cave Generation](2579-procedural-cave-generation.md)
Procedural cave generation is a subtractive method that carves voids into a solid volumetric terrain by tracing particles or evaluating noise thresholds to remove voxels. It differs from additive methods (like [Procedural Object Generation](5028-procedural-object-generation.md)) by defining space through absence rather than presence, and from graph-based approaches (like [Cave Tunnel Generation via Graph Edges](21383-cave-tunnel-generation-via-graph-edges.md)) by using continuous particle tracing or scalar field thresholds instead of discrete structural instantiation [G]. This method efficiently simulates speleological erosion without the computational cost of fluid dynamics.

### [Procedural Voxel World Generation](3891-procedural-voxel-world-generation.md)
Procedural Voxel World Generation determines the material type of every voxel in a 3D grid by evaluating a deterministic function per coordinate, typically implemented as a shader or callback. It solves the problem of generating complex, multi-layered terrain with features like caves, trees, and clouds without storing explicit geometry data. It differs from sibling methods like [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md) by computing block types per voxel rather than relying on a single 2D elevation map, and from [Procedural Cave Generation](2579-procedural-cave-generation.md) by integrating cave noise directly into the per-voxel block type evaluation rather than using a separate random-walk or octree traversal.

### [Chunk-Based Voxel Terrain Generation](4140-chunk-based-voxel-terrain-generation.md)
Chunk-Based Voxel Terrain Generation is a procedural technique that divides a 3D world into fixed-size cubic chunks and populates each chunk with voxel data by sampling multi-octave noise functions for height and moisture, then applying biome logic and elevation thresholds. It differs from static generation by organizing output into fixed-size chunks for efficient memory management and localized updates, and from pure implicit volumes by explicitly discretizing space into a grid of typed voxels rather than a continuous field [G].

### [Spiral Chunk Generation](4271-spiral-chunk-generation.md)
Spiral Chunk Generation produces a queue of 3D chunk positions in a spiral pattern or vertical columns to drive procedural octree and mesh generation. It differs from sibling methods by explicitly decoupling the spatial traversal order from the chunk processing pipeline via a thread-safe queue.

### [Simplex Noise Chunk Generation](5016-simplex-noise-chunk-generation.md)
Generates a voxel chunk's geometry and data using a 3D simplex noise function to determine voxel presence or height, allocating vertex and index buffers for rendering. It evaluates noise in 3D space to determine block existence directly within a fixed-size dense grid.

### [Procedural Object Generation](5028-procedural-object-generation.md)
Constructs a basic rectangular house with a floor, roof, walls, a door on a specified side, and supporting legs extending down to solid ground.

### [Volumetric Terrain Generation via Layered Limits](13346-volumetric-terrain-generation-via-layered-limits.md)
Volumetric Terrain Generation via Layered Limits is a procedural method that converts a terrain composed of stacked layers, veins, and caves into a volume representation by defining mixed areas between layers to remove sharp frontiers. It represents data as columns subdivided into chunks, where each column consists of stacked material limits that define volume properties at specific heights. This method sets itself apart from sibling methods like [Procedural Terrain Heightmap Generation](1850-procedural-terrain-heightmap-generation.md) by storing full volumetric material composition and flow vectors rather than just surface height, and from [Chunk Generation with Base Terrain](1110-chunk-generation-with-base-terrain.md) by using a limit-based interpolation system that dynamically generates voxels based on proximity to layer boundaries rather than fixed grid assignments.

### [Online Terrain Generation](13358-online-terrain-generation.md)
An algorithm to extend an already existing terrain by generating new chunks adjacent to the original plot, preserving the density of veins and caves. Unlike offline generation where layer composition and properties are calculated during generation, online generation calculates the composition and properties of layers beforehand. This architectural difference allows the method to extend terrain without regenerating the entire volume.

### [Voxel Octree Terrain Generation and Meshing](15190-voxel-octree-terrain-generation-and-meshing.md)
This method generates a sparse voxel terrain representation by managing terrain chunks via an octree structure, generating height maps, populating voxel grids based on height, and generating triangle meshes for visible chunks using a multi-threaded task system. It builds on [Chunk Generation with Base Terrain](1110-chunk-generation-with-base-terrain.md) by introducing explicit octree traversal and LOD-based meshing.

### [Chunked Voxel Evaluation (Top-Down Procedural Generation)](15467-chunked-voxel-evaluation-top-down-procedural-generation.md)
This method generates voxel data on-demand by evaluating procedural objects per chunk, passing high-level parameters from the CPU to the GPU to derive local coordinates for rendering objects that span multiple chunks. It differs from pre-baked generation by computing voxel values directly in the shader based on camera locality, allowing for seamless normal calculation through chunk redundancy.

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H \cdot D)$ per chunk to initialize the voxel array, where $W, H, D$ are chunk dimensions [S1, unofficial].
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ per chunk to store the voxel data [S1, unofficial].
*   **Limitations:** Lacks visual complexity on its own; requires additional systems (render distance, mesh generation) to be useful [S1, unofficial].
*   **When to use:** As a starting point for voxel engine development; for simple, uniform terrain [S1, unofficial].

## Background
The method originates from practical tutorials on building voxel engines, specifically "Make yourself a Voxel Engine THIS weekend" [S1, unofficial]. The concept of generating chunks on demand with a base geometry is central to many voxel engine architectures [S1, unofficial].

## Sources
[S1] Make yourself a Voxel Engine THIS weekend, https://daymare.net/blogs/voxel-engine-in-a-weekend/, fetched 2026-10-26 (unofficial)
[S2] Procedural feature generation for volumetric terrains, https://doi.org/10.1145/3102163.3102216, fetched 2026-10-26
[S3] adrienlabayle/VoxelEngine, https://github.com/adrienlabayle/VoxelEngine, fetched 2026-10-27 (unofficial)
