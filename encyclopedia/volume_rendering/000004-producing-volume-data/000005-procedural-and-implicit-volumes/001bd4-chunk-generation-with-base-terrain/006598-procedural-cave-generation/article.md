# Procedural Cave Generation

Also called: Blobby cavities, Cave Generation, Cave Network, Cave Tunnel, GenerateCaves, Particle-based Cave Generation

## Overview
Procedural cave generation is a subtractive method that carves voids into a solid volumetric terrain by tracing particles or evaluating noise thresholds to remove voxels [S1][S2, S4, unofficial]. It differs from additive methods (like [Procedural Object Generation](5028-procedural-object-generation.md)) by defining space through absence rather than presence, and from graph-based approaches (like [Cave Tunnel Generation via Graph Edges](21383-cave-tunnel-generation-via-graph-edges.md)) by using continuous particle tracing or scalar field thresholds instead of discrete structural instantiation [G]. This method efficiently simulates speleological erosion without the computational cost of fluid dynamics [S1].

## How it works
The method operates on a pre-existing solid terrain volume, typically generated using 3D Perlin noise [S4, unofficial]. Two primary algorithmic variants exist: particle-based tracing and noise-threshold subtraction [S1][S2, S4, unofficial].

### Inputs and Outputs
*   **Input:** A volumetric dataset (voxel grid) representing solid rock, often initialized with base terrain generation techniques [S1][S4, unofficial].
*   **Output:** A modified volumetric dataset where specific voxels are marked as air or assigned negative density, creating cave structures [S1][S2, unofficial].

### Data Structures
*   **Voxel Grid:** A 3D array or sparse buffer storing block types or density values [S1][S2, unofficial]. In block-based implementations, values are integers (e.g., `1` for stone, `0` for air) [S2, unofficial].
*   **Particle State (Particle Variant):**
    *   `P0`: Initial position vector $(x, y, z)$ [S1].
    *   `r0`: Initial radius [S1].
    *   `D`: Direction vector [S1].
    *   `G`: Gravity vector [S1].
    *   `U`: Curl noise velocity vector [S1].
*   **Cave Map (Block Variant):** A 2D array `caveMap` of size `worldWidth` × `worldWidth` tracking surface cave openings [S2, unofficial].

### Algorithm 1: Particle-Based Tracing
This method traces a sphere through the volume, removing voxels within its radius [S1].

1.  **Initialization:** Define initial particle position $P_0$, initial radius $r_0$, direction $D$, gravity $G$, decay parameter $\lambda$, and iteration count $T$ [S1].
2.  **Iteration Loop:** For each step $t$ from $0$ to $T$:
    *   **Update Position:** Calculate the cumulative particle position using the direction, gravity, and curl noise velocity $U$ [S1]:
        $$P(t) = P_0 + t \cdot (D + G + U)$$
        Here, $U$ is generated using curl noise [Bridson et al. 2007] to create turbulent, organic paths [S1].
    *   **Update Radius:** Decay the particle radius to simulate erosion narrowing [S1]:
        $$r(t) = r_0 - t\lambda$$
        Where $\lambda$ is the decay parameter [S1].
    *   **Voxel Removal:** For each voxel $V$ in the vicinity of $P(t)$:
        *   Compute the distance $\|P(t) - V\|$.
        *   Evaluate the removal function [S1]:
            $$D_{Cave}(V, P, r) = \begin{cases} 0, & \text{if } \|P - V\| < r \\ 1, & \text{otherwise} \end{cases}$$
        *   If $D_{Cave} = 0$, mark voxel $V$ as air or apply negative density to remove it from the terrain [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def particle_cave_generation(P0, r0, D, G, U, lambda_decay, T, voxel_grid):
    """
    Traces a decaying sphere through a voxel grid to carve caves.
    P0: tuple (x, y, z) initial position
    r0: float initial radius
    D, G, U: tuple (x, y, z) direction, gravity, curl noise velocity
    lambda_decay: float decay rate per step
    T: int number of iterations
    voxel_grid: 3D array/dict storing voxel density or type
    """
    for t in range(T + 1):
        # Update position and radius per [S1]
        P_t = (P0[0] + t * (D[0] + G[0] + U[0]),
               P0[1] + t * (D[1] + G[1] + U[1]),
               P0[2] + t * (D[2] + G[2] + U[2]))
        r_t = r0 - t * lambda_decay
        
        # Remove voxels within the sphere
        for V in voxels_in_sphere(P_t, r_t, voxel_grid):
            if distance(P_t, V) < r_t:
                voxel_grid[V] = 0  # Air or negative density [S1]
    return voxel_grid
```

### Algorithm 2: Noise-Threshold Subtraction
This method evaluates a noise field against a threshold to carve caves directly into the stone volume [S2, S4, unofficial].

1.  **Initialization:**
    *   Generate solid rock terrain using 3D Perlin noise [S4, unofficial].
    *   Apply 3D simplex noise to carve caves [S2, unofficial].
    *   Define `compression` (scaling factor for noise coordinates), `threshold` (noise value cutoff), and `liquidID` [S2, unofficial].
    *   Ensure a guaranteed spawn room exists at the center of the world [S4, unofficial].
    *   Enclose the world with an indestructible outer shell [S4, unofficial].
2.  **Voxel Evaluation:** Loop through all voxels $(x, y, z)$ in the world:
    *   **Check Block Type:** If `GetBlockData(x, y, z) != 1` (stone), skip processing [S2, unofficial].
    *   **Liquid Adjacency Check:** Check adjacent blocks $(y+1, y-1, z+1, z-1, x+1, x-1)$ [S2, unofficial].
    *   **Skip Liquid-Adjacent:** If any adjacent block matches `liquidID`, set `liquidAdjacent = true` [S2, unofficial]. If `liquidAdjacent` is true, skip this block to prevent caves from forming inside or directly adjacent to liquids [S2, unofficial].
    *   **Noise Evaluation:** Calculate noise value:
        $$noiseValue = \text{noise.simplex3}\left(\frac{x \cdot \text{compression}}{100}, \frac{y \cdot \text{compression}}{100}, \frac{z \cdot \text{compression}}{100}\right)$$
    *   **Carve Cave:** If $noiseValue > \text{threshold}$, set `BlockData(x, y, z)` to `0` (air) [S2, unofficial].
    *   **Surface Tracking:** If the removed block is at the surface ($y == \text{heightMap}[x][z]$), set `caveMap[x][z] = 1` to mark a surface entrance [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def noise_cave_generation(world_width, world_height, compression, threshold, liquid_id, voxel_grid, height_map):
    """
    Carves caves by thresholding 3D simplex noise on stone blocks.
    world_width, world_height: int dimensions
    compression: float scaling factor
    threshold: float noise cutoff
    liquid_id: int block type for liquids
    voxel_grid: 3D array storing block types
    height_map: 2D array storing surface heights
    """
    cave_map = [[0] * world_width for _ in range(world_width)]
    for x in range(world_width):
        for y in range(world_height):
            for z in range(world_width):
                if voxel_grid[x, y, z] != 1:  # Not stone [S2, unofficial]
                    continue
                if is_liquid_adjacent(x, y, z, voxel_grid, liquid_id):  # Skip if adjacent to liquid [S2, unofficial]
                    continue
                noise_val = simplex3(x * compression / 100, y * compression / 100, z * compression / 100)
                if noise_val > threshold:
                    voxel_grid[x, y, z] = 0  # Remove block [S2, unofficial]
                    if y == height_map[x][z]:
                        cave_map[x][z] = 1  # Mark surface entrance [S2, unofficial]
    return voxel_grid, cave_map
```

### Parameters
*   **Particle Variant [S1]:**
    *   $\lambda$ (Decay parameter): Reduces sphere radius per iteration. Value not given in the sources.
    *   $G$ (Gravity): Vector affecting direction. Value not given in the sources.
    *   $D$ (Direction): User-specified initial direction. Value not given in the sources.
*   **Noise Variant [S2, unofficial]:**
    *   `compression`: Scaling factor for noise coordinates. Value not given in the sources.
    *   `threshold`: Noise value cutoff for carving. Value not given in the sources.
*   **Configurable Path Parameters [S3, unofficial]:**
    *   `Cave Path Count`: Number of main paths (default 3 or 4) [S3, unofficial].
    *   `Path Segments` / `Cave Segments`: Segments per path (default 24 or 18) [S3, unofficial].
    *   `Path Width` / `Cave Tunnel Radius`: Width of paths (default 3.2) and radius of tunnels (default 2.2) [S3, unofficial].
    *   `Cave Room Chance`: Probability of a room (default 0.18) [S3, unofficial].
    *   `Cave Room Radius`: Radius of rooms (default 4.5) [S3, unofficial].
    *   `Cave Frequency`: Generation frequency (default 0.045) [S3, unofficial].
    *   `Cave Strength`: Carving strength (default 3.5) [S3, unofficial].

### Edge Cases and Pitfalls
*   **Liquid Adjacency:** In noise-based methods, failing to check for adjacent liquids can result in caves forming inside water or lava, which is often undesirable [S2, unofficial].
*   **Boundary Conditions:** The world must be enclosed by an indestructible shell to prevent caves from breaking the world bounds [S4, unofficial].
*   **Spawn Safety:** A guaranteed spawn room must be explicitly created at the center of the world [S4, unofficial].

## Subtopics

### [Cave Tunnel Generation via Graph Edges](21383-cave-tunnel-generation-via-graph-edges.md)
Generates cave networks by instantiating prefabs along graph edges. Chose this for structured, connected tunnel systems; differs from particle tracing by being constructive rather than subtractive [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(V)$ for storing the voxel grid [S1][S2, unofficial]. The particle method requires minimal additional memory for particle state [S1].
*   **Performance:** The particle method efficiently estimates speleological erosion without fluid dynamics [S1].
*   **Strengths:** Organic, blobby cave shapes; easy to integrate with existing terrain generators; non-destructive if using density blending [S1].
*   **Limitations:** Particle method may produce disconnected or overly thin tunnels if parameters are not tuned; noise method can produce noisy, disconnected voids if threshold is not carefully set [S2, S4, unofficial].
*   **When to use:** When organic, eroded-looking caves are desired and performance is a concern (particle method), or when simple, widespread cave systems are needed (noise method) [S1][S2, unofficial].
*   **When not to use:** When strictly connected, graph-based tunnel networks are required (use [Cave Tunnel Generation via Graph Edges](21383-cave-tunnel-generation-via-graph-edges.md)) [G].

## Background
The particle-based cave generation method was introduced by [S1] as an extension to procedural volumetric terrain features, aiming to simulate speleological erosion efficiently. It builds on base terrain generation techniques like 3D Perlin noise [S4, unofficial]. The noise-threshold approach is commonly found in voxel game implementations (e.g., Minecraft-like games) [S2, S4, unofficial]. The method relies on curl noise for particle turbulence [Bridson et al. 2007] and surface nets for mesh extraction [Gibson 1998] [S1].

## Sources
[S1] Procedural feature generation for volumetric terrains, https://doi.org/10.1145/3102163.3102216, fetched 2026-10-26
[S2] mayakeele/bad-minecraft, https://github.com/mayakeele/bad-minecraft, fetched 2026-10-27 (unofficial)
[S3] TsokasGit/primitive-voxels-godot, https://github.com/TsokasGit/primitive-voxels-godot, fetched 2026-10-27 (unofficial)
[S4] Rabidus4k/UnityVoxelTerrain, https://github.com/Rabidus4k/UnityVoxelTerrain, fetched 2026-10-28 (unofficial)
