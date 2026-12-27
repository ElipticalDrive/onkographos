# Naive Jumping Farthest Away (JFA)

Also called: InizializationNaive, Naive Jumping Farthest Away (JFA) Initialization, Naive Jumping Farthest Away (JFA) Processing, NaiveJFA, ProcessingNaive

## Overview
Naive Jumping Farthest Away (JFA) is a GPU-based algorithm for computing the Signed Distance Field (SDF) and the position of the closest surface point for a dense 3D voxel grid [S1, unofficial]. It solves the problem of efficiently propagating distance information from known surface voxels to empty space using a multi-pass approach where the search radius $K$ is halved in each iteration [S1, unofficial]. It differs from its sibling [SDF Voxel Grid Generation (Brute Force)](15296-sdf-voxel-grid-generation-brute-force.md) by avoiding per-voxel distance calculations to all primitives, instead relying on neighbor propagation, and from [Sequential Jumping Farthest Away (JFA)](7637-sequential-jumping-farthest-away-jfa.md) by its specific GPU kernel structure and lack of explicit sequential ordering constraints [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid containing occupancy data and grid metadata (origin, voxel size, dimensions) [S1, unofficial].
*   **Outputs:** Two arrays of size $N = W \times H \times D$ (where $W, H, D$ are grid dimensions): `outSDF` (float array storing signed distance values) and `outPositions` (array of 3D vectors storing closest surface point positions) [S1, unofficial].

**Data Structures:**
The implementation uses `DeviceVoxelsGrid<T>` for GPU memory and `HostVoxelsGrid<T>` for CPU memory [S1, unofficial]. Each contains `mData` (CUDA device pointer or host memory) and `mView` [S1, unofficial]. The view provides access to `mGrid`, `mSizeX`, `mSizeY`, `mSizeZ`, `mVoxelSize`, origin methods (`OriginX()`, `OriginY()`, `OriginZ()`), and `VoxelsPerSide()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

INFINITY = float('inf')
copysignf = math.copysign

def NaiveJFA(grid):
    W = grid.VoxelsPerSide()
    N = W * W * W
    inSDF = [INFINITY] * N
    outSDF = [INFINITY] * N
    inPositions = [None] * N
    outPositions = [None] * N

    # Phase 1: Initialization (InizializationNaive)
    for voxelIndex in range(N):
        voxelZ = voxelIndex // (W * W)
        voxelY = (voxelIndex % (W * W)) // W
        voxelX = voxelIndex % W

        if not grid.Voxel(voxelX, voxelY, voxelZ):
            continue

        pos = Position(
            grid.OriginX() + voxelX * grid.VoxelSize(),
            grid.OriginY() + voxelY * grid.VoxelSize(),
            grid.OriginZ() + voxelZ * grid.VoxelSize()
        )

        is_boundary = False
        for dz in range(-1, 2):
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nx, ny, nz = voxelX + dx, voxelY + dy, voxelZ + dz
                    if nx < 0 or nx >= W or ny < 0 or ny >= W or nz < 0 or nz >= W:
                        is_boundary = True
                        break
                    if not grid.Voxel(nx, ny, nz):
                        is_boundary = True
                        break
                if is_boundary: break
            if is_boundary: break

        if is_boundary:
            outSDF[voxelIndex] = 0.0
            outPositions[voxelIndex] = pos
        else:
            outSDF[voxelIndex] = INFINITY
            outPositions[voxelIndex] = None

    # Phase 2: Processing Loop (ProcessingNaive)
    K = W // 2
    while K >= 1:
        for voxelIndex in range(N):
            voxelZ = voxelIndex // (W * W)
            voxelY = (voxelIndex % (W * W)) // W
            voxelX = voxelIndex % W

            if not grid.Voxel(voxelX, voxelY, voxelZ):
                continue

            voxelPos = Position(
                grid.OriginX() + voxelX * grid.VoxelSize(),
                grid.OriginY() + voxelY * grid.VoxelSize(),
                grid.OriginZ() + voxelZ * grid.VoxelSize()
            )

            bestDistance = inSDF[voxelIndex]
            bestPosition = inPositions[voxelIndex]
            findNewBest = False

            for dz in range(-1, 2):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        nx, ny, nz = voxelX + (dx * K), voxelY + (dy * K), voxelZ + (dz * K)
                        if nx < 0 or nx >= W or ny < 0 or ny >= W or nz < 0 or nz >= W:
                            continue

                        seed = inSDF[nz * W * W + ny * W + nx]
                        if abs(seed) < INFINITY:
                            seedPos = inPositions[nz * W * W + ny * W + nx]
                            distance = math.dist(voxelPos, seedPos)
                            if distance < abs(bestDistance):
                                findNewBest = True
                                bestDistance = copysignf(distance, bestDistance)
                                bestPosition = seedPos

            if findNewBest:
                outSDF[voxelIndex] = bestDistance
                outPositions[voxelIndex] = bestPosition

        # Ping-pong buffer swap
        inSDF = outSDF
        inPositions = outPositions
        K = K // 2
```

**Parameters:**
*   $K$: Search radius in voxel units. Starts at $W/2$, halves each iteration until 1 [S1, unofficial].
*   $W$: Grid width (assumes cubic $W \times W \times W$) [S1, unofficial].

**Pitfalls:**
*   **Boundary Conditions:** Neighbor indices $nx, ny, nz$ must be strictly checked against $0$ and $W$ to avoid out-of-bounds memory access [S1, unofficial].
*   **Infinity Handling:** Seeds with $|seed| == INFINITY$ are ignored to prevent invalid distance calculations [S1, unofficial].
*   **Sign Propagation:** The source specifies `copysignf(distance, bestDistance)`, which preserves the sign of the previous best estimate [S1, unofficial]. If the initial best distance is $0$ (boundary), the sign remains $0$; for interior voxels, the sign logic depends on the initial state and neighbor values, which the source does not explicitly resolve beyond copying the sign [S1, unofficial].

## Subtopics

### [Sequential Jumping Farthest Away (JFA)](7637-sequential-jumping-farthest-away-jfa.md)
Sequential Jumping Farthest Away (JFA) is a sequential algorithm to compute the Signed Distance Field (SDF) and surface positions for a voxel grid by identifying boundary voxels and propagating distance information using a multi-scale search. It differs from its parent [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md) by explicitly defining the sequential execution order and data layout for CPU implementation, and from [Breadth-First Distance Field Expansion](9703-breadth-first-distance-field-expansion.md) by using a geometric stride-based search rather than a queue-based expansion [G]. Choose it when CPU-bound sequential processing is required.

### [Breadth-First Distance Field Expansion](9703-breadth-first-distance-field-expansion.md)
Breadth-First Distance Field Expansion computes the Signed Distance Field (SDF) for a voxel grid by propagating distance values from known surface voxels to empty space using a queue-based breadth-first search. It differs from [Naive Jumping Farthest Away (JFA)](7621-naive-jumping-farthest-away-jfa.md) by processing neighbors in strict distance order rather than using a halving radius strategy. Choose it when exact distance ordering is required over parallel speed.

### [Closest Point Propagation](11844-closest-point-propagation.md)
Closest Point Propagation is a heuristic-based algorithm for computing a signed-distance volume and the position of the closest surface point for a voxel grid. It solves the problem of filling the distance volume by propagating geometric information from an initialized "zero set" (samples known to be on or near the surface) to the rest of the volume. Unlike priority-queue methods that visit each sample once with $O(n \log n)$ time, this FIFO queue method may update a sample multiple times but runs in $O(n)$ time on tested surfaces because updates per sample tend toward one. Choose it for large-scale surface propagation where $O(n)$ performance is prioritized.

### Jump Flood Algorithm (JFA) for UV SDF Generation
Generates metric SDFs on a 2D UV texture by iteratively propagating nearest seed distances, achieving $O(\text{texels} \log \text{texels})$ complexity [S2, unofficial].
*   **Steps:** 1. Seed: Rasterize primitives into UV seed buffer using Bresenham line rasterization. 2. JFA: Iterative distance propagation with ping-pong buffers. Jump steps decrease: $\text{texture\_size}/2, \text{texture\_size}/4, \dots, 1$ [S2, unofficial]. 3. Finalize: Convert seeds to metric SDF using torus surface metric. Subtract radius for final SDF. 4. Pass B (Render): Ray march inverted torus and sample ink texture [S2, unofficial].
*   **Formula:** Complexity: $O(\text{texels} \times \log(\max(\text{texture\_dimension})))$ [S2, unofficial].
*   **Parameters:** `texture_size` determines the initial jump step and subsequent halving sequence [S2, unofficial].
*   **Layout:** Seed buffer format: R32I (integer distance storage) [S2, unofficial].
*   **Pitfalls:** Previous UV-GPU version crashed at N=10,000; JFA implementation achieves infinite speedup by avoiding per-primitive ray marching [S2, unofficial].
*   **Usage:** Enabled via `--uv` CLI flag, recommended for large datasets [S2, unofficial].

### Brixelizer SDF Construction
A method for building a global SDF for triangle geometry in real-time, supporting dynamic geometry, for use in global illumination [S3, unofficial].
*   **Steps:** 1. Construct local distance fields called 'Bricks' around the surface of geometry [S3, unofficial]. 2. Construct a tree of AABBs of the bricks in a bottom-up fashion (potentially using parallel tree construction) [S3, unofficial]. 3. Use Jump-Flooding Algorithm (JFA) to populate samples not directly intersecting the surface [S3, unofficial]. 4. JFA Details: Set all samples intersecting the surface to the minimum representable value [S3, unofficial]. Extrapolate distance values for all remaining samples in the volume [S3, unofficial].
*   **Pitfalls:** JFA offers no benefit when evaluating analytical SDFs because the intersection test product is the distance value itself, making the extrapolation redundant [S3, unofficial].
*   **Usage:** Used by AMD Brixelizer (Kramer, 2023) [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \log W)$ where $N$ is the number of voxels and $W$ is the grid side length, due to $\log_2 W$ iterations of 26-neighbor checks per voxel [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for SDF and position arrays [S1, unofficial].
*   **Measured Performance:** Specific 3D grid metrics are not provided in the sources [S1, unofficial]. Related 2D UV implementations achieve $O(\text{texels} \log \text{texels})$ complexity and scale to $N=10,000+$ primitives where other methods crash or timeout [S2, unofficial].
*   **Scaling:** Performance scales logarithmically with grid resolution due to the halving search radius [S1, unofficial].
*   **Strengths:** Simple GPU implementation; highly parallelizable; avoids complex data structures like queues or trees; efficient for dense grids [S1, unofficial].
*   **Limitations:** Approximate distance field; requires multiple passes; performance depends on grid resolution ($\log W$ factor); sign determination may be ambiguous without additional occupancy checks [S1, unofficial].
*   **When to use:** When an approximate SDF is sufficient for rendering or collision detection, and the grid is dense and regular [S1, unofficial].
*   **When not to use:** When exact distance values are required; when the grid is sparse (use sparse voxel octrees or marching cubes); when the geometry is complex and analytical SDFs are available [S1, unofficial].

## Background
The Jump Flooding Algorithm (JFA) was originally introduced for generating Voronoi diagrams and distance transforms on GPUs [S1, unofficial]. It has been adapted for various graphics applications, including UV texture SDF generation for phyllotaxis torus visualization [S2, unofficial] and global SDF construction for real-time rendering in AMD's Brixelizer (Kramer, 2023) [S3, unofficial]. The specific "Naive" GPU implementation for 3D voxel grids is described in the context of CUDA mesh voxelization tools for batch processing and benchmarking [S1, unofficial].

## Sources
[S1] bigmat18/cuda-mesh-voxelization, https://github.com/bigmat18/cuda-mesh-voxelization, fetched 2026-10-26 (unofficial)
[S2] Add OpenGL GPU ray marching renderers for Intel HD Graphics 630 with Jump Flood Algorithm optimization, https://github.com/rhythmatician/phyllotaxis-torus/pull/1, fetched 2026-10-26 (unofficial)
[S3] PDF Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
