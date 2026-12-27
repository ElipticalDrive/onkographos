# Simplex Noise Chunk Generation

Also called: Procedural Chunk Generation with Simplex Noise

## Overview
Generates a voxel chunk's geometry and data using a 3D simplex noise function to determine voxel presence or height, allocating vertex and index buffers for rendering [S1, unofficial]. It evaluates noise in 3D space to determine block existence directly within a fixed-size dense grid [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Chunk world coordinates $(x_{pos}, y_{pos}, z_{pos})$, chunk size $S$, noise frequency scaling factors $(f_x, f_y, f_z)$, and noise amplitude $A$ [S1, unofficial].
*   **Outputs:** A vertex buffer containing surface geometry and an index buffer defining the triangles [S1, unofficial].

**Data Structures:**
1.  **`blockMap`**: A 3D boolean grid of dimensions $(S + 2) \times (S + 2) \times (S + 2)$, implemented as `std::vector<std::vector<std::vector<bool>>>` [S1, unofficial]. It is padded by 1 voxel on all sides to facilitate neighbor checks for surface extraction [S1, unofficial].
2.  **`chunkVertices`**: A `GLfloat*` array pre-allocated to size $S \times S \times S \times 144$ [S1, unofficial].
3.  **`chunkIndices`**: An index array pre-allocated to size $S \times S \times S \times 36$ [S1, unofficial].

**Parameters:**
*   $S = 16$ (chunk dimension in voxels) [S1, unofficial].
*   $f_x = 30.0, f_y = 40.0, f_z = 30.0$ (noise frequency scaling factors) [S1, unofficial].
*   $A = 10.0$ (noise magnitude multiplier) [S1, unofficial].

**Steps:**
1.  Initialize `blockMap` with dimensions $(S + 2)^3$ [S1, unofficial].
2.  Allocate `chunkVertices` and `chunkIndices` buffers [S1, unofficial].
3.  Loop over $x$ from $x_{pos}$ to $x_{pos} + S + 1$, $y$ from $y_{pos}$ to $y_{pos} + S + 1$, and $z$ from $z_{pos}$ to $z_{pos} + S + 1$ [S1, unofficial].
4.  Calculate local coordinates $posX = x - x_{pos}$, $posY = y - y_{pos}$, $posZ = z - z_{pos}$ [S1, unofficial].
5.  Compute the noise height $h$:
    $$ h = \lfloor A \cdot \text{simplex}(x/f_x, y/f_y, z/f_z) \rfloor $$
    where `simplex` is a 3D simplex noise function [G].
6.  If $h > 0$, mark `blockMap[posX][posY][posZ]` as true and process the voxel for surface extraction [S1, unofficial].
7.  For each of the 6 faces of the voxel, check if the neighbor in `blockMap` is empty (false) [S1, unofficial].
8.  If a neighbor is empty, append the corresponding vertex data (24 floats per face) to `chunkVertices` and index data (6 indices per face) to `chunkIndices`, offsetting indices by $4 \times \text{counter}$, then increment the counter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_chunk(x_pos, y_pos, z_pos, size=16, fx=30.0, fy=40.0, fz=30.0, amplitude=10.0):
    # Initialize padded grid
    block_map = [[[False for _ in range(size + 2)] for _ in range(size + 2)] for _ in range(size + 2)]
    
    # Pre-allocate buffers
    chunk_vertices = [0.0] * (size * size * size * 144)
    chunk_indices = [0] * (size * size * size * 36)
    
    counter = 0
    
    # Standard 3D simplex noise function [G]
    def simplex_noise(x, y, z):
        # Implementation-specific 3D simplex noise evaluation
        return 0.0 

    # Pre-defined face data: 6 faces, each with 4 vertices (24 floats) and 2 triangles (6 indices)
    FACE_VERTS = [
        [0.0]*24, [1.0]*24, [0.0]*24, [1.0]*24, [0.0]*24, [1.0]*24  # Placeholder for actual face vertex arrays
    ]
    FACE_INDICES = [
        [0,1,2, 0,2,3], [0,1,2, 0,2,3], [0,1,2, 0,2,3],
        [0,1,2, 0,2,3], [0,1,2, 0,2,3], [0,1,2, 0,2,3]
    ]

    # Loop over padded volume
    for x in range(x_pos, x_pos + size + 2):
        for y in range(y_pos, y_pos + size + 2):
            for z in range(z_pos, z_pos + size + 2):
                posX = x - x_pos
                posY = y - y_pos
                posZ = z - z_pos
                
                noise_val = simplex_noise(x / fx, y / fy, z / fz)
                h = int(amplitude * noise_val) if amplitude * noise_val >= 0 else int(amplitude * noise_val) - 1
                
                if h > 0:
                    block_map[posX][posY][posZ] = True
                    
                    # Check 6 neighbors for surface extraction
                    neighbors = [
                        (posX - 1, posY, posZ), (posX + 1, posY, posZ),
                        (posX, posY - 1, posZ), (posX, posY + 1, posZ),
                        (posX, posY, posZ - 1), (posX, posY, posZ + 1)
                    ]
                    
                    for i, (nx, ny, nz) in enumerate(neighbors):
                        # Handle boundary conditions for the padded map
                        is_empty = False
                        if 0 <= nx <= size + 1 and 0 <= ny <= size + 1 and 0 <= nz <= size + 1:
                            if not block_map[nx][ny][nz]:
                                is_empty = True
                        else:
                            is_empty = True # Outside chunk is empty
                        
                        if is_empty:
                            # Append vertices
                            for k in range(24):
                                chunk_vertices[counter * 24 + k] = FACE_VERTS[i][k]
                            
                            # Append indices with offset 4 * counter
                            for k in range(6):
                                chunk_indices[counter * 6 + k] = FACE_INDICES[i][k] + 4 * counter
                            
                            counter += 1
                            
    return chunk_vertices, chunk_indices, counter
```

## Subtopics

### Multi-Octave Simplex Noise Terrain Generation
Generates voxel terrain heightmaps by summing multiple SimplexNoise evaluations at different frequencies and scaling the result to a discrete height [S2, unofficial]. It differs from the base method by using 2D noise for heightmaps rather than 3D noise for volume, and by combining octaves to create more detailed terrain [S2, unofficial]. Formula: $z = \max(0, 24 + \lfloor \frac{N_1 + N_2 + N_3}{3} \times 16 \rfloor)$, where $N_1 = \text{noise}(x \cdot 0.005, y \cdot 0.005, 0)$, $N_2 = \text{noise}(x \cdot 0.004, y \cdot 0.0004, 0)$, $N_3 = \text{noise}(x \cdot 0.01, y \cdot 0.01, 0)$ [S2, unofficial]. Parameters: Base height offset 24, height scale 16, 3 octaves, chunk size 16x16x32 [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(S^3)$ for the loop iterating over $(S+2)^3$ voxels [S1, unofficial].
*   **Memory Complexity:** $O(S^3)$ for the `blockMap` and vertex/index buffers [S1, unofficial].
*   **Performance:** Memory allocation is proportional to the cube of the chunk size. The provided source code snippet cuts off mid-function, so the exact performance of the surface extraction logic is incomplete [S1, unofficial].
*   **Strengths:** Simple implementation using standard simplex noise; fixed memory footprint per chunk.
*   **Limitations:** The source code is incomplete, making the exact voxel placement or surface extraction logic undefined [S1, unofficial]. Not given in the sources.

## Background
The method is implemented in the Proccraft repository [S1, unofficial] and extended in the Voxel-Engine repository [S2, unofficial].

## Sources
[S1] FredrikErikJohansson/Proccraft, https://github.com/FredrikErikJohansson/Proccraft, fetched 2026-10-27 (unofficial)
[S2] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
