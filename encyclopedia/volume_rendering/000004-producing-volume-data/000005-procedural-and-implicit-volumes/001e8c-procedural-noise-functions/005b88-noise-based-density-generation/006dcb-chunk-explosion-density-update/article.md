# Chunk Explosion Density Update
## Overview
A parallel job that updates noise density values within a spherical region (explosion) in a chunk's noise map [S1, unofficial]. It differs from standard density generation by applying a localized, conditional overwrite of existing noise data based on spatial proximity to an origin point, rather than computing values from scratch for the entire volume [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: `noiseMap` (array of floats representing density values), `explosionOrigin` (float3), `explosionRange` (float), `newDensity` (float) [S1, unofficial].
*   Output: Updated `noiseMap` [S1, unofficial].

**Data Structures:**
*   `noiseMap`: A 1D array of size $N = \text{size}^3$, where `size` is the dimension of the cubic chunk. The index $i$ corresponds to 3D coordinates $(x, y, z)$ via linearization [S1, unofficial].

**Steps:**
1.  Launch a parallel job with one thread per element in `noiseMap` [S1, unofficial].
2.  Each thread calculates its global index `index` [S1, unofficial].
3.  Convert `index` to 3D position `pos` within the chunk:
    $$x = \text{index} / (\text{size} \times \text{size})$$
    $$y = (\text{index} / \text{size}) \pmod{\text{size}}$$
    $$z = \text{index} \pmod{\text{size}}$$
    $$\text{pos} = \text{float3}(x, y, z)$$ [S1, unofficial].
4.  Calculate the Euclidean distance between `pos` and `explosionOrigin`:
    $$d = \text{distance}(\text{pos}, \text{explosionOrigin})$$ [S1, unofficial].
5.  If $d < \text{explosionRange}$, update the density value:
    $$\text{noiseMap}[\text{index}] = \text{newDensity}$$ [S1, unofficial].
6.  Otherwise, leave `noiseMap[index]` unchanged [S1, unofficial].

**Parameters:**
*   `explosionOrigin`: The center of the spherical update region [S1, unofficial].
*   `explosionRange`: The radius of the sphere [S1, unofficial].
*   `newDensity`: The scalar value written to affected voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If the sphere extends beyond the chunk boundaries, the distance check naturally handles culling [S1, unofficial].
*   **Precision:** Floating-point comparison $d < \text{explosionRange}$ may exhibit jitter at the boundary if `explosionRange` is not carefully chosen relative to voxel size [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def chunk_explosion_update(noise_map, size, explosion_origin, explosion_range, new_density):
    """
    Updates density values in a chunk's noise map within a spherical region.
    
    Args:
        noise_map (list[float]): 1D array of size^3 density values.
        size (int): Dimension of the cubic chunk.
        explosion_origin (tuple[float, float, float]): Center of the explosion in chunk-local coordinates.
        explosion_range (float): Radius of the explosion.
        new_density (float): Value to write into the sphere.
    """
    total_elements = size * size * size
    for index in range(total_elements):
        x = index // (size * size)
        y = (index // size) % size
        z = index % size
        pos = (x, y, z)
        
        dx = pos[0] - explosion_origin[0]
        dy = pos[1] - explosion_origin[1]
        dz = pos[2] - explosion_origin[2]
        distance = (dx*dx + dy*dy + dz*dz) ** 0.5
        
        if distance < explosion_range:
            noise_map[index] = new_density
```

## Subtopics

### 3D Noise Density Generation via 2D Projection Averaging
A compute shader that generates 3D density data for Marching Cubes by sampling a 2D noise texture at multiple projected 2D planes and averaging the results [S2, unofficial]. It differs from the main method by synthesizing 3D structure from 2D sources rather than updating existing 3D data [S2, unofficial]. Choose this when 3D noise textures are unavailable or memory-constrained, but 2D noise is accessible [S2, unofficial].
*   **Definition:** Generates 3D density by averaging samples from six 2D projections [S2, unofficial].
*   **Steps:** For each thread ID `id`, if `id.x/y/z >= pointsPerAxis`, return [S2, unofficial]. Otherwise, calculate world position `ws = id + worldPos` [S2, unofficial]. Sample the 2D noise texture at six 2D projections of the 3D world position: `(ws.xy)`, `(ws.xz)`, `(ws.yz)`, `(ws.yx)`, `(ws.zx)`, `(ws.zy)` [S2, unofficial]. Apply modulo `size` and scale to the texture coordinates [S2, unofficial].
*   **Formula:** Density value: $density = \frac{1}{6} \sum_{pairs \in \{xy, xz, yz, yx, zx, zy\}} Noise(pair)$ [S2, unofficial].
*   **Parameters:** `pointsPerAxis`: The resolution of the 3D density grid along each axis [S2, unofficial]. `worldPos`: The 3D offset added to the local grid coordinates to determine the world position for noise sampling [S2, unofficial].
*   **Layout:** Input: `Texture2D<float4> noiseTex`, `int size`, `float scale`, `uint2 idxy`. Output: `RWTexture3D<float> densityData` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per chunk, where $N$ is the number of voxels, as the parallel job iterates over all elements to evaluate the spherical condition [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.

## Background
Originating from the referenced implementation [S1, unofficial].

## Sources
[S1] Fobri/Fast-Unity-Marching-Cubes, https://github.com/Fobri/Fast-Unity-Marching-Cubes, fetched 2026-10-26 (unofficial)
[S2] gtaharaedmonds/marching-cubes-gpu, https://github.com/gtaharaedmonds/marching-cubes-gpu, fetched 2026-10-31 (unofficial)
