# Bitwise Marching Cubes

Also called: Marching Cubes with Bitwise Cube Index Propagation, Optimized Marching Cubes

## Overview
Bitwise Marching Cubes is a surface extraction algorithm that generates a triangular mesh from voxel data by determining the topology of an isosurface within each voxel cube [S1, unofficial]. It distinguishes itself from standard Marching Cubes implementations by using a bitwise propagation technique to compute the cube index (case number) for the current cell, reusing bits from the previous cell in the X, Y, and Z directions to avoid redundant voxel lookups for shared corners [S1, unofficial]. While standard implementations often sample all 8 corners of a cube independently, this method derives the configuration by shifting and masking indices from previously processed neighbors, optimizing the inner loop of the traversal [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A 3D voxel grid of scalar values (e.g., density) [S1, unofficial].
*   A threshold value $T$ defining the isosurface level [S1, unofficial].
*   The dimensions of the region to process: `uRegionWidthInVoxels` (X), `uRegionHeightInVoxels` (Y), `uRegionDepthInVoxels` (Z) [S1, unofficial].

**Outputs:**
*   A triangular mesh consisting of vertices and indices representing the isosurface [S2, unofficial].

### Data Structures
The algorithm maintains several state arrays to propagate cube indices and store vertex indices across the traversal:

1.  **`pPreviousSliceCellIndices`**: A 2D array of `uint8`, indexed by `[uXRegSpace, uYRegSpace]`, storing the cube index for the previous slice (Z-1) at each X, Y position [S1, unofficial].
2.  **`pPreviousRowCellIndices`**: A 1D array of `uint8`, indexed by `uXRegSpace`, storing the cube index for the previous row (Y-1) at each X position [S1, unofficial].
3.  **`pIndices`**: A 2D array of vertex indices, indexed by `[uXRegSpace, uYRegSpace]`, storing vertex indices for the current slice (Z) at each X, Y position [S1, unofficial].
4.  **`pPreviousIndices`**: A 2D array of vertex indices, indexed by `[uXRegSpace, uYRegSpace]`, storing vertex indices for the previous slice (Z-1) [S1, unofficial].
5.  **`uPreviousCellIndex`**: A `uint8` variable holding the cube index of the immediately preceding cell in the X direction [S1, unofficial].
6.  **`EdgeTable`**: A standard lookup table mapping an 8-bit cube index (0-255) to a 16-bit bitmask indicating which of the 12 edges of the cube are intersected by the isosurface [G].
7.  **`TriTable`**: A standard lookup table mapping an 8-bit cube index to a sequence of triangle vertex edge indices (terminated by -1) [G].

### Algorithm Steps

The algorithm iterates through the volume in nested loops: Z (outer), Y (middle), X (inner) [S1, unofficial].

1.  **Initialization**:
    *   Initialize a voxel sampler at the start of the current row [S1, unofficial].
    *   Initialize `uPreviousCellIndex` to 0 [S1, unofficial].
    *   Initialize `pPreviousRowCellIndices` and `pPreviousSliceCellIndices` to 0 for the start of the volume [S1, unofficial].

2.  **Outer Loop (Z)**:
    *   Iterate `uZRegSpace` from 0 to `uRegionDepthInVoxels - 1` [S1, unofficial].
    *   At the start of each Z-slice, swap `pIndices` and `pPreviousIndices` buffers to reuse memory for the new slice [S1, unofficial].

3.  **Middle Loop (Y)**:
    *   Iterate `uYRegSpace` from 0 to `uRegionHeightInVoxels - 1` [S1, unofficial].
    *   Reset `uPreviousCellIndex` to 0 for the new row [S1, unofficial].
    *   Move the sampler to the start of the row [S1, unofficial].

4.  **Inner Loop (X)**:
    *   Iterate `uXRegSpace` from 0 to `uRegionWidthInVoxels - 1` [S1, unofficial].
    *   **Compute Cube Index (`uCellIndex`)**:
        *   Initialize `uCellIndex = 0` [S1, unofficial].
        *   **Propagate Z (Previous Slice)**: Retrieve `uPreviousCellIndexZ` from `pPreviousSliceCellIndices[uXRegSpace, uYRegSpace]`. Shift right by 4 bits (`>> 4`) to align the top-face bits of the previous cube with the current cube's top face. OR into `uCellIndex` [S1, unofficial].
            $$ uCellIndex \ |= \ (uPreviousCellIndexZ \gg 4) $$
        *   **Propagate Y (Previous Row)**: Retrieve `uPreviousCellIndexY` from `pPreviousRowCellIndices[uXRegSpace]`. Mask with `204` (binary `11001100`, bits 7,6,3,2) to isolate relevant bits. Shift right by 2 bits (`>> 2`). OR into `uCellIndex` [S1, unofficial].
            $$ uCellIndex \ |= \ ((uPreviousCellIndexY \ \& \ 204) \gg 2) $$
        *   **Propagate X (Previous Cell)**: Retrieve `uPreviousCellIndexX` from `uPreviousCellIndex`. Mask with `170` (binary `10101010`, bits 7,5,3,1) to isolate relevant bits. Shift right by 1 bit (`>> 1`). OR into `uCellIndex` [S1, unofficial].
            $$ uCellIndex \ |= \ ((uPreviousCellIndexX \ \& \ 170) \gg 1) $$
        *   **Sample Current Corner (111)**: Sample the voxel at the current position (corner 111, the "far" corner in the positive direction). If the converted density is below the threshold $T$, set the least significant bit (128) of `uCellIndex` [S1, unofficial].
            $$ \text{if } (\text{density}(111) < T) \text{ then } uCellIndex \ |= \ 128 $$
        *   **Update State**:
            *   Set `uPreviousCellIndex = uCellIndex` [S1, unofficial].
            *   Update `pPreviousRowCellIndices[uXRegSpace] = uCellIndex` [S1, unofficial].
            *   Update `pPreviousSliceCellIndices[uXRegSpace, uYRegSpace] = uCellIndex` [S1, unofficial].

    *   **Edge Intersection Check**:
        *   Look up the edge mask: `uEdge = EdgeTable[uCellIndex]` [S1, unofficial].
        *   If `uEdge` is non-zero, process intersected edges. The algorithm checks specific bits of `uEdge` corresponding to edges 64 (X-axis negative), 32 (Y-axis negative), and 1024 (Z-axis negative) [S1, unofficial]. The source code explicitly handles these three negative-direction edges during the vertex generation phase to manage boundary conditions and vertex storage [S1, unofficial].

    *   **Vertex Generation (Negative Edges)**:
        *   **Edge 64 (X-)**: If `(uEdge & 64)` and `uXRegSpace > 0`:
            *   Sample voxel `v011` (corner 011).
            *   Calculate interpolation factor: $fInterp = \frac{T - \text{density}(011)}{\text{density}(111) - \text{density}(011)}$ [S1, unofficial].
            *   Calculate position: $P = (uXRegSpace - 1 + fInterp, uYRegSpace, uZRegSpace)$ [S1, unofficial].
            *   Scale position by 256: $P_{scaled} = P \times 256$ [S1, unofficial].
            *   Create vertex, add to result, and store index in `pIndices[uXRegSpace, uYRegSpace]` [S1, unofficial].
        *   **Edge 32 (Y-)**: If `(uEdge & 32)` and `uYRegSpace > 0`:
            *   Sample voxel `v101` (corner 101).
            *   Calculate interpolation factor: $fInterp = \frac{T - \text{density}(101)}{\text{density}(111) - \text{density}(101)}$ [S1, unofficial].
            *   Calculate position: $P = (uXRegSpace, uYRegSpace - 1 + fInterp, uZRegSpace)$ [S1, unofficial].
            *   Scale position by 256.
            *   Create vertex, add to result, and store index in `pIndices[uXRegSpace, uYRegSpace]` [S1, unofficial].
        *   **Edge 1024 (Z-)**: If `(uEdge & 1024)` and `uZRegSpace > 0`:
            *   Sample voxel `v110` (corner 110).
            *   Calculate interpolation factor: $fInterp = \frac{T - \text{density}(110)}{\text{density}(111) - \text{density}(110)}$ [S1, unofficial].
            *   Calculate position: $P = (uXRegSpace, uYRegSpace, uZRegSpace - 1 + fInterp)$ [S1, unofficial].
            *   Scale position by 256.
            *   Create vertex, add to result, and store index in `pIndices[uXRegSpace, uYRegSpace]` [S1, unofficial].

    *   **Triangle Generation**:
        *   If `uXRegSpace != 0`, `uYRegSpace != 0`, and `uZRegSpace != 0`:
            *   Initialize `indlist[12]` [S1, unofficial].
            *   Map the 12 edge bits (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048) to indices in `indlist`. Retrieve stored vertex indices from `pPreviousIndices` (for Z-1 neighbors) or `pIndices` (for current slice neighbors) based on the edge bit and neighbor coordinates [S1, unofficial].
            *   Iterate through `TriTable[uCellIndex]` in steps of 3. For each triplet of edge indices $(e_0, e_1, e_2)$:
                *   Retrieve vertex indices $v_0 = indlist[e_0]$, $v_1 = indlist[e_1]$, $v_2 = indlist[e_2]$ [S1, unofficial].
                *   If all three are valid (not -1), add triangle $(v_0, v_1, v_2)$ to the result [S1, unofficial].

    *   **Loop Cleanup**:
        *   After the X loop, move the sampler positive X [S1, unofficial].
        *   After the Y loop, move the start of the row positive Y [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bitwise_marching_cubes(voxel_grid, threshold, width, height, depth):
    # Standard Marching Cubes lookup tables [G]
    EDGE_TABLE = [...] # 256 entries, uint16
    TRI_TABLE = [...]  # 256 entries, int16[]
    
    # Data structures per evidence [S1, unofficial]
    pPreviousSliceCellIndices = [[0] * height for _ in range(width)]
    pPreviousRowCellIndices = [0] * width
    pIndices = [[None] * height for _ in range(width)]
    pPreviousIndices = [[None] * height for _ in range(width)]
    uPreviousCellIndex = 0
    
    result_vertices = []
    result_triangles = []
    
    def get_density(x, y, z):
        if 0 <= x < width and 0 <= y < height and 0 <= z < depth:
            return voxel_grid[x][y][z]
        return 0.0 # Boundary handling [G]
    
    def create_vertex(x, y, z):
        sx = int(x * 256.0)
        sy = int(y * 256.0)
        sz = int(z * 256.0)
        idx = len(result_vertices)
        result_vertices.append((sx, sy, sz))
        return idx
    
    def get_vertex_index(edge_bit, x, y, z):
        # Map edge bit to stored vertex index based on evidence [S1, unofficial]
        # Negative edges (64, 32, 1024) are stored at pIndices[x][y]
        # Positive edges are stored at neighbor coordinates in pIndices or pPreviousIndices
        if edge_bit == 64: return pIndices[x][y]
        if edge_bit == 32: return pIndices[x][y]
        if edge_bit == 1024: return pIndices[x][y]
        if edge_bit == 1: return pIndices[x][y]
        if edge_bit == 2: return pIndices[x][y]
        if edge_bit == 4: return pIndices[x][y]
        if edge_bit == 8: return pIndices[x][y]
        if edge_bit == 16: return pIndices[x][y]
        if edge_bit == 128: return pIndices[x][y]
        if edge_bit == 256: return pIndices[x][y]
        if edge_bit == 512: return pIndices[x][y]
        if edge_bit == 2048: return pIndices[x][y]
        return -1 # Fallback [G]
    
    for z in range(depth):
        # Swap buffers for Z iteration [S1, unofficial]
        pPreviousIndices, pIndices = pIndices, pPreviousIndices
        
        for y in range(height):
            uPreviousCellIndex = 0
            
            for x in range(width):
                uCellIndex = 0
                
                # 1. Propagate from Previous Slice (Z-1) [S1, unofficial]
                if z > 0:
                    uPrevZ = pPreviousSliceCellIndices[x][y]
                    uCellIndex |= (uPrevZ >> 4)
                
                # 2. Propagate from Previous Row (Y-1) [S1, unofficial]
                if y > 0:
                    uPrevY = pPreviousRowCellIndices[x]
                    uCellIndex |= ((uPrevY & 204) >> 2)
                
                # 3. Propagate from Previous Cell (X-1) [S1, unofficial]
                uCellIndex |= ((uPreviousCellIndex & 170) >> 1)
                
                # 4. Sample Current Corner (111) [S1, unofficial]
                d111 = get_density(x, y, z)
                if d111 < threshold:
                    uCellIndex |= 128
                
                # 5. Update State [S1, unofficial]
                uPreviousCellIndex = uCellIndex
                pPreviousRowCellIndices[x] = uCellIndex
                if z > 0:
                    pPreviousSliceCellIndices[x][y] = uCellIndex
                
                # 6. Determine Edges [S1, unofficial]
                uEdge = EDGE_TABLE[uCellIndex]
                
                if uEdge != 0:
                    # Edge 64 (X-) [S1, unofficial]
                    if (uEdge & 64) and x > 0:
                        d011 = get_density(x-1, y, z)
                        if d111 != d011:
                            fInterp = (threshold - d011) / (d111 - d011)
                            vx = x - 1 + fInterp
                            vy = y
                            vz = z
                            v = create_vertex(vx, vy, vz)
                            pIndices[x][y] = v
                    
                    # Edge 32 (Y-) [S1, unofficial]
                    if (uEdge & 32) and y > 0:
                        d101 = get_density(x, y-1, z)
                        if d111 != d101:
                            fInterp = (threshold - d101) / (d111 - d101)
                            vx = x
                            vy = y - 1 + fInterp
                            vz = z
                            v = create_vertex(vx, vy, vz)
                            pIndices[x][y] = v
                            
                    # Edge 1024 (Z-) [S1, unofficial]
                    if (uEdge & 1024) and z > 0:
                        d110 = get_density(x, y, z-1)
                        if d111 != d110:
                            fInterp = (threshold - d110) / (d111 - d110)
                            vx = x
                            vy = y
                            vz = z - 1 + fInterp
                            v = create_vertex(vx, vy, vz)
                            pIndices[x][y] = v
                    
                    # 7. Generate Triangles [S1, unofficial]
                    if x > 0 and y > 0 and z > 0:
                        indlist = [-1] * 12
                        # Map edge bits to indices in indlist [S1, unofficial]
                        for i, bit in enumerate([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]):
                            if uEdge & bit:
                                indlist[i] = get_vertex_index(bit, x, y, z)
                        
                        # Iterate TriTable [S1, unofficial]
                        tri_data = TRI_TABLE[uCellIndex]
                        i = 0
                        while i < len(tri_data) and tri_data[i] != -1:
                            e0 = tri_data[i]
                            e1 = tri_data[i+1]
                            e2 = tri_data[i+2]
                            
                            v0_idx = indlist[e0]
                            v1_idx = indlist[e1]
                            v2_idx = indlist[e2]
                            
                            if v0_idx != -1 and v1_idx != -1 and v2_idx != -1:
                                result_triangles.append((v0_idx, v1_idx, v2_idx))
                            
                            i += 3

    return result_vertices, result_triangles
```

### Parameters
*   **Threshold**: The density value below which a voxel is considered part of the surface [S1, unofficial]. Typical value is not specified in the source code, but it is a runtime parameter [S1, unofficial].
*   **Position Scaling**: Vertex positions are scaled by 256.0f before storage to maintain precision [S1, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Conditions**: Vertex generation for negative direction edges (64, 32, 1024) requires checking if the current coordinate is greater than 0 (`uXRegSpace > 0`, etc.) to avoid accessing invalid previous cells [S1, unofficial]. Index generation also requires `uXRegSpace != 0`, `uYRegSpace != 0`, and `uZRegSpace != 0` [S1, unofficial].
*   **Zero Gradient Normals**: If a voxel has the same density as its neighbors (e.g., solid voxel surrounded by empty ones), the gradient can be zero, leading to zero interpolated normals. The source code notes that normal computation is currently disabled (`//const FVector n111 = ...`) [S1, unofficial].
*   **Performance Trade-off**: The code keeps vertex/edge generation inline despite performance overhead because moving it to a function requires passing ~10 parameters, which adds overhead and slows down the occupied cell case by 10-20% [S1, unofficial].

## Operating characteristics

*   **Time Complexity**: $O(N)$ where $N$ is the number of voxels, as each voxel is processed once in a single pass. The bitwise propagation reduces the number of voxel lookups compared to naive implementations, but the source notes that retrieving voxel values is not the main cost; bitwise combining is [S1, unofficial].
*   **Memory Complexity**: $O(W \times H)$ for the cell index and vertex index buffers, where $W$ and $H$ are the width and height of the volume. This is significantly less than storing indices for all voxels [S1, unofficial].
*   **Measured Performance**: The inline version runs in 34ms on an empty volume on an i7 4790 CPU (single thread) [S1, unofficial].
*   **Strengths**: Faster than calling `setPosition()` for every corner due to bitwise propagation [S1, unofficial]. Efficient memory usage by reusing buffers [S1, unofficial].
*   **Limitations**: Packing 4 cell indices into a 32-bit value was considered but rejected due to complexity and packing/unpacking costs [S1, unofficial]. Normal computation is not handled in the active code path [S1, unofficial].

## Background

*   **Origin**: The method is implemented in the PolyVox library, modified for use in Unreal Engine 4 by Jay Stevens [S1, unofficial]. The original PolyVox library was created by David Williams and Matthew Williams [S1, unofficial].
*   **History**: The bitwise propagation technique was developed to optimize the inner loop of Marching Cubes by avoiding redundant voxel lookups for shared corners [S1, unofficial].
*   **Usage**: Used in voxel-based terrain generation and mesh extraction in game engines and 3D modeling tools [S1, S2, unofficial].

## Sources

[S1] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
[S2] Llama version of Voxel Compression, https://www.flyriver.com/l/voxel-compression, fetched 2026-10-27 (unofficial)
