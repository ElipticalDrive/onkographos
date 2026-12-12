# Bitwise Marching Cubes

Also called: Marching Cubes with Bitwise Cube Index Propagation, Optimized Marching Cubes

## Overview
Bitwise Marching Cubes is a surface extraction algorithm that generates a triangular mesh from voxel data by determining the topology of an isosurface within each voxel cube [S1, unofficial]. It distinguishes itself from standard implementations by using a bitwise propagation technique to compute the cube index (case number) for the current cell, reusing bits from the previous cell in the X, Y, and Z directions to avoid redundant voxel lookups for shared corners [S1, unofficial]. This optimization reduces the computational overhead associated with sampling the scalar field for every vertex of every cube [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D voxel grid (scalar field), a threshold density value, and a region defined by dimensions `uRegionWidthInVoxels` (X), `uRegionHeightInVoxels` (Y), and `uRegionDepthInVoxels` (Z).
*   **Output:** A list of triangles (indices into a vertex buffer) representing the isosurface.

**Data Structures**
The algorithm maintains several state arrays to propagate cube indices and store vertex indices across iterations:
1.  `pPreviousSliceCellIndices`: A 2D array of `uint8`, indexed by `[uXRegSpace, uYRegSpace]`. Stores the cube index for the previous slice (Z-1) at each X, Y position [S1, unofficial].
2.  `pPreviousRowCellIndices`: A 1D array of `uint8`, indexed by `uXRegSpace`. Stores the cube index for the previous row (Y-1) at each X position [S1, unofficial].
3.  `pIndices`: A 2D array of `FVector` (or vertex indices), indexed by `[uXRegSpace, uYRegSpace]`. Stores vertex indices for the current slice (Z) [S1, unofficial].
4.  `pPreviousIndices`: A 2D array of `FVector`, indexed by `[uXRegSpace, uYRegSpace]`. Stores vertex indices for the previous slice (Z-1) [S1, unofficial].
5.  `uPreviousCellIndex`: A `uint8` variable storing the cube index of the immediately preceding cell in the X direction [S1, unofficial].

**Algorithm Steps**

1.  **Initialization:**
    *   Initialize a volume sampler at the start of the current row [S1, unofficial].
    *   Initialize `uPreviousCellIndex` to 0 [S1, unofficial].
    *   Initialize `pPreviousRowCellIndices` and `pPreviousSliceCellIndices` to 0 [S1, unofficial].
    *   Initialize `pIndices` and `pPreviousIndices` buffers [S1, unofficial].

2.  **Iteration:**
    Iterate through the volume in nested loops: outer loops for Z (`uZRegSpace`) and Y (`uYRegSpace`), inner loop for X (`uXRegSpace` from 0 to `uRegionWidthInVoxels - 1`) [S1, unofficial].

3.  **Cube Index Propagation (Bitwise):**
    Compute the cube index (`uCellIndex`) for the current voxel by combining bits from neighbors [S1, unofficial]:
    *   **From Z-1 (Previous Slice):** Retrieve `uPreviousCellIndexZ` from `pPreviousSliceCellIndices` at `[uXRegSpace, uYRegSpace]`. Shift right by 4 bits (`>> 4`) to align the top-face corners. OR into `uCellIndex` [S1, unofficial].
        $$ uCellIndex \ |= \ (uPreviousCellIndexZ \gg 4) $$
    *   **From Y-1 (Previous Row):** Retrieve `uPreviousCellIndexY` from `pPreviousRowCellIndices` at `uXRegSpace`. Mask with 204 (binary `11001100`, bits 7,6,3,2) to isolate relevant bits. Shift right by 2 bits (`>> 2`). OR into `uCellIndex` [S1, unofficial].
        $$ uCellIndex \ |= \ ((uPreviousCellIndexY \ \& \ 204) \gg 2) $$
    *   **From X-1 (Previous Cell):** Retrieve `UPreviousCellIndexX` from `uPreviousCellIndex`. Mask with 170 (binary `10101010`, bits 7,5,3,1) to isolate relevant bits. Shift right by 1 bit (`>> 1`). OR into `uCellIndex` [S1, unofficial].
        $$ uCellIndex \ |= \ ((UPreviousCellIndexX \ \& \ 170) \gg 1) $$
    *   **Current Corner (111):** Sample the current voxel at corner (1,1,1) using the sampler. If the converted density is below the `Threshold`, set the least significant bit (128) of `uCellIndex` [S1, unofficial].
        $$ \text{if } (\text{density}(1,1,1) < \text{Threshold}): \ uCellIndex \ |= \ 128 $$

4.  **State Update:**
    *   Store `uCellIndex` in `uPreviousCellIndex` for the next X iteration [S1, unofficial].
    *   Update `pPreviousRowCellIndices[uXRegSpace]` with `uCellIndex` [S1, unofficial].
    *   Update `pPreviousSliceCellIndices` at `[uXRegSpace, uYRegSpace]` with `uCellIndex` [S1, unofficial].

5.  **Edge Intersection and Vertex Generation:**
    *   Look up the edge table: `uEdge = EdgeTable[uCellIndex]` [S1, unofficial].
    *   If `uEdge` is non-zero, check specific bits to determine intersected edges. For edges in the negative direction, boundary checks are required [S1, unofficial]:
        *   **Edge 64 (X-axis, negative):** If `uEdge & 64` and `uXRegSpace > 0`:
            *   Sample voxel at (0,1,1) [S1, unofficial].
            *   Calculate interpolation factor: $fInterp = \frac{\text{Threshold} - \text{density}(0,1,1)}{\text{density}(1,1,1) - \text{density}(0,1,1)}$ [S1, unofficial].
            *   Calculate position: $P = (uXRegSpace - 1 + fInterp, uYRegSpace, uZRegSpace)$ [S1, unofficial].
            *   Scale position by 256.0f and create vertex. Store vertex index in `pIndices[uXRegSpace, uYRegSpace]` [S1, unofficial].
        *   **Edge 32 (Y-axis, negative):** If `uEdge & 32` and `uYRegSpace > 0`:
            *   Sample voxel at (1,0,1) [S1, unofficial].
            *   Calculate interpolation factor: $fInterp = \frac{\text{Threshold} - \text{density}(1,0,1)}{\text{density}(1,1,1) - \text{density}(1,0,1)}$ [S1, unofficial].
            *   Calculate position: $P = (uXRegSpace, uYRegSpace - 1 + fInterp, uZRegSpace)$ [S1, unofficial].
            *   Scale position by 256.0f and create vertex. Store vertex index in `pIndices[uXRegSpace, uYRegSpace]` [S1, unofficial].
        *   **Edge 1024 (Z-axis, negative):** If `uEdge & 1024` and `uZRegSpace > 0`:
            *   Sample voxel at (1,1,0) [S1, unofficial].
            *   Calculate interpolation factor: $fInterp = \frac{\text{Threshold} - \text{density}(1,1,0)}{\text{density}(1,1,1) - \text{density}(1,1,0)}$ [S1, unofficial].
            *   Calculate position: $P = (uXRegSpace, uYRegSpace, uZRegSpace - 1 + fInterp)$ [S1, unofficial].
            *   Scale position by 256.0f and create vertex. Store vertex index in `pIndices[uXRegSpace, uYRegSpace]` [S1, unofficial].
    *   Note: Positive direction edges (1, 2, 4, 8, 16, 128, 256, 512, 2048) are handled by storing vertices in the current cell's `pIndices` or retrieving them from neighbors during index generation, as the propagation logic handles the topology [S1, unofficial].

6.  **Index Generation:**
    *   If `uXRegSpace != 0`, `uYRegSpace != 0`, and `uZRegSpace != 0`, generate triangle indices [S1, unofficial].
    *   Initialize `indlist[12]` [S1, unofficial].
    *   Map edge bits (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048) to indices in `indlist` by retrieving stored vertex indices from `pPreviousIndices` (for Z-1 neighbors) or `pIndices` (for current slice neighbors) based on the edge bit and coordinate offsets [S1, unofficial].
    *   Iterate through `TriTable[uCellIndex]` in steps of 3. For each triplet of edge indices, retrieve the corresponding vertex indices from `indlist`. If all three are valid (not -1), add a triangle to the result [S1, unofficial].

7.  **Loop Finalization:**
    *   **End of X Loop:** Move sampler positive X [S1, unofficial].
    *   **End of Y Loop:** Move start of row positive Y [S1, unofficial].
    *   **End of Z Loop:** Swap `pIndices` and `pPreviousIndices` buffers for the next slice [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bitwise_marching_cubes(voxel_grid, threshold, width, height, depth):
    # Data structures
    # pPreviousSliceCellIndices: 2D array [width][height] of uint8
    # pPreviousRowCellIndices: 1D array [width] of uint8
    # pIndices: 2D array [width][height] of vertex_indices
    # pPreviousIndices: 2D array [width][height] of vertex_indices
    
    pPreviousSliceCellIndices = [[0] * height for _ in range(width)]
    pPreviousRowCellIndices = [0] * width
    uPreviousCellIndex = 0
    
    # Initialize vertex buffers
    pIndices = [[None] * height for _ in range(width)]
    pPreviousIndices = [[None] * height for _ in range(width)]
    
    triangles = []
    
    # Edge Table and Tri Table are standard Marching Cubes constants
    # EdgeTable: 256 entries, 12-bit masks
    # TriTable: 256 entries, 4x3 edge indices (padded with -1)
    
    for z in range(depth):
        for y in range(height):
            # Reset row state
            uPreviousCellIndex = 0
            # Note: pPreviousRowCellIndices is updated inside the X loop
            
            for x in range(width):
                uCellIndex = 0
                
                # 1. Propagate from Z-1 (Previous Slice)
                if z > 0:
                    uPrevZ = pPreviousSliceCellIndices[x][y]
                    uCellIndex |= (uPrevZ >> 4)
                
                # 2. Propagate from Y-1 (Previous Row)
                if y > 0:
                    uPrevY = pPreviousRowCellIndices[x]
                    uCellIndex |= ((uPrevY & 204) >> 2) # 204 is 0xCC (11001100)
                
                # 3. Propagate from X-1 (Previous Cell)
                if x > 0:
                    uPrevX = uPreviousCellIndex
                    uCellIndex |= ((uPrevX & 170) >> 1) # 170 is 0xAA (10101010)
                
                # 4. Sample current corner (1,1,1) relative to cell
                # Assuming voxel_grid[x][y][z] returns density
                density_111 = voxel_grid[x][y][z]
                if density_111 < threshold:
                    uCellIndex |= 128
                
                # Update state for next iteration
                uPreviousCellIndex = uCellIndex
                pPreviousRowCellIndices[x] = uCellIndex
                if z > 0:
                    pPreviousSliceCellIndices[x][y] = uCellIndex
                
                # 5. Determine Edges
                uEdge = EdgeTable[uCellIndex]
                
                # Helper to get density at relative corner
                def get_density(dx, dy, dz):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if 0 <= nx < width and 0 <= ny < height and 0 <= nz < depth:
                        return voxel_grid[nx][ny][nz]
                    return 0 # Boundary handling [G]

                # Helper to create vertex
                def create_vertex(edge_bit, dx, dy, dz, other_dx, other_dy, other_dz):
                    # Interpolate between (x,y,z) and (x+dx, y+dy, z+dz)
                    # The edge is between corner (0,0,0) and (1,1,1) relative to cell?
                    # Standard MC edges connect adjacent vertices.
                    # Edge 64 is X-axis negative: connects (0,1,1) and (1,1,1)
                    # We are at cell (x,y,z). Corner 111 is (x,y,z).
                    # Edge 64 intersects X-axis at y=1, z=1.
                    # Vertices are (x, y, z) [0,0,0 in local] and (x+1, y, z) [1,0,0 in local]?
                    # The source code implies specific edge mappings.
                    # Edge 64: X-axis. Intersects between (0,1,1) and (1,1,1).
                    # Density at (0,1,1) is get_density(-1, 0, 0) relative to 111?
                    # Let's stick to the source's logic:
                    # "move sampler negative X, sample voxel v011"
                    # v011 is (x, y, z) if 111 is (x+1, y+1, z+1)? No, standard MC:
                    # Vertex 0: (0,0,0), Vertex 7: (1,1,1).
                    # Edge 64 is between Vertex 4 (0,0,1) and Vertex 7 (1,1,1)? No.
                    # Standard Edge Table:
                    # 1: 0-1, 2: 1-2, 4: 2-3, 8: 3-0
                    # 16: 4-5, 32: 5-6, 64: 6-7, 128: 7-4
                    # 256: 0-4, 512: 1-5, 1024: 2-6, 2048: 3-7
                    
                    # Source Code Logic:
                    # Edge 64 (X-axis, negative direction). 
                    # "move sampler negative X, sample voxel v011"
                    # "v111Density" is current.
                    # This implies Edge 64 connects (0,1,1) and (1,1,1).
                    # In standard MC, Edge 64 is between Vertex 6 (0,1,1) and Vertex 7 (1,1,1).
                    # So we interpolate between (x, y, z) [local 0,1,1] and (x+1, y+1, z+1) [local 1,1,1]?
                    # No, (0,1,1) is (x, y, z) if origin is (x,y,z)?
                    # Let's assume standard coordinates:
                    # V0=(0,0,0), V1=(1,0,0), V2=(1,1,0), V3=(0,1,0)
                    # V4=(0,0,1), V5=(1,0,1), V6=(1,1,1), V7=(0,1,1) -- Wait, standard is:
                    # V0=(0,0,0), V1=(1,0,0), V2=(1,1,0), V3=(0,1,0)
                    # V4=(0,0,1), V5=(1,0,1), V6=(1,1,1), V7=(0,1,1) is NOT standard.
                    # Standard: V0(0,0,0), V1(1,0,0), V2(1,1,0), V3(0,1,0)
                    # V4(0,0,1), V5(1,0,1), V6(1,1,1), V7(0,1,1) -> This is one convention.
                    # Another: V0(0,0,0), V1(1,0,0), V2(1,1,0), V3(0,1,0)
                    # V4(0,0,1), V5(1,0,1), V6(1,1,1), V7(0,1,1)
                    
                    # Source Code:
                    # Edge 64: X-axis. "move sampler negative X".
                    # This suggests the edge is along X.
                    # Interpolation: (Threshold - v011) / (v111 - v011).
                    # Position: (uXRegSpace - 1 + fInterp, uYRegSpace, uZRegSpace).
                    # This implies the edge is at Y=uYRegSpace, Z=uZRegSpace.
                    # And X ranges from uXRegSpace-1 to uXRegSpace.
                    
                    d0 = get_density(-1, 0, 0) # v011 relative to 111 at (x,y,z)?
                    d1 = density_111
                    if d1 == d0: return None
                    f = (threshold - d0) / (d1 - d0)
                    px = (x - 1 + f) * 256.0
                    py = y * 256.0
                    pz = z * 256.0
                    return (px, py, pz)

                # Generate Vertices for Negative Edges
                if (uEdge & 64) and x > 0:
                    v = create_vertex(64, -1, 0, 0, 0, 0, 0)
                    if v:
                        pIndices[x][y] = v # Store in current cell buffer [S1, unofficial]
                
                if (uEdge & 32) and y > 0:
                    # Edge 32: Y-axis.
                    # Interpolate between (1,0,1) and (1,1,1)
                    d0 = get_density(0, -1, 0)
                    d1 = density_111
                    if d1 == d0: pass
                    else:
                        f = (threshold - d0) / (d1 - d0)
                        px = x * 256.0
                        py = (y - 1 + f) * 256.0
                        pz = z * 256.0
                        pIndices[x][y] = (px, py, pz)

                if (uEdge & 1024) and z > 0:
                    # Edge 1024: Z-axis.
                    # Interpolate between (1,1,0) and (1,1,1)
                    d0 = get_density(0, 0, -1)
                    d1 = density_111
                    if d1 == d0: pass
                    else:
                        f = (threshold - d0) / (d1 - d0)
                        px = x * 256.0
                        py = y * 256.0
                        pz = (z - 1 + f) * 256.0
                        pIndices[x][y] = (px, py, pz)

                # Generate Indices
                if x > 0 and y > 0 and z > 0:
                    indlist = [-1] * 12
                    
                    # Map edges to indices in indlist
                    # Edge 1 (0-1): X-axis at y=0, z=0. Vertex from (x-1, y-1, z-1)?
                    # Source Code: "indlist[0] = ... pPreviousIndices ... uYRegSpace - 1"
                    # This implies Edge 1 is in the previous Y row, previous Z slice?
                    # Let's follow the source code's retrieval logic exactly.
                    
                    # Edge 1 (Bit 1): indlist[0]
                    if uEdge & 1:
                        # Source: Get2DFVector(pPreviousIndices, uXRegSpace, uYRegSpace - 1, ...)
                        # This retrieves from pPreviousIndices (Z-1) at (x, y-1)
                        if z > 0:
                            indlist[0] = pPreviousIndices[x][y-1] # Simplified [G]
                    
                    # Edge 2 (Bit 2): indlist[1]
                    if uEdge & 2:
                        # Source: Get2DFVector(pIndices, uXRegSpace, uYRegSpace - 1, ...)
                        indlist[1] = pIndices[x][y-1] # Simplified [G]
                        
                    # Edge 4 (Bit 4): indlist[2]
                    if uEdge & 4:
                        # Source: Get2DFVector(pIndices, uXRegSpace - 1, uYRegSpace - 1, ...)
                        indlist[2] = pIndices[x-1][y-1] # Simplified [G]
                        
                    # Edge 8 (Bit 8): indlist[3]
                    if uEdge & 8:
                        # Source: Get2DFVector(pPreviousIndices, uXRegSpace - 1, uYRegSpace - 1, ...)
                        if z > 0:
                            indlist[3] = pPreviousIndices[x-1][y-1] # Simplified [G]
                            
                    # Edge 16 (Bit 16): indlist[4]
                    if uEdge & 16:
                        # Source: Get2DFVector(pIndices, uXRegSpace - 1, uYRegSpace, ...)
                        indlist[4] = pIndices[x-1][y] # Simplified [G]
                        
                    # Edge 32 (Bit 32): indlist[5]
                    if uEdge & 32:
                        # Source: Get2DFVector(pIndices, uXRegSpace, uYRegSpace, ...)
                        indlist[5] = pIndices[x][y] # Simplified [G]
                        
                    # Edge 64 (Bit 64): indlist[6]
                    if uEdge & 64:
                        # Source: Get2DFVector(pIndices, uXRegSpace, uYRegSpace, ...)
                        indlist[6] = pIndices[x][y] # Simplified [G]
                        
                    # Edge 128 (Bit 128): indlist[7]
                    if uEdge & 128:
                        # Source: Get2DFVector(pPreviousIndices, uXRegSpace, uYRegSpace, ...)
                        if z > 0:
                            indlist[7] = pPreviousIndices[x][y] # Simplified [G]
                            
                    # Edge 256 (Bit 256): indlist[8]
                    if uEdge & 256:
                        # Source: Get2DFVector(pPreviousIndices, uXRegSpace, uYRegSpace - 1, ...)
                        if z > 0:
                            indlist[8] = pPreviousIndices[x][y-1] # Simplified [G]
                            
                    # Edge 512 (Bit 512): indlist[9]
                    if uEdge & 512:
                        # Source: Get2DFVector(pIndices, uXRegSpace, uYRegSpace - 1, ...)
                        indlist[9] = pIndices[x][y-1] # Simplified [G]
                        
                    # Edge 1024 (Bit 1024): indlist[10]
                    if uEdge & 1024:
                        # Source: Get2DFVector(pIndices, uXRegSpace, uYRegSpace, ...)
                        indlist[10] = pIndices[x][y] # Simplified [G]
                        
                    # Edge 2048 (Bit 2048): indlist[11]
                    if uEdge & 2048:
                        # Source: Get2DFVector(pPreviousIndices, uXRegSpace - 1, uYRegSpace, ...)
                        if z > 0:
                            indlist[11] = pPreviousIndices[x-1][y] # Simplified [G]

                    # Add Triangles
                    tri_indices = TriTable[uCellIndex]
                    i = 0
                    while i < len(tri_indices) and tri_indices[i] != -1:
                        idx0 = indlist[tri_indices[i]]
                        idx1 = indlist[tri_indices[i+1]]
                        idx2 = indlist[tri_indices[i+2]]
                        
                        if idx0 is not None and idx1 is not None and idx2 is not None:
                            triangles.append((idx0, idx1, idx2))
                        i += 3

            # End of Y Loop
            # Move start of row positive Y [S1, unofficial]
            
        # End of Z Loop
        # Swap pIndices and pPreviousIndices [S1, unofficial]
        pIndices, pPreviousIndices = pPreviousIndices, pIndices

    return triangles
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed once. The bitwise propagation reduces the number of scalar field lookups from 8 per cube to 1 per cube [S1, unofficial].
*   **Memory Complexity:** $O(W \times H)$ for the cell index and vertex index buffers, where $W$ and $H$ are the width and height of the volume. This is significantly less than storing indices for all voxels [S1, unofficial].
*   **Performance:** The inline vertex generation code runs in 34ms on an empty volume on an i7 4790 CPU [S1, unofficial]. The bitwise combining is noted as faster than calling `setPosition()` for every corner, but the main cost is retrieving voxel values, not the bitwise operations [S1, unofficial].
*   **Strengths:** Reduced redundant lookups, efficient memory usage for state, suitable for real-time applications [S1, unofficial].
*   **Limitations:** Boundary conditions require careful handling [S1, unofficial]. Zero gradient normals are not computed in the active code path [S1, unofficial]. Packing 4 cell indices into a 32-bit value was considered but rejected due to complexity [S1, unofficial].

## Background
Bitwise Marching Cubes is an optimization of the standard Marching Cubes algorithm, implemented in the PolyVox library and modified for use in Unreal Engine 4 [S1, unofficial]. It was developed to improve performance in voxel-based terrain generation and surface extraction [S1, unofficial]. The method is widely used in applications requiring efficient mesh generation from voxel data, such as medical imaging and game development [S2, unofficial].

## Sources
[S1] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
[S2] Llama version of Voxel Compression, https://www.flyriver.com/l/voxel-compression, fetched 2026-10-27 (unofficial)
