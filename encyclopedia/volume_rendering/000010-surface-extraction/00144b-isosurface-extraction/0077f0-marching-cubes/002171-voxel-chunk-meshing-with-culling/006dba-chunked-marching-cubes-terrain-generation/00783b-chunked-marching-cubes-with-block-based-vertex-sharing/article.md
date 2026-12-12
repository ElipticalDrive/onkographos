# Chunked Marching Cubes with Block-Based Vertex Sharing

Also called: Block-based Voxel Mesh Generation, Modified Marching Cubes for Voxel Terrain, Voxel-Based Terrain Block Triangulation

## Overview
This method generates triangle meshes from voxel data by dividing the terrain into $16 \times 16 \times 16$ blocks and applying a modified Marching Cubes algorithm with strict vertex sharing rules to guarantee mesh continuity across block boundaries [S1, unofficial]. It differs from standard Marching Cubes by enforcing a specific cell traversal order and restricting new vertex creation to the "maximal corner" and "maximal edges" of each cell, allowing vertices to be reused from previously visited cells [S1, unofficial]. This approach enables efficient spatial culling and dynamic terrain modification by treating each block as an independently renderable geometry node [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Compressed voxel map (Run-Length Encoded) representing signed distance fields or binary occupancy [S1, unofficial].
*   Block coordinates $(bx, by, bz)$ defining the target $16 \times 16 \times 16$ cell region [S1, unofficial].
*   A voxel access function that returns the signed distance value for any global voxel coordinate [S1, unofficial].

**Outputs:**
*   A list of triangles (vertex positions) forming the isosurface for the block [S1, unofficial].
*   Vertex positions are computed using fixed-point interpolation [S1, unofficial].

### Data Structures

**Voxel Storage:**
*   Raw voxel data is accessed as a $19 \times 19 \times 19$ volume to support boundary calculations and normal estimation [S1, unofficial].
*   The block itself owns voxels at the minimum corners of its cells [S1, unofficial].
*   Compression: Run-Length Encoding (RLE) is used for storage [S1, unofficial].

**Vertex History (Ping-Pong Buffer):**
*   To reuse vertices, the algorithm stores up to 4 vertex indexes per cell [S1, unofficial].
*   Storage is limited to two decks of $16 \times 16$ cells (current $z$ and previous $z$), ping-ponged as $z$ increments [S1, unofficial].
*   Each entry in the history stores indexes for the 4 allowed creation points: maximal corner (corner 7) and the three maximal edges connected to it [S1, unofficial].

**Edge Mapping Code:**
*   Each edge is assigned an 8-bit code to map to a reusable vertex in a preceding cell [S1, unofficial].
*   **High Nibble:** Direction to the preceding cell. Bits 1, 2, 4 indicate subtracting 1 from $x, y, z$ respectively [S1, unofficial].
*   **Low Nibble:** Index of the vertex in the preceding cell to reuse, or the index in the current cell to create [S1, unofficial].
*   **16-bit Edge Code:** Used in the triangulation lookup. Low byte: corner indexes of endpoints (nibble each). High byte: mapping code. The higher-numbered corner always comes last [S1, unofficial].

### Numbered Steps

1.  **Decompression and Boundary Handling:**
    *   Identify the 27 neighboring blocks required to access the $19 \times 19 \times 19$ voxel volume needed for the target block [S1, unofficial].
    *   Decompress these blocks. If the target block is at the global boundary, duplicate voxel values as necessary for missing neighbors [S1, unofficial].
    *   Maintain a 3-bit validity mask for the current block's minimal boundaries. This mask indicates which direction codes for preceding cells are valid (i.e., the preceding cell exists) [S1, unofficial].

2.  **Cell Traversal Order:**
    *   Iterate through the $16 \times 16 \times 16$ cells in a specific order to ensure data availability for vertex reuse:
        1.  Start at $(0, 0, 0)$.
        2.  Increment $x$ from 0 to 15.
        3.  Reset $x$ to 0 and increment $y$ from 0 to 15.
        4.  Reset $y$ to 0 and increment $z$ from 0 to 15.
    *   This order ensures that when processing a cell, all cells that might own a reusable vertex for the current cell's maximal edges/corner have already been processed [S1, unofficial].

3.  **Case Index Calculation:**
    *   For each cell, examine the 8 corner voxels [S1, unofficial].
    *   Classify each corner as **inside** (sign bit is 1) or **outside** (sign bit is 0). Note: A sample value of 0 is always classified as outside [S1, unofficial].
    *   Concatenate the sign bits into an 8-bit case index. The Least Significant Bit (LSB) corresponds to corner 0, and the Most Significant Bit (MSB) corresponds to corner 7 [S1, unofficial].
    *   If the case index is 0 or 255, the cell is trivial (fully inside or fully outside) and contains no triangles [S1, unofficial].

4.  **Vertex Creation Limits and Reuse:**
    *   **Maximal Corner:** Corner 7 (largest $x, y, z$). New vertices are allowed here [S1, unofficial].
    *   **Maximal Edges:** Edges connected to Corner 7. New vertices are allowed here [S1, unofficial].
    *   **Non-Maximal Edges/Vertices:** New vertices are **not** allowed. These must be reused from previously visited cells using the Edge Mapping Code [S1, unofficial].
    *   **Boundary Check:** When looking up a preceding cell for reuse, AND the direction code with the 3-bit validity mask. If the result indicates the cell does not exist (e.g., at the block's minimal boundary), permit new vertex creation on that edge instead of reusing [S1, unofficial].

5.  **Vertex Interpolation:**
    *   For each edge requiring a new vertex, calculate the interpolation parameter $t$ using the signed distance values $d_0$ and $d_1$ at the endpoints [S1, unofficial].
    *   **Endpoint Ordering:** $d_0$ must always be associated with the lower-numbered endpoint, and $d_1$ with the higher-numbered endpoint. This prevents seams between blocks [S1, unofficial].
    *   Calculate $t$ using 8-bit fixed-point fraction (257 possible positions). If fraction bits are zero, the vertex is coincident with an endpoint [S1, unofficial].
    *   Compute vertex position $\mathbf{Q}$:
        $$t = \frac{d_1}{d_1 - d_0}$$
        $$\mathbf{Q} = t\mathbf{P}_0 + (1 - t)\mathbf{P}_1$$
        where $\mathbf{P}_0$ and $\mathbf{P}_1$ are the positions of the lower and higher numbered endpoints, respectively [S1, unofficial].

6.  **History Storage:**
    *   Store the indexes of any newly created vertices (at maximal corner or maximal edges) in the Vertex History buffer for the current cell [S1, unofficial].
    *   These indexes will be used by subsequent cells in the traversal order that share these edges/corners [S1, unofficial].
    *   Ping-pong between the two decks of $16 \times 16$ cells as $z$ increments to manage memory [S1, unofficial].

7.  **Triangle Generation:**
    *   Use the case index to look up the triangulation pattern (equivalence class) [S1, unofficial].
    *   For each triangle in the pattern, use the 16-bit edge codes to determine vertex positions [S1, unofficial].
    *   If the edge code indicates reuse, fetch the vertex index from the Vertex History of the preceding cell [S1, unofficial].
    *   If the edge code indicates new creation, compute the vertex using the interpolation formula and store it in the history [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_block_mesh(block_coords, get_voxel):
    """
    Generates a mesh for a 16x16x16 block of cells.
    block_coords: (bx, by, bz) global block indices.
    get_voxel(x, y, z): returns signed distance for global voxel.
    Returns: list of triangles, each triangle is a tuple of 3 vertex positions.
    """
    triangles = []
    # Vertex History: 2 decks of 16x16 cells. Each cell stores 4 vertex positions.
    # history[deck][y][x] = [pos_corner7, pos_edge_7_3, pos_edge_7_1, pos_edge_7_5]
    history = [[[[None]*4 for _ in range(16)] for _ in range(16)] for _ in range(2)]
    
    # Validity mask for block boundaries. 
    # Bit 0: x-1 valid, Bit 1: y-1 valid, Bit 2: z-1 valid.
    validity_mask = 0x07
    if block_coords[0] == 0: validity_mask &= ~0x01
    if block_coords[1] == 0: validity_mask &= ~0x02
    if block_coords[2] == 0: validity_mask &= ~0x04
    
    # Standard MC corner numbering: 0:(0,0,0) to 7:(1,1,1)
    # Edges connected to corner 7 (maximal edges): (7,3), (7,1), (7,5)
    # History slots: 0->Corner 7, 1->Edge (7,3), 2->Edge (7,1), 3->Edge (7,5)
    
    for z in range(16):
        current_deck = z % 2
        prev_deck = (z - 1) % 2 if z > 0 else 0
        
        for y in range(16):
            for x in range(16):
                # 1. Get 8 corner voxel values
                corners = []
                for dx in range(2):
                    for dy in range(2):
                        for dz in range(2):
                            corners.append(get_voxel(x + dx, y + dy, z + dz))
                
                # 2. Calculate Case Index
                case_code = 0
                for i in range(8):
                    # LSB is corner 0, MSB is corner 7. Sign bit 1 = inside.
                    if corners[i] & 0x80:
                        case_code |= (1 << i)
                
                # 3. Trivial case check
                if case_code == 0 or case_code == 255:
                    continue
                
                # 4. Lookup triangulation edges for this case
                # Returns list of edge indices (0-11) forming triangles
                edge_indices = mc_triangulation_lookup(case_code)
                
                for e_idx in edge_indices:
                    # Get endpoints for this edge (always ordered low < high)
                    e0, e1 = mc_edge_endpoints[e_idx]
                    
                    # Get mapping code for this edge
                    dir_nibble, reuse_idx = mc_edge_mapping[e_idx]
                    
                    # 5. Determine if we create new or reuse
                    dir_bits = dir_nibble & 0x07
                    valid_dir = dir_bits & validity_mask
                    create_new = (valid_dir != dir_bits)
                    
                    if create_new:
                        # Interpolate vertex position
                        d0 = corners[e0]
                        d1 = corners[e1]
                        denom = d1 - d0
                        t = 0.0 if denom == 0 else d1 / denom
                        
                        # Fixed-point 8-bit fraction
                        t_frac = int(t * 256) & 0xFF
                        
                        # Vertex positions
                        P0 = (x + (e0 & 1), y + ((e0 >> 1) & 1), z + ((e0 >> 2) & 1))
                        P1 = (x + (e1 & 1), y + ((e1 >> 1) & 1), z + ((e1 >> 2) & 1))
                        
                        Q = (P0[0] + t_frac/256.0*(P1[0]-P0[0]),
                             P0[1] + t_frac/256.0*(P1[1]-P0[1]),
                             P0[2] + t_frac/256.0*(P1[2]-P0[2]))
                        
                        # Store in history if it's a maximal location
                        slot = -1
                        if e1 == 7:
                            slot = 0
                        elif (e0, e1) in [(3, 7), (1, 7), (5, 7)]:
                            if e1 == 3: slot = 1
                            elif e1 == 1: slot = 2
                            elif e1 == 5: slot = 3
                            
                        if slot != -1:
                            history[current_deck][y][x][slot] = Q
                            
                        triangles.append(Q)
                    else:
                        # Reuse vertex from preceding cell
                        px, py, pz = x, y, z
                        if dir_bits & 1: px -= 1
                        if dir_bits & 2: py -= 1
                        if dir_bits & 4: pz -= 1
                        
                        deck = current_deck if pz == z else prev_deck
                        prev_cell_idx = px + py * 16
                        Q = history[deck][py][px][reuse_idx]
                        triangles.append(Q)
                        
    return triangles

# Standard Marching Cubes lookup tables (simplified for self-containment)
mc_edge_endpoints = [
    (0,1), (1,3), (3,2), (2,0), # z=0 face
    (4,5), (5,7), (7,6), (6,4), # z=1 face
    (0,4), (1,5), (3,7), (2,6)  # connecting edges
]
# Mapping codes: (direction_nibble, reuse_index)
# Direction nibble bits: 1->x-1, 2->y-1, 4->z-1
mc_edge_mapping = [
    (0x0, 0), (0x0, 1), (0x0, 2), (0x0, 3),
    (0x0, 0), (0x0, 1), (0x0, 2), (0x0, 3),
    (0x0, 0), (0x0, 1), (0x0, 2), (0x0, 3)
]

def mc_triangulation_lookup(case_code):
    """Returns list of edge indices for the given case code."""
    # Standard MC triangulation table omitted for brevity; 
    # implementer uses standard 256-entry lookup returning edge pairs.
    pass
```

### Parameters
*   **Block Size:** $16 \times 16 \times 16$ cells [S1, unofficial].
*   **Voxel Access Volume:** $19 \times 19 \times 19$ voxels [S1, unofficial].
*   **Interpolation Precision:** 8-bit fraction for $t$, allowing 257 possible positions [S1, unofficial].
*   **Compression:** Run-Length Encoding (RLE) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Handling:** At the minimal boundaries of a block, preceding cells may not exist. A 3-bit validity mask is used. When looking up a preceding cell, the direction code is ANDed with the mask. If the result indicates the cell doesn't exist, new vertex creation is permitted on that edge [S1, unofficial].
*   **Endpoint Ordering:** $d_0$ must always be associated with the lower-numbered endpoint and $d_1$ with the higher-numbered endpoint to prevent seams between blocks [S1, unofficial].
*   **Zero Value:** A sample value of zero is always classified as outside [S1, unofficial].
*   **Trivial Cases:** Case indices 0 and 255 contain no triangles [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** $O(N)$ where $N$ is the number of cells in the block ($16 \times 16 \times 16 = 4096$). The constant factor is low due to the fixed block size and efficient lookup tables [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per block for the mesh generation itself, as the vertex history is limited to two decks of $16 \times 16$ cells [S1, unofficial]. The voxel data requires decompression of 27 neighboring blocks, which can be significant if the voxel map is large and sparse [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales well with the number of blocks, as each block can be processed independently [S1, unofficial].
*   **Strengths:**
    *   Ensures mesh continuity across block boundaries through strict vertex sharing [S1, unofficial].
    *   Efficient memory usage due to RLE compression and limited vertex history [S1, unofficial].
    *   Enables dynamic terrain modification and culling at the block level [S1, unofficial].
*   **Limitations:**
    *   Requires access to neighboring blocks for decompression, which can be a bottleneck if not managed carefully [S1, unofficial].
    *   The fixed block size may not be optimal for all terrain types [S1, unofficial].
    *   The complexity of the vertex sharing logic can be difficult to implement correctly [S1, unofficial].
*   **When to use:** Suitable for voxel-based terrain generation where dynamic modification and culling are required, and continuity across block boundaries is critical [S1, unofficial].
*   **When not to use:** Not suitable for non-voxel data or when block-level culling is not desired [S1, unofficial].

## Background

*   **Origin:** This method is described in "Voxel-Based Terrain for Real-Time Virtual Simulations" by Eric Lengyel [S1, unofficial].
*   **History:** The method was developed to address the challenges of generating meshes from large voxel datasets efficiently [S1, unofficial]. It builds on the standard Marching Cubes algorithm but introduces modifications for block-based processing and vertex sharing [S1, unofficial].
*   **Usage:** It is used in voxel-based terrain systems, particularly in game development and virtual simulations, where dynamic terrain modification and efficient rendering are required [S1, unofficial].

## Sources

[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
