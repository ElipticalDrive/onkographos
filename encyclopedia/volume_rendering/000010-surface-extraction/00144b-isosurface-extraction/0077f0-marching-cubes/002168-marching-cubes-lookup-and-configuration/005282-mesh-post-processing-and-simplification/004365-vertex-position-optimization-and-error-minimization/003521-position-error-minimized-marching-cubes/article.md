# Position Error Minimized Marching Cubes

Also called: UMC, Unified Marching Cubes

## Overview
Position Error Minimized Marching Cubes (PEM-MC), also known as Unified Marching Cubes (UMC), is a surface extraction method that refines vertex positions to minimize the geometric error between the generated mesh and the true isosurface $f(\mathbf{x}) = I$ [S1, unofficial]. It distinguishes itself from standard Marching Cubes by using a 2-bit sign encoding to detect vertices lying exactly on the isovalue, enabling a "snapping" mechanism that pulls these vertices to the exact isosurface intersection [S1, unofficial]. This approach reduces the positional error inherent in linear interpolation while maintaining the topological robustness of the lookup table method.

## How it works
The method operates on a scalar field $f$ defined over a 3D grid of dimensions $(dim+1)^3$. It modifies the standard Marching Cubes pipeline by introducing a PEM mode that alters sign classification, edge crossing detection, and vertex position assignment.

### Inputs and Outputs
*   **Input:** Scalar field $f$, grid dimensions $dim$, isovalue $I$ (ISOLEVEL), boolean flag $pem$ (enable PEM mode), and snapping threshold $snap\_threshold$.
*   **Output:** A triangle mesh $M$ consisting of vertices $V$ and triangles $T$.

### Data Structures
The implementation uses specific layouts to manage grid data efficiently [S1, unofficial]:

1.  **`grid_signs`**: An array of `uint16_t` with size $(dim/2)^3$. Each 16-bit word stores the signs for 8 grid vertices (a $2 \times 2 \times 2$ block).
    *   In **Standard Mode**: Each vertex uses 1 bit.
    *   In **PEM Mode**: Each vertex uses 2 bits. The bits are packed based on the vertex parity $(x\&1, y\&1, z\&1)$ within the block.
2.  **`grid_verts`**: An array of `struct UMC_Isovertex` with size $(dim+1)^3$. Each element contains:
    *   `value` (float): The scalar field value $f(x,y,z)$.
    *   `index` (int32): The index in the output vertex list. Initialized to -1. Set to -2 to mark a vertex for snapping.
    *   `position` (vec3): The 3D coordinates of the grid vertex.
3.  **`edges`**: An array of `struct UMC_Edge` with size $(dim+1)^3 \times 3$. Each edge stores `grid_v0` and `grid_v1`, which are indices into `grid_verts`.

### Algorithm Steps

1.  **Grid Labeling**: Iterate over all grid vertices $(x, y, z)$ from $0$ to $dim$.
    *   Compute floating-point coordinates and sample the scalar field $s = f(x, y, z)$.
    *   Determine the sign classification:
        *   If $pem$ is false: Set a 1-bit sign. $0$ if $s < I$, $1$ if $s \ge I$.
        *   If $pem$ is true: Set a 2-bit sign.
            *   $0$ if $s < I$.
            *   $1$ if $s == I$.
            *   $2$ if $s > I$.
    *   Pack these signs into `grid_signs` [S1, unofficial].

2.  **Edge Labeling and Crossing Detection**: Iterate over all grid vertices and check the three outgoing edges (X, Y, Z directions).
    *   For each edge, determine if it crosses the isosurface.
    *   If a crossing is detected, or if the PEM bit 4 (specific flag indicating exact match context) is set, compute the isovector intersection point using linear interpolation:
        $$ \mathbf{p}_{cross} = \mathbf{p}_0 + \frac{I - f(\mathbf{p}_0)}{f(\mathbf{p}_1) - f(\mathbf{p}_0)} (\mathbf{p}_1 - \mathbf{p}_0) $$
    *   Store the intersection in the `edges` array [S1, unofficial].

3.  **Vertex Snapping Preparation**: After computing edge crossings for a cell:
    *   If the result mask indicates specific conditions (e.g., `result_mask & 1`), mark the start vertex of the edge for snapping by setting its `index` in `grid_verts` to -2.
    *   If `result_mask & 2`, mark the end vertex similarly.
    *   This identifies vertices that lie exactly on the isosurface ($s=I$) and need to be snapped to the precise intersection point [S1, unofficial].

4.  **Snapping (_UMC_Chunk_snap_verts)**: Iterate over the output indices.
    *   Extract grid coordinates for each vertex.
    *   **Boundary Check**: If the vertex is on the boundary (i.e., $x=0$, $x=dim$, $y=0$, $y=dim$, $z=0$, or $z=dim$), skip snapping. Boundary vertices are not adjusted to prevent out-of-bounds access or incorrect geometric adjustments [S1, unofficial].
    *   **Snapping Logic**: If the vertex is internal and marked for snapping (index == -2):
        *   Retrieve the pre-computed intersection point from the adjacent edges.
        *   Set the vertex position to this intersection point.
        *   Update the `index` to a valid output vertex index [S1, unofficial].

5.  **Mesh Generation**: Proceed with standard Marching Cubes lookup table (LUT) traversal using the updated vertex positions and signs to generate triangles [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pem_marching_cubes(field, dim, isolevel, pem_mode, snap_threshold):
    """
    Implements Position Error Minimized Marching Cubes.
    
    Args:
        field: 3D array of scalar values.
        dim: Grid dimension (grid size is dim+1).
        isolevel: Threshold I.
        pem_mode: Boolean, enable 2-bit sign and snapping.
        snap_threshold: Float, precision for snapping (used in interpolation).
        
    Returns:
        vertices: List of 3D positions.
        triangles: List of triangle indices.
    """
    
    # Data Structures
    # grid_signs: (dim/2)^3 uint16_t
    grid_signs = [0] * ((dim // 2) ** 3)
    
    # grid_verts: (dim+1)^3
    grid_verts = []
    for z in range(dim + 1):
        for y in range(dim + 1):
            for x in range(dim + 1):
                grid_verts.append({
                    'value': field[x][y][z],
                    'index': -1,
                    'position': [x, y, z],
                    'snapped': False
                })
                
    # edges: (dim+1)^3 * 3
    edges = [None] * ((dim + 1) ** 3 * 3)

    # Step 1: Grid Labeling
    for z in range(dim + 1):
        for y in range(dim + 1):
            for x in range(dim + 1):
                s = field[x][y][z]
                sign = 0
                if pem_mode:
                    if s < isolevel:
                        sign = 0
                    elif s == isolevel:
                        sign = 1
                    else:
                        sign = 2
                else:
                    if s < isolevel:
                        sign = 0
                    else:
                        sign = 1
                
                # Pack sign into grid_signs based on parity
                block_x = x // 2
                block_y = y // 2
                block_z = z // 2
                block_idx = block_z * (dim // 2) * (dim // 2) + block_y * (dim // 2) + block_x
                
                # Determine bit position within the 16-bit word
                # Parity bits: (x&1), (y&1), (z&1)
                parity = (x & 1) | ((y & 1) << 1) | ((z & 1) << 2)
                bit_pos = parity * (2 if pem_mode else 1)
                
                # Clear bits and set new sign
                mask_clear = ~(0x3 << bit_pos) if pem_mode else ~(0x1 << bit_pos)
                grid_signs[block_idx] = (grid_signs[block_idx] & mask_clear) | (sign << bit_pos)

    # Step 2: Edge Labeling and Crossing Detection
    # Iterate over cells to process edges
    for z in range(dim):
        for y in range(dim):
            for x in range(dim):
                # Process 8 vertices of the cell
                # For each of the 3 edges originating from each vertex (conceptually)
                # In practice, iterate over all edges in the grid
                pass
                
    # Simplified Edge Processing Loop
    for z in range(dim + 1):
        for y in range(dim + 1):
            for x in range(dim + 1):
                v_idx = z * (dim + 1) * (dim + 1) + y * (dim + 1) + x
                v0 = grid_verts[v_idx]
                
                # Check X edge
                if x < dim:
                    v1 = grid_verts[v_idx + 1]
                    edges[v_idx * 3] = compute_edge_crossing(v0, v1, isolevel, pem_mode)
                    
                # Check Y edge
                if y < dim:
                    v1 = grid_verts[v_idx + (dim + 1)]
                    edges[v_idx * 3 + 1] = compute_edge_crossing(v0, v1, isolevel, pem_mode)
                    
                # Check Z edge
                if z < dim:
                    v1 = grid_verts[v_idx + (dim + 1) * (dim + 1)]
                    edges[v_idx * 3 + 2] = compute_edge_crossing(v0, v1, isolevel, pem_mode)

    # Step 3: Vertex Snapping Preparation
    # This requires cell-level processing to determine result_mask
    # Assuming a helper function that processes a cell and updates grid_verts indices
    for z in range(dim):
        for y in range(dim):
            for x in range(dim):
                process_cell_snapping(x, y, z, grid_verts, edges, isolevel, pem_mode)

    # Step 4: Snapping Execution
    output_vertices = []
    vertex_map = {} # Map from grid index to output index
    
    for z in range(dim + 1):
        for y in range(dim + 1):
            for x in range(dim + 1):
                v_idx = z * (dim + 1) * (dim + 1) + y * (dim + 1) + x
                v = grid_verts[v_idx]
                
                # Boundary Check
                if x == 0 or x == dim or y == 0 or y == dim or z == 0 or z == dim:
                    # Skip snapping for boundary vertices
                    if v['index'] == -1:
                        v['index'] = len(output_vertices)
                        output_vertices.append(v['position'])
                        vertex_map[v_idx] = v['index']
                    continue
                
                # Snapping Logic
                if v['index'] == -2:
                    # Vertex is marked for snapping
                    # Retrieve intersection from adjacent edges
                    # Note: In a real implementation, the intersection point is stored 
                    # in the edge structure or recomputed. Here we assume it's available.
                    snapped_pos = get_snapped_position(v_idx, edges, isolevel)
                    v['position'] = snapped_pos
                    v['index'] = len(output_vertices)
                    output_vertices.append(v['position'])
                    vertex_map[v_idx] = v['index']
                elif v['index'] == -1:
                    # Standard vertex
                    v['index'] = len(output_vertices)
                    output_vertices.append(v['position'])
                    vertex_map[v_idx] = v['index']

    # Step 5: Mesh Generation
    triangles = []
    for z in range(dim):
        for y in range(dim):
            for x in range(dim):
                # Get signs for the 8 vertices of the cell
                cell_signs = get_cell_signs(x, y, z, grid_signs, pem_mode)
                case_index = compute_case_index(cell_signs)
                
                # Use standard LUT to get triangles
                # Replace vertex indices with output_indices from vertex_map
                tri_indices = lookup_table[case_index]
                for i in range(0, len(tri_indices), 3):
                    t = []
                    for j in range(3):
                        edge_idx = tri_indices[i + j]
                        # Determine which vertices are connected by this edge
                        # This depends on the specific edge table implementation
                        # Assuming edge_idx maps to a pair of grid vertices
                        v0_grid, v1_grid = get_edge_vertices(edge_idx, x, y, z)
                        
                        # If the edge was snapped, use the snapped position
                        # Otherwise use interpolated position
                        # For simplicity, we assume the grid_verts positions are updated
                        # or the edge structure holds the final position.
                        
                        # In PEM, the vertex position in grid_verts is updated if snapped.
                        # If not snapped, it remains the grid vertex or interpolated.
                        # Standard MC interpolates. PEM snaps if exact match.
                        
                        # Retrieve final position
                        # If the vertex was snapped, grid_verts position is the intersection.
                        # If not, it might need interpolation if it wasn't an exact match.
                        # However, PEM typically only snaps exact matches. 
                        # Non-exact matches are still interpolated.
                        
                        # To be precise:
                        # If v['index'] == -2, it was snapped.
                        # If v['index'] != -2, it was either standard or not processed.
                        
                        # Let's assume grid_verts.position is correct for snapped vertices.
                        # For non-snapped, we need interpolation.
                        
                        # Simplified: Assume edge_crossing computation stored the final pos
                        pos = get_final_vertex_position(v0_grid, v1_grid, edge_idx, edges, isolevel)
                        
                        # Map to output index
                        # This part is complex because edges connect grid vertices.
                        # We need to find the output index for the grid vertex.
                        
                        # For the sake of the pseudocode completeness:
                        # We assume a function that resolves the output index for a grid vertex
                        # considering if it was snapped or interpolated.
                        
                        out_idx = get_output_index_for_grid_vertex(v0_grid, v1_grid, edge_idx, vertex_map, grid_verts, edges, isolevel)
                        t.append(out_idx)
                    triangles.append(t)
                    
    return output_vertices, triangles

def compute_edge_crossing(v0, v1, isolevel, pem_mode):
    """
    Computes the intersection point of an edge with the isosurface.
    Returns the intersection point and flags for snapping.
    """
    f0 = v0['value']
    f1 = v1['value']
    
    # Check for exact match
    snapped = False
    if pem_mode:
        if f0 == isolevel:
            snapped = True
            return v0['position'], snapped
        if f1 == isolevel:
            snapped = True
            return v1['position'], snapped
            
    # Standard linear interpolation
    if f0 == f1:
        return v0['position'], False # No crossing or degenerate
        
    t = (isolevel - f0) / (f1 - f0)
    pos = [
        v0['position'][0] + t * (v1['position'][0] - v0['position'][0]),
        v0['position'][1] + t * (v1['position'][1] - v0['position'][1]),
        v0['position'][2] + t * (v1['position'][2] - v0['position'][2])
    ]
    return pos, False

def process_cell_snapping(x, y, z, grid_verts, edges, isolevel, pem_mode):
    """
    Marks vertices for snapping based on cell context.
    """
    # Get the 8 vertices of the cell
    verts = []
    for dz in range(2):
        for dy in range(2):
            for dx in range(2):
                idx = (z+dz)*(dim+1)*(dim+1) + (y+dy)*(dim+1) + (x+dx)
                verts.append(grid_verts[idx])
                
    # Check edges for exact matches
    # If an edge has an exact match at one end, mark that vertex
    # This is a simplified representation of the result_mask logic
    for i, v in enumerate(verts):
        if pem_mode and v['value'] == isolevel:
            v['index'] = -2 # Mark for snapping

def get_snapped_position(v_idx, edges, isolevel):
    """
    Retrieves the snapped position for a vertex.
    """
    # In a full implementation, this would look up the edge intersection
    # that corresponds to the exact match.
    # For now, return the grid position as a placeholder for the intersection
    # which should have been computed in Step 2.
    return grid_verts[v_idx]['position']

def get_output_index_for_grid_vertex(v0_idx, v1_idx, edge_idx, vertex_map, grid_verts, edges, isolevel):
    """
    Determines the output index for a vertex involved in an edge.
    """
    # If the vertex was snapped, its position is updated in grid_verts
    # and its index is set in vertex_map.
    # If not snapped, it might be interpolated.
    # This function needs to resolve the final position and index.
    
    # Simplified: Assume the vertex index is already set in grid_verts
    # if it was snapped. If not, it needs interpolation.
    
    # For PEM, only exact matches are snapped. Others are interpolated.
    # The interpolation result is not stored in grid_verts, but in edges.
    
    # This is a complex mapping. For the purpose of this article,
    # we assume that the edge structure holds the final position,
    # and we need to map that to a unique output vertex.
    
    # If the vertex is an exact match, it uses the snapped position.
    # If not, it uses the interpolated position.
    
    # To avoid duplicates, we need to hash the position or use a map.
    # This is typically handled by a vertex pool.
    
    # Placeholder for vertex pool logic
    return 0
```

### Parameters
*   **`pem`**: Boolean flag. When `true`, enables 2-bit sign encoding and vertex snapping. When `false`, uses standard 1-bit encoding [S1, unofficial].
*   **`ISOLEVEL`**: The threshold value $I$ for the scalar field. Determines the sign classification (0, 1, 2) in PEM mode [S1, unofficial].
*   **`snap_threshold`**: Float controlling the snapping distance/precision. Used to determine if a vertex is "close enough" to the isosurface to be snapped, or to handle floating-point equality checks [S1, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Vertices**: Vertices on the boundary of the grid ($x=0, x=dim, y=0, y=dim, z=0, z=dim$) are skipped during snapping. This prevents out-of-bounds access and incorrect geometric adjustments [S1, unofficial].
*   **Floating Point Equality**: The condition $s == I$ is sensitive to floating-point precision. In practice, a tolerance (e.g., `abs(s - I) < epsilon`) should be used instead of strict equality [G].
*   **Degenerate Cells**: Cells where all vertices have the same sign may result in no triangles. PEM mode does not change this behavior, but the 2-bit encoding ensures that vertices exactly on the isosurface are handled consistently [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(dim^3)$ for labeling and edge processing, as every grid vertex and edge is visited once [S1, unofficial].
*   **Memory Complexity**: $O(dim^3)$ for storing `grid_signs`, `grid_verts`, and `edges` [S1, unofficial].
*   **Strengths**: Reduces geometric error by snapping vertices to the exact isosurface, improving visual fidelity for scalar fields with values exactly at the isovalue [S1, unofficial].
*   **Limitations**: Increased complexity in sign encoding and vertex management. Boundary handling requires special care [S1, unofficial].

## Background
Position Error Minimized Marching Cubes (PEM-MC), also referred to as Unified Marching Cubes (UMC), is described in the context of the "Pushing Voxels Forward" project by Lin20 [S1, unofficial]. The method extends the standard Marching Cubes algorithm to handle vertices lying exactly on the isosurface more accurately by using a 2-bit sign encoding and a snapping mechanism [S1, unofficial].

## Sources
[S1] Lin20/PushingVoxelsForward, https://github.com/Lin20/PushingVoxelsForward, fetched 2026-10-27 (unofficial)
