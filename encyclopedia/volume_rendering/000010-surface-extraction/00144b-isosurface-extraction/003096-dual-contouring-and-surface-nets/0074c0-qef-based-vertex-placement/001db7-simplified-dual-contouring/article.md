# Simplified Dual Contouring

Also called: Dual Contouring (Simplified/Naive), Dual Contouring with Point Averaging, naive dual contouring

## Overview
Simplified Dual Contouring is a surface extraction method that generates geometry from a scalar field or point cloud by averaging all intersection points per cell instead of solving a Quadratic Error Function (QEF) to determine vertex positions [S1, unofficial]. It places a single vertex at the center of every voxel cell where the scalar field values at the eight corners exhibit a sign change along any axis-aligned edge, and constructs a quad mesh by connecting these vertices based on their relative positions in the grid [S2, unofficial]. Unlike standard Dual Contouring, which minimizes a QEF to place vertices optimally within the cell, this method uses a fixed geometric heuristic (averaging or centering) to bypass the linear system solve, trading geometric accuracy for computational simplicity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on a 3D grid. The implementation assumes an interface `DCInput` providing bounds, scalar values at integer grid coordinates, and gradient vectors (normals) at those coordinates [S2, unofficial].
*   **Output:** A mesh defined by a vertex buffer, a normal buffer, and an index list forming quadrilaterals [S2, unofficial].

**Data Structures:**
*   `DCBounds`: Struct containing `x`, `y`, `z` fields, each a tuple `(i32, i32)` representing inclusive start and exclusive end bounds for each axis [S2, unofficial].
*   `vertex_map`: A hash map mapping grid positions (`IVec3`) to vertex indices (`u32`) in the vertex buffer [S2, unofficial].
*   `vertex_buffer`: List of vertex positions `[f32; 3]` [S2, unofficial].
*   `normal_buffer`: List of normal vectors `[f32; 3]` [S2, unofficial].
*   `index_list`: List of vertex indices forming quads [S2, unofficial].

**Algorithm Steps:**
1.  Initialize empty `vertex_buffer`, `normal_buffer`, `index_list`, and `vertex_map` [S2, unofficial].
2.  Define fixed plane basis vectors to ensure outward-facing quads: `planes = [(IVec3::X, IVec3::Y), (IVec3::Z, IVec3::X), (IVec3::Y, IVec3::Z)]` [S2, unofficial]. Changing this order causes mesh faces to invert [S2, unofficial].
3.  Loop over the grid cells defined by `bounds` [S2, unofficial]. For each cell at integer coordinates $(x, y, z)$:
    a.  Call `dc_place_vertex` to determine if the cell intersects the isosurface and to compute the vertex position [S2, unofficial].
    b.  If a vertex is returned:
        i.  Insert the position $(x, y, z)$ into `vertex_map` with the value `vertex_buffer.len()` as `u32` [S2, unofficial].
        ii. Push the vertex position to `vertex_buffer` [S2, unofficial].
        iii. Push the gradient at $(x, y, z)$ to `normal_buffer` [S2, unofficial].
        iv. For each `(basis_1, basis_2)` in `planes`, call `check_quad` to generate mesh indices [S2, unofficial].
4.  Return the constructed `DCOutput` struct [S2, unofficial].

**Vertex Placement (`dc_place_vertex`):**
1.  Retrieve scalar values at the 8 corners of the cell:
    *   $p_0 = (x, y, z)$, $p_1 = (x+1, y, z)$, $p_2 = (x+1, y+1, z)$, $p_3 = (x, y+1, z)$
    *   $p_4 = (x, y, z+1)$, $p_5 = (x+1, y, z+1)$, $p_6 = (x+1, y+1, z+1)$, $p_7 = (x, y+1, z+1)$ [S2, unofficial].
2.  Iterate through edges defined by indices $i$ from 0 to 6 [S2, unofficial]. Check for a sign change between $p_i$ and $p_{i+1}$ using the function `sign_change(a, b)` [S2, unofficial]:
    $$ \text{sign\_change}(a, b) = (\max(a, b) > 0 \land \min(a, b) < 0) \lor (a = 0 \land b \neq 0) \lor (a \neq 0 \land b = 0) $$
3.  If a sign change is detected on any edge, the cell intersects the isosurface [S2, unofficial]. Return the cell center as the vertex position:
    $$ v = [x + 0.5, y + 0.5, z + 0.5] $$
    *Note: Source [S1, unofficial] describes an alternative where all intersection points are averaged. However, the provided implementation [S2, unofficial] returns the fixed center if *any* sign change is found. The text notes that averaging is used in some variants to avoid QEF calculation [S1, unofficial].*
4.  If no sign change is found, return `None` [S2, unofficial].

**Quad Generation (`check_quad`):**
1.  Given a vertex position `position` and basis vectors `basis_1`, `basis_2`:
    *   $top\_left = position - basis_1$
    *   $top\_right = position$
    *   $bottom\_left = position - basis_1 - basis_2$ [S2, unofficial]
    *   $bottom\_right = position - basis_2$
2.  Check if `bottom_left` is within bounds and if `vertex_map` contains entries for `top_left`, `bottom_left`, and `bottom_right` [S2, unofficial].
3.  If all conditions are met, create a quad using the indices from `vertex_map` [S2, unofficial]. The winding order is determined by the sign of the scalar value at `position`: if `input.get_value(position) > 0`, the quad is created with clockwise winding; otherwise, counter-clockwise (implied by "outward-facing" requirement) [S2, unofficial].

**Parameters:**
*   **Threshold:** The scalar field value used to detect intersections. In one implementation, this is set to `DCManager.radius * 0.55f` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dc_meshing(input_data, bounds):
    """
    input_data: Object implementing get_value(x,y,z) -> float and get_gradient(x,y,z) -> [float, float, float]
    bounds: Tuple of ((x_min, x_max), (y_min, y_max), (z_min, z_max))
    Returns: (vertices, normals, indices)
    """
    vertices = []
    normals = []
    indices = []
    vertex_map = {} # Maps (x,y,z) tuple to index in vertices list

    # Fixed plane basis vectors to ensure outward-facing quads
    # Order matters: changing this causes mesh faces to invert [S2, unofficial]
    planes = [
        ((1, 0, 0), (0, 1, 0)), # X, Y
        ((0, 0, 1), (1, 0, 0)), # Z, X
        ((0, 1, 0), (0, 0, 1))  # Y, Z
    ]

    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    z_min, z_max = bounds[2]

    # Loop over cells. Note: bounds are typically inclusive start, exclusive end for iteration
    for x in range(x_min, x_max - 1):
        for y in range(y_min, y_max - 1):
            for z in range(z_min, z_max - 1):
                vertex = dc_place_vertex(input_data, x, y, z)
                
                if vertex is not None:
                    position = (x, y, z)
                    vertex_idx = len(vertices)
                    
                    vertex_map[position] = vertex_idx
                    vertices.append(vertex)
                    normals.append(input_data.get_gradient(x, y, z))

                    for basis_1, basis_2 in planes:
                        check_quad(position, basis_1, basis_2, vertex_map, indices, input_data, bounds)

    return vertices, normals, indices

def sign_change(a, b):
    """Returns True if a and b have different signs or one is zero and the other is not."""
    if (max(a, b) > 0 and min(a, b) < 0):
        return True
    if (a == 0 and b != 0):
        return True
    if (a != 0 and b == 0):
        return True
    return False

def dc_place_vertex(input_data, x, y, z):
    """
    Checks for sign changes along the 7 edges of the cell.
    If found, returns the cell center [x+0.5, y+0.5, z+0.5].
    """
    # Corner values
    p = [
        input_data.get_value(x, y, z),
        input_data.get_value(x + 1, y, z),
        input_data.get_value(x + 1, y + 1, z),
        input_data.get_value(x, y + 1, z),
        input_data.get_value(x, y, z + 1),
        input_data.get_value(x + 1, y, z + 1),
        input_data.get_value(x + 1, y + 1, z + 1),
        input_data.get_value(x, y + 1, z + 1)
    ]

    # Check edges 0-6 against 1-7
    for i in range(7):
        if sign_change(p[i], p[i+1]):
            return [x + 0.5, y + 0.5, z + 0.5]
            
    return None

def check_quad(position, basis_1, basis_2, vertex_map, indices, input_data, bounds):
    """
    position: (x, y, z)
    basis_1, basis_2: (dx, dy, dz) tuples
    """
    x, y, z = position
    b1x, b1y, b1z = basis_1
    b2x, b2y, b2z = basis_2

    # Calculate neighbor positions
    top_left = (x - b1x, y - b1y, z - b1z)
    top_right = (x, y, z)
    bottom_left = (x - b1x - b2x, y - b1y - b2y, z - b1z - b2z)
    bottom_right = (x - b2x, y - b2y, z - b2z)

    # Check bounds for bottom_left
    x_min, x_max = bounds[0]
    y_min, y_max = bounds[1]
    z_min, z_max = bounds[2]
    
    if (bottom_left[0] > x_min and bottom_left[1] > y_min and bottom_left[2] > z_min):
        # Check if all required vertices exist in the map
        if (top_left in vertex_map and 
            bottom_left in vertex_map and 
            bottom_right in vertex_map):
            
            idx_tl = vertex_map[top_left]
            idx_tr = vertex_map[top_right]
            idx_bl = vertex_map[bottom_left]
            idx_br = vertex_map[bottom_right]

            # Determine winding based on scalar value at current position
            # If value > 0, clockwise; otherwise counter-clockwise (to face outward)
            val = input_data.get_value(position[0], position[1], position[2])
            
            if val > 0:
                # Clockwise
                indices.extend([idx_tl, idx_tr, idx_br, idx_bl])
            else:
                # Counter-Clockwise (standard for outward normals in many systems)
                indices.extend([idx_tl, idx_bl, idx_br, idx_tr])
```

## Subtopics

### [Dual Contouring with Adaptive Split Selection](3667-dual-contouring-with-adaptive-split-selection.md)
Dual Contouring with Adaptive Split Selection is a mesh extraction method that converts voxel grid data into a triangle mesh by constructing quads from connected voxels and splitting them into triangles based on geometric alignment or weight products.

### [Gradient-Consistent Quadrilateral Splitting](11144-gradient-consistent-quadrilateral-splitting.md)
Gradient-Consistent Quadrilateral Splitting is a post-processing step that splits quadrilaterals formed by four neighboring dual vertices into triangles using a gamma parameter derived from gradient consistency or scalar field values. It resolves quad triangulation ambiguity by selecting diagonal splits based on the dot product of normalized gradients at opposite vertices, differing from sibling methods by relying on this fixed gamma-based heuristic rather than adaptive geometric criteria.

## Operating characteristics
**Time and Memory Complexity:**
The algorithm iterates over each cell in the grid once, performing constant-time checks for sign changes and hash map lookups [S2, unofficial]. Thus, the time complexity is $O(N)$ where $N$ is the number of cells [G]. The memory complexity is also $O(N)$ to store the vertex map and buffers [G].

**Measured Performance:**
Specific performance metrics are not provided in the sources [S1, S2, unofficial]. However, the method is described as an "oversimplification" intended to avoid the computational cost of solving the QEF linear system [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Extremely simple to implement; no linear algebra solvers (SVD, Gaussian elimination) required; fast execution due to fixed vertex placement [S1, unofficial].
*   **Limitations:** Geometric accuracy is lower than QEF-based methods because vertices are not placed optimally to satisfy surface normals [S1, unofficial]. Cracks and gaps may appear between contiguous chunks at different levels of detail, and stitching mechanisms are described as "ugly and broken" in early implementations [S1, unofficial]. The fixed center placement may not capture fine surface details as accurately as averaged intersection points or QEF solutions.

**When to Use:**
Use when computational resources are limited, or when a quick, approximate isosurface is sufficient and high geometric fidelity is not required [S1, unofficial].

## Background
Simplified Dual Contouring is an informal variant of Dual Contouring, often referred to as "naive" dual contouring. It was notably used in the context of a procedural planet octree renderer for point cloud data [S1, unofficial]. The author of the referenced project described the method as a simplification where the quadratic error function is replaced by averaging intersection points or using fixed positions to avoid artifacts at an early stage of development [S1, unofficial]. Another implementation exists in Rust as an unfinished general-purpose dual-contouring isosurface extraction tool [S2, unofficial].

## Sources
[S1] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
[S2] dual_contouring, https://github.com/soundeffects/dual_contouring, fetched 2026-10-26 (unofficial)
