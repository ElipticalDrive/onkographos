# Conservative Voxelization via Depth Range

Also called: Depth range voxelization

## Overview
Conservative Voxelization via Depth Range is a GPU-based technique that generates a 3D voxel grid by computing the depth range of a projected triangle over a fragment rectangle and encoding occupancy bits into a texture [S1, unofficial]. It solves the problem of real-time voxelization by ensuring that every voxel intersecting the input geometry is marked as occupied, without missing any voxels due to rasterization gaps [S1, unofficial]. Unlike standard rasterization which discards fragments behind the depth buffer, this method retains depth information to determine the full extent of the triangle along the view axis, allowing for the accumulation of all intersecting geometry in a single pass per slice group [S1, unofficial]. It sets itself apart from [Slicemap Boundary Voxelization](3344-slicemap-boundary-voxelization.md) by encoding depth ranges directly into occupancy bits via a lookup table, rather than explicitly mapping specific depth slices to bit positions for bitwise accumulation [S1, unofficial].

## How it works
**Inputs:** A 3D triangle mesh defined by vertices $P_i = (x_i, y_i, z_i)$ for $i \in \{1, 2, 3\}$; a projection matrix defining the view frustum; a target voxel grid resolution $(res_x, res_y, res_z)$; and a fragment rectangle $R$ corresponding to a pixel in the 2D projection plane [S1, unofficial].
**Outputs:** A texture (or frame buffer) where each texel stores a bitmask representing the occupancy of voxels along the depth axis for that $(x, y)$ pixel [S1, unofficial].

**Data Structures:**
1.  **Lookup Table Texture:**
    *   **Standard Mode:** A $32 \times 32$ texture [S1, unofficial]. Each texel is in RGBA8 format (8 bits per channel, 32 bits total) [S1, unofficial]. The index into the texture is determined by $z^*_{min} = \lfloor z_{min} \times 32 \rfloor$ and $z^*_{max} = \lfloor z_{max} \times 32 \rfloor$ [S1, unofficial]. The texel value is a 32-bit integer where the $k$-th bit is 1 if the voxel at depth $k$ is occupied [S1, unofficial].
    *   **MRT Mode:** A $512 \times 128$ texture [S1, unofficial]. Supports 128 slices per pass. Each bit-mask is 128 bits, stored across four texels [S1, unofficial]. The lookup table contains $128 \times 128$ permutations [S1, unofficial].

**Parameters:**
*   $\epsilon_m$: Machine error constant for initializing enlarged width/height [S1, unofficial].
*   $\epsilon_I$: Threshold for detecting parallel lines and degenerate edges [S1, unofficial].
*   $\epsilon_S$: Threshold for detecting degenerate triangles based on projected area [S1, unofficial].
*   $\delta$: Floating point error constant ($10^{-5}$) added to the computed depth range to address limited GPU precision [S1, unofficial].

**Steps:**

1.  **Vertex Processing (Partial Derivatives):**
    For each vertex $P_i$, compute the partial derivatives of the barycentric coordinates $\mathbf{C}$ and depth $z$ [S1, unofficial].
    First, compute the signed area $S$ of the projected triangle $T_p$:
    $$ S = x_1 y_2 - x_2 y_1 + x_2 y_3 - x_3 y_2 + x_3 y_1 - x_1 y_3 $$
    Compute the partial derivatives of barycentric coordinates:
    $$ \frac{\partial \mathbf{C}}{\partial x} = \frac{(y_2 - y_3, y_3 - y_1, y_1 - y_2)}{S} $$
    $$ \frac{\partial \mathbf{C}}{\partial y} = \frac{(x_3 - x_2, x_1 - x_3, x_2 - x_1)}{S} $$
    Compute the partial derivatives of depth $z$ using dot products with the vertex depths $(z_1, z_2, z_3)$:
    $$ \frac{\partial z}{\partial x} = (z_1, z_2, z_3) \cdot \frac{\partial \mathbf{C}}{\partial x} $$
    $$ \frac{\partial z}{\partial y} = (z_1, z_2, z_3) \cdot \frac{\partial \mathbf{C}}{\partial y} $$
    Compute $\Delta \mathbf{C}$ for each vertex $P_i$ using the sign of the depth derivatives:
    $$ \Delta \mathbf{C} = \text{sign}\left(\frac{\partial z}{\partial x}\right) \cdot \frac{\partial \mathbf{C}}{\partial x} + \frac{1}{2} \cdot \text{sign}\left(\frac{\partial z}{\partial y}\right) \cdot \frac{\partial \mathbf{C}}{\partial y} $$
    Output $C^* = C(P_i) - \Delta \mathbf{C}$ as a 3D vector for each vertex [S1, unofficial].

2.  **Edge Intersection Computation:**
    For each edge $P_i P_j$ of the triangle, compute intersection points $Q$ with the four edges of the fragment rectangle $R$ (Top, Bottom, Left, Right) [S1, unofficial].
    Calculate coefficients:
    $$ a_{ij}^y = \frac{1}{y_j - y_i}, \quad b_{ij}^y = \frac{-y_i}{y_j - y_i} $$
    $$ a_{ij}^x = \frac{1}{x_j - x_i}, \quad b_{ij}^x = \frac{-x_i}{x_j - x_i} $$
    For the Top edge ($y = y_{\max}$), compute parameter $t$:
    $$ t = a_{ij}^y \cdot y_{\max} + b_{ij}^y $$
    Compute intersection point $Q = \mathcal{L}(P_i, P_j, t)$, where $\mathcal{L}$ is linear interpolation [S1, unofficial].
    Check if $Q$ lies on both the triangle edge $P_i P_j$ and the rectangle edge [S1, unofficial]. If true, set $z(Q) = \mathcal{L}(z_i, z_j, t)$ [S1, unofficial]. Otherwise, assign $z(Q)$ a huge value (infinity) [S1, unofficial].
    Repeat for all 12 edge pairs (3 triangle edges $\times$ 4 rectangle edges) [S1, unofficial].

3.  **Depth Range Determination:**
    Find the minimal depth value $z_{min}$ and maximal depth value $z_{max}$ among the valid intersection points [S1, unofficial].
    Apply floating-point error correction:
    $$ z_{min} \leftarrow z_{min} - \delta $$
    $$ z_{max} \leftarrow z_{max} + \delta $$
    [S1, unofficial]

4.  **Voxel Encoding:**
    Perform a texture lookup using the precomputed lookup table with indices $z^*_{min} = \lfloor z_{min} \times 32 \rfloor$ and $z^*_{max} = \lfloor z_{max} \times 32 \rfloor$ [S1, unofficial].
    The resulting bitmask is written to the frame buffer texture for the current fragment [S1, unofficial]. If using MRT, the bitmask is split across four render targets [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_depth_range(vertices, rect, epsilon_I, epsilon_S, epsilon_m, delta):
    """
    Computes the conservative depth range [z_min, z_max] for a triangle.
    vertices: List of 3 tuples (x, y, z).
    rect: Tuple (x_min, x_max, y_min, y_max).
    """
    x1, y1, z1 = vertices[0]
    x2, y2, z2 = vertices[1]
    x3, y3, z3 = vertices[2]
    x_min, x_max, y_min, y_max = rect

    S = (x1 * y2 - x2 * y1 + x2 * y3 - x3 * y2 + x3 * y1 - x1 * y3)
    if abs(S) < epsilon_S:
        # Degenerate triangle: set C* = (-1, -1, -1) and enlarge R by sqrt(2)*h
        # h is minimal triangle height. Not computed here for brevity.
        return None, None, True

    inv_S = 1.0 / S
    dC_dx = ((y2 - y3) * inv_S, (y3 - y1) * inv_S, (y1 - y2) * inv_S)
    dC_dy = ((x3 - x2) * inv_S, (x1 - x3) * inv_S, (x2 - x1) * inv_S)
    dz_dx = z1*dC_dx[0] + z2*dC_dx[1] + z3*dC_dx[2]
    dz_dy = z1*dC_dy[0] + z2*dC_dy[1] + z3*dC_dy[2]

    sign_dz_dx = 1.0 if dz_dx >= 0 else -1.0
    sign_dz_dy = 1.0 if dz_dy >= 0 else -1.0
    dC = (sign_dz_dx * dC_dx[0] + 0.5 * sign_dz_dy * dC_dy[0],
          sign_dz_dx * dC_dx[1] + 0.5 * sign_dz_dy * dC_dy[1],
          sign_dz_dx * dC_dx[2] + 0.5 * sign_dz_dy * dC_dy[2])

    z_values = []
    xE = epsilon_m
    yE = epsilon_m

    for i in range(3):
        j = (i + 1) % 3
        xi, yi, zi = vertices[i]
        xj, yj, zj = vertices[j]
        dx = xj - xi
        dy = yj - yi
        
        # Handle parallel to y-axis (horizontal edge)
        if abs(dx) < 1e-9 or abs(dy / dx) < max(epsilon_I, epsilon_I * abs(dx)):
            ay_ij, by_ij = 0.0, 2.0
            yE = max(yE, epsilon_I)
        else:
            ay_ij, by_ij = 1.0 / dy, -yi / dy
            
        # Handle parallel to x-axis (vertical edge)
        if abs(dy) < 1e-9 or abs(dx / dy) < max(epsilon_I, epsilon_I * abs(dy)):
            ax_ij, bx_ij = 0.0, 2.0
            xE = max(xE, epsilon_I)
        else:
            ax_ij, bx_ij = 1.0 / dx, -xi / dx

        def lerp(v1, v2, t):
            return (v1[0] + t*(v2[0]-v1[0]), v1[1] + t*(v2[1]-v1[1]), v1[2] + t*(v2[2]-v1[2]))

        def on_segment(p, v1, v2):
            return min(v1[0], v2[0]) - epsilon_I <= p[0] <= max(v1[0], v2[0]) + epsilon_I and \
                   min(v1[1], v2[1]) - epsilon_I <= p[1] <= max(v1[1], v2[1]) + epsilon_I

        def on_rect_edge(p, edge):
            if edge == 'top': return abs(p[1] - y_max) < epsilon_I and x_min - epsilon_I <= p[0] <= x_max + epsilon_I
            if edge == 'bottom': return abs(p[1] - y_min) < epsilon_I and x_min - epsilon_I <= p[0] <= x_max + epsilon_I
            if edge == 'left': return abs(p[0] - x_min) < epsilon_I and y_min - epsilon_I <= p[1] <= y_max + epsilon_I
            if edge == 'right': return abs(p[0] - x_max) < epsilon_I and y_min - epsilon_I <= p[1] <= y_max + epsilon_I
            return False

        t_top = ay_ij * y_max + by_ij
        Q = lerp(vertices[i], vertices[j], t_top)
        if on_segment(Q, vertices[i], vertices[j]) and on_rect_edge(Q, 'top'):
            z_values.append(Q[2])
            
        t_bot = ay_ij * y_min + by_ij
        Q = lerp(vertices[i], vertices[j], t_bot)
        if on_segment(Q, vertices[i], vertices[j]) and on_rect_edge(Q, 'bottom'):
            z_values.append(Q[2])

        t_left = ax_ij * x_min + bx_ij
        Q = lerp(vertices[i], vertices[j], t_left)
        if on_segment(Q, vertices[i], vertices[j]) and on_rect_edge(Q, 'left'):
            z_values.append(Q[2])

        t_right = ax_ij * x_max + bx_ij
        Q = lerp(vertices[i], vertices[j], t_right)
        if on_segment(Q, vertices[i], vertices[j]) and on_rect_edge(Q, 'right'):
            z_values.append(Q[2])

    if not z_values:
        # Degenerate edge case: assume vertices inside if close
        inside_z = [v[2] for v in vertices if x_min - epsilon_I <= v[0] <= x_max + epsilon_I and y_min - epsilon_I <= v[1] <= y_max + epsilon_I]
        if inside_z:
            z_values = inside_z
        else:
            return None, None, False

    z_min = min(z_values) - delta
    z_max = max(z_values) + delta
    return z_min, z_max, False
```

## Subtopics

### [Slicemap Boundary Voxelization](3344-slicemap-boundary-voxelization.md)
Represents a binary 3D grid using a single 2D texture where bits encode occupancy. Sets itself apart by explicitly mapping depth slices to bit positions for efficient bitwise accumulation. Choose when real-time accumulation of all intersecting geometry via bitwise ops is preferred over depth-range lookup.

### [Conservative Swept Volume Boundary Approximation via Texture Sampling](24087-conservative-swept-volume-boundary-approximation-via-texture.md)
Approximates swept volume boundaries with conservative tolerance and simplifies the mesh. Sets itself apart by bounding errors from texture sampling and triangle scaling. Choose when a simplified mesh within a strict error bound is required rather than a full voxel grid.

## Operating characteristics
**Time Complexity:** The vertex processing step is $O(1)$ per triangle [S1, unofficial]. The intersection computation involves a constant number of operations (12 edge pairs) [S1, unofficial]. The lookup table access is $O(1)$. The overall complexity is linear with respect to the number of triangles, $O(N)$, where $N$ is the triangle count [S1, unofficial].
**Memory Complexity:** The lookup table requires $32 \times 32$ texels (standard) or $512 \times 128$ texels (MRT) [S1, unofficial]. The output texture size is $res_x \times res_y \times (res_z / 32)$ texels (standard) or $res_x \times res_y \times (res_z / 128)$ texels (MRT) [S1, unofficial].
**Strengths:**
*   Conservative correctness: Does not miss any intersecting voxels [S1, unofficial].
*   Hardware acceleration: Leverages GPU 4D vector processing for simultaneous intersection calculations [S1, unofficial].
*   MRT support: Reduces rendering passes by processing 128 slices in a single pass [S1, unofficial].
**Limitations:**
*   Precision errors: Limited GPU floating-point precision can cause small errors, addressed by enlarging the depth range by $10^{-5}$, which may rarely cause overconservative results [S1, unofficial].
*   Degenerate cases: Requires careful handling of parallel lines and degenerate triangles to maintain correctness [S1, unofficial].
*   Lookup Table Size: The lookup table grows quadratically with the number of slices per pass ($128 \times 128$ for MRT), requiring precomputation and storage [S1, unofficial].
**When to use:** Real-time voxelization of static or semi-static meshes where conservative coverage is critical [S1, unofficial].
**When not to use:** When memory bandwidth is extremely limited and MRT is not available, or when exact non-conservative voxelization is sufficient [S1, unofficial].

## Background
The method was introduced in the paper "Conservative Voxelization" [S1, unofficial]. It addresses the limitations of standard rasterization for voxelization, which can miss voxels due to the discrete nature of fragments [S1, unofficial]. The approach utilizes the GPU's native support for 4D vector processing to accelerate the computation of intersection points between triangle edges and fragment rectangle edges [S1, unofficial]. The technique encodes voxel occupancy into texture bits, adapting previous encoding techniques for conservative coverage [S1, unofficial].

## Sources
[S1] PDF Conservative voxelization ∗∗ - GitHub Pages, https://wo1fsea.github.io/files/About_NavMesh/P1_Conservative_voxelization.pdf, fetched 2026-10-27 (unofficial)
