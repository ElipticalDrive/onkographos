# Polygon Rasterization (2D)
Also called: Edge Walking, Rasterization algorithm for polygons, Rasterization algorithms for triangles, Scan-line polygon rasterization, Scanline Triangle Rasterization, Triangle Filling

## Overview
This method rasterizes a 2D polygon into a P-Buffer (presence buffer) by decomposing the polygon into triangles and flipping presence bits for covered positions [S1, unofficial]. It differs from standard framebuffer rasterization by using a bit-flip parity mechanism to determine voxel inclusion, which is specifically designed for 3D voxelization workflows where the 2D projection serves as a slice or projection step [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A 2D polygon defined by a list of vertices $V = \{v_1, v_2, ..., v_n\}$ in 2D space [S1, unofficial].
- A color value associated with the polygon [S1, unofficial].

**Outputs:**
- A P-Buffer: A 2D grid of bits where each bit represents a voxel's presence (1 if inside, 0 if outside) [S1, unofficial].
- A Framebuffer: The final colored voxels extracted from the P-Buffer [S1, unofficial].

### Data Structures
**P-Buffer:**
- A 2D array of bits [S1, unofficial].
- Dimensions: Corresponds to the minimal bounding box of the polygon [S1, unofficial].
- Value: `0` (empty) or `1` (filled) [S1, unofficial].
- Operation: Bitwise XOR (flip) during rasterization [S1, unofficial].

### Algorithm Steps
1. Compute the minimal bounding box of the polygon [S1, unofficial].
2. Compute the centroid $C$ of the polygon [S1, unofficial].
3. For each edge of the polygon:
   - Construct a triangle using the centroid $C$ and the current edge vertices [S1, unofficial].
   - Rasterize this triangle into the P-Buffer (see Triangle Rasterization) [S1, unofficial].
   - Repeat until all edges are processed [S1, unofficial].
4. Transfer all positions from the P-Buffer in the minimal bounding box with presence value equal to 1 to the framebuffer, applying the corresponding color [S1, unofficial].

#### Triangle Rasterization (Scanline)
The triangle rasterization uses a scanline approach with slope updates for edge walking [S1, unofficial]. An alternative integer-based traversal using error accumulation is also described [S2, unofficial].

**Preprocessing:**
1. Sort the triangle vertices by their y-coordinate such that $y_C \le y_B \le y_A$ (where $C$ is the bottom vertex) [S1, unofficial]. Let the sorted vertices be $v_1, v_2, v_3$ with coordinates $(x_1, y_1), (x_2, y_2), (x_3, y_3)$ [S2, unofficial].
2. Initialize scanline variables: $x_l = x_r = x_1$, $y = y_1$ [S1, unofficial].
3. Calculate slopes: $i_l = \frac{x_3 - x_1}{y_3 - y_1}$ (slope of left edge $v_1-v_3$), $i_r = \frac{x_2 - x_1}{y_2 - y_1}$ (slope of right edge $v_1-v_2$) [S1, unofficial].
4. Ensure $i_l \le i_r$. If $i_r < i_l$, swap $i_l$ and $i_r$, and swap $x_l$ and $x_r$ [S1, unofficial].

**First Half (Upper Triangle):**
1. Loop while $y < y_3$:
   - Flip the P-Buffer bits for the range $[x_l, x_r]$ at row $y$ [S1, unofficial].
   - Increment $y$.
   - Update $x_l \leftarrow x_l + i_l$, $x_r \leftarrow x_r + i_r$ [S1, unofficial].
2. If $y_1 == y_2$ (flat-top triangle), the first half loop does not execute [S2, unofficial].

**Second Half (Lower Triangle):**
1. If $y$ reaches $y_2$, update the slope for the edge connecting $v_2$ to $v_3$: $i_{new} = \frac{x_3 - x_2}{y_3 - y_2}$ [S1, unofficial].
2. Assign $i_{new}$ to the variable corresponding to the edge connected to $v_2$ and $v_3$. If a swap occurred in preprocessing, update $i_l$; otherwise, update $i_r$ [S1, unofficial].
3. Continue the loop until $y > y_3$ [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterize_polygon_2d(vertices, color, p_buffer):
    """
    Rasterizes a 2D polygon into a P-Buffer using centroid decomposition.
    
    Args:
        vertices: List of (x, y) tuples.
        color: Color value to apply.
        p_buffer: 2D array of bits (0 or 1).
    """
    # Step 1: Compute centroid
    n = len(vertices)
    cx = sum(v[0] for v in vertices) / n
    cy = sum(v[1] for v in vertices) / n
    centroid = (cx, cy)
    
    # Step 2: Decompose into triangles and rasterize
    for i in range(n):
        v1 = vertices[i]
        v2 = vertices[(i + 1) % n]
        rasterize_triangle(centroid, v1, v2, p_buffer)
        
    # Step 3: Transfer to framebuffer
    for y in range(p_buffer.height):
        for x in range(p_buffer.width):
            if p_buffer[y][x] == 1:
                p_buffer[y][x] = color

def rasterize_triangle(p1, p2, p3, p_buffer):
    """
    Rasterizes a single triangle into the P-Buffer using slope-based scanline.
    """
    # Sort vertices by y: C (bottom), B (middle), A (top)
    pts = sorted([p1, p2, p3], key=lambda p: p[1])
    C, B, A = pts
    xl = xr = C[0]
    y = C[1]
    
    # Calculate slopes (guard for horizontal edges [G])
    il = (A[0] - C[0]) / (A[1] - C[1]) if A[1] != C[1] else 0.0
    ir = (B[0] - C[0]) / (B[1] - C[1]) if B[1] != C[1] else 0.0
    
    # Ensure il <= ir
    if ir < il:
        il, ir = ir, il
        xl, xr = xr, xl
        
    while y < A[1]:
        # Flip bits in P-Buffer from xl to xr
        for x in range(int(xl), int(xr) + 1):
            p_buffer[y][x] ^= 1
        y += 1
        xl += il
        xr += ir
        
        # Update slope for the edge connected to B when reaching the middle vertex
        if y == B[1]:
            new_slope = (A[0] - B[0]) / (A[1] - B[1]) if A[1] != B[1] else 0.0
            if ir < il: # Swap occurred, so il originally held the right edge slope
                il = new_slope
            else:
                ir = new_slope
```

### Edge Cases and Pitfalls
- **Flat-top triangles:** If $y_1 == y_2$, the first half loop does not execute [S2, unofficial].
- **Horizontal edges:** If $dy = 0$, the slope is undefined [S2, unofficial]. The pseudocode handles this by setting the slope to 0.0 [G].
- **Non-unit cell size:** Scaling coordinates to the target grid resolution is required, but exact scaling factors are Not given in the sources.
- **Degenerate triangles:** If vertices are collinear, the triangle has no area. Handling is Not given in the sources.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Simple implementation, suitable for voxelization where parity is sufficient [S1, unofficial].
- **Limitations:** Not optimized for modern GPUs; relies on CPU-side loop [S1, unofficial].

## Background
This method originates from work on voxelization of solids [S1, unofficial]. It is designed for 3D rasterization where the 2D algorithm serves as a core component for projecting 3D solids into a voxel grid [S1, unofficial]. The use of a P-Buffer with bit-flipping is a key innovation for determining solid occupancy [S1, unofficial].

## Sources
[S1] Voxelization of solids using simplicial coverings, http://wscg.zcu.cz/wscg2004/Papers_2004_Short/J53.pdf, fetched 2026-10-26 (unofficial)
[S2] CDevJoud/Damascene, https://github.com/CDevJoud/Damascene, fetched 2026-10-27 (unofficial)
