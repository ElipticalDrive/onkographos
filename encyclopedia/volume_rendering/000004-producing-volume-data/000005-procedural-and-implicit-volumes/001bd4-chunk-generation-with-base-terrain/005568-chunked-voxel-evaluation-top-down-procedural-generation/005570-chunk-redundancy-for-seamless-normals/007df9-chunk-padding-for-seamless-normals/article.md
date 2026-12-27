# Chunk Padding for Seamless Normals

Also called: Halo Padding for Normals, Padding Ring Approach, Ring Method (Padding Ring/Skirt), Skirt Approach

## Overview
Chunk Padding for Seamless Normals computes vertex normals on procedural terrain chunks by sampling a padded height grid larger than the visible area to guarantee seam continuity [S1, unofficial]. It differs from naive central-difference methods by treating every rendered vertex as an interior point of an extended grid, eliminating boundary discontinuities without requiring analytical derivatives [S1, unofficial].

## How it works
The method computes normals for a visible chunk of $S \times S$ vertices by sampling a larger $(S+3) \times (S+3)$ grid of height values, computing normals on this extended grid, and extracting the inner $(S+1) \times (S+1)$ normals [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Chunk coordinates $(cx, cz)$, terrain parameters $p$ (including $segments$, $cellSize$, and height function $H$) [S1, unofficial].
*   **Output:** A flat array of $(segments+1)^2$ normal vectors (each 3 floats), representing the normals for the visible chunk vertices [S1, unofficial].

**Data Structures:**
1.  **Height Patch:** A flat array of height values with dimensions $(segments+3) \times (segments+3)$ [S1, unofficial].
2.  **Position Buffer:** A flat array of vertex positions for the padded grid, size $(segments+3)^2 \times 3$ [S1, unofficial].
3.  **Normal Buffer (Wide):** A flat array of normals for the padded grid, size $(segments+3)^2 \times 3$ [S1, unofficial].
4.  **Output Buffer:** A flat array of normals for the visible chunk, size $(segments+1)^2 \times 3$ [S1, unofficial].

**Parameters:**
*   $S$: Number of vertices per side of the visible chunk ($segments$) [S1, unofficial].
*   $C$: Cell size (grid spacing) [S1, unofficial].
*   $H(x, z)$: Height function returning elevation at world coordinates [S1, unofficial].
*   $ring$: Padded grid dimension, $ring = S + 3$ [S1, unofficial].
*   $out\_span$: Output grid dimension, $out\_span = S + 1$ [S1, unofficial].

**Steps:**

1.  **Sample Extended Heights:**
    Let $ring = S + 3$. For $j$ from $0$ to $ring-1$ and $i$ from $0$ to $ring-1$:
    $$
    x_{local} = (i - 1) \cdot C
    $$
    $$
    z_{local} = (j - 1) \cdot C
    $$
    $$
    y_{local} = H(cx \cdot S \cdot C + x_{local}, cz \cdot S \cdot C + z_{local})
    $$
    Store $y_{local}$ in the height patch array at index $j \cdot ring + i$ [S1, unofficial].

2.  **Construct Padded Geometry Positions:**
    For $j$ from $0$ to $ring-1$ and $i$ from $0$ to $ring-1$:
    $$
    P_{i,j} = (x_{local}, y_{local}, z_{local})
    $$
    Store $P_{i,j}$ in the position buffer at index $(j \cdot ring + i) \times 3$ [S1, unofficial].

3.  **Compute Normals on Padded Grid:**
    For $j$ from $0$ to $ring-1$ and $i$ from $0$ to $ring-1$:
    $$
    dx = \frac{patch[j \cdot ring + (i + 1)] - patch[j \cdot ring + (i - 1)]}{2 \cdot C}
    $$
    $$
    dz = \frac{patch[(j + 1) \cdot ring + i] - patch[(j - 1) \cdot ring + i]}{2 \cdot C}
    $$
    $$
    len = \sqrt{dx^2 + 1 + dz^2}
    $$
    $$
    N_{i,j} = \left( -\frac{dx}{len}, \frac{1}{len}, -\frac{dz}{len} \right)
    $$
    Store $N_{i,j}$ in the normal buffer at index $(j \cdot ring + i) \times 3$ [S1, unofficial].

4.  **Extract Visible Normals:**
    Let $out\_span = S + 1$. Create the output buffer of size $out\_span \times out\_span \times 3$. For $j$ from $0$ to $out\_span-1$ and $i$ from $0$ to $out\_span-1$:
    $$
    Out_{j,i} = WideNorm_{j+1, i+1}
    $$
    Copy the normal vector from the wide buffer at source index $((j + 1) \cdot ring + (i + 1)) \times 3$ to the destination index $(j \cdot out\_span + i) \times 3$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_chunk_normals(cx, cz, segments, cell_size, height_fn):
    """
    Computes seamless normals for a terrain chunk using padding.
    
    Args:
        cx, cz: Chunk coordinates
        segments: Number of vertices per side of the visible chunk (S)
        cell_size: Grid spacing (C)
        height_fn: Function H(x, z) returning height
        
    Returns:
        List of floats of size (segments * segments * 3) containing normals
    """
    S = segments
    C = cell_size
    ring = S + 3
    out_span = S + 1
    
    # Step 1: Sample extended heights
    height_patch = [0.0] * (ring * ring)
    
    for j in range(ring):
        for i in range(ring):
            x_local = (i - 1) * C
            z_local = (j - 1) * C
            world_x = cx * S * C + x_local
            world_z = cz * S * C + z_local
            height_patch[j * ring + i] = height_fn(world_x, world_z)
            
    # Step 2 & 3: Compute normals on padded grid
    padded_normals = [0.0] * (ring * ring * 3)
    
    for j in range(ring):
        for i in range(ring):
            # Central difference with correct divisor 2*C
            h_right = height_patch[j * ring + (i + 1)]
            h_left = height_patch[j * ring + (i - 1)]
            h_up = height_patch[(j + 1) * ring + i]
            h_down = height_patch[(j - 1) * ring + i]
            
            dx = (h_right - h_left) / (2.0 * C)
            dz = (h_up - h_down) / (2.0 * C)
            
            len_n = math.sqrt(dx * dx + 1.0 + dz * dz)
            
            k = (j * ring + i) * 3
            padded_normals[k] = -dx / len_n
            padded_normals[k + 1] = 1.0 / len_n
            padded_normals[k + 2] = -dz / len_n
            
    # Step 4: Extract inner (S+1)x(S+1) normals
    output = [0.0] * (out_span * out_span * 3)
    
    for j in range(out_span):
        for i in range(out_span):
            src_idx = ((j + 1) * ring + (i + 1)) * 3
            dst_idx = (j * out_span + i) * 3
            
            output[dst_idx] = padded_normals[src_idx]
            output[dst_idx + 1] = padded_normals[src_idx + 1]
            output[dst_idx + 2] = padded_normals[src_idx + 2]
            
    return output
```

**Edge Cases and Pitfalls:**
*   **Divisor Error:** Using $C$ instead of $2 \cdot C$ in the central difference denominator doubles the gradient magnitude and produces incorrect normals [S1, unofficial].
*   **Boundary Sampling:** The height function must be callable for coordinates one cell outside the chunk boundaries [S1, unofficial].
*   **Seam Continuity:** The ring method produces exactly 0 seam error because edge vertices remain in the interior of the ring grid, ensuring identical summation order in both adjacent chunks [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(S^2)$ for sampling and normal computation, where $S$ is the number of segments per side [S1, unofficial].
*   **Memory Complexity:** $O(S^2)$ for storing the height patch and normal buffers, with a constant factor increase due to the $(S+3)^2$ padded grid [S1, unofficial].
*   **Performance:** The method is deterministic and avoids the overhead of analytical derivative calculations required by alternative approaches [S1, unofficial].
*   **Strengths:** Produces exactly 0 seam error and works with any height source, including PNG textures or sculpted meshes, provided one cell past the boundary is sampled [S1, unofficial].
*   **Limitations:** Requires access to height data outside the chunk boundaries, which may not be available for strictly bounded terrain definitions [S1, unofficial].

## Background
The chunk padding method, also known as the ring or skirt approach, is used in procedural terrain generation to ensure visual continuity between adjacent chunks [S1, unofficial]. It is particularly relevant in real-time rendering engines where terrain is divided into manageable chunks for efficient loading and rendering [S1, unofficial]. The method addresses the common issue of visible seams at chunk boundaries caused by discontinuous normal calculations [S1, unofficial].

## Sources
[S1] m2-md/chunked-heightmap-terrain-threejs, https://github.com/m2-md/chunked-heightmap-terrain-threejs, fetched 2026-11-06 (unofficial)
