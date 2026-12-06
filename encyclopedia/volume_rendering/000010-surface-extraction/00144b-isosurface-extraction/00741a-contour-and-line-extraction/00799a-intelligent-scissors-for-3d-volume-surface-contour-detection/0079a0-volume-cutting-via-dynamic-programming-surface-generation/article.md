# Volume Cutting via Dynamic Programming Surface Generation

Also called: Cost function minimization, Cutting Surface Finding via Dynamic Programming, Cutting surface estimation algorithm, Cutting surface generation, Interactive Volume Cutting

## Overview
This method generates a cutting surface to detach a 3D Region of Interest (ROI) from volumetric data by spanning a user-defined closed contour on the volume surface [S1, unofficial]. It minimizes a cost function combining voxel gradient magnitude and surface continuity using a one-pass dynamic programming algorithm, producing a smooth, flat surface that adheres to internal iso-surfaces [S1, unofficial]. Unlike the parent method, which detects boundaries on the existing surface, this method creates a new internal surface to separate volume regions [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Volumetric data $I(x, y, z)$ [S1, unofficial].
*   A user-defined closed contour $\mathcal{C}$ on the volume surface [S1, unofficial].
*   Weighting parameters $\alpha$ (iso-surface fitting) and $\beta$ (continuity) [S1, unofficial].

**Outputs:**
*   A set of voxels $\mathcal{M}$ defining the cutting surface [S1, unofficial].
*   The minimum total cost $C_{\mathcal{M}}$ [S1, unofficial].

### Data Structures
*   **Grid Surface:** A 2D discrete grid $(i, j)$ representing the projection of the volume surface interior [S1, unofficial].
*   **$V[i, j]$:** Array of 3D vectors storing the voxel coordinates $(x, y, z)$ that form the cutting surface at grid point $(i, j)$ [S1, unofficial].
*   **$c[i, j]$:** Array of scalars storing the minimum accumulated cost to reach grid point $(i, j)$ [S1, unofficial].
*   **$\mathcal{G}$:** Set of voxels involved in the mesh, used to identify neighbors [S1, unofficial].
*   **$L(x, y)$:** Array storing the shortest distance (pixel hops) from grid point $(x, y)$ to the boundary [S1, unofficial].
*   **$I(x, y)$:** Binary mask array indicating if a grid point is within the projected contour [S1, unofficial].
*   **$\mathcal{B}_k$:** Set of grid points at distance $k$ from the boundary [S1, unofficial].

### Continuity Function and Distance Map
The continuity function classifies voxels by their shortest distance to the boundary [S1, unofficial]. It is computed by generating a distance map $L(x, y)$ on the 2D grid:
1.  Initialize $L(x, y) \leftarrow \infty$ for all $(x, y)$ [S1, unofficial].
2.  Set $I(x, y) \leftarrow 1$ for all $(x, y)$ within the projected contour [S1, unofficial].
3.  Identify edge pixels (boundary of the projected contour). For each edge pixel $(x, y)$, set $L(x, y) \leftarrow 0$ and $I(x, y) \leftarrow 0$ [S1, unofficial].
4.  Perform a Breadth-First Search (BFS) on the 2D grid to propagate distances:
    *   Initialize a FIFO queue with all edge pixels [G].
    *   While the queue is not empty:
        *   Extract pixel $q$ [G].
        *   For each unvisited neighbor $v$ of $q$:
            *   Set $L(v) \leftarrow L(q) + 1$ [G].
            *   Set $I(v) \leftarrow 0$ [G].
            *   Enqueue $v$ [G].
5.  $L(x, y)$ now holds the pixel hop distance [S1, unofficial].

The continuity factor for a voxel $(x, y, z)$ is defined as:
$$S(x, y, z) = \frac{\sqrt{\sum_{\vec{v} \in \mathcal{A}_{(x, y, z)}} \|\vec{v} - (x, y, z)\|^2}}{|\mathcal{A}_{(x, y, z)}|} \quad (11)$$
where $\mathcal{A}_{(x, y, z)}$ is the set of neighboring voxels in the mesh and $\vec{v}$ represents their 3D coordinates [S1, unofficial].

### Cost Function
The cost for a single voxel is:
$$C(x, y, z) = -\alpha |\nabla I(x, y, z)| + \beta S(x, y, z) \quad (6)$$
where $|\nabla I(x, y, z)|$ is the gradient magnitude [S1, unofficial].

The total cost for the cutting surface $\mathcal{M}$ is:
$$C_{\mathcal{M}} = \sum_{(x, y, z) \in \mathcal{M}} C(x, y, z) \quad (7)$$

### Algorithm Steps
1.  **Preprocessing:** Project the user-defined closed contour $\mathcal{C}$ onto a discrete 2D grid surface [S1, unofficial]. Rotate the projected surface to an optimal orientation to maximize the number of junctions (grid points) in the mesh [S1, unofficial]. If the contour cannot be bijectively mapped to grid points, recursively divide it into smaller contours until valid mapping is achieved [S1, unofficial]. Generate junctions by mapping each grid point within the interior of the projected contour to a unique voxel in the volume [S1, unofficial]. Compute the distance map $L(x, y)$ and continuity function $S(x, y, z)$ for all relevant voxels [S1, unofficial].
2.  **Initialization:** Let $\mathcal{C}_{voxels}$ be the set of voxels touching the given contour [S1, unofficial]. Set $\mathcal{G} \leftarrow \mathcal{C}_{voxels}$ [S1, unofficial]. Set $k \leftarrow 1$ [S1, unofficial]. For all grid points $(i, j)$, set $V[i, j] \leftarrow \text{null}$ [S1, unofficial]. For all grid points $(i, j)$, set $c[i, j] \leftarrow \infty$ [S1, unofficial].
3.  **Boundary Initialization:** For each voxel $(x, y, z) \in \mathcal{C}_{voxels}$: Let $(x_p, y_p)$ be the projected grid point of $(x, y, z)$ [S1, unofficial]. Set $c[x_p, y_p] \leftarrow 0$ [S1, unofficial]. Set $V[x_p, y_p] \leftarrow (x, y, z)$ [S1, unofficial].
4.  **Dynamic Programming Propagation:** Set $\mathcal{D} \leftarrow \mathcal{B}_k$ (grid points at distance $k$ from boundary) [S1, unofficial]. If $\mathcal{D}$ is empty, exit [S1, unofficial]. For each grid point $(x_p, y_p) \in \mathcal{D}$: Identify the set of candidate voxels $\mathcal{A}_{(x_p, y_p)}$ from the volume that map to this grid point or its neighbors [S1, unofficial]. For each candidate voxel $(x', y', z') \in \mathcal{A}_{(x_p, y_p)}$: Calculate local cost $C(x', y', z')$ using Equation 6 [S1, unofficial]. Calculate $m_{tmp} \leftarrow \sum_{(x'', y'', z'') \in \mathcal{A}_{(x', y', z')}} C(x'', y'', z'')$ [S1, unofficial]. If $m_{tmp} < c[x_p, y_p]$: Set $c[x_p, y_p] \leftarrow m_{tmp}$ [S1, unofficial]. Set $V[x_p, y_p] \leftarrow (x', y', z')$ [S1, unofficial]. Update $\mathcal{G} \leftarrow \bigcup_{i, j} V[i, j] \setminus \{\text{null}\}$ [S1, unofficial]. Increment $k \leftarrow k + 1$ [S1, unofficial]. Go to Step 4.
5.  **Result:** The cutting surface is defined by the set of voxels stored in $V[i, j]$ for all $(i, j)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_cutting(volume, contour, alpha, beta, epsilon):
    # Preprocessing: project contour, generate grid, compute L and S
    grid, L, S = preprocess_contour(volume, contour, epsilon)
    rows, cols = grid.shape
    
    # Data structures
    V = [[None] * cols for _ in range(rows)]
    c = [[float('inf')] * cols for _ in range(rows)]
    G = set()
    
    # Step 2: Initialization
    k = 1
    C_voxels = get_voxels_touching_contour(volume, contour)
    G.update(C_voxels)
    
    # Step 3: Boundary Initialization
    for (x, y, z) in C_voxels:
        xp, yp = project_to_grid(x, y, z, grid)
        c[xp][yp] = 0.0
        V[xp][yp] = (x, y, z)
        
    # Step 4: Dynamic Programming Propagation
    while True:
        D = get_grid_points_at_distance(k, L)
        if not D:
            break
            
        for (xp, yp) in D:
            neighbors = get_neighbors_in_G((xp, yp), G, epsilon)
            for (x, y, z) in neighbors:
                cost = -alpha * gradient_magnitude(volume, x, y, z) + beta * S[x][y][z]
                m_tmp = sum(-alpha * gradient_magnitude(volume, nx, ny, nz) + beta * S[nx][ny][nz] 
                            for (nx, ny, nz) in get_neighbors_in_G((x, y, z), G, epsilon))
                
                if m_tmp < c[xp][yp]:
                    c[xp][yp] = m_tmp
                    V[xp][yp] = (x, y, z)
                    
        G = {(x, y, z) for row in V for (x, y, z) in row if (x, y, z) is not None}
        k += 1
        
    return V, c
```

### Parameters
*   $\alpha$: Weighting parameter for the gradient term (iso-surface fitting) [S1, unofficial].
*   $\beta$: Weighting parameter for the continuity term [S1, unofficial].
*   $\varepsilon$: Connectivity parameter for neighbor definition. Range 1.0 to 1.5. If $\varepsilon = 1.0$, neighbors have 4-connectedness on the projected surface [S1, unofficial].

### Edge Cases and Pitfalls
*   **Projection Failure:** If the user-defined contour cannot be bijectively projected to the grid, the algorithm fails. The solution is to recursively divide the contour into smaller sub-contours until a valid projection is possible [S1, unofficial].
*   **Flatness:** The continuity function $S(x, y, z)$ is designed to prevent the mesh from becoming too flat, which can happen with simple average distance metrics [S1, unofficial].
*   **Precision:** Grid points $(x_p, y_p)$ are rounded off when updating costs [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm uses a one-pass dynamic programming approach, making it fast. The complexity is linear with respect to the number of voxels in the ROI interior, dominated by the BFS for the distance map and the single pass over grid layers [S1, unofficial].
*   **Memory Complexity:** Requires storage for the volume data, the 2D grid arrays $V$, $c$, $L$, and $I$, plus the boundary sets $\mathcal{G}$ and $\mathcal{B}_k$ [S1, unofficial].
*   **Strengths:** Interactive, intuitive, produces smooth surfaces, fast computation [S1, unofficial].
*   **Limitations:** Requires a closed contour on the surface; sensitive to contour projection issues [S1, unofficial].

## Background
The method was introduced in 1998 by researchers in the field of interactive volume visualization [S1, unofficial]. It extends the "Intelligent Scissors" concept from 2D image segmentation to 3D volume cutting [S1, unofficial]. It is used in medical data visualization to create various views of internal structures and in volume data editing to create new models from existing ones [S1, unofficial].

## Sources
[S1] Interactive Volume Cutting, Graphics Interface, https://graphicsinterface.org/wp-content/uploads/gi1998-13.pdf, fetched 2026-10-29 (unofficial)
