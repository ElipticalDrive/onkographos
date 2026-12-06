# Integer-based Chamfer Metric

Also called: Chamfer Distance with Scale Factor, Continuity Function Calculation, Map of L(x, y) calculation, Shortest distance map algorithm

## Overview
The Integer-based Chamfer Metric approximates Euclidean distance using integer local distances and a scalar scale factor, outperforming city-block and chess-board metrics while retaining computational efficiency [S1, unofficial]. It functions as the distance calculation engine for the Continuity Function in interactive volume cutting [S2, unofficial]. Unlike exact Euclidean Distance Transforms that require multiple passes and vector length computations, this metric confines processing to a small neighborhood (e.g., $3 \times 3 \times 3$) and relies on pre-defined integer weights [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   A discrete 2D or 3D grid representing the volume or projected surface [S2, unofficial].
*   A binary mask identifying the projected interior region [S2, unofficial].
*   Integer weights $(a, b, c)$ for axial and diagonal steps, and a scale factor $N$ for distance normalization [S1, unofficial].
*   A connectivity parameter $\varepsilon \in [1.0, 1.5]$ for 3D neighbor selection [S2, unofficial].

**Outputs:**
*   An integer distance map $L(x, y)$ storing the shortest hop distance to the boundary [S2, unofficial].
*   A scalar continuity factor $S(x, y, z)$ computed from the distance map and local voxel neighborhoods [S2, unofficial].

### Data Structures
*   **Distance Map:** A 2D integer array $L(x, y)$ initialized to infinity, storing hop counts from the boundary [S2, unofficial].
*   **Interior Flag Map:** A boolean array $I(x, y)$ tracking unprocessed interior pixels during boundary expansion [S2, unofficial].
*   **Integer Weights:** Small integers $a, b, c$ defining local step costs [S1, unofficial].

### Algorithm Steps
1. Initialize counter $c \leftarrow 0$ and set all $L(x, y) \leftarrow \infty$ [S2, unofficial].
2. For all $(x, y)$ inside the projected contour, set $I(x, y) \leftarrow 1$ [S2, unofficial].
3. Identify all edge pixels $(x, y)$ (interior pixels adjacent to exterior pixels or grid boundaries) [S2, unofficial]. Set $L(x, y) \leftarrow c$ and $I(x, y) \leftarrow 0$ for these pixels [S2, unofficial].
4. If all $I(x, y) = 0$, exit the loop [S2, unofficial].
5. Increment $c \leftarrow c + 1$ and return to Step 3 [S2, unofficial].
6. Apply integer weights $a, b, c$ to the distance map if sub-pixel accuracy is required, then divide all values by the scale factor $N$ to recover the final metric [S1, unofficial].

### Formulas
The set of voxels $\mathcal{A}_{(x, y, z)}$ contributing to the continuity factor is defined as:
$$ \mathcal{A}_{(x, y, z)} = \mathcal{N}_{(x, y, z)} \cap \mathcal{B}_{(L(x_p, y_p) - 1)} \cap \mathcal{G} $$
$$ \mathcal{N}_{(x, y, z)} = \{ (x', y', z') \mid \|(x'_p, y'_p) - (x_p, y_p)\| < \varepsilon \} $$
$$ \mathcal{B}_k = \{ (x, y, z) \mid L(x_p, y_p) = k \} $$
where $(x_p, y_p)$ and $(x'_p, y'_p)$ are the 2D projections of 3D voxels, $\varepsilon$ controls projected surface connectedness, and $\mathcal{G}$ is the guaranteed surface voxel set [S2, unofficial]. The continuity factor is then:
$$ S(x, y, z) = \frac{\sqrt{\sum_{\vec{v} \in \mathcal{A}_{(x, y, z)}} \|\vec{v} - (x, y, z)\|^2}}{|\mathcal{A}_{(x, y, z)}|} $$
This factor depends exclusively on points within $\mathcal{A}_{(x, y, z)}$ [S2, unofficial].

### Parameters
*   **Optimal 2D Local Distances (Floating Point):** $a = 0.95509$, $b = 1.36930$, yielding a maximum relative error of $3.2\%$ [S1, unofficial].
*   **Integer Combinations:** Optimal integer approximations are found by multiplying floating-point distances by a factor $N$, rounding to nearest integers, and dividing by $N$ at the end [S1, unofficial]. Valid combinations include $(a=3, b=4, c=5)$ with Scale Factor $3.0725$ (Max Error $7.94\%$) and $(a=4, b=6, c=7)$ with Scale Factor $3.2913$ (Max Error $6.79\%$) [S1, unofficial].
*   **Connectivity Parameter $\varepsilon$:** A real number between $1.0$ and $1.5$; $\varepsilon = 1.0$ enforces 4-connectedness on the projected surface [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_L_map(contour_mask):
    """
    Implements the iterative boundary expansion algorithm for L(x, y) from [S2, unofficial].
    contour_mask: 2D boolean array, True for interior pixels.
    Returns: 2D integer array L with shortest hop distances to boundary.
    """
    height, width = contour_mask.shape
    L = [[float('inf')] * width for _ in range(height)]
    I = [[row[:] for row in contour_mask]]  # Copy of interior flags
    
    c = 0
    while True:
        # Step 3: Identify edge pixels and assign distance
        edge_pixels = []
        for y in range(height):
            for x in range(width):
                if I[y][x]:
                    is_edge = False
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = y + dy, x + dx
                            if not (0 <= ny < height and 0 <= nx < width) or not I[ny][nx]:
                                is_edge = True
                                break
                        if is_edge:
                            break
                    if is_edge:
                        L[y][x] = c
                        I[y][x] = False
                        edge_pixels.append((y, x))
        
        # Step 4: Check termination
        if not any(I[y][x] for y in range(height) for x in range(width)):
            break
            
        # Step 5: Increment counter and repeat
        c += 1
        
    return L
```

### Edge Cases and Pitfalls
*   **Metric Bias:** Standard city-block metrics over-estimate Euclidean distance by $>40\%$ at $45^\circ$, while chess-board metrics under-estimate by $\sim30\%$ [S1, unofficial].
*   **Precision Limits:** Integer approximations on a $3 \times 3 \times 3$ window keep relative error under $10\%$, but larger distances accumulate quantization error [S1, unofficial].
*   **Boundary Handling:** The iterative expansion assumes a closed projected contour; open boundaries require explicit padding or flag initialization [G].

## Subtopics

### [Chamfer Distance Transform](16562-chamfer-distance-transform.md)
Generalizes the metric to full distance transforms across arbitrary shapes.

### [Vector Distance Transform](16563-vector-distance-transform.md)
Stores direction vectors for higher accuracy at the cost of increased memory.

### [Continuity Function Calculation](2446-chamfer-distance.md)
Uses the Integer-based Chamfer Metric to compute surface continuity in volume cutting.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of grid cells, due to a fixed number of propagation passes [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for the distance map, significantly lower than vector distance transforms that store multiple values per voxel [S1, unofficial].
*   **Performance:** Computationally efficient compared to exact Euclidean Distance Transforms; maximum relative error is $\sim3.2\%$ for optimal floating-point weights and $<10\%$ for integer approximations [S1, unofficial].
*   **Strengths:** Speed, low memory footprint, and simplicity of implementation [S1, unofficial].
*   **Limitations:** Approximation error, sensitivity to weight selection, and reduced accuracy for large distances due to fixed neighborhood size [S1, unofficial].

## Background
The method originates from digital image processing and volume analysis research [S1, unofficial]. Borgefors (1986) established optimal local distances for chamfer metrics by minimizing maximum deviation from Euclidean distance [S1, unofficial]. Verwer (1991) and Borgefors (1991) refined integer approximations and scaling factors for improved accuracy [S1, unofficial]. The specific application to continuity function calculation in interactive volume cutting was formalized in Graphics Interface (1998) [S2, unofficial].

## Sources
[S1] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S2] PDF Interactive Volume Cutting - Graphics Interface, https://graphicsinterface.org/wp-content/uploads/gi1998-13.pdf, fetched 2026-10-29 (unofficial)
