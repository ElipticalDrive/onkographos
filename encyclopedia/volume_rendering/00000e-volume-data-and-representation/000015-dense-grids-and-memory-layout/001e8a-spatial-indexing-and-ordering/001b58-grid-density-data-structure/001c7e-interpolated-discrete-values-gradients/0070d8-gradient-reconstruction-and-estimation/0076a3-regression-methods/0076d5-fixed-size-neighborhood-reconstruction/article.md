# Fixed-Size Neighborhood Reconstruction

Also called: Fixed-Size Neighbor Gradient

## Overview
Fixed-Size Neighborhood Reconstruction is a gradient estimation method that approximates the continuous gradient $\nabla f(\mathbf{v})$ using a linear combination of a fixed number $K$ of neighboring samples, rather than all available connectivity neighbors [S1]. It solves the problem of encoding irregular vertex-to-vertex connectivity in GPU texture memory, enabling efficient on-the-fly computation for dynamic or time-varying meshes [S1]. Unlike full-connectivity methods, it trades off some accuracy for regular memory access patterns and reduced storage overhead [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of scalar values $f(\mathbf{v}_i)$ at discrete sample points (vertices) $\mathbf{v}_i$, and a pre-selected subset of $K$ neighbors for each query vertex [S1].
*   **Output:** The estimated gradient vector $\nabla f(\mathbf{v})$ at the query vertex [S1].

**Data Structures:**
The method relies on a fixed-size neighborhood structure encoded in a 2D texture for GPU efficiency [S1].
*   **Neighbor Texture:** A 2D texture where each texel (or block of texels) corresponds to a vertex [S1]. It stores up to $K$ neighbor indices per vertex, with a regular layout allowing standard texture sampling [S1].
*   **Scalar Field Texture:** Stores the scalar values $f(\mathbf{v}_i)$ at the vertex locations [S1].

**Numbered Steps:**
1.  **Neighbor Selection:** For each vertex, select $K$ neighbors from the available connectivity [S1]. The selection criteria significantly impact accuracy [S1]. Three ranking methods are defined:
    *   **Unsorted:** Neighbors are chosen randomly or in arbitrary order [S1].
    *   **Distance:** Neighbors are ranked in decreasing order of distance from the query vertex (farthest first) [S1].
    *   **Inverse Distance:** Neighbors are ranked in increasing order of distance (closest first), effectively weighting closer neighbors more heavily in the selection process [S1].
2.  **Preprocessing (Optional):** For static data, a prepass computes gradients [S1]. This involves traversing all vertices in parallel by drawing a quadrilateral covering the vertex texture [S1]. A shader implements the regression on the fixed-size neighborhood and writes results to a gradient texture [S1].
3.  **On-the-Fly Computation (Alternative):** For dynamic data, the regression is included directly in the volume rendering shader [S1]. This avoids storing a gradient texture but increases per-pixel computation cost [S1].
4.  **Gradient Estimation:** Compute the gradient using linear regression on the $K$ selected neighbors [S1].

**Formulas:**
The gradient is estimated by solving a least-squares problem that minimizes the reconstruction error between the scalar field and a linear approximation around the query vertex $\mathbf{v}_0$:
$$ \min_{\mathbf{g}} \sum_{i=1}^K \left( f(\mathbf{v}_i) - \left( f(\mathbf{v}_0) + \mathbf{g} \cdot (\mathbf{v}_i - \mathbf{v}_0) \right) \right)^2 $$
where $\mathbf{g}$ is the estimated gradient vector [S1]. This expands to the normal equations $(A^T A) \mathbf{g} = A^T \mathbf{b}$, where $A$ contains the displacement vectors $(\mathbf{v}_i - \mathbf{v}_0)$ and $\mathbf{b}$ contains the scalar differences $(f(\mathbf{v}_i) - f(\mathbf{v}_0))$ [S1].

**Parameters:**
*   **$K$ (Fixed Size):** The number of neighbors to encode [S1].
    *   $K=4$: Lowest quality, fastest computation [S1].
    *   $K=8$: Medium quality [S1].
    *   Typical values are small integers (4 or 8) to fit within texture limits and maintain performance [S1].

**Edge Cases and Pitfalls:**
*   **Irregular Connectivity:** Vertex-to-vertex connectivity is irregular and costly to encode in textures [S1]. Fixed-size neighborhoods solve this by enforcing a regular 2D texture layout [S1].
*   **Selection Bias:** The order of neighbor selection matters [S1]. Inverse distance ranking generally produces more accurate estimates than naive distance or random selection for $K > 3$ [S1].
*   **Outliers:** Using a subset of neighbors (e.g., 4 or 8) with inverse distance ranking can yield higher accuracy than using the full neighborhood, suggesting that distant neighbors may act as outliers [S1].
*   **Small $K$:** For $K=3$, unsorted neighbors produced a better estimate than distance-ranked neighbors in tested grid datasets [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_fixed_size(vertex_pos, neighbor_indices, scalar_field, neighbor_positions, K):
    A = []
    b = []
    ref_val = scalar_field[neighbor_indices[0]]
    for i in range(K):
        idx = neighbor_indices[i]
        pos = neighbor_positions[idx]
        val = scalar_field[idx]
        displacement = [pos[j] - vertex_pos[j] for j in range(3)]
        A.append(displacement)
        b.append(val - ref_val)
    return solve_least_squares_3d(A, b)

def solve_least_squares_3d(A, b):
    # Solves min ||A*g - b||^2 for 3D gradient g using normal equations (A^T A) g = A^T b [G]
    ATA = [[0.0]*3 for _ in range(3)]
    ATb = [0.0]*3
    for i, row in enumerate(A):
        val = b[i]
        for r in range(3):
            ATb[r] += row[r] * val
            for c in range(3):
                ATA[r][c] += row[r] * row[c]
    ATA_inv = invert_3x3(ATA)
    gradient = [0.0]*3
    for r in range(3):
        for c in range(3):
            gradient[r] += ATA_inv[r][c] * ATb[c]
    return gradient

def invert_3x3(M):
    # Standard 3x3 matrix inversion [G]
    det = M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0])
    if det == 0.0: return [[0.0]*3 for _ in range(3)]
    inv_det = 1.0 / det
    return [
        [(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
        [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
        [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]
    ]

def select_neighbors(vertex_pos, all_neighbor_indices, neighbor_positions, K, method='inverse_distance'):
    if method == 'unsorted':
        return all_neighbor_indices[:K]
    elif method == 'distance':
        dists = []
        for idx in all_neighbor_indices:
            pos = neighbor_positions[idx]
            dist = sum((pos[j] - vertex_pos[j])**2 for j in range(3))
            dists.append((dist, idx))
        dists.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in dists[:K]]
    elif method == 'inverse_distance':
        dists = []
        for idx in all_neighbor_indices:
            pos = neighbor_positions[idx]
            dist = sum((pos[j] - vertex_pos[j])**2 for j in range(3))
            dists.append((dist, idx))
        dists.sort(key=lambda x: x[0])
        return [idx for _, idx in dists[:K]]
    return all_neighbor_indices[:K]
```

## Subtopics

### Precomputed Gradient Texture
A variant where gradients are computed in a prepass and stored in a texture [S1]. This saves rendering time but requires extra GPU memory [S1].

### On-the-Fly Gradient Reconstruction
Computing gradients directly in the volume rendering shader [S1]. This saves memory but increases rendering cost [S1].

## Operating characteristics
*   **Time Complexity:** $O(K)$ per vertex for gradient computation, where $K$ is small (4 or 8) [S1].
*   **Memory Complexity:** Storing up to $K$ neighbor indices per vertex requires extra memory proportional to the number of vertices [S1]. This is significantly less than storing full connectivity for irregular meshes [S1].
*   **Performance:** Enables interactive exploration of time-varying data sets with low computation cost [S1].
*   **Strengths:** Efficient GPU encoding via regular 2D textures; suitable for dynamic meshes; reduces memory requirements compared to full connectivity [S1].
*   **Limitations:** Accuracy depends on neighbor selection; may be less accurate than full-connectivity methods due to outlier inclusion or insufficient sampling [S1].
*   **When to Use:** Dynamic or time-varying meshes where precomputing gradients is not feasible; scenarios with limited GPU memory; interactive exploration where approximate gradients are acceptable [S1].
*   **When Not to Use:** Static meshes where high-accuracy gradients are critical and memory is not a constraint; scenes with highly irregular scalar fields where neighbor selection is difficult [S1].

## Background
The method was introduced in the context of volume rendering on unstructured meshes, specifically to address the challenges of encoding irregular vertex-to-vertex connectivity for gradient estimation [S1]. It builds on regression methods for gradient reconstruction, which approximate the gradient as a linear combination of neighbor values [S1]. The approach was evaluated for its suitability in GPU-assisted volume rendering, particularly for dynamic data [S1].

## Sources
[S1] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
