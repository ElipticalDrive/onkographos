# Fixed-Size Neighborhood Reconstruction

Also called: Fixed-Size Neighbor Gradient

## Overview
Fixed-Size Neighborhood Reconstruction is a gradient estimation method for unstructured meshes that selects a fixed number of neighbors ($K$) per vertex rather than using all connectivity neighbors [S1]. It solves the problem of irregular vertex-to-vertex connectivity, which is costly to encode and access in GPU texture memory, by enabling efficient, regular 2D texture encoding for dynamic or time-varying data [S1]. It sets itself apart from full-connectivity methods by trading some accuracy for significant gains in memory efficiency and on-the-fly computational feasibility [S1].

## How it works
**Inputs:**
- Vertex positions $\mathbf{p}_i$ and scalar values $s_i$ for the mesh [S1].
- A target neighbor count $K$ [S1].
- A neighbor selection strategy (Unsorted, Distance, or Inverse Distance) [S1].

**Outputs:**
- Per-vertex gradient vectors $\nabla s_i$ [S1].
- Optionally, a gradient texture storing these vectors [S1].

**Data Structures:**
- **Neighbor Texture:** A 2D texture where each texel (or group of texels) corresponds to a vertex [S1]. It stores up to $K$ neighbor indices or positions in a regular layout, allowing standard texture sampling [S1].
- **Gradient Texture:** A 2D texture storing the computed gradient vectors for each vertex [S1].

**Steps:**
1. **Neighbor Selection:** For each vertex $i$, select $K$ neighbors from the available connectivity set [S1]. The selection criteria are:
    - **Unsorted:** Select $K$ neighbors randomly or in arbitrary order [S1].
    - **Distance:** Rank neighbors by distance [S1].
    - **Inverse Distance:** Rank neighbors by inverse distance to prioritize closer neighbors, which contribute more to the gradient estimate [S1].
2. **Preprocessing (Optional):**
    - Traverse all vertices in parallel by drawing a quadrilateral covering the vertex texture [S1].
    - A shader program implements the regression method using the fixed-size neighborhood data stored in the neighbor texture [S1].
    - Write the resulting gradient vectors to the gradient texture [S1].
3. **Alternative Implementation (On-the-fly):**
    - Include the regression-based gradient reconstruction directly within the volume rendering shader [S1].
    - This avoids storing the gradient texture but increases rendering computation cost [S1].

**Formulas:**
The gradient $\nabla s$ is estimated via linear regression on the selected $K$ neighbors [S1]. The method minimizes the weighted sum of squared errors for the linear model $s_j \approx s_i + \nabla s \cdot (\mathbf{p}_j - \mathbf{p}_i)$ [G]. The weights are defined as $w_j = 1 / \|\mathbf{p}_j - \mathbf{p}_i\|$ [S1]. Inverse distance weighting provides better estimates than unweighted regression [S1].

**Parameters:**
- **$K$ (Fixed Size):** The number of neighbors to encode [S1].
    - $K=4$: Lowest quality, fastest computation [S1].
    - $K=8$: Medium quality [S1].
    - Typical values are 4 or 8 [S1].

**Edge Cases and Pitfalls:**
- **Irregular Connectivity:** Vertex-to-vertex connectivity is irregular, making direct texture encoding inefficient [S1]. Fixed-size neighborhoods solve this by regularizing the data structure [S1].
- **Outliers:** Using the full neighborhood may include outliers, reducing accuracy [S1]. A subset with inverse distance ranking often yields higher accuracy than the full set [S1].
- **Small $K$:** For $K=3$, unsorted neighbors may produce a better estimate than inverse distance ranking in grid datasets [S1]. For $K > 3$, inverse distance ranking is superior [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradients(vertices, neighbor_indices, K, strategy):
    """
    Compute gradients for all vertices using a fixed-size neighborhood.
    
    Args:
        vertices: List of (pos: vec3, val: float) tuples.
        neighbor_indices: List of lists, neighbor_indices[i] contains indices of neighbors for vertex i.
        K: Number of neighbors to use.
        strategy: 'unsorted', 'distance', or 'inverse_distance'.
    
    Returns:
        gradients: List of vec3 gradient vectors for each vertex.
    """
    gradients = []
    for i, (pos_i, val_i) in enumerate(vertices):
        # 1. Select K neighbors
        candidates = neighbor_indices[i]
        if len(candidates) <= K:
            selected = candidates
        else:
            if strategy == 'unsorted':
                selected = candidates[:K]
            elif strategy == 'distance':
                candidates.sort(key=lambda j: length(vertices[j].pos - pos_i))
                selected = candidates[:K]
            elif strategy == 'inverse_distance':
                candidates.sort(key=lambda j: 1.0 / max(length(vertices[j].pos - pos_i), 1e-6))
                selected = candidates[:K]
            else:
                raise ValueError("Unknown strategy")

        # 2. Linear regression on selected neighbors
        # Model: s_j = s_i + grad . (p_j - p_i)
        # Minimize sum_k w_k * || (s_k - s_i) - grad . (p_k - p_i) ||^2
        # where w_k = 1 / ||p_k - p_i||
        A = []
        b = []
        W = []
        for j in selected:
            p_j, s_j = vertices[j].pos, vertices[j].val
            diff = p_j - pos_i
            dist = length(diff)
            w = 1.0 / max(dist, 1e-6)
            A.append(diff)
            b.append(s_j - val_i)
            W.append(w)

        # Solve weighted least squares: (A^T W A) grad = A^T W b
        # For 3D, A is Kx3, W is KxK diagonal.
        M = [[0.0]*3 for _ in range(3)]
        v = [0.0]*3
        for k in range(len(A)):
            w_k = W[k]
            a_k = A[k]
            for r in range(3):
                for c in range(3):
                    M[r][c] += w_k * a_k[r] * a_k[c]
                v[r] += w_k * a_k[r] * b[k]

        grad = solve_3x3(M, v)
        gradients.append(grad)
    return gradients

def solve_3x3(M, v):
    """Solve 3x3 linear system M * x = v using Gaussian elimination."""
    aug = [M[i] + [v[i]] for i in range(3)]
    for i in range(3):
        pivot = aug[i][i]
        if abs(pivot) < 1e-9: pivot = 1e-9
        for j in range(i, 4):
            aug[i][j] /= pivot
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
    return [aug[i][3] for i in range(3)]
```

## Operating characteristics
- **Time Complexity:** Depends on $K$ and the regression solve [G]. Since $K$ is small and fixed, it is $O(K)$ per vertex for neighbor selection and a constant-time regression solve [G].
- **Memory Complexity:** Requires storing $K$ neighbors per vertex in a texture [S1]. This is significantly less than storing full connectivity if the average degree is high, but more than storing just the vertex position [G].
- **Measured Performance:** $K=4$ provides the lowest quality but fastest computation; $K=8$ provides medium quality [S1].
- **Scaling:** Suitable for dynamic meshes because the fixed size allows efficient GPU encoding and on-the-fly computation [S1].
- **Strengths:** Efficient GPU encoding due to regular 2D texture layout; suitable for time-varying data; reduces memory requirements compared to full connectivity storage [S1].
- **Limitations:** Accuracy depends on neighbor selection; may be less accurate than full-connectivity methods if global trends are required, though inverse distance ranking often outperforms the full set due to outlier rejection [S1].
- **When to use:** Interactive exploration of time-varying data; dynamic meshes; scenarios where memory bandwidth or texture encoding efficiency is a bottleneck [S1].
- **When not to use:** Not given in the sources.

## Background
- **Origin:** The method is described in "A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes" [S1].
- **History:** It was developed to address the challenges of rendering unstructured meshes on GPUs, particularly for dynamic data where traditional connectivity-based methods are inefficient [S1].
- **Usage:** Used in volume rendering techniques including cell projection, raycasting, and point-based methods [S1].

## Sources
[S1] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
